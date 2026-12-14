"""Map course observations and PPO actions to a phase-conditioned joint controller."""
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn

FIRMWARE_ORDER = ("R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4")


class PeriodicActionMap(nn.Module):
    """The caller supplies the number of control steps since this episode reset."""

    def __init__(self, table: Tensor, period_s: float, ramp_s: float, dt: float, arm: str):
        super().__init__()
        if arm not in {"A", "B", "C", "D"}:
            raise ValueError(f"Unknown periodic PPO arm {arm}")
        if table.ndim != 2 or table.shape[1] != 8 or table.shape[0] < 2:
            raise ValueError("Expected at least two eight-joint samples per period")
        if not torch.isfinite(table).all() or table.abs().max() > 1.000001:
            raise ValueError("Expected normalized finite joint targets in [-1,1]")
        if not all(math.isfinite(v) and v > 0 for v in (period_s, ramp_s, dt)):
            raise ValueError("Period, ramp duration and control interval must be positive")
        self.arm = arm
        self.period_s = float(period_s)
        self.ramp_s = float(ramp_s)
        self.dt = float(dt)
        self.register_buffer("table", table.detach().clone().to(dtype=torch.float32))

    @classmethod
    def from_file(cls, path, arm):
        reference = json.loads(Path(path).read_text())
        if tuple(reference["joint_names"]) != FIRMWARE_ORDER or abs(reference["control_dt_s"] - 0.02) > 1e-9:
            raise ValueError("Reference joint order or control interval does not match the walking task")
        return cls(torch.tensor(reference["normalized_actions"]), reference["period_s"],
                   reference["ramp_s"], reference["control_dt_s"], arm)

    def phase(self, episode_step: Tensor) -> Tensor:
        # Work in steps to avoid accumulated clock drift across repeated cycles.
        return torch.remainder(episode_step.to(self.table.dtype) / (self.period_s / self.dt), 1.0)

    @torch.jit.export
    def actor_input(self, obs36: Tensor, episode_step: Tensor) -> Tensor:
        if self.arm == "B" or self.arm == "D":
            angle = (2.0 * math.pi) * self.phase(episode_step)
            return torch.cat([obs36, torch.stack([angle.sin(), angle.cos()], dim=-1)], dim=-1)
        return obs36

    @torch.jit.export
    def reference(self, episode_step: Tensor) -> Tensor:
        n = self.table.size(0)
        index = self.phase(episode_step) * n
        lower = torch.floor(index).long()
        fraction = (index - lower).unsqueeze(-1)
        signal = torch.lerp(self.table[lower % n], self.table[(lower + 1) % n], fraction)
        x = torch.clamp(episode_step.to(self.table.dtype) * (self.dt / self.ramp_s), min=0., max=1.)
        return signal * (x * x * (3.0 - 2.0 * x)).unsqueeze(-1)

    @torch.jit.export
    def joint_actions(self, raw8: Tensor, episode_step: Tensor) -> Tensor:
        if self.arm == "C":
            return self.reference(episode_step)
        if self.arm == "D":
            raw8 = self.reference(episode_step) + raw8
        return raw8.clamp(-1.0, 1.0)


class PeriodicTrainingEnv:
    """Compose the action before the existing RSL wrapper and Isaac actuator path."""

    def __init__(self, wrapped, action_map):
        self.wrapped = wrapped
        self.action_map = action_map

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def _policy_observations(self, data):
        return data.set("policy", self.action_map.actor_input(data["policy"], self.wrapped.episode_length_buf))

    def get_observations(self):
        return self._policy_observations(self.wrapped.get_observations())

    def reset(self):
        obs, extras = self.wrapped.reset()
        return self._policy_observations(obs), extras

    def step(self, actions):
        combined = self.action_map.joint_actions(actions, self.wrapped.episode_length_buf)
        obs, rewards, dones, extras = self.wrapped.step(combined)
        return self._policy_observations(obs), rewards, dones, extras
