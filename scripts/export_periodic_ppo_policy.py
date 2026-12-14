"""Export the composed deterministic walking action using the original RSL-RL actor."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_rl.periodic_policy import PeriodicActionMap


class WalkingController(nn.Module):
    def __init__(self, action_map, normalizer, actor):
        super().__init__()
        self.mapping = action_map
        self.normalizer = normalizer
        self.actor = actor

    def forward(self, obs36: torch.Tensor, episode_step: torch.Tensor) -> torch.Tensor:
        inputs = self.mapping.actor_input(obs36, episode_step)
        raw = self.actor(self.normalizer(inputs))
        return self.mapping.joint_actions(raw, episode_step)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_noise_free_rollout(policy, trace_path):
    """Reconstruct noise-free actor inputs from the independently recorded Isaac state."""
    with np.load(trace_path, allow_pickle=False) as trace:
        state = {
            key: torch.from_numpy(trace[key][:-1].copy())
            for key in (
                "root_quat_w",
                "root_lin_vel_w",
                "root_ang_vel_w",
                "joint_pos",
                "joint_vel",
                "applied_actions",
            )
        }
        expected = torch.from_numpy(trace["applied_actions"][1:].copy())
    quat = state["root_quat_w"]
    vector = -quat[:, 1:4]

    def body(world):
        cross = 2 * torch.linalg.cross(vector, world)
        return world + quat[:, :1] * cross + torch.linalg.cross(vector, cross)

    n = len(expected)
    gravity = torch.tensor([0.0, 0.0, -1.0]).expand(n, -1)
    command = torch.tensor([0.10, 0.0, 0.0]).expand(n, -1)
    stand = torch.deg2rad(
        torch.tensor([135.0, 45.0, 45.0, 135.0, 0.0, 180.0, 0.0, 180.0])
    )
    obs = torch.cat(
        (
            5 * body(state["root_lin_vel_w"]),
            0.25 * body(state["root_ang_vel_w"]),
            body(gravity),
            5 * body(command),
            state["joint_pos"] - stand,
            state["joint_vel"] / 10.471975512,
            state["applied_actions"],
        ),
        dim=-1,
    )
    actual = policy(obs.clamp(-20, 20), torch.arange(n))
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    return float((actual - expected).abs().max())


def export(run, arm, seed, output, source):
    reference = run / "reference/periodic_reference.json"
    mapping = PeriodicActionMap.from_file(reference, arm).eval()
    folder = source or run / "training" / f"{arm}_seed{seed}"
    config = json.loads((folder / "ppo_config.json").read_text())
    kwargs = config["policy"].copy()
    kwargs.pop("class_name")
    training_obs = 36 if arm == "A" else 38
    sample = TensorDict({"policy": torch.zeros(1, training_obs)}, batch_size=[1])
    original = ActorCritic(sample, config["obs_groups"], 8, **kwargs).cpu().eval()
    checkpoint = folder / "final.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    original.load_state_dict(state["model_state_dict"])
    wrapped = WalkingController(
        mapping, original.actor_obs_normalizer, nn.Sequential(*list(original.actor))
    ).eval()
    output.mkdir(exist_ok=True, parents=True)
    name = f"{arm}_seed{seed}"
    path = output / f"{name}.pt"
    with torch.inference_mode():
        compiled = torch.jit.freeze(torch.jit.script(wrapped))
        compiled.save(str(path))
        loaded = torch.jit.load(str(path)).eval()
        rng = torch.Generator().manual_seed(92741)
        maximum = 0.0
        for n in (1, 32, 501):
            ticks = torch.arange(n, dtype=torch.int64)
            obs = torch.randn((n, 36), generator=rng)
            if n > 1:
                obs[0] = 0.0
            pack = TensorDict(
                {"policy": mapping.actor_input(obs, ticks)}, batch_size=[n]
            )
            expected = mapping.joint_actions(original.act_inference(pack), ticks)
            actual = loaded(obs, ticks)
            maximum = max(maximum, float((actual - expected).abs().max()))
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        rollout_errors = {}
        environment = run / "evaluation" / "environment_config.json"
        if source is None and environment.is_file():
            conditions = ["nominal"]
            if not json.loads(environment.read_text())["dr_observation_noise"]:
                conditions.append("randomized")
            for condition in conditions:
                trace_path = run / "evaluation" / "traces" / f"{name}_{condition}.npz"
                if trace_path.is_file():
                    rollout_errors[condition] = check_noise_free_rollout(
                        loaded, trace_path
                    )
    return dict(
        arm=arm,
        seed=seed,
        file=path.name,
        weights_sha256=sha(checkpoint),
        artifact_sha256=sha(path),
        reference_sha256=sha(reference),
        max_abs_error=maximum,
        rollout_max_abs_error=rollout_errors,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument(
        "--arms", nargs="+", default=["A", "B", "D"], choices=["A", "B", "D"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--source",
        type=Path,
        help="Use a single known training directory for a smoke test.",
    )
    a = ap.parse_args()
    if a.source and len(a.arms) * len(a.seeds) != 1:
        ap.error("--source needs one arm and one seed")
    out = a.output or a.run / "inference"
    results = [
        export(a.run, arm, seed, out, a.source) for arm in a.arms for seed in a.seeds
    ]
    (out / "manifest.json").write_text(json.dumps(results, indent=2))
    print(out, max(r["max_abs_error"] for r in results))


if __name__ == "__main__":
    main()
