"""One observation, projection and reward definition for physics and imagination.

Coordinates in state are (x, y, yaw, height, gravity/up, gyro, board pose,
joint rates, four body-local foot positions, displacement velocities). The
actor sees only the predictor history and the selected, immutable reference.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .physics import (
    BOARD_ORDER,
    DEFAULT_PROFILE,
    DIRECTION,
    HIGH,
    INVERSE,
    JOINTS,
    LOW,
    QZERO,
    RATE,
    SPEEDS,
    STAND,
    N,
    check_targets,
)

HISTORY = 6
SENSOR = 39
PREVIEW = (0, 1, 2, 4, 7, 11)
GOAL = 16 * len(PREVIEW) + 5
CRITIC = SENSOR + GOAL
STATE = 41


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def grid(x: torch.Tensor) -> torch.Tensor:
    """Round on the forward pass and use the local identity derivative in BPTT."""
    return x + (torch.round(x) - x).detach()


def gate(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(x, hi), lo)


class TrackingTask(nn.Module):
    def __init__(self, raw, board, speed, residual=3.0):
        super().__init__()
        if speed not in SPEEDS or not 0.1 <= residual <= 8.0:
            raise ValueError("Unknown command speed or residual scale")
        if raw.shape != (N + 1, 46) or board.shape != (N, 8) or not np.isfinite(raw).all():
            raise ValueError("Expect a full 10 second rollout")
        check_targets(board)
        self.speed = float(speed)
        self.residual = float(residual)
        self.rate = float(RATE)
        self.gap = float(min(24.0, max(20.0, np.floor(np.min(board[:, ::4] - board[:, 1::4]) + 1e-6))))
        self.register_buffer("lo", tensor(LOW * 10.0))
        self.register_buffer("hi", tensor(HIGH * 10.0))
        self.register_buffer("order", torch.tensor(INVERSE, dtype=torch.long))
        self.register_buffer("qzero", tensor(QZERO))
        self.register_buffer("direction", tensor(DIRECTION))
        self.register_buffer("stand", tensor(STAND))
        self.register_buffer("ref", tensor(np.concatenate((board, board[-1:]))))
        frames = tensor(raw)
        pose = self.pose(frames)
        pose[:, :2] -= pose[:1, :2].clone()
        dr = pose[1:, :3] - pose[:-1, :3]
        vel = torch.cat((torch.zeros(1, 3), 50.0 * dr), 0)
        target = torch.cat((pose, vel), -1)
        self.register_buffer("target", target)
        indices = torch.clamp(torch.arange(N + 1)[:, None] + torch.tensor(PREVIEW), max=N)
        preview = torch.cat(((target[:, 10:18] - self.stand) / 45.0, (self.ref - self.stand) / 45.0), 1)
        self.register_buffer("preview", preview[indices].flatten(1))
        # Early acceleration occurs during the reference itself. No velocities
        # or externally prescribed motion are assigned to the simulated robot.
        self.register_buffer("goal_v", self.speed * (torch.arange(N + 1) / 12.0).clamp(max=1.0))
        self.register_buffer("path", torch.arange(N + 1) * (0.02 * self.speed))

    def pose(self, frame: torch.Tensor) -> torch.Tensor:
        # Native MuJoCo frame: qpos(15), qvel(14), geom world xyz(12), ground contacts(5).
        w, x, y, z = frame[:, 3:7].unbind(-1)
        angle = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        up = torch.stack((2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), 1)
        deg = (
            self.stand
            + (frame[:, 7:15].index_select(1, self.order) * (180.0 / math.pi) - self.qzero)
            * self.direction
        )
        rates = frame[:, 21:29].index_select(1, self.order) * self.direction
        feet = frame[:, 29:41].reshape(-1, 4, 3) - frame[:, None, :3]
        sn, cs = torch.sin(angle)[:, None], torch.cos(angle)[:, None]
        local = torch.stack(
            (
                feet[:, :, 0] * cs + feet[:, :, 1] * sn,
                -feet[:, :, 0] * sn + feet[:, :, 1] * cs,
                feet[:, :, 2],
            ),
            -1,
        )
        return torch.cat(
            (
                frame[:, :2],
                angle[:, None],
                frame[:, 2:3],
                up,
                frame[:, 18:21],
                deg,
                rates,
                local.flatten(1),
            ),
            1,
        )

    def sensors(self, s: torch.Tensor, index: torch.Tensor, last: torch.Tensor, ema: torch.Tensor):
        error_x = (s[:, 0] - self.path[index]) / 0.10
        error_y = s[:, 1] / 0.06
        heading = s[:, 2] / 0.18
        e_v = (self.goal_v[index] - ema[:, 0]) / 0.07
        speed = torch.ones_like(e_v) * self.speed * 2.0
        extras = torch.stack((speed, error_x, error_y, heading, e_v), 1).clamp(-5.0, 5.0)
        # Absolute progression, lateral drift and heading are visible to the actor.
        sensor = torch.cat(
            (
                extras,
                (s[:, 3:4] - 0.045) / 0.012,
                s[:, 4:7],
                s[:, 7:10] / 6.0,
                (s[:, 10:18] - self.stand) / 45.0,
                s[:, 18:26] / 10.0,
                (last - self.stand) / 45.0,
                ema[:, 0:1] * 2.0,
                ema[:, 1:2] / 0.1,
                ema[:, 2:3] / 2.0,
            ),
            1,
        )
        return sensor.clamp(-5.0, 5.0), torch.cat((self.preview[index], extras), 1)

    def update_history(
        self,
        s: torch.Tensor,
        index: torch.Tensor,
        last: torch.Tensor,
        ema: torch.Tensor,
        history: torch.Tensor,
    ):
        sensor, goal = self.sensors(s, index, last, ema)
        h = torch.cat((history[:, 1:], sensor[:, None, :]), 1)
        h = torch.where((index == 0)[:, None, None], sensor[:, None, :], h)
        return h, goal

    def project(self, request: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        # Use integer tenths for bounds AND pair projection. A saturated hip
        # must never be corrected beyond the other joint's per-frame limit.
        p = grid(last * 10.0)
        l = torch.maximum(self.lo, p - 10.0 * self.rate)
        h = torch.minimum(self.hi, p + 10.0 * self.rate)
        a = gate(grid(request * 10.0), l, h)
        f, r = a[:, ::4], a[:, 1::4]
        gap = 10.0 * self.gap
        mid = gate(
            grid((f + r + gap) / 2.0),
            torch.maximum(l[:, ::4], l[:, 1::4] + gap),
            torch.minimum(h[:, ::4], h[:, 1::4] + gap),
        )
        mask = (f - r) < gap
        ff, rr = torch.where(mask, mid, f), torch.where(mask, mid - gap, r)
        return (
            torch.cat((ff[:, 0:1], rr[:, 0:1], a[:, 2:4], ff[:, 1:2], rr[:, 1:2], a[:, 6:8]), 1) / 10.0
        )

    def command(self, action: torch.Tensor, index: torch.Tensor, last: torch.Tensor):
        request = self.ref[index] + self.residual * torch.tanh(action)
        target = self.project(request, last)
        return target, request

    def reward(self, state, ema, index, actual, request, previous):
        """Score the post-step state at t+1, using the same function in both learners."""
        ref = self.target[index]
        dv = ema[:, 0] - self.goal_v[index]
        ex = state[:, 0] - self.path[index]
        y = state[:, 1]
        a = state[:, 2]
        z = state[:, 3]

        def kernel(e):
            return torch.exp(-e.square())

        v = kernel(dv / (0.047 + 0.060 * self.speed))
        advance = kernel(ex / (0.055 + 0.15 * self.speed))
        lane = kernel(y / 0.058)
        heading = kernel(a / 0.17)
        stable = kernel((z - ref[:, 3]) / 0.012) * kernel((1.0 - state[:, 6]) / 0.07)
        foot = kernel((state[:, 26:38] - ref[:, 26:38]) / 0.009).mean(-1)
        joint = kernel((state[:, 10:18] - ref[:, 10:18]) / 9.0).mean(-1)
        # Penalize commands that need repair; also penalize a measured small hip gap.
        separation = state[:, 10:18:4] - state[:, 11:18:4]
        gap = torch.relu((21.0 - separation) / 4.0).square().mean(-1)
        guard = torch.relu((self.gap - (request[:, ::4] - request[:, 1::4])) / 3.0).square().mean(-1)
        repair = ((actual - request) / self.residual).square().mean(-1)
        delta = ((actual - previous) / 12.0).square().mean(-1)
        prior = ((actual - self.ref[index - 1]) / self.residual).square().mean(-1)
        score = (
            2.0 * v
            + advance
            + 0.9 * lane
            + 0.8 * heading
            + 0.4 * stable
            + 0.6 * foot
            + 0.3 * joint
            - 0.18 * repair
            - 0.12 * gap
            - 0.10 * guard
            - 0.055 * delta
            - 0.08 * prior
        )
        return 0.02 * score

    @staticmethod
    def velocity(current: torch.Tensor, prior: torch.Tensor):
        d = current[:, :3] - prior[:, :3]
        angle = torch.atan2(torch.sin(d[:, 2:3]), torch.cos(d[:, 2:3]))
        return 50.0 * torch.cat((d[:, :2], angle), -1)

    @staticmethod
    def filtered(ema: torch.Tensor, state: torch.Tensor):
        return 0.84 * ema + 0.16 * state[:, 38:41]


def load_task(file: Path, residual=3.0):
    with np.load(file, allow_pickle=False) as d:
        if tuple(d["board_order"]) != BOARD_ORDER or tuple(d["joint_names"]) != tuple(JOINTS):
            raise ValueError("Reference joint order changed")
        if str(d["mapping_sha256"]) != hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest():
            raise ValueError("Reference requires its original calibration profile")
        return TrackingTask(d["state"], d["board"], float(d["speed"]), residual)
