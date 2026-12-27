"""Agent-authored, constrained forward motion programs and physical selection.

Search only nominal / development rollouts. Candidate angles are transformed
before simulating. A reference is a record of real MuJoCo states, never a desired
root trajectory spliced into the state. See also teacher.py for non-Agent sources.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .physics import (
    HZ,
    STAND,
    Batch,
    N,
    check_targets,
    project,
    resources,
    save_json,
    up,
    yaw,
)

# Shared phase, alternating left/right, separate fore/hind offsets and duty cycle.
# Front and rear hip offsets are physical angles in degrees. Peaks are projected
# before evaluation. Parameters are defined on continuous time, not stored states.
FIELDS = (
    "period_ticks",
    "center",
    "amp",
    "knee_base",
    "knee_amp",
    "knee_lag",
    "start_phase",
    "hind_phase",
    "center_shift",
    "hind_amp_ratio",
    "hind_knee_bias",
    "hind_lag",
    "hip_harmonic",
    "knee_harmonic",
    "ramp_ticks",
    "steer",
    "hind_hip_harmonic",
)
LOWER = np.array(
    [5.75, 14, 6, -12, 4, -0.24, 0, 0.28, -18, 0.55, -16, -0.16, -0.35, -0.5, 5, -0.05, -0.3]
)
UPPER = np.array([23, 60, 64, 62, 60, 0.24, 1, 0.72, 18, 1.55, 16, 0.16, 0.35, 0.5, 29, 0.05, 0.3])
CENTER = np.array([11.0, 35, 26, 19, 23, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 14, 0, 0])
SCALE = np.array([3.0, 8, 11, 14, 10, 0.055, 0.24, 0.060, 7, 0.18, 6, 0.047, 0.14, 0.17, 5, 0.009, 0.12])


def program(params, frames=N):
    a = np.atleast_2d(params).astype(float)
    (period, h0, amp, b, k, lag, start, hind, shift, ha, kb, hl, hh, kh, ramp, steer, hh2) = [
        v[:, None, None] for v in a.T
    ]
    j = np.arange(frames)[None, :, None]
    rear = np.array([0, 1, 0, 1.0])
    side = np.array([1, 1, -1, -1.0])
    angle = (j / period + start + rear * hind + (1 - side) * 0.25) * (2 * np.pi)
    knee_phase = angle - (lag + rear * hl) * (2 * np.pi)
    hip = (
        (1 - 2 * rear) * h0
        + shift
        + amp
        * (1 + (ha - 1) * rear)
        * (1 + steer * side)
        * (np.sin(angle) + (hh + rear * hh2) * np.sin(2 * angle))
    )
    knee = b + kb * rear + k * (np.cos(knee_phase) + kh * np.cos(2 * knee_phase))
    raw = np.concatenate([hip[:, :, :2], knee[:, :, :2], hip[:, :, 2:], knee[:, :, 2:]], -1)
    x = np.minimum(1.0, (j + 1.0) / ramp)
    return project(STAND + (raw - STAND) * x * x * (3 - 2 * x))


def measures(states):
    xy = states[:, :, :2] - states[:, :1, :2]
    f = states.shape[1] - 1
    t = f / HZ
    a = np.unwrap(yaw(states), axis=1)
    vx = xy[:, -1, 0] / t
    window = min(25, f // 3)
    vs = (xy[:, window:, 0] - xy[:, :-window, 0]) * (HZ / window)
    steady = vs[:, min(20, f // 4) :]
    gap = up(states)
    return dict(
        vx=vx,
        cruise=steady.mean(1),
        jitter=steady.std(1),
        y=xy[:, -1, 1],
        y_max=abs(xy[:, :, 1]).max(1),
        yaw_rms=np.sqrt((a * a).mean(1)),
        yaw_max=abs(a).max(1),
        z=states[:, :, 2].min(1),
        up=gap.min(1),
        fall=((states[:, :, 2] < 0.023) | (gap < 0.5)).any(1),
        nonfoot=states[:, 1:, 45].mean(1),
        flight=(states[:, 1:, 41:45].sum(-1) == 0).mean(1),
    )


def cost(m, target, duration, final=False):
    error = abs(m["vx"] - target)
    return (
        error
        + (0.40 if not final else 0.12) * abs(m["cruise"] - target)
        + 0.29 * m["jitter"]
        + (0.23 if final else 0.12) * m["yaw_rms"]
        + 0.035 * m["yaw_max"]
        + (0.35 if final else 0.28) * m["y_max"] / duration
        + 5.0 * m["fall"]
        + 2.0 * m["nonfoot"]
        + 2.0 * np.maximum(0.032 - m["z"], 0)
        + 0.5 * np.maximum(0.93 - m["up"], 0)
    )


def population(rng, batch, iteration, bank, target):
    q = CENTER + SCALE * rng.normal(size=(batch, len(CENTER)))
    q[:, 6] = rng.random(batch)
    if target < 0.15:
        q[:, 0] += 3
        q[:, 2] *= 0.48
        q[:, 3] *= 0.45
    else:
        q[:, 3] += 8
    n = len(bank)
    if n > 0:
        delta = max(0.1, 1 - iteration / 50)
        p = rng.integers(0, min(n, batch), size=batch)
        pool = bank[p]
        sigma = 10 ** rng.uniform(-1.75, -0.05, (batch, 1)) * (0.45 + delta)
        query = pool + sigma * SCALE * rng.normal(size=q.shape)
        cross = rng.random(batch) < 0.20
        query[cross] += 0.40 * (
            bank[rng.integers(0, n, size=cross.sum())] - bank[rng.integers(0, n, size=cross.sum())]
        )
        new = rng.random(batch) < (0.10 if iteration > 5 else 0.50)
        query[new] = q[new]
        q = query
    q[:, 6] %= 1.0
    return np.clip(q, LOWER, UPPER)


def search(speed, folder, rounds=36, batch=30, workers=3, seed=42):
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    sim = Batch(batch, workers)
    bank = np.empty((0, len(CENTER)))
    scores = np.empty(0)
    prev_f = 0
    started = time.monotonic()
    save_json(
        folder / "config.json",
        dict(
            goal=speed,
            rounds=rounds,
            batch=batch,
            seed=seed,
            fields=FIELDS,
            source="MimicAgent local authored gait program and CPU MuJoCo",
        ),
    )
    for i in range(rounds):
        resources()
        f = 86 if i < rounds * 0.58 else (170 if i < rounds * 0.87 else 300)
        p = population(rng, batch, i, bank, speed)
        if i and f != prev_f:
            p[: min(len(bank), batch)] = bank[:batch]
            bank = bank[:0]
        m = measures(sim.trajectory(program(p, f)))
        v = cost(m, speed, f / HZ)
        if len(bank):
            p = np.vstack((p, bank))
            v = np.r_[v, scores]
        ids = np.argsort(v)[:batch]
        bank, scores = p[ids], v[ids]
        prev_f = f
        if i % 4 == 0 or i == rounds - 1:
            np.savez(folder / f"round{i:03d}.npz", params=bank, scores=scores)
            print(
                f"{speed:.2f} gen {i:3d} frames {f} peak {m['vx'].max():.4f} best cost {scores[0]:.4f}"
                f" elapsed {time.monotonic() - started:.1f}",
                flush=True,
            )
    # Full 10 seconds from a stationary pose, only on held-in nominal dynamics.
    resources()
    commands = program(bank)
    check_targets(commands)
    m = measures(sim.trajectory(commands))
    scores = cost(m, speed, 10.0, True)
    ids = np.argsort(scores)
    np.savez(
        folder / "shortlist.npz",
        params=bank[ids],
        scores=scores[ids],
        **{k: v[ids] for k, v in m.items()},
    )
    save_json(
        folder / "top.json",
        [dict(params=bank[j].tolist(), **{k: v[j].item() for k, v in m.items()}) for j in ids[:8]],
    )
    print("FULL", speed, {k: v[ids[0]].item() for k, v in m.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.5, 0.3, 0.1])
    ap.add_argument("--batch", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=36)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for s in a.speeds:
        search(
            s, a.folder / f"{round(s * 100):03d}", a.rounds, a.batch, a.workers, a.seed + round(s * 100)
        )
