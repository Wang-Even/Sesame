"""Development-only velocity search for the two reference families."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import design, teacher
from .physics import SPEEDS, Batch, N, check_targets, resources, save_json


def rank(m, v, t):
    # Target net distance, not peak sample velocity. Penalize course drift.
    speed = np.abs(m["vx"] - v)
    cruise = np.maximum(np.abs(m["cruise"] - v) - min(0.02, 0.25 / t), 0.0)
    return (
        speed
        + 0.31 * cruise
        + 0.26 * m["jitter"]
        + 0.14 * m["yaw_rms"]
        + 0.035 * m["yaw_max"]
        + 0.65 * m["y_max"] / t
        + 3.0 * m["fall"]
        + 1.5 * m["nonfoot"]
        + 2.0 * np.maximum(0.032 - m["z"], 0)
        + 0.5 * np.maximum(0.95 - m["up"], 0)
        + 0.18 * np.maximum(m["flight"] - 0.4, 0)
    )


def search(src, speed, folder, budget, batch, seed, workers, init=None):
    rng = np.random.default_rng(seed)
    folder.mkdir(exist_ok=False, parents=True)
    sim = Batch(batch, workers)
    module = teacher if src == "teacher" else design
    samples, files = teacher.fit(speed) if src == "teacher" else (None, [])
    if init is not None:
        with np.load(init / "shortlist.npz") as d:
            samples = d["params"].copy()
    if samples is None:
        raise ValueError("Pass Agent gait search directory to --init")
    bounds = module.LOWER.copy()
    bounds[0] = 4.25
    new_teacher = src == "teacher" and init is None
    save_json(
        folder / "config.json",
        dict(
            seed=seed,
            speed=speed,
            source=src,
            episodes=files,
            init=str(init),
            generations=budget,
            batch=batch,
        ),
    )
    start = time.monotonic()
    top = samples
    cost = None
    commands = None
    last = 0
    for it in range(budget):
        resources()
        a = it / budget
        duration = 84 if a < 0.42 else 147 if a < 0.70 else 260 if a < 0.88 else N
        if not new_teacher:
            duration = 140 if a < 0.45 else 260 if a < 0.76 else N
        p = top[rng.integers(0, min(batch, len(top)), size=batch)].copy()
        if cost is not None:
            m = batch // 4
            p[:m] = top[rng.integers(0, 4, m)]
            p[m : 2 * m] += 0.4 * (top[rng.integers(0, len(top), m)] - top[rng.integers(0, len(top), m)])
        magnitude = 10 ** rng.uniform(-2.2, -0.05, (batch, 1)) * max(0.16, 1 - a)
        p += rng.normal(size=p.shape) * magnitude * module.SCALE
        if new_teacher and a < 0.48:
            count = batch if it == 0 else batch // 4
            t = samples[rng.integers(0, len(samples), size=count)].copy()
            t[:, 2] = rng.random(count)
            t[:, 0] = np.where(rng.random(count) < 0.6, rng.uniform(4.5, 10.5, count), t[:, 0])
            t[:, 7:15] *= rng.uniform(0.8, 2.8, (count, 1))
            if speed > 0.2:
                t[:, 5:7] += rng.uniform(0, 26, (count, 1))
            p[-count:] = t + module.SCALE * rng.normal(size=t.shape) * 0.4
        if last != duration:
            if it or not new_teacher:
                p[: min(len(top), batch // 2)] = top[: batch // 2]
            cost = None
        if src == "agent":
            p[:, 6] %= 1.0
        else:
            p[:, 2] %= 1.0
        p = np.clip(p, bounds, module.UPPER)
        # Reject duplicate motor waveforms, not just duplicate float parameters.
        b = module.program(p, duration)
        metrics = design.measures(sim.trajectory(b))
        loss = rank(metrics, speed, duration / 50)
        if cost is not None:
            p = np.vstack([p, top])
            loss = np.r_[loss, cost]
            b = np.concatenate((b, commands))
        chosen = []
        keys = set()
        for i in np.argsort(loss):
            key = b[i].tobytes()
            if key not in keys:
                chosen.append(i)
                keys.add(key)
            if len(chosen) >= batch:
                break
        top, cost, commands = p[chosen], loss[chosen], b[chosen]
        last = duration
        if it % 10 == 0 or it == budget - 1 or duration == N and it % 4 == 0:
            print(
                f"{src} {speed} gen {it} len {duration} best {cost[0]:.5f} speed peak "
                f"{metrics['vx'].max():.4f} elapsed {time.monotonic() - start:.1f}",
                flush=True,
            )
            np.savez(folder / f"round{it:03d}.npz", params=top, scores=cost)
    if len(top) < batch:
        top = np.resize(top, (batch, top.shape[1]))
    commands = module.program(top, N)
    check_targets(commands)
    metrics = design.measures(sim.trajectory(commands))
    scores = rank(metrics, speed, 10.0)
    ids = np.argsort(scores)
    np.savez(
        folder / "shortlist.npz",
        params=top[ids],
        scores=scores[ids],
        **{k: v[ids] for k, v in metrics.items()},
    )
    summary = [
        dict(
            params=top[i].tolist(), rank=float(scores[i]), **{k: v[i].item() for k, v in metrics.items()}
        )
        for i in ids
    ]
    save_json(folder / "top.json", summary)
    print("FULL", src, speed, {k: round(float(v[ids[0]]), 5) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", choices=["agent", "teacher"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--speeds", type=float, nargs="+", choices=SPEEDS, default=[0.5, 0.3, 0.1])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--seed", type=int, default=73001)
    args = ap.parse_args()
    for v in args.speeds:
        key = f"{round(100 * v):03d}"
        search(
            args.source,
            v,
            args.folder / key,
            args.rounds,
            args.batch,
            args.seed + round(100 * v),
            args.workers,
            args.init / key if args.init else None,
        )
