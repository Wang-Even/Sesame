"""Train fresh independent speed-specific trackers. Launch explicitly as a module."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import resource
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .env import run_episode, selection_cost, summarize, training_env, validation_env
from .learners import Actor, TrackingPPO, TrackingSuperMimic
from .physics import SPEEDS, resources, save_json
from .task import GOAL, HISTORY, SENSOR, load_task

METHODS = {"ppo": "teacher", "supermimic": "teacher", "mimicagent": "agent"}


def key(v):
    return f"{round(v * 100):03d}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_weights(dest, data):
    tmp = dest.with_suffix(".saving")
    torch.save(data, tmp)
    tmp.replace(dest)


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def train(a, method, speed):
    resources()
    folder = a.root / a.run / str(method) / key(speed)
    source = a.root / a.refs / METHODS[method] / key(speed) / "motion.npz"
    task = load_task(source, a.residual)
    if task.speed != speed:
        raise ValueError("Reference and policy target do not match")
    folder.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(source, folder / "motion.npz")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    lr = a.ppo_lr if method == "ppo" else a.sm_lr
    agent = Actor()
    fresh = {name: t.detach().clone() for name, t in agent.named_parameters()}
    opts = dict(
        method=method,
        speed=speed,
        seed=a.seed,
        reference=str(source),
        reference_sha256=digest(source),
        family=METHODS[method],
        action="residual on board-degree feedforward followed by exact projection",
        residual_scale_deg=a.residual,
        projected_gap_deg=task.gap,
        hz=50,
        seconds=10,
        sensor=SENSOR,
        history=HISTORY,
        goal=GOAL,
        learning_rate=lr,
        workers=a.workers,
        envs=a.envs,
        block=a.block,
        updates=a.updates,
        eval_every=a.eval_every,
        imagined_batch=a.batch if method != "ppo" else 0,
        imagined_horizon=a.horizon if method != "ppo" else 0,
        noise=a.noise,
        device="cpu",
        torch=str(torch.__version__),
        sources={
            p.name: digest(p)
            for p in sorted(Path(__file__).parent.glob("*"))
            if p.suffix in (".py", ".c")
        },
    )
    save_json(folder / "protocol.json", opts)
    t0 = time.monotonic()
    env = training_env(task, a.envs, a.seed + 7001, a.workers)
    val = validation_env(task, a.workers)
    if method == "ppo":
        alg = TrackingPPO(agent, env, a.block, lr, a.noise)
    else:
        alg = TrackingSuperMimic(agent, env, a.block, lr, a.noise, a.horizon, a.batch)
    status = dict(status="running", method=method, speed=speed, steps=0, imagined=0)
    save_json(folder / "status.json", status)
    steps = imagined = 0
    best = float("inf")
    try:
        with (
            (folder / "curve.jsonl").open("x", buffering=1) as curve,
            (folder / "updates.jsonl").open("x", buffering=1) as log,
        ):
            for i in range(a.updates + 1):
                if i % 5 == 0:
                    resources()
                if i:
                    scores, extra = alg.update()
                    imagined += extra
                    steps += a.block * a.envs
                    log.write(
                        json.dumps(
                            dict(
                                iteration=i,
                                steps=steps,
                                imagined=imagined,
                                elapsed=time.monotonic() - t0,
                                **scores,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                if i and i % a.eval_every and i != a.updates and i != min(8, a.eval_every):
                    continue
                agent.eval()
                metrics, _ = run_episode(val, agent if i else None)
                rank = selection_cost(metrics)
                delta = sum(
                    float((p.detach() - fresh[k]).abs().sum()) for k, p in agent.named_parameters()
                )
                record = dict(
                    iteration=i,
                    steps=steps,
                    imagined=imagined,
                    selection=rank,
                    elapsed=time.monotonic() - t0,
                    weight_l1_change=delta,
                    peak_rss_mib=rss(),
                    **summarize(metrics),
                    nominal={k: v[0].item() for k, v in metrics.items()},
                    by_episode={k: v.tolist() for k, v in metrics.items()},
                )
                curve.write(json.dumps(record, allow_nan=False) + "\n")
                print(
                    f"{method} {speed:.2f} it {i:4d} {steps:7d} steps + {imagined} imagined, "
                    f"v {metrics['vx'][0]:.4f} avg {record['speed']:.4f} |y| {record['abs_side_m']:.3f} "
                    f"yaw {record['yaw_deg']:.2f} gap {record['min_gap_deg']:.1f} falls {record['falls']} "
                    f"cost {rank:.5f} rss {rss()} MiB {record['elapsed']:.1f}s",
                    flush=True,
                )
                if i:
                    if not np.isfinite(delta) or delta <= 0 or (method != "ppo" and not imagined):
                        raise RuntimeError("Training update did not change actor weights")
                    bundle = dict(
                        version=1,
                        method=method,
                        speed=speed,
                        steps=steps,
                        imagined=imagined,
                        actor=agent.state_dict(),
                        protocol=opts,
                        **alg.extras(),
                    )
                    write_weights(folder / "latest.pt", bundle)
                    if rank < best:
                        best = rank
                        status.update(best_iter=i, best_steps=steps, best_cost=rank)
                        save_json(folder / "validation_best.json", record)
                        write_weights(folder / "best.pt", bundle)
                status.update(
                    steps=steps, imagined=imagined, elapsed=record["elapsed"], peak_rss_mib=rss()
                )
                save_json(folder / "status.json", status)
        (folder / "latest.pt").replace(folder / "final.pt")
        status.update(
            status="complete",
            best_sha256=digest(folder / "best.pt"),
            final_sha256=digest(folder / "final.pt"),
        )
        save_json(folder / "status.json", status)
    except BaseException:
        status.update(status="interrupted", error=traceback.format_exc())
        save_json(folder / "status.json", status)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", choices=SPEEDS, required=True)
    ap.add_argument("--run", default="training")
    ap.add_argument("--refs", default="references")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--envs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--updates", type=int, default=160)
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--ppo-lr", type=float, default=2e-4)
    ap.add_argument("--sm-lr", type=float, default=1.6e-4)
    ap.add_argument("--noise", type=float, default=0.32)
    ap.add_argument("--residual", type=float, default=3.0)
    a = ap.parse_args()
    if (
        not 4 <= a.envs <= 48
        or not 10 <= a.block <= 128
        or not 4 <= a.horizon <= 32
        or not 8 <= a.batch <= 512
        or not 1 <= a.workers <= 6
        or a.updates < 6
        or a.eval_every < 6
        or a.envs * a.block % 4
        or not 0 < a.noise <= 1
    ):
        ap.error("Invalid CPU training budget or data shape")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        ap.error("Run with CUDA_VISIBLE_DEVICES='' on the shared host")
    for s in a.speeds:
        for m in a.methods:
            train(a, m, s)
            gc.collect()
