"""Matched CUDA learners with native MuJoCo physics and CPU validation.

Only explicit invocation runs training. Each invocation owns one new output
directory and will not overwrite, stop, or signal any existing experiment.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .env import (
    WalkingEnv,
    run_episode,
    selection_cost,
    summarize,
    training_env,
    validation_env,
)
from .learners import Actor
from .physics import SPEEDS, save_json
from .references import initials
from .task import GOAL, HISTORY, SENSOR, load_task
from .train import digest, key, rss, write_weights

clock = time.perf_counter
MIB = 2**20
EXTRA_STARTS = 8097412


def check(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def hardware():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.free,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    free, used, util = map(int, result.strip().split(","))
    ram = (
        next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        // 1024
    )
    return dict(host_available_mib=ram, gpu_free_mib=free, gpu_used_mib=used, gpu_util_percent=util)


def guard(folder, iteration, initial=False):
    start = clock()
    while True:
        info = hardware()
        if not initial:
            info.update(
                cuda_reserved_mib=torch.cuda.memory_reserved() / MIB,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
                peak_rss_mib=rss(),
            )
        with (folder / "resources.jsonl").open("a") as f:
            print(json.dumps(dict(unix=time.time(), iteration=iteration, **info)), file=f)
        if (
            info["host_available_mib"] >= 8192
            and info["gpu_free_mib"] >= (12288 if initial else 8192)
            and os.getloadavg()[0] < 13
            and (not initial or info["gpu_util_percent"] < 45)
        ):
            return clock() - start
        print("Waiting for available resources", info, flush=True)
        time.sleep(20)


def evaluate(env, model):
    metrics, _ = run_episode(env, model)
    return dict(
        **summarize(metrics),
        mean_return=fmean(metrics["return"]),
        selection=selection_cost(metrics) if env.n == 6 else None,
        by_episode={k: v.tolist() for k, v in metrics.items()},
    )


def as_cpu(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu()
    if isinstance(t, dict):
        return {k: as_cpu(v) for k, v in t.items()}
    return t


def record(f, x):
    print(json.dumps(x, allow_nan=False), file=f, flush=True)


def resolve_reference(args):
    """Load one immutable source for both trackers before any GPU initialization."""
    v = args.speed
    if args.references is not None:
        base = args.references / "teacher" / key(v)
        source = base / "motion.npz"
        record = json.loads((base / "selection.json").read_text())
        ref = digest(source)
        check(
            record["source"] == "mujoco_ppo"
            and record["speed"] == v
            and record["reference_sha256"] == ref
            and record["nominal"]["valid"],
            "Unverified MuJoCo teacher",
        )
        with np.load(source, allow_pickle=False) as motion:
            check(str(motion["checkpoint_sha256"]) == record["checkpoint_sha256"], "Teacher mismatch")
        # Same rates and action definition as train.py and the matched GPU experiment.
        return (
            source,
            ref,
            2e-4 if args.method == "ppo" else 1.6e-4,
            ("residual on board-degree feedforward followed by exact projection"),
        )
    base = args.source / "ppo" / key(v)
    protocol = json.loads((base / "protocol.json").read_text())
    other = json.loads((args.source / "supermimic" / key(v) / "protocol.json").read_text())
    source = base / "motion.npz"
    ref = digest(source)
    check(ref == protocol["reference_sha256"] == other["reference_sha256"], "Reference mismatch")
    lr = protocol["learning_rate"] if args.method == "ppo" else other["learning_rate"]
    return source, ref, lr, protocol["action"]


def run(args, folder, status):
    from .gpu_learners import TrackingPPO, TrackingSuperMimic

    method, v = args.method, args.speed
    ppo = method == "ppo"
    source, ref, lr, action = resolve_reference(args)
    task = load_task(source, 3.0)
    check(task.speed == v, "Incorrect speed")
    shutil.copyfile(source, folder / "motion.npz")
    guard(folder, -1, initial=True)
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "Please expose only GPU 0")
    check(torch.cuda.is_available(), "CUDA not available")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    source_dir = Path(__file__).parent
    config = dict(
        method=method,
        speed=v,
        seed=args.seed,
        reference=str(source),
        reference_sha256=ref,
        family="teacher",
        device="cuda:0",
        physics="native CPU MuJoCo",
        validation="CPU",
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        pid=os.getpid(),
        lr=lr,
        learning_rate=lr,
        envs=24,
        workers=3,
        block=50,
        updates=160,
        eval_every=16,
        extra_starts_seed=EXTRA_STARTS,
        noise=0.32,
        imagined_batch=0 if ppo else args.batch,
        captured=not ppo and not args.eager,
        imagined_horizon=0 if ppo else args.horizon,
        hz=50,
        seconds=10,
        history=HISTORY,
        sensor=SENSOR,
        goal=GOAL,
        residual_scale_deg=3.0,
        projected_gap_deg=task.gap,
        action=action,
        sources={p.name: digest(p) for p in sorted(source_dir.iterdir()) if p.suffix in (".py", ".c")},
    )
    save_json(folder / "protocol.json", config)
    print(
        method, v, config["gpu"], "seed", args.seed, "reference", ref[:10], "pid", os.getpid(), flush=True
    )
    status.update(status="training", pid=os.getpid(), gpu=config["gpu"])
    save_json(folder / "status.json", status)
    torch.cuda.synchronize()
    t0 = clock()
    cpu = Actor()
    fresh = {k: p.detach().clone() for k, p in cpu.named_parameters()}
    initial = hashlib.sha256(b"".join(p.numpy().tobytes() for p in fresh.values())).hexdigest()
    actor = copy.deepcopy(cpu).to("cuda:0")
    env = training_env(task, 24, args.seed + 7001, 3)
    alg = (
        TrackingPPO(actor, env, 50, lr, 0.32)
        if ppo
        else TrackingSuperMimic(actor, env, 50, lr, 0.32, args.horizon, args.batch, capture=not args.eager)
    )
    check(all(p.is_cuda for p in actor.parameters()), "Actor not on GPU")
    torch.cuda.synchronize()
    setup = clock() - t0
    training = setup
    val = validation_env(task, 3)
    config.update(initial_actor_sha256=initial, setup_s=setup)
    save_json(folder / "protocol.json", config)
    val_time = guard_time = 0.0
    imagined = 0
    min_cost = float("inf")
    with (folder / "curve.jsonl").open("x") as curve, (folder / "updates.jsonl").open("x") as log:
        for i in range(161):
            if i % 8 == 0:
                guard_time += guard(folder, i)
            steps = i * 1200
            if i:
                before = clock()
                scores, extra = alg.update()
                torch.cuda.synchronize()
                update_time = clock() - before
                training += update_time
                imagined += extra
                expected = 0 if ppo else max(0, i - 4) * args.batch * args.horizon
                check(imagined == expected, "Wrong imagination budget")
                record(
                    log,
                    dict(
                        iteration=i,
                        steps=steps,
                        imagined=imagined,
                        training_s=training,
                        update_s=update_time,
                        elapsed=clock() - t0,
                        **{k: float(v) for k, v in scores.items()},
                    ),
                )
            if i % 16 and i != 8:
                continue
            t = clock()
            cpu.load_state_dict(actor.state_dict())
            cpu.eval()
            delta = sum(float((p.detach() - fresh[k]).abs().sum()) for k, p in cpu.named_parameters())
            check(np.isfinite(delta) and (not i or delta > 0), "Actor has not learned")
            metrics = evaluate(val, cpu if i else None)
            val_time += clock() - t
            r = dict(
                iteration=i,
                steps=steps,
                imagined=imagined,
                elapsed=clock() - t0,
                training_s=training,
                setup_s=setup,
                evaluation_s=val_time,
                guard_s=guard_time,
                weight_l1_change=delta,
                peak_rss_mib=rss(),
                peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
                **metrics,
            )
            record(curve, r)
            print(
                f"{method} v={v} i={i:3d} sim={steps:6d} model={imagined:6d} train={training:.2f}s "
                f"return={r['mean_return']:.3f} MAE={r['speed_mae'] * 1000:.2f}mm/s "
                f"side={r['abs_side_m'] * 100:.2f}cm GPU={r['peak_cuda_reserved_mib']:.0f}MiB",
                flush=True,
            )
            best = i and r["selection"] < min_cost
            if best or i == 160:
                bundle = dict(
                    version=1,
                    method=method,
                    speed=v,
                    steps=steps,
                    imagined=imagined,
                    actor=cpu.state_dict(),
                    protocol=config,
                    **as_cpu(alg.extras()),
                )
                if best:
                    min_cost = r["selection"]
                    write_weights(folder / "best.pt", bundle)
                    save_json(folder / "validation_best.json", r)
                    status.update(best_steps=steps, best_iter=i, best_cost=min_cost)
                if i == 160:
                    write_weights(folder / "final.pt", bundle)
            status.update({k: value for k, value in r.items() if k not in ("by_episode", "speed")})
            status["validation_speed"] = r["speed"]
            save_json(folder / "status.json", status)
    extra_checks(folder, status, task, cpu, t0)


def extra_checks(folder, status, task, cpu, t0=None):
    # The extra starts never select a checkpoint. Both methods use identical starts.
    before = clock()
    extra_env = WalkingEnv(task, initials(12, EXTRA_STARTS, 1.2), workers=3)
    checks = {}
    for split in ["reference", "best", "final"]:
        if t0 is not None:
            guard(folder, 161)
        if split != "reference":
            model = torch.load(folder / f"{split}.pt", map_location="cpu", weights_only=True)
            cpu.load_state_dict(model["actor"])
        checks[split] = evaluate(extra_env, None if split == "reference" else cpu.eval())
    save_json(folder / "extra_starts.json", checks)
    status.update(
        status="complete",
        best_sha256=digest(folder / "best.pt"),
        final_sha256=digest(folder / "final.pt"),
        total_with_extra_s=clock() - t0 if t0 is not None else None,
        extra_s=clock() - before,
    )
    status.pop("error", None)
    save_json(folder / "status.json", status)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, default=Path("runs/multispeed_20261227/release/training"))
    inputs.add_argument("--references", type=Path, help="Direct MuJoCo PPO release/references directory")
    ap.add_argument("--method", choices=["ppo", "supermimic"], required=True)
    ap.add_argument("--speed", type=float, choices=SPEEDS, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--eager", action="store_true", help="Run without CUDA graph capture")
    args = ap.parse_args()
    check(8 <= args.batch <= 2048 and 8 <= args.horizon <= 32, "Unbounded GPU workload")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = args.output / args.method / key(args.speed)
    folder.mkdir(exist_ok=False, parents=True)
    status = dict(status="preparing", seed=args.seed, method=args.method, speed=args.speed)
    try:
        run(args, folder, status)
    except BaseException:
        status.update(status="interrupted", error=traceback.format_exc())
        save_json(folder / "status.json", status)
        raise


if __name__ == "__main__":
    main()
