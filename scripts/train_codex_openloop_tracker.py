"""Train the official Sesame SuperMimic tracker on disjoint Codex motion programs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ("squat", "bow", "step")


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(base, out, tasks=TASKS):
    rows = list(csv.DictReader((base / "screening.csv").open()))
    rng = random.Random(42)
    splits = {"train": [], "validation": [], "test": []}
    hashes = set()
    records = []
    for task in tasks:
        passed = {}
        for r in rows:
            if (
                r["task"] == task
                and r["condition"] == "nominal"
                and r["passed"] == "True"
            ):
                passed.setdefault(r["candidate"], set()).add(r["timing"])
        ids = sorted(
            name for name, modes in passed.items() if modes == {"sync", "serial"}
        )
        if len(ids) < 3:
            raise ValueError(
                f"{task}: insufficient independent accepted candidates: {ids}"
            )
        rng.shuffle(ids)
        held_count = max(1, min(6, len(ids) // 5)) if task == "leg_lift" else 1
        for split, members in [
            ("train", ids[2 * held_count:]),
            ("validation", ids[:held_count]),
            ("test", ids[held_count:2 * held_count]),
        ]:
            for cand in members:
                name = f"{task}__{cand}"
                trace = base / "screen_traces" / task / cand / "sync.npz"
                prog = base / "candidates" / task / cand / "motion.py"
                ph = sha(prog)
                if ph in hashes:
                    raise ValueError("Duplicate motion program")
                hashes.add(ph)
                trial_metrics = {}
                if task == "leg_lift":
                    from sesame_trajectory_agent.leg_lift_metrics import assess_lift
                    with np.load(trace) as trace_data:
                        metrics = assess_lift(trace_data)
                    if not metrics["passed"]:
                        raise ValueError(f"{name}: included trace failed physical task check")
                    trial_metrics = {key: metrics[key] for key in (
                        "peak_clearance_mm", "hold_median_clearance_mm",
                        "continuous_hold_s", "tripod_support_fraction",
                    )}
                splits[split].append((name, trace))
                records.append(
                    dict(
                        name=name,
                        split=split,
                        source=str(trace.relative_to(base)),
                        trace_sha256=sha(trace),
                        program_sha256=ph,
                        **trial_metrics,
                    )
                )
    meta_old = json.loads(
        (ROOT / "datasets/course_comparison_20261115/common_test/meta.json").read_text()
    )
    frames_expected = None
    for split, clips in splits.items():
        d = out / "data" / split
        d.mkdir(parents=True, exist_ok=False)
        arrays = {}
        names = []
        ends = []
        total = 0
        for name, trace in clips:
            with np.load(trace) as z:
                time = z["time_s"]
                assert np.allclose(np.diff(time), 0.02)
                p, q = z["root_pos_w"], z["root_quat_w"]
                r = Rotation.from_quat(q[:, [1, 2, 3, 0]])
                w = (r[1:] * r[:-1].inv()).as_rotvec() / 0.02
                ang = np.vstack([w[:1], (w[:-1] + w[1:]) / 2, w[-1:]])
                assert list(z["joint_names"]) == meta_old["joint_names"]
                data = dict(
                    root_pos_w=p,
                    root_quat_w=q,
                    root_lin_vel_w=np.gradient(p, 0.02, axis=0),
                    root_ang_vel_w=ang,
                    joint_pos=z["joint_pos"],
                    joint_vel=z["joint_vel"],
                )
                for key, a in data.items():
                    if not np.isfinite(a).all():
                        raise ValueError(name)
                    arrays.setdefault(key, []).append(a.astype("float32"))
                total += len(p)
                ends.append(total)
                names.append(name)
                if frames_expected is None:
                    frames_expected = len(p)
                assert len(p) == frames_expected
        for key, chunks in arrays.items():
            np.save(d / (key + ".npy"), np.concatenate(chunks))
        np.save(d / "motion_ends.npy", np.array(ends, dtype=np.int64))
        write(d / "motion_names.json", names)
        write(d / "joint_names.json", meta_old["joint_names"])
        write(
            d / "meta.json",
            dict(
                meta_old,
                clips=len(names),
                frames=total,
                duration_h=(total - len(names)) * 0.02 / 3600,
                description="Codex independent program IDs, nominal synchronous simulated execution",
            ),
        )
    write(
        out / "split.json",
        dict(
            seed=42,
            preselection="Both nominal timing modes passed the predefined task checks",
            records=records,
            model_selection="Final checkpoint at fixed budget",
            eval_steps=frames_expected - 1,
        ),
    )
    return frames_expected - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=1048576)
    parser.add_argument("--tasks", nargs="+", choices=(*TASKS, "leg_lift"), default=TASKS)
    args = parser.parse_args()
    base = args.run.resolve()
    out = base / "tracker"
    out.mkdir(exist_ok=False)
    steps = prepare(base, out, args.tasks)
    data = out / "data"
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/train_research_sesame.py"),
        "--method",
        "supermimic",
        "--output",
        str(out / "training"),
        "--seed",
        "42",
        "--envs",
        "512",
        "--steps",
        str(args.steps),
        "--width",
        "512",
        "--batch",
        "2048",
        "--horizon",
        "16",
        "--wm-batch",
        "512",
        "--wm-batches",
        "10",
        "--eval-every",
        "131072",
        "--eval-steps",
        str(steps),
        "--motion-file",
        str(data / "train"),
        "--validation-file",
        str(data / "validation"),
        "--test-file",
        str(data / "test"),
        "--physics-dt",
        ".0005",
        "--sampling-mode",
        "uniform",
        "--diagnostic-only-metrics",
        "velocity_rmse_m_s",
        "contact_foot_speed_rms_m_s",
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "WANDB_MODE": "disabled",
        "XDG_CACHE_HOME": str(ROOT / ".runtime/research_cache"),
    }
    # Same architecture, batch sizes and physics period as the course H=16 ablation.
    cache = (
        ROOT
        / ".runtime/course_comparison_cache/course_comparison_dense_20261116/supermimic_h16"
    )
    if cache.is_dir():
        env.update(
            TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
        )
    write(out / "launch.json", dict(command=cmd, cache=str(cache), from_scratch=True))
    with (out / "training.log").open("w") as f:
        subprocess.run(
            cmd, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True
        )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_codex_openloop_tracker.py"),
            str(base),
        ],
        check=True,
        cwd=ROOT,
        env=env,
    )


if __name__ == "__main__":
    main()
