"""Pair authored and frozen-policy serial commands under the same held-out dynamics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sesame_trajectory_agent.open_loop_physics import make_conditions, replay
from test_codex_openloop_skills import assess
from sesame_trajectory_agent.leg_lift_metrics import assess_lift


def trial(job):
    task, source, candidate, seed_index, condition, initial, angles = job
    trace = replay(
        angles, timing="serial", condition=condition, initial_pose_rad=initial
    )
    return dict(
        task=task,
        source=source,
        candidate=candidate,
        condition=f"test{seed_index + 1}",
        **(assess_lift(trace) if task == "leg_lift" else assess(task, trace)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    base = args.run.resolve()
    out = base / "tracker/evaluation"
    nominal = json.loads((out / "summary.json").read_text())
    conditions = make_conditions(12, 92741)
    screen = base / "replay_protocol.json"
    screen_conditions = json.loads(screen.read_text())["test_conditions"] if screen.is_file() else None
    if screen_conditions is not None and conditions != screen_conditions:
        raise ValueError(
            "Perturbations differ from the fixed-command screening protocol"
        )
    jobs = []
    for key, result in nominal["skills"].items():
        task = key.split("__")[0]
        if not result["completed"]:
            raise ValueError(f"{task}: policy targets end early")
        candidate = result["candidate"]
        with np.load(
            base / "candidates" / task / candidate / "reference.npz"
        ) as reference:
            authored = reference["joint_pos"]
        with np.load(out / key / "policy.npz") as policy:
            issued = policy["executed_joint_target"]
        # The native replay array includes the final timestamp, after the last command.
        frozen = np.vstack([issued, issued[-1]])
        if authored.shape != frozen.shape:
            raise ValueError(f"{task}: command tables cover different time spans")
        for i, condition in enumerate(conditions):
            for source, angles in (("authored", authored), ("frozen_policy", frozen)):
                jobs.append(
                    (task, source, candidate, i, condition, authored[0], angles)
                )

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial, jobs))
    with (out / "frozen_serial_held_out.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        seed=92741,
        conditions=12,
        replay="unrounded, sequential 20 ms servo writes",
        skills={},
    )
    gait_amplitude = {"squat": "drop_mm", "bow": "bow_deg", "step": "forward_mm"}
    for key, result in nominal["skills"].items():
        task = key.split("__")[0]
        if task == "leg_lift":
            ranges = ("peak_clearance_mm", "hold_median_clearance_mm", "continuous_hold_s",
                      "tripod_support_fraction", "final_lf_contact_fraction")
        else:
            ranges = (gait_amplitude[task], "lateral_mm", "final_yaw_deg", "lifted_feet",
                      "nonfoot_contact_fraction")
        summary["skills"][key] = {}
        for src in ("authored", "frozen_policy"):
            group = [r for r in rows if r["task"] == task and r["source"] == src
                     and r["candidate"] == result["candidate"]]
            summary["skills"][key][src] = dict(
                candidate=group[0]["candidate"],
                passed=sum(r["passed"] for r in group),
                total=len(group),
                ranges={
                    k: [min(r[k] for r in group), max(r[k] for r in group)]
                    for k in ranges
                },
                violation_counts={
                    v: sum(v in r["violations"].split(",") for r in group)
                    for v in sorted(
                        {v for r in group for v in r["violations"].split(",") if v}
                    )
                },
            )
    (out / "frozen_serial_held_out.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            task: {src: stats["passed"] for src, stats in sources.items()}
            for task, sources in summary["skills"].items()
        }
    )


if __name__ == "__main__":
    main()
