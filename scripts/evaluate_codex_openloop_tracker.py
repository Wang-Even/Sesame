"""Measure final SuperMimic actions on held-out authored motion programs."""

from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/supermimic_official_5efbf114/src")]
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg
from sesame_research import evaluation
from sesame_trajectory_agent.open_loop_physics import FEET, JOINTS, replay
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from test_codex_openloop_skills import assess


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def score_skill(task, trace):
    if task == "leg_lift":
        from sesame_trajectory_agent.leg_lift_metrics import assess_lift
        return assess_lift(trace)
    return assess(task, trace)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--output", type=Path, help="Write a separate evaluation replicate here")
    args = ap.parse_args()
    base = args.run.resolve()
    tracker = base / "tracker"
    out = args.output.resolve() if args.output else tracker / "evaluation"
    out.mkdir(exist_ok=False, parents=True)
    data = tracker / "data/test"
    names = read(data / "motion_names.json")
    tr = tracker / "training"
    proto = read(tr / "protocol.json")
    steps = proto["args"]["eval_steps"]
    assert names and torch.cuda.is_available()
    task_ids = [name.split("__")[0] for name in names]
    original = evaluation.make_cfg

    def sensed(*args, **kwargs):
        cfg = original(*args, **kwargs)
        cfg.scene.sensors = (
            ContactSensorCfg(
                name="ground_contact",
                primary=ContactMatch(mode="geom", pattern=".*", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
            ),
        )
        return cfg

    evaluation.make_cfg = sensed
    try:
        evaluator = evaluation.Evaluator(
            data,
            91042,
            0.0005,
            diagnostic_only_metrics=proto["args"]["diagnostic_only_metrics"],
        )
    finally:
        evaluation.make_cfg = original
    try:
        cfg = load_runner_cfg({"runner_cfg": proto["runner_config"]})
        wm = build_world_model(cfg, evaluator.env, "cuda:0")
        actor = build_actor(cfg, wm, "cuda:0")
        bundle = torch.load(tr / "final.pt", map_location="cuda:0", weights_only=False)
        wm.load_bundle(bundle["world_model"])
        actor.load_state_dict(bundle["actor"])
        actor.eval()
        raw = evaluator.env.unwrapped
        sensor = raw.scene["ground_contact"]
        geom_names = [n.split("/")[-1] for n in sensor.primary_names]
        feet = [geom_names.index(n + "_collision") for n in FEET]
        nonfeet = [i for i in range(len(geom_names)) if i not in feet]
        d = raw.scene["robot"].data
        assert list(raw.scene["robot"].joint_names) == list(JOINTS)
        foot_geoms = [list(raw.scene["robot"].geom_names).index(n + "_collision") for n in FEET]
        stored = {}

        def save(k, x):
            stored.setdefault(k, []).append(x.detach().clone())

        def capture(t, raw, alive, reference):
            con = (sensor.data.found > 0) & (sensor.data.force[:, :, 2].abs() > 0.01)
            for key, val in dict(
                root_pos_w=d.root_link_pos_w - raw.scene.env_origins,
                root_quat_w=d.root_link_quat_w,
                joint_pos=d.joint_pos,
                foot_contact=con[:, feet],
                nonfoot_contact=con[:, nonfeet].any(1),
                foot_pos_w=d.geom_pos_w[:, foot_geoms]
                - raw.scene.env_origins[:, None],
                reference_root_pos_w=reference[0][:, 0],
                reference_root_quat_w=reference[1][:, 0],
                alive=alive,
            ).items():
                save(key, val)

        step = evaluator.env.step

        def step_and_record(action):
            commanded = d.default_joint_pos + 0.58 * action
            result = step(action)
            # Fully terminal auto-reset buffers are excluded from this mapping check.
            keep = ~result[2].bool().reshape(-1)
            if keep.any() and not torch.allclose(
                d.joint_pos_target[keep], commanded[keep], rtol=0, atol=1e-6
            ):
                raise RuntimeError("Action to target convention changed")
            save("executed_joint_target", commanded)
            return result

        evaluator.env.step = step_and_record
        metrics = evaluator.run(
            actor,
            wm.representation,
            wm.sim_context,
            cfg.history_length,
            steps,
            trace_callback=capture,
        )
        arrays = {k: torch.stack(v).cpu().numpy() for k, v in stored.items()}
        final_failed = raw.termination_manager.terminated.cpu().numpy().copy()
    finally:
        evaluator.close()

    results = {}
    for i, name in enumerate(names):
        task, cand = name.split("__")
        result_id = name if task == "leg_lift" or task_ids.count(task) > 1 else task
        folder = out / result_id
        folder.mkdir(exist_ok=True)
        n = int(arrays["alive"][:, i].sum())
        complete = n == steps and not final_failed[i]
        named = {k: v[:n, i] for k, v in arrays.items()}
        named.update(
            time_s=np.arange(n) * 0.02,
            joint_names=np.array(JOINTS),
            foot_names=np.array(FEET),
        )
        np.savez_compressed(folder / "policy.npz", **named)
        original_traces = base / "screen_traces" / task / cand
        with np.load(original_traces / "sync.npz") as z:
            intended = score_skill(task, z)
        with np.load(original_traces / "serial.npz") as z:
            intended_serial = score_skill(task, z)
        result = dict(
            candidate=cand,
            valid_frames=n,
            completed=bool(complete),
            reference=intended,
            reference_serial=intended_serial,
            tracking_return=metrics["episode_returns"][i],
        )
        if n >= 20:
            result["policy"] = score_skill(task, named)
            if not complete:
                result["policy"]["passed"] = False
                result["policy"]["violations"] += ",early_termination"
        if complete:
            with np.load(base / "candidates" / task / cand / "reference.npz") as z:
                initial = z["joint_pos"][0].copy()
            target = named["executed_joint_target"]
            result["command_outside_0_180_deg_fraction"] = float(
                ((target < 0) | (target > np.pi)).mean()
            )
            # A terminal sample represents the end of the last control interval.
            target = np.vstack([target, target[-1]])
            for timing in ("sync", "serial"):
                frozen = replay(
                    target, timing=timing, condition=None, initial_pose_rad=initial
                )
                np.savez_compressed(folder / ("frozen_" + timing + ".npz"), **frozen)
                result["frozen_" + timing] = score_skill(task, frozen)
        results[result_id] = result
    report = dict(
        eval_seed=91042,
        policy_checkpoint=str(tr / "final.pt"),
        metrics=metrics,
        skills=results,
        rollout="Closed-loop nominal mjlab 50 Hz; direct task checks on valid pre-step states. Final actor fixed before test.",
        replay="Frozen nominal-policy joint targets at 50 Hz, same 0.8s home settling and output schedules as reference screen. Native MuJoCo; unrounded model angles, no servo calibration.",
    )
    write(out / "summary.json", report)
    print(
        json.dumps(
            {
                k: {
                    s: v.get(s, {}).get("passed")
                    for s in ("policy", "frozen_sync", "frozen_serial")
                }
                for k, v in results.items()
            }
        )
    )


if __name__ == "__main__":
    main()
