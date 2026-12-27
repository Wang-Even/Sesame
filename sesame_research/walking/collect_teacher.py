"""Record genuine MuJoCo PPO teacher trajectories and check command replay."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from sesame_deploy.mujoco_model import URDF

from .pack_teacher import pack
from .physics import (
    BOARD_ORDER,
    DEFAULT_PROFILE,
    HZ,
    JOINTS,
    MAPPER,
    SPEEDS,
    STAND,
    Batch,
    check_targets,
    rad,
    resources,
    save_json,
)
from .references import initials
from .task import load_task
from .velocity_ppo import Actor, Locomotion, digest, key, metrics, rollout, subset


def write_table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def verify_targets(board):
    check_targets(board)
    prev = STAND
    for action, cmd in zip(rad(board), board, strict=True):
        f = MAPPER.targets_rad(action, joint_names=JOINTS, previous_deg=prev)
        if f.limited_joints or f.guarded_sides or not np.allclose(cmd, f.board_deg, rtol=0, atol=1e-8):
            raise RuntimeError("Reordering or projection changed a teacher action")
        prev = f.board_deg


def group_summary(m):
    return dict(
        n=len(m["vx"]),
        mean_speed=float(m["vx"].mean()),
        speed_mae=float(m["error"].mean()),
        mean_abs_y=float(abs(m["y"]).mean()),
        mean_yaw_deg=float(m["yaw_deg"].mean()),
        valid=int(m["valid"].sum()),
        falls=int(m["fall"].sum()),
        min_gap_deg=float(m["gap"].min()),
        max_nonfoot=float(m["nonfoot"].max()),
    )


def collect(root, save, v, workers):
    tag = key(v)
    folder = root / "training" / tag
    cfg = json.loads((folder / "protocol.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    selected = json.loads((folder / "best.json").read_text())
    checkpoint = folder / "best.pt"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        data["speed"] != v
        or data["iteration"] != selected["iteration"]
        or status["status"] != "complete"
        or data["protocol"] != cfg
        or cfg["urdf_sha256"] != digest(URDF)
        or cfg["mapping_sha256"] != digest(DEFAULT_PROFILE)
        or not selected["all_valid"]
    ):
        raise ValueError(f"Unverified teacher {tag}")
    actor = Actor().eval()
    actor.load_state_dict(data["actor"])
    # Use the same batch size as selection to check exact recovery, including 0.1° rounding.
    ini = np.array(cfg["dev"])
    board, tr = rollout(Locomotion(v, ini, workers), actor)
    m = metrics(tr, v)
    if not m["valid"].all() or abs(m["vx"][0] - selected["nominal"]["vx"]) > 1e-9:
        raise ValueError("The selected checkpoint did not reproduce")
    verify_targets(board[0])
    reference = save / "references" / "teacher" / tag
    reference.mkdir(parents=True)
    info = dict(
        speed=v,
        joint_names=JOINTS,
        board_order=BOARD_ORDER,
        mapping_sha256=cfg["mapping_sha256"],
        fps=HZ,
        checkpoint_sha256=digest(checkpoint),
        iteration=int(data["iteration"]),
    )
    motion = reference / "motion.npz"
    np.savez_compressed(motion, state=tr[0], board=board[0], **info)
    task = load_task(motion)
    replay = Batch(1, 1).trajectory(board[:1])
    replay_error = float(np.max(abs(replay - tr[:1])))
    if task.speed != v or replay_error > 1e-8:
        raise RuntimeError("Invalid motion playback")
    with (reference / "commands.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["frame", "t_s", *[j + "_deg" for j in BOARD_ORDER]])
        for i, b in enumerate(board[0]):
            w.writerow([i, f"{i / HZ:.2f}", *[f"{x:.1f}" for x in b]])
    # No perturbed or test trial influences the single-reference checkpoint.
    selected_info = dict(
        source="mujoco_ppo",
        speed=v,
        iteration=data["iteration"],
        checkpoint_sha256=digest(checkpoint),
        reference_sha256=digest(motion),
        selection_cost=selected["cost"],
        nominal=subset(m, 0),
        max_replay_error=replay_error,
    )
    save_json(reference / "selection.json", selected_info)
    print(
        f"{v} mean {m['vx'][0]:.6f}, side {m['y'][0] * 100:.2f} cm, replay diff {replay_error:.2g}",
        flush=True,
    )
    stats = []
    corpus = {}
    for split, n, keep, seed in [
        ("train", 32, 8, 371105),
        ("validation", 20, 4, 371205),
        ("test", 20, 4, 371305),
    ]:
        resources()
        # Disjoint, independently initialized rollout pools. No altered state or resampling of frames.
        x0 = initials(n, seed, 1.1)
        commands, state = rollout(Locomotion(v, x0, workers), actor)
        g = metrics(state, v)
        rank = (
            2.4 * g["error"]
            + 0.25 * g["jitter"]
            + 0.22 * g["y_max"]
            + 0.20 * g["yaw_rms"]
            + 0.04 * g["yaw_max"]
            + g["nonfoot"]
        )
        ids = [int(i) for i in np.argsort(rank) if g["valid"][i]][:keep]
        if len(ids) < keep:
            raise ValueError(f"{v}, {split}: only {len(ids)} admissible trajectories")
        dest = save / "episodes" / split
        dest.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            dest / (tag + ".npz"),
            state=state[ids],
            board=commands[ids],
            split=split,
            initial_deg=x0[ids],
            pool_index=ids,
            seed=seed,
            **info,
        )
        corpus[split] = group_summary({k: z[ids] for k, z in g.items()})
        for i in range(n):
            stats.append(
                dict(
                    speed=v,
                    split=split,
                    seed=seed,
                    trial=i,
                    included=i in ids,
                    clip_index=ids.index(i) if i in ids else None,
                    **subset(g, i),
                )
            )
    heldout = []
    trials = {}
    seed = 947203
    ini = initials(12, seed, 1.1)
    online = Locomotion(v, ini, workers)
    _, states = rollout(online, actor)
    frozen = online.batch.trajectory(np.repeat(board[:1], len(ini), axis=0))
    for label, trial in [("closed", states), ("frozen", frozen)]:
        g = metrics(trial, v)
        trials[label] = group_summary(g)
        for j in range(len(ini)):
            heldout.append(dict(speed=v, mode=label, seed=seed, trial=j, **subset(g, j)))
    return dict(**selected_info, corpus=corpus, heldout=trials), stats, heldout


def export(root, workers):
    torch.set_num_threads(1)
    tables, checks = [], []
    result = {}
    dest = root / "release"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=root, prefix=".collect_") as d:
        stage = Path(d) / "release"
        for v in SPEEDS:
            resources()
            result[key(v)], pool, hold = collect(root, stage, v, workers)
            tables.extend(pool)
            checks.extend(hold)
        manifest = pack(stage)
        if manifest["unique_clips"] != 48:
            raise RuntimeError("Unexpected number of motions")
        write_table(stage / "episode_pool.csv", tables)
        write_table(stage / "paired_starts.csv", checks)
        save_json(stage / "summary.json", result)
        stage.rename(dest)
    print("Released", dest, manifest["unique_clips"], "unique clips", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = parser.parse_args()
    export(args.root, args.workers)
