"""Create matched validated training references, separate from the final trial seeds."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import design, teacher
from .physics import (
    BOARD_ORDER,
    DEFAULT_PROFILE,
    GAP,
    JOINTS,
    MAPPER,
    SPEEDS,
    STAND,
    Batch,
    N,
    check_targets,
    deg,
    project,
    rad,
    resources,
    save_json,
)
from .refine import rank


def initials(n, seed, amplitude=0.9):
    rng = np.random.default_rng(seed)
    targets = STAND + rng.uniform(-amplitude, amplitude, size=(n, 1, 8))
    return project(targets)[:, 0]


def disturbed(n, seed, strength=1.0):
    """Moderate parameter randomization, with paired seeds, never change the initial velocity."""
    rng = np.random.default_rng(seed)
    arr = []
    for _i in range(n):
        k = strength
        arr.append(
            dict(
                friction=1.0 + k * rng.uniform(-0.25, 0.12),
                mass_scale=1.0 + k * rng.uniform(-0.08, 0.08),
                base_com_xyz_m=(k * rng.uniform(-0.001, 0.001, 3)).tolist(),
                kp_scale=1.0 + k * rng.uniform(-0.09, 0.09),
                effort_scale=1.0 + k * rng.uniform(-0.09, 0),
                velocity_scale=1.0 + k * rng.uniform(-0.06, 0),
                zero_bias_rad=(k * rng.uniform(-0.012, 0.012, 8)).tolist(),
            )
        )
    return arr


def make_reference(root, folder, family, v, extra, workers=3, count=12, periodic=False):
    key = f"{round(100 * v):03d}"
    save = folder / family / key
    if save.exists():
        raise FileExistsError(save)
    resources()
    origins = []
    tables = []
    module = teacher if family == "teacher" else design
    files = [] if periodic else [root / family / key / "shortlist.npz"]
    files += [
        root / x / family / key / "shortlist.npz"
        for x in extra
        if (root / x / family / key / "shortlist.npz").is_file()
    ]
    if not files:
        raise ValueError(f"No candidates found for {family} {key}")
    for file in files:
        with np.load(file) as d:
            b = d["board"] if "board" in d else module.program(d["params"])
            for i in range(min(len(b), count)):
                tables.append(b[i])
                origins.append(
                    dict(path=str(file), index=i, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
                )
    b = np.asarray(tables)
    if np.min(b[..., ::4] - b[..., 1::4]) < 23:
        base = b
        expanded = []
        notes = []
        for threshold in (22.0, 24.0) if periodic else (20.0, 22.0, 24.0):
            expanded.append(project(base, gap=threshold))
            notes.extend([{**note, "gap": threshold} for note in origins])
        origins = notes
        b = np.concatenate(expanded)
    check_targets(b)
    n = len(b)
    # Bound MuJoCo's private per-environment arenas irrespective of shortlist size.
    chunk = min(12, n)
    sim = Batch(chunk, workers)

    def sample():
        frames = []
        for start in range(0, n, chunk):
            resources()
            q = b[start : start + chunk]
            frames.append(sim.trajectory(np.resize(q, (chunk, N, 8)))[: len(q)])
        return np.concatenate(frames)

    tr = sample()
    m = design.measures(tr)
    # Check achieved joint geometries as well as issued targets. A limit on
    # commands alone does not guarantee that the moving links keep clearance.
    q = deg(tr[:, :, 7:15])
    gap = np.min(q[..., ::4] - q[..., 1::4], axis=(1, 2))
    # Preserve continuity from rest and avoid letting training-set candidates
    # profit from persistent contacts of a non-foot link with the floor.
    cost = (
        rank(m, v, 10.0)
        + 100 * (gap < GAP)
        + 10 * (m["nonfoot"] > 0.01)
        + 0.003 * np.maximum(22 - gap, 0.0)
    )
    report = [
        {
            "nominal": {k: z[i].item() for k, z in m.items()},
            "gap": float(gap[i]),
            "checks": [],
            "origin": origins[i],
        }
        for i in range(n)
    ]
    for ini in initials(3, 21310):
        resources()
        sim.reset(ini)
        s = sample()
        r = design.measures(s)
        q = deg(s[:, :, 7:15])
        r["min_gap"] = np.min(q[..., ::4] - q[..., 1::4], axis=(1, 2))
        cost += 0.42 * rank(r, v, 10.0) + 100 * (r["min_gap"] < GAP) + 10 * (r["nonfoot"] > 0.01)
        for j in range(n):
            report[j]["checks"].append({k: x[j].item() for k, x in r.items()})
    if periodic:
        # Additional development-only trials for selecting a high-speed
        # periodic candidate. These plants and resets are never used as tests.
        cost += 2.0 * abs(m["vx"] - v) + 0.1 * (m["nonfoot"] > 0)
        cfgs = disturbed(5, 370755, 0.86)
        for params in cfgs:
            sim = Batch(chunk, workers, [params] * chunk)
            s = sample()
            r = design.measures(s)
            q = deg(s[:, :, 7:15])
            r["min_gap"] = np.min(q[..., ::4] - q[..., 1::4], axis=(1, 2))
            cost += 0.27 * rank(r, v, 10.0) + 40 * (r["min_gap"] < GAP) + 12 * (r["nonfoot"] > 0.01)
            for j in range(n):
                report[j].setdefault("extra_checks", []).append({k: x[j].item() for k, x in r.items()})
        del sim
    for j in range(n):
        report[j]["score"] = float(cost[j])
    best = int(np.argmin(cost))
    if (
        m["fall"][best]
        or gap[best] < GAP
        or m["nonfoot"][best] > 0.01
        or any(
            x["min_gap"] < GAP or x["fall"] or x["nonfoot"] > 0.01
            for x in report[best]["checks"] + report[best].get("extra_checks", [])
        )
    ):
        raise ValueError(f"No admissible target for {family} {v}. Best candidate: {report[best]}")
    save.mkdir(parents=True)
    state = tr[best]
    commands = b[best]
    prev = MAPPER.board_at_model_stand_deg
    for target, line in zip(rad(commands), commands, strict=True):
        frame = MAPPER.targets_rad(target, previous_deg=prev, joint_names=JOINTS)
        if frame.limited_joints or frame.guarded_sides or not np.allclose(line, frame.board_deg):
            raise ValueError("Constrained targets do not match the deployment mapper")
        prev = frame.board_deg
    np.savez_compressed(
        save / "motion.npz",
        state=state,
        board=commands,
        speed=v,
        joint_names=JOINTS,
        board_order=BOARD_ORDER,
        mapping_sha256=hashlib.sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),
    )
    save_json(save / "selection.json", dict(family=family, goal=v, chosen=best, records=report))
    print(
        f"{family} {v:.1f}: {origins[best]} "
        f"nominal {m['vx'][best]:.5f} lateral {m['y'][best]:.4f} min achieved gap {gap[best]:.2f} "
        f"dev {[round(row['vx'], 4) for row in report[best]['checks']]}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", default="references")
    ap.add_argument("--families", nargs="+", default=["teacher", "agent"], choices=["teacher", "agent"])
    ap.add_argument("--speeds", type=float, nargs="+", choices=SPEEDS, default=list(SPEEDS))
    ap.add_argument("--extra", nargs="*", default=["polish"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--periodic",
        action="store_true",
        help="Evaluate just --extra candidates on additional development plants",
    )
    a = ap.parse_args()
    for f in a.families:
        for v in a.speeds:
            make_reference(a.root, a.root / a.output, f, v, a.extra, a.workers, periodic=a.periodic)
