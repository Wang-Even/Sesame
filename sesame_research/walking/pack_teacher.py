"""Pack native MuJoCo PPO rollouts as 10 s mjlab clips, without running a simulator.

Only the nine episodes/{train,validation,test}/{010,030,050}.npz files of
the specified run supply trajectory data. Use --validate-only to compare an
existing pack with its source recordings, without writing any files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from sesame_deploy.joints import BOARD_ORDER, MUJOCO_ORDER

SPLITS = ("train", "validation", "test")
SPEEDS = {"010": 0.1, "030": 0.3, "050": 0.5}
FPS = 50
FRAMES = 501
# Sesame with the original fixed links retained, base first as required by
# sesame_research.task.make_cfg and the tracking reward.
BODIES = (
    "base",
    "r1_link",
    "r3_link",
    "r3_foot",
    "r2_link",
    "r4_link",
    "r4_foot",
    "l1_link",
    "l3_link",
    "l3_foot",
    "l2_link",
    "l4_link",
    "l4_foot",
    "imu",
    "front_camera",
)


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fields(state: np.ndarray) -> dict[str, np.ndarray]:
    # walking/native.c records qpos(15), qvel(14), four feet and contacts.
    # A free joint stores linear velocity in world axes and angular velocity
    # in body axes. mjlab's MotionLoader expects both in world axes.
    q = state[:, 3:7].astype(np.float64)
    if not np.allclose(np.linalg.norm(q, axis=1), 1.0, rtol=0.0, atol=1e-5):
        raise ValueError("Expected a unit wxyz root quaternion in every frame")
    xyz, omega = q[:, 1:], state[:, 18:21].astype(np.float64)
    world = omega + 2 * np.cross(xyz, q[:, :1] * omega + np.cross(xyz, omega))
    raw = {
        "root_pos_w": state[:, :3],
        "root_quat_w": state[:, 3:7],
        "root_lin_vel_w": state[:, 15:18],
        "root_ang_vel_w": world,
        "joint_pos": state[:, 7:15],
        "joint_vel": state[:, 21:29],
    }
    clip = {k: np.ascontiguousarray(v, dtype="<f4") for k, v in raw.items()}
    if any(not np.isfinite(a).all() for a in clip.values()):
        raise ValueError("Motion cannot be represented as finite float32")
    return clip


def _split(root: Path, split: str, seen: dict[str, str]) -> dict:
    parts = {}
    records = []
    names = []
    for tag, speed in SPEEDS.items():
        rel = Path("episodes") / split / f"{tag}.npz"
        path = root / rel
        if path.resolve(strict=True) != path:
            raise ValueError(f"Expected local episodes, found a symlink in {path}")
        source_sha = _sha(path)
        with np.load(path, allow_pickle=False) as data:
            if data["speed"].shape or not np.isclose(float(data["speed"]), speed, rtol=0, atol=1e-7):
                raise ValueError(f"Unexpected command speed in {rel}")
            for key, expected in (
                ("joint_names", MUJOCO_ORDER),
                ("board_order", BOARD_ORDER),
                ("split", split),
                ("fps", FPS),
            ):
                if key in data and not np.array_equal(data[key], expected):
                    raise ValueError(f"Incorrect {key} in {rel}")
            state, board = data["state"], data["board"]
            extra = {}
            for key in ("checkpoint_sha256", "mapping_sha256"):
                if key in data:
                    digest = str(data[key].item())
                    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                        raise ValueError(f"Invalid {key} in {rel}")
                    extra[key] = digest
        if state.ndim != 3 or not len(state) or state.shape[1:] != (FRAMES, 46):
            raise ValueError(f"Expected [n,501,46] states in {rel}")
        if board.shape != (len(state), FRAMES - 1, 8):
            raise ValueError(f"Expected [n,500,8] commands in {rel}")
        if any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (state, board)):
            raise ValueError(f"Invalid numeric data in {rel}")
        for i, (trace, targets) in enumerate(zip(state, board, strict=True)):
            name = f"{split}_{tag}_{i:03d}"
            clip = _fields(trace)
            # Match the field order in scripts/prepare_course_comparison_data.py.
            # Hash what the learner receives, ignoring labels and command metadata.
            digest = hashlib.sha256()
            for key, value in clip.items():
                digest.update(value)
                parts.setdefault(key, []).append(value)
            fingerprint = digest.hexdigest()
            if fingerprint in seen:
                raise ValueError(f"Duplicate motion: {seen[fingerprint]} and {name}")
            seen[fingerprint] = name
            start = len(names) * FRAMES
            names.append("mujoco_ppo__" + name)
            records.append(
                dict(
                    source="mujoco_ppo",
                    name=name,
                    source_file=rel.as_posix(),
                    source_sha256=source_sha,
                    source_index=i,
                    frames=[0, FRAMES],
                    packed_frames=[start, start + FRAMES],
                    target_speed_m_s=speed,
                    measured_speed_m_s=(float(trace[-1, 0]) - float(trace[0, 0])) / 10,
                    board_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
                    content_sha256=fingerprint,
                    **extra,
                )
            )
    count = len(names)
    return {
        **{key + ".npy": np.concatenate(arrays) for key, arrays in parts.items()},
        "motion_ends.npy": FRAMES * np.arange(1, count + 1, dtype=np.int64),
        "motion_names.json": names,
        "joint_names.json": list(MUJOCO_ORDER),
        "provenance.json": records,
        "meta.json": dict(
            joint_names=list(MUJOCO_ORDER),
            body_names=list(BODIES),
            fps=FPS,
            clips=count,
            frames=FRAMES * count,
            duration_h=(FRAMES - 1) * count / FPS / 3600,
            description="MuJoCo PPO teacher. Full 10 s executed trajectories, including the initial state.",
        ),
    }


def _save_or_check(path: Path, expected, check: bool):
    if path.suffix == ".npy":
        if check:
            actual = np.load(path, allow_pickle=False, mmap_mode="r")
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError(f"Incorrect motion array in {path}")
        else:
            np.save(path, expected, allow_pickle=False)
    elif check:
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Incorrect metadata in {path}")
    else:
        path.write_text(json.dumps(expected, indent=2, allow_nan=False) + "\n")


def _process(root: Path, output: Path, *, check: bool) -> dict:
    seen = {}
    splits = {}
    for split in SPLITS:
        folder = output / split
        if not check:
            folder.mkdir()
        files = _split(root, split, seen)
        for name, value in files.items():
            _save_or_check(folder / name, value, check)
        splits[split] = dict(
            meta=files["meta.json"],
            files_sha256={name: _sha(folder / name) for name in files},
        )
        del files
    manifest = dict(
        source="mujoco_ppo",
        splits=splits,
        unique_clips=len(seen),
        board_order=list(BOARD_ORDER),
        source_paths_relative_to="run root",
        conversion="World linear velocity, wxyz body-to-world rotation of angular velocity, joint radians.",
    )
    _save_or_check(output / "manifest.json", manifest, check)
    return manifest


def validate(root: Path) -> dict:
    """Rebuild expected arrays in memory and check every stored split without writing."""
    root = Path(root).resolve(strict=True)
    return _process(root, root / "mjlab", check=True)


def pack(root: Path) -> dict:
    """Publish one complete, verified dataset without overwriting an earlier pack."""
    root = Path(root).resolve(strict=True)
    output = root / "mjlab"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"{output} already exists. Use --validate-only to verify it.")
    with tempfile.TemporaryDirectory(dir=root, prefix=".pack_") as tmp:
        staging = Path(tmp) / "mjlab"
        staging.mkdir()
        _process(root, staging, check=False)
        manifest = _process(root, staging, check=True)
        staging.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--validate-only", action="store_true", help="Verify an existing pack without writing"
    )
    args = parser.parse_args()
    result = validate(args.root) if args.validate_only else pack(args.root)
    print(json.dumps({k: v["meta"]["clips"] for k, v in result["splits"].items()}))
