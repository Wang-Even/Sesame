"""Small native CPU backend with explicit resource and geometry checks.

All inputs are in board order and physical degrees unless specified. No board I/O.
"""

from __future__ import annotations

import ctypes as ct
import json
import os
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from sesame_deploy.joints import (
    BOARD_LIMITS_DEG,
    BOARD_ORDER,
    DEFAULT_PROFILE,
    MODEL_LIMITS_DEG,
    MODEL_STAND_DEG,
    MUJOCO_ORDER,
    JointMapper,
)
from sesame_trajectory_agent.open_loop_physics import (
    DT,
    FEET,
    JOINTS,
    NOMINAL,
    SETTLE_S,
    make_model,
)

ROOT = Path(__file__).resolve().parents[2]
PROFILE = json.loads(DEFAULT_PROFILE.read_text())
MAPPER = JointMapper(PROFILE)
STAND = np.array(MAPPER.board_at_model_stand_deg)
DIRECTION = np.array([PROFILE["joints"][n]["direction"] for n in BOARD_ORDER])
QZERO = np.array(MODEL_STAND_DEG)
LOW, HIGH = np.array(BOARD_LIMITS_DEG, dtype=float).T.copy()
ENDS = STAND[:, None] + DIRECTION[:, None] * (np.array(MODEL_LIMITS_DEG) - QZERO[:, None])
LOW, HIGH = np.maximum(LOW, ENDS.min(1)), np.minimum(HIGH, ENDS.max(1))
RATE = PROFILE["max_step_deg"]
GAP = 20.0
LIMITS = np.ascontiguousarray(np.r_[LOW, HIGH, RATE, GAP] * 10)
ORDER = [BOARD_ORDER.index(j) for j in JOINTS]
INVERSE = [JOINTS.index(j) for j in BOARD_ORDER]
HZ = 50
N = 500
SPEEDS = (0.10, 0.30, 0.50)
assert tuple(JOINTS) == MUJOCO_ORDER and DT == 0.0005
assert 0 < RATE <= 12 and tuple(BOARD_ORDER) == ("L1", "L2", "L3", "L4", "R1", "R2", "R3", "R4")


def resources():
    """Block only our own work if the machine lacks headroom."""
    while True:
        mem = {
            k: int(v.strip().split()[0])
            for k, v in (s.split(":", 1) for s in Path("/proc/meminfo").read_text().splitlines())
        }
        if mem["MemAvailable"] >= 6 * 1024**2 and os.getloadavg()[0] < 13:
            return
        print(
            f"Waiting for free resources: {mem['MemAvailable'] // 1024} MiB, load {os.getloadavg()[0]:.2f}",
            flush=True,
        )
        time.sleep(30)


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def rad(board):
    return np.deg2rad((QZERO + (np.asarray(board) - STAND) * DIRECTION)[..., ORDER])


def deg(q):
    return STAND + (np.rad2deg(np.asarray(q)[..., INVERSE]) - QZERO) * DIRECTION


def check_targets(board, initial=STAND):
    a = np.asarray(board)
    if a.shape[-1] != 8 or not np.isfinite(a).all():
        raise ValueError("Expected finite board target")
    start = np.broadcast_to(initial, a.shape[:-2] + (8,))
    b = np.concatenate((start[..., None, :], a), axis=-2)
    if (
        np.any(b < LOW - 1e-7)
        or np.any(b > HIGH + 1e-7)
        or (b[..., ::4] - b[..., 1::4]).min() < GAP - 1e-7
        or np.abs(np.diff(b, axis=-2)).max() > RATE + 1e-7
        or np.max(np.abs(b * 10 - np.rint(b * 10))) > 1e-6
    ):
        raise ValueError("Range, gap, grid or slew error")


@lru_cache(maxsize=1)
def native():
    resources()
    base = Path(mj.__file__).resolve().parent
    lib = base / ("libmujoco.so." + mj.__version__)
    source = Path(__file__).with_name("native.c")
    with tempfile.TemporaryDirectory(prefix="sesame_walk_") as tmp:
        out = Path(tmp) / "step.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-fPIC",
                "-std=c11",
                "-shared",
                "-fopenmp",
                "-I" + str(base / "include"),
                str(source),
                str(lib),
                "-lm",
                "-Wl,-rpath," + str(base),
                "-o",
                str(out),
            ],
            check=True,
        )
        obj = ct.CDLL(str(out))
    if obj.linked_version() != mj.mj_version():
        raise RuntimeError("MuJoCo library mismatch")
    obj.simulate.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 5
    obj.simulate.restype = ct.c_int
    obj.project.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2
    obj.project.restype = None
    return obj


def project(request, initial=STAND, gap=GAP):
    """Exact same 0.1 degree grid and simultaneous slew and gap projection as JointMapper."""
    a = np.ascontiguousarray(request, dtype=np.float64)
    if a.ndim < 2 or a.shape[-1] != 8 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("Expected finite [..., time, 8] targets")
    prev = np.ascontiguousarray(np.broadcast_to(initial, a.shape[:-2] + (8,)), dtype=np.float64)
    check_targets(prev[..., None, :], prev)
    if (
        not GAP <= gap <= 45
        or gap * 10 != round(gap * 10)
        or np.any(prev[..., ::4] - prev[..., 1::4] < gap - 1e-7)
    ):
        raise ValueError("Invalid design margin for hip separation")
    limits = LIMITS.copy()
    limits[-1] = gap * 10
    out = np.empty_like(a)
    native().project(
        a.ctypes.data, prev.ctypes.data, limits.ctypes.data, out.ctypes.data, prev.size // 8, a.shape[-2]
    )
    return out


def yaw(poses):
    w, x, y, z = np.moveaxis(poses[..., 3:7], -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def up(poses):
    return 1 - 2 * (poses[..., 4] ** 2 + poses[..., 5] ** 2)


class Batch:
    """One independent MuJoCo data per rollout, axes batch × frames × state."""

    def __init__(self, n, workers=3, conditions=None):
        resources()
        if not 1 <= n <= 96 or not 1 <= workers <= 6:
            raise ValueError("Native batch limited to 96 environments and 6 CPU threads")
        if conditions is None:
            conditions = [{}] * n
        if len(conditions) != n:
            raise ValueError("One condition per environment required")
        self.n, self.workers = n, min(n, workers)
        self.lib = native()
        self.conds = [{**NOMINAL, **c} for c in conditions]
        model = make_model()
        if (model.nq, model.nv, model.nu) != (15, 14, 0) or any(
            model.jnt_qposadr[model.joint(name).id] != 7 + i
            or model.jnt_dofadr[model.joint(name).id] != 6 + i
            for i, name in enumerate(JOINTS)
        ):
            raise ValueError("Model state order mismatch")
        self.models = [make_model(c) if c else model for c in conditions]
        self.data = [mj.MjData(m) for m in self.models]
        self.ptrs = [
            np.array([x._address for x in objects], dtype=np.uintp)
            for objects in (self.models, self.data)
        ]
        self.params = np.ascontiguousarray(
            [
                [
                    5 * c["kp_scale"],
                    0.18 * c["effort_scale"],
                    10.471975512 * c["velocity_scale"],
                    *c["zero_bias_rad"],
                ]
                for c in self.conds
            ],
            dtype=np.float64,
        )
        if self.params.shape != (n, 11) or not np.isfinite(self.params).all():
            raise ValueError("Invalid motor data")
        self.feet = np.array(
            [model.geom(s + "_collision").id for s in FEET] + [model.geom("floor").id], np.int32
        )
        self.start = self.reset()

    def reset(self, initial=STAND):
        q = rad(np.broadcast_to(initial, (self.n, 8)))
        for i, (d, m) in enumerate(zip(self.data, self.models, strict=True)):
            mj.mj_resetData(m, d)
            d.qpos[:7] = (0, 0, 0.1, 1, 0, 0, 0)
            d.qpos[7:] = q[i]
            mj.mj_forward(m, d)
            d.qpos[2] += 0.0001 - (d.geom_xpos[self.feet[:4], 2] - m.geom_size[self.feet[:4], 0]).min()
            mj.mj_forward(m, d)
        state = self.run(q[:, None, :], substeps=round(SETTLE_S / DT))[:, 0]
        self.initial_data = [
            (d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), d.time) for d in self.data
        ]
        self.start = state.copy()
        return state

    def rewind(self, indices=None):
        for i in range(self.n) if indices is None else indices:
            d = self.data[i]
            q, v, w, t = self.initial_data[i]
            d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.time = q, v, w, t
        return self.start.copy()

    def run(self, goals, substeps=40, details=True):
        a = np.ascontiguousarray(goals, dtype=np.float64)
        if (
            a.ndim != 3
            or a.shape != (self.n, a.shape[1], 8)
            or a.shape[1] < 1
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected finite [batch,time,8] absolute joint angles")
        out = np.zeros((self.n, a.shape[1], 46))
        err = self.lib.simulate(
            *(x.ctypes.data for x in (*self.ptrs, self.params, self.feet, a, out)),
            self.n,
            a.shape[1],
            substeps,
            self.workers,
            int(details),
        )
        if err or not np.isfinite(out).all():
            raise RuntimeError("MuJoCo step failed, solver warning or nonfinite state")
        return out

    def trajectory(self, board, details=True):
        a = self.rewind()
        z = self.run(rad(board), details=details)
        return np.concatenate((a[:, None], z), axis=1)
