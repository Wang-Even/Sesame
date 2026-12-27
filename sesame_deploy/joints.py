"""Map one 20 ms Sesame control frame on the host, without device I/O.

Model angles are radians. Board angles are physical degrees in M1..M8 order.
The board already implements its own signed physical-degree to PWM calibration.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Sequence

ISAAC_ORDER = ("R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4")
MUJOCO_ORDER = ("R1", "R3", "R2", "R4", "L1", "L3", "L2", "L4")
BOARD_ORDER = ("L1", "L2", "L3", "L4", "R1", "R2", "R3", "R4")
DEFAULT_PROFILE = Path(__file__).with_name("mg90s_v1.json")
CONTROL_MS = 20
ACTION_SCALE_RAD = 0.58

# All constants below use BOARD_ORDER. Model limits come from sesame.urdf.
MODEL_STAND_DEG = (45, 135, 0, 180, 135, 45, 180, 0)
MODEL_LIMITS_DEG = ((0, 135), (45, 180), (0, 180), (0, 180),
                    (45, 180), (0, 135), (0, 180), (0, 180))
# Symmetric soft limits from hardware.md section 3.3, inside the PWM limits.
BOARD_LIMITS_DEG = ((-14, 99), (-99, 14), (-23, 99), (-23, 99)) * 2
_TICKS = 10  # All constraint arithmetic uses integer tenths of a degree.
_HIP_GAP = 20 * _TICKS


def _number(x: Real) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"Expected a finite real number, got {x!r}")
    return float(x)


def _require_eight(values) -> None:
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)) or not hasattr(values, "__len__"):
        raise ValueError("Expected an ordered sequence")
    if len(values) != 8:
        raise ValueError("Expected exactly eight entries")


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    _require_eight(values)
    return tuple(_number(x) for x in values)


def _ticks(deg: float) -> int:
    value = _number(deg) * _TICKS
    # Tolerate the representation error of a float32 degree value.
    if not math.isfinite(value) or abs(value - round(value)) > 1e-4:
        raise ValueError(f"Expected a multiple of 0.1 degree, got {deg!r}")
    return round(value)


def _order(names: Sequence[str]) -> tuple[str, ...]:
    _require_eight(names)
    names = tuple(names)
    if not all(isinstance(n, str) for n in names) or set(names) != set(BOARD_ORDER):
        raise ValueError("Joint names must be a permutation of L1..L4, R1..R4")
    return names


def _unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate calibration key {name!r}")
        result[name] = value
    return result


def _clip(value, low, high):
    return min(high, max(low, value))


@dataclass(frozen=True)
class Frame:
    """Angles for the board and the equivalent final targets for the predictor."""

    joint_names: tuple[str, ...]
    requested_deg: tuple[float, ...]  # M1..M8 before safety limits
    board_deg: tuple[float, ...]      # M1..M8 after all limits and rounding
    predictor_rad: tuple[float, ...]  # same joint order as the input
    limited_joints: tuple[str, ...]   # range or rate limit
    guarded_sides: tuple[str, ...]    # hip separation correction
    command: str | None              # None for an unverified profile


class JointMapper:
    """Stateless mapper. Supply the last accepted physical target explicitly.

    The delivered profile is an unverified geometric estimate. It permits
    numeric inspection but cannot produce a firmware command.
    """

    def __init__(self, profile: str | Path | dict = DEFAULT_PROFILE):
        data = profile
        if isinstance(profile, (str, Path)):
            data = json.loads(Path(profile).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(data, dict) or set(data) != {"board", "verified", "max_step_deg", "joints"}:
            raise ValueError("Invalid MG90S calibration fields")
        if data["board"] != "RL_robot_MG90S_V1.0" or type(data["verified"]) is not bool:
            raise ValueError("Invalid board or verification flag")
        self._verified = data["verified"]
        self._step = _ticks(data["max_step_deg"])
        if not 1 <= self._step <= 12 * _TICKS:
            raise ValueError("max_step_deg must be in [0.1, 12.0] per 20 ms")
        joints = data["joints"]
        if not isinstance(joints, dict) or set(joints) != set(BOARD_ORDER):
            raise ValueError("Calibration must specify each of the eight joints exactly once")

        # Intersect the image of each model interval with the board interval.
        signs, anchors, bounds = [], [], []
        for i, name in enumerate(BOARD_ORDER):
            row = joints[name]
            if not isinstance(row, dict) or set(row) != {"direction", "board_at_model_stand_deg"}:
                raise ValueError(f"Invalid calibration for {name}")
            sign = _number(row["direction"])
            if sign not in (-1, 1):
                raise ValueError(f"{name} direction must be -1 or +1")
            anchor = _ticks(row["board_at_model_stand_deg"])
            endpoints = [anchor + int(sign) * (q - MODEL_STAND_DEG[i]) * _TICKS
                         for q in MODEL_LIMITS_DEG[i]]
            lower, upper = BOARD_LIMITS_DEG[i]
            bounds.append((max(min(endpoints), lower * _TICKS),
                           min(max(endpoints), upper * _TICKS)))
            signs.append(int(sign))
            anchors.append(anchor)
        self._signs = tuple(signs)
        self._anchors = tuple(anchors)
        self._bounds = tuple(bounds)
        self._check_pose(self._anchors)

    @property
    def verified(self) -> bool:
        return self._verified

    @property
    def board_at_model_stand_deg(self) -> tuple[float, ...]:
        return tuple(t / _TICKS for t in self._anchors)

    def _check_pose(self, ticks: Sequence[int]) -> None:
        for name, angle, (lo, hi) in zip(BOARD_ORDER, ticks, self._bounds):
            if not lo <= angle <= hi:
                raise ValueError(f"{name} outside the common model/board range")
        for front in (0, 4):
            if ticks[front] - ticks[front + 1] < _HIP_GAP:
                raise ValueError(f"{BOARD_ORDER[front][0]} hip separation below 20 degrees")

    def board_to_model_rad(self, board_deg: Sequence[float], *,
                           joint_names: Sequence[str]) -> tuple[float, ...]:
        """Invert a physical pose for predictor initialization or target updates."""
        order = _order(joint_names)
        ticks = tuple(_ticks(x) for x in _vector(board_deg))
        self._check_pose(ticks)
        q = {
            name: math.radians(MODEL_STAND_DEG[i] +
                               self._signs[i] * (ticks[i] - self._anchors[i]) / _TICKS)
            for i, name in enumerate(BOARD_ORDER)
        }
        return tuple(q[name] for name in order)

    def isaac_action(self, action: Sequence[float], *, previous_deg: Sequence[float]) -> Frame:
        """Final composed action, after phase/reference addition or DQN bin decoding."""
        clipped = tuple(_clip(x, -1.0, 1.0) for x in _vector(action))
        return self._action(clipped, ISAAC_ORDER, previous_deg)

    def mujoco_action(self, action: Sequence[float], *, previous_deg: Sequence[float]) -> Frame:
        """Raw motion actor output, as in evaluate_codex_openloop_tracker.py."""
        return self._action(_vector(action), MUJOCO_ORDER, previous_deg)

    def _action(self, action, order, previous_deg):
        targets = [math.radians(MODEL_STAND_DEG[BOARD_ORDER.index(name)]) + ACTION_SCALE_RAD * a
                   for name, a in zip(order, action)]
        return self.targets_rad(targets, joint_names=order, previous_deg=previous_deg)

    def targets_rad(self, targets: Sequence[float], *, joint_names: Sequence[str],
                    previous_deg: Sequence[float]) -> Frame:
        """Map absolute model targets, applying the 20 ms slew bound exactly once.

        Pass joint names from the target field, which can differ from state order.
        previous_deg is always the eight board angles, including on the first call.
        """
        order = _order(joint_names)
        q = dict(zip(order, _vector(targets)))
        if any(abs(x) > math.tau for x in q.values()):
            raise ValueError("Unexpected absolute target beyond one revolution. Check radians.")
        previous = tuple(_ticks(x) for x in _vector(previous_deg))
        self._check_pose(previous)
        requested = tuple(
            self._anchors[i] / _TICKS + self._signs[i] * (math.degrees(q[name]) - MODEL_STAND_DEG[i])
            for i, name in enumerate(BOARD_ORDER)
        )
        bounds = [(max(lo, p - self._step), min(hi, p + self._step))
                  for (lo, hi), p in zip(self._bounds, previous)]
        raw = [round(x * _TICKS) for x in requested]
        out = [_clip(x, lo, hi) for x, (lo, hi) in zip(raw, bounds)]
        limited = tuple(name for name, x, y in zip(BOARD_ORDER, raw, out) if x != y)

        # Project each violating pair onto front = rear + gap. Intersecting
        # both bounded intervals prevents the correction breaking the slew limit.
        guarded = []
        for front in (0, 4):
            rear = front + 1
            if out[front] - out[rear] >= _HIP_GAP:
                continue
            lo = max(bounds[front][0], bounds[rear][0] + _HIP_GAP)
            hi = min(bounds[front][1], bounds[rear][1] + _HIP_GAP)
            if lo > hi:
                raise ValueError("No feasible hip pair within the current step")
            mid = round((out[front] + out[rear] + _HIP_GAP) / 2)
            out[front] = _clip(mid, lo, hi)
            out[rear] = out[front] - _HIP_GAP
            guarded.append(BOARD_ORDER[front][0])

        board = tuple(t / _TICKS for t in out)
        predictor = self.board_to_model_rad(board, joint_names=order)
        if any(abs(t - p) > self._step for t, p in zip(out, previous)):
            raise ValueError("Final target exceeds the per-tick limit")
        command = None
        if self.verified:
            command = "[" + ";".join(f"{v:.1f}" for v in board) + f"],{CONTROL_MS}\n"
        return Frame(order, requested, board, predictor, limited, tuple(guarded), command)
