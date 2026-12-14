"""Replay frozen Sesame servo positions in native MuJoCo (no policy inference).

Both modes start from a settled stance. At 50 Hz synchronous playback latches all
eight targets at each timestamp. Serial playback latches a frame at the start of
each 160 ms block, writes one channel every 20 ms in upstream ServoNames order,
and holds its previous command until the next write. The table and angles are
identical in both tests. Serial mode models timing only, not integer rounding,
PWM electronics, electrical brownouts or backlash.
"""

from __future__ import annotations

from functools import lru_cache
import copy

import mujoco
import numpy as np

from sesame_research.robot import SOURCE_JOINTS, get_spec

JOINTS = ("R1", "R3", "R2", "R4", "L1", "L3", "L2", "L4")
SERIAL_ORDER = ("R1", "R2", "L1", "L2", "R4", "R3", "L3", "L4")
assert tuple(SOURCE_JOINTS) == SERIAL_ORDER
FEET = ("r3_foot", "r4_foot", "l3_foot", "l4_foot")
DT = 0.0005
SETTLE_S = 0.8
RANDOM_RANGES = {
    "friction": (0.55, 1.15),  # effective sliding coefficient
    "mass_scale": (0.88, 1.12),  # whole-body mass and inertia
    "base_com_xyz_m": (-0.002, 0.002),  # independent base-frame axes
    "zero_bias_rad": (-0.025, 0.025),  # independent encoder zeros
    "kp_scale": (0.85, 1.15),
    "effort_scale": (0.85, 1.0),
    "velocity_scale": (0.85, 1.0),
    "extra_delay_frames": (0, 2),  # integer, 20 ms frames
}
NOMINAL = dict(
    friction=1.0,
    mass_scale=1.0,
    base_com_xyz_m=[0.0] * 3,
    zero_bias_rad=[0.0] * 8,
    kp_scale=1.0,
    effort_scale=1.0,
    velocity_scale=1.0,
    extra_delay_frames=0,
)


def make_conditions(n, seed):
    """Generate paired variation; reuse the returned dicts across candidates."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        cond = {}
        for key, limits in RANDOM_RANGES.items():
            if key == "extra_delay_frames":
                cond[key] = int(rng.integers(limits[0], limits[1] + 1))
            elif key in ("zero_bias_rad", "base_com_xyz_m"):
                size = 8 if key == "zero_bias_rad" else 3
                cond[key] = rng.uniform(*limits, size=size).tolist()
            else:
                cond[key] = float(rng.uniform(*limits))
        out.append(cond)
    return out


@lru_cache(maxsize=1)
def _template():
    spec = (
        get_spec()
    )  # original URDF with identical collision filtering and visual assets
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.01],
        rgba=[0.72, 0.75, 0.78, 1.0],
    )
    spec.worldbody.add_light(pos=[0.2, -0.2, 0.55], dir=[-0.25, 0.25, -1.0])
    model = spec.compile()
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.timestep = DT
    model.opt.iterations = 10
    model.vis.map.znear = 0.005
    return model


def make_model(condition=None):
    """Create a private model with the canonical Sesame joint/body/geom names."""
    c = NOMINAL if condition is None else {**NOMINAL, **condition}
    model = copy.copy(_template())
    model.body_mass[1:] *= c["mass_scale"]
    model.body_inertia[1:] *= c["mass_scale"]
    model.body_ipos[model.body("base").id] += np.asarray(c["base_com_xyz_m"])
    # Equal-priority MuJoCo contacts mix the two geom coefficients via max.
    # The original nominal robot (.8) and floor (1.) give effective friction 1.
    # Set both contact partners in the sweep so lower coefficients take effect.
    model.geom_friction[model.geom("floor").id, 0] = c["friction"]
    if condition is not None:
        model.geom_friction[
            (model.geom_contype != 0) | (model.geom_conaffinity != 0), 0
        ] = c["friction"]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


def scheduled_targets(table, timing, delay_frames=0, initial_pose_rad=None):
    table = np.asarray(table, dtype=float)
    if (
        table.ndim != 2
        or table.shape[1] != 8
        or len(table) < 2
        or not np.isfinite(table).all()
    ):
        raise ValueError("Need finite [frames,8] joint targets")
    if (
        timing not in ("sync", "serial")
        or int(delay_frames) != delay_frames
        or delay_frames < 0
    ):
        raise ValueError("Invalid timing mode or delay")
    initial = (
        table[0]
        if initial_pose_rad is None
        else np.asarray(initial_pose_rad, dtype=float)
    )
    if initial.shape != (8,) or not np.isfinite(initial).all():
        raise ValueError("Expected eight finite initial joint angles")
    if timing == "sync":
        plan = table.copy()
    else:
        channels = [JOINTS.index(name) for name in SERIAL_ORDER]
        plan = np.empty_like(table)
        held = initial.copy()
        for frame in range(len(table)):
            channel = channels[frame % len(channels)]
            source = frame - frame % len(channels)
            held[channel] = table[source, channel]
            plan[frame] = held
    delayed = plan[np.maximum(0, np.arange(len(plan)) - int(delay_frames))]
    delayed[: int(delay_frames)] = initial
    return delayed


def replay(
    targets_rad, *, timing="sync", condition=None, fps=50, initial_pose_rad=None
):
    """Return frame-aligned states and commands; command[i] acts over [i,i+1).

    foot_contact and nonfoot_contact denote ground normal force >0.01 N at the
    observation instant. foot_pos_w are the centers of the collision spheres.
    Body/root quaternion uses wxyz. Time zero follows 0.8 s of physical settling.
    """
    if fps != 50:
        raise ValueError("Both controller schedules use 50 Hz motion tables")
    c = NOMINAL if condition is None else {**NOMINAL, **condition}
    plan = scheduled_targets(
        targets_rad, timing, c["extra_delay_frames"], initial_pose_rad
    )
    initial = (
        plan[0]
        if initial_pose_rad is None
        else np.asarray(initial_pose_rad, dtype=float)
    )
    model = make_model(condition)
    data = mujoco.MjData(model)
    joints = [model.joint(n).id for n in JOINTS]
    joint_q = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    free = model.joint("root").qposadr[0]
    base = model.body("base").id
    foot_ids = np.array([model.geom(n + "_collision").id for n in FEET])
    foot_lut = {int(g): i for i, g in enumerate(foot_ids)}
    floor = model.geom("floor").id
    bias = np.asarray(c["zero_bias_rad"], dtype=float)
    kp, kd = 5.0 * c["kp_scale"], 0.0025
    stall, vmax = 0.18 * c["effort_scale"], 10.471975512 * c["velocity_scale"]
    data.qpos[joint_q] = initial
    data.qpos[free : free + 7] = [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    # Place all bodies just above the floor via one common initial translation.
    min_sole = np.min(data.geom_xpos[foot_ids, 2] - model.geom_size[foot_ids, 0])
    data.qpos[free + 2] -= min_sole - 0.0001
    mujoco.mj_forward(model, data)

    def advance(goal, count):
        effective = goal - bias
        for _ in range(count):
            vel = data.qvel[dofs]
            effort = kp * (effective - data.qpos[joint_q]) - kd * vel
            # mjlab DcMotorActuator: signed speed envelope plus effort ceiling.
            speed = np.clip(vel / vmax, -2.0, 2.0)
            low = np.maximum(-stall, stall * (-1.0 - speed))
            high = np.minimum(stall, stall * (1.0 - speed))
            data.qfrc_applied[dofs] = np.clip(effort, low, high)
            mujoco.mj_step(model, data)

    advance(initial, round(SETTLE_S / DT))
    n = len(plan)
    trace = dict(
        time_s=np.arange(n) / fps,
        joint_names=np.array(JOINTS),
        foot_names=np.array(FEET),
        executed_joint_target=plan,
        effective_joint_target_rad=plan - bias,
        joint_pos=np.empty((n, 8)),
        joint_vel=np.empty((n, 8)),
        joint_torque_Nm=np.empty((n, 8)),
        root_pos_w=np.empty((n, 3)),
        root_quat_w=np.empty((n, 4)),
        foot_pos_w=np.empty((n, 4, 3)),
        foot_contact=np.zeros((n, 4), bool),
        nonfoot_contact=np.zeros(n, bool),
    )
    force = np.zeros(6)
    for i in range(n):
        if i:
            advance(plan[i - 1], round(1 / (fps * DT)))
        # Refresh derived poses and contact solver forces at this timestamp.
        mujoco.mj_forward(model, data)
        trace["joint_pos"][i] = data.qpos[joint_q]
        trace["joint_vel"][i] = data.qvel[dofs]
        trace["joint_torque_Nm"][i] = data.qfrc_applied[dofs]
        trace["root_pos_w"][i] = data.xpos[base]
        trace["root_quat_w"][i] = data.xquat[base]
        trace["foot_pos_w"][i] = data.geom_xpos[foot_ids]
        for ci, con in enumerate(data.contact):
            a, b = int(con.geom1), int(con.geom2)
            if floor not in (a, b):
                continue
            mujoco.mj_contactForce(model, data, ci, force)
            if force[0] <= 0.01:
                continue
            other = a if b == floor else b
            if other in foot_lut:
                trace["foot_contact"][i, foot_lut[other]] = True
            else:
                trace["nonfoot_contact"][i] = True
    if not np.isfinite(trace["joint_pos"]).all() or any(w.number for w in data.warning):
        raise RuntimeError("Solver warned or returned a nonfinite state")
    return trace
