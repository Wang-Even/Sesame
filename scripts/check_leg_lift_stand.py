"""Run the stationary native MuJoCo control for the one-foot lift study."""

from pathlib import Path
import argparse
import json
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_trajectory_agent.leg_lift_metrics import assess_lift, RADIUS_M, FOOT
from sesame_trajectory_agent.open_loop_physics import FEET, JOINTS, make_model, replay
from author_open_loop_skills import HOME


def static_loads(trace):
    # The last 0.4 s are stationary. Rebuild the terminal static state with its
    # measured joint effort to read the native solver's contact-force vector.
    model = make_model()
    data = mujoco.MjData(model)
    joints = [model.joint(k).id for k in JOINTS]
    indices = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    free = model.joint("root").qposadr[0]
    data.qpos[free : free + 3] = trace["root_pos_w"][-1]
    data.qpos[free + 3 : free + 7] = trace["root_quat_w"][-1]
    data.qpos[indices] = trace["joint_pos"][-1]
    data.qvel[dofs] = trace["joint_vel"][-1]
    data.qfrc_applied[dofs] = trace["joint_torque_Nm"][-1]
    mujoco.mj_forward(model, data)
    sphere_ids = [model.geom(k + "_collision").id for k in FEET]
    floor = model.geom("floor").id
    forces = np.zeros(len(FEET))
    for ci, c in enumerate(data.contact):
        a, b = int(c.geom1), int(c.geom2)
        if floor not in (a, b):
            continue
        other = a if b == floor else b
        if other not in sphere_ids:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, ci, force)
        forces[sphere_ids.index(other)] += force[0]
    weight = -float(model.opt.gravity[2] * model.body_mass.sum())
    if not np.isclose(forces.sum(), weight, rtol=0.005):
        raise RuntimeError("Ground reaction and standing weight do not balance")
    foot_id = FEET.index(FOOT)
    # Verify that mjlab's named foot-body origin is a collision sphere center.
    np.testing.assert_allclose(
        data.xpos[model.body(FOOT).id], data.geom_xpos[sphere_ids[foot_id]], atol=1e-9
    )
    assert np.isclose(model.geom_size[sphere_ids[foot_id], 0], RADIUS_M)
    lf_body_xyz = (
        data.geom_xpos[sphere_ids[foot_id]] - data.xpos[model.body("base").id]
    ) @ data.xmat[model.body("base").id].reshape(3, 3)
    assert lf_body_xyz[0] > 0 and lf_body_xyz[1] > 0
    return dict(
        body_weight_N=weight,
        sole_z_mm=dict(
            zip(
                FEET,
                (
                    1000
                    * (data.geom_xpos[sphere_ids, 2] - model.geom_size[sphere_ids, 0])
                ).tolist(),
            )
        ),
        held_static_normal_force_N=dict(zip(FEET, forces.tolist())),
        left_front_xyz_body_mm=(lf_body_xyz * 1000).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    out = p.parse_args().run / "negative_controls"
    out.mkdir(parents=True, exist_ok=True)
    cmds = np.repeat(HOME[None, :], 201, axis=0)
    report = {}
    for timing in ("sync", "serial"):
        data = replay(cmds, timing=timing)
        score = assess_lift(data)
        if score["passed"] or score["violations"] != "lift_and_hold":
            raise RuntimeError(f"Invalid standing negative control: {score}")
        report[timing] = dict(score=score, static=static_loads(data))
        np.savez_compressed(out / (timing + ".npz"), **data)
    (out / "stand.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["serial"], indent=2))


if __name__ == "__main__":
    main()
