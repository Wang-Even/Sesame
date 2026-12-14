"""Author and execute left-foreleg lift references against the Sesame URDF."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from author_open_loop_skills import FEET, HOME, JOINTS, FootKinematics, initial, phase, smooth, suffix
from sesame_trajectory_agent.mimic_prompts import validate_plan
from sesame_trajectory_agent.motion_program import parse_program, run_program

# hip stance sweep, left-front knee lift, flying hip offset, lift completion time,
# release start time. Different programs share the task but have distinct poses and timing.
DESIGNS = [
    (.12, .68, .00, 1.38, 2.54), (.21, .74, -.06, 1.33, 2.60),
    (.30, .80, .08, 1.41, 2.56), (.24, .86, -.10, 1.35, 2.62),
    (.18, .92, .04, 1.37, 2.50), (.30, .98, -.08, 1.43, 2.60),
    (.33, 1.04, .06, 1.33, 2.58), (.20, 1.10, -.03, 1.40, 2.55),
    (.31, 1.16, .02, 1.35, 2.53), (.24, .89, .12, 1.42, 2.62),
    (.35, .95, -.14, 1.36, 2.54), (.16, 1.01, .10, 1.39, 2.57),
    (.25, 1.08, -.12, 1.31, 2.51), (.34, .84, .14, 1.40, 2.59),
    (.21, .78, .03, 1.33, 2.52), (.27, 1.13, .07, 1.42, 2.62),
]
TRIPOD = [f for f in FEET if f != 'left_front']


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def program(design):
    stance, lift, presentation, lift_end, release = design
    bounds = np.array([0., .20, .76, .81, lift_end, release, 3.17, 3.68, 4.]) / 4.
    names = ['stand', 'transfer_weight', 'settle', 'lift_left_front',
             'hold_left_front', 'lower_left_front', 'recover', 'stand']
    phases = [phase(float(a), float(b), n, TRIPOD if n in names[3:6] else FEET,
                    'remain upright over support feet', n.replace('_', ' '))
              for a, b, n in zip(bounds, bounds[1:], names)]
    plan = dict(intent='Lift and hold only the left forefoot, then place it and recover.',
                cyclic=False, phases=phases, coding_notes='Body frame +X forward, +Y left. L1/L3 actuate l3_foot. No state feedback.')
    validate_plan(plan)
    lines = initial()
    for name, a, b in [('shift_in',1,2),('shift_out',6,7),('lift_in',3,4),('lift_out',5,6)]:
        smooth(lines, name, float(bounds[a]), float(bounds[b]))
    lines += ['    support = shift_in - shift_out', '    swing = lift_in - lift_out',
              f'    shift = {stance!r}*support',f'    rear_right = {-0.30*stance!r}*support',
              f'    left_front_hip = -shift + {presentation!r}*swing',
              f'    left_front_knee = {lift!r}*swing',
              "    q = home['joint_pos'] + m.stack([shift,zero,rear_right,zero,left_front_hip,left_front_knee,-shift,zero],dim=-1)",
              '    feet = m.feet(q)',
              # Approximate a stationary support centroid. The learning targets
              # below use simulated poses rather than these kinematic diagnostics.
              "    offset = (home['feet_b'][0]+home['feet_b'][1]+home['feet_b'][3] - feet[:,0,:]-feet[:,1,:]-feet[:,3,:])/3",
              "    pos = m.stack([offset[:,0],offset[:,1],home['base_height']+offset[:,2]],dim=-1)",
              "    rpy = m.stack([zero,zero,zero],dim=-1)",
              "    contacts = m.stack([one>0,one>0,swing<0.015,one>0],dim=-1)"]
    suffix(lines)
    src = '\n'.join(lines) + '\n'
    parse_program(src)
    return plan, src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    out = args.run / 'candidates/leg_lift'
    out.mkdir(parents=True, exist_ok=False)
    kin = FootKinematics()
    feet = kin(HOME[None])[0]
    assert feet[2,0] > 0 and feet[2,1] > 0
    t = np.arange(201)/50
    home = dict(duration=4., joint_pos=HOME, feet_b=feet,
                base_height=float(np.mean(kin.radii-feet[:,2])))
    maths = dict(where=np.where, sin=np.sin, cos=np.cos,
                 stack=lambda seq, dim=-1: np.stack(seq, axis=dim), feet=kin)
    for i, design in enumerate(DESIGNS):
        folder = out / f'candidate_{i:03d}'
        folder.mkdir()
        plan, src = program(design)
        (folder / 'motion.py').write_text(src)
        write_json(folder / 'plan.json', plan)
        motion = run_program(src, t, home, maths)
        q = motion['joint_pos']
        assert q.shape == (len(t), 8) and np.isfinite(q).all()
        np.testing.assert_allclose(q[[0,-1]], np.stack([HOME, HOME]))
        pos = kin(q) + motion['root_pos_w'][:, None, :]
        write_json(folder / 'design.json', dict(author='Codex', external_api_calls=0,
                   active_foot='l3_foot', active_joints=['L1','L3'], support_sweep_rad=design[0],
                   knee_lift_rad=design[1], swing_hip_rad=design[2], plateau_s=list(design[3:]),
                   planned_peak_left_sole_clearance_mm=float(1000*(pos[:,2,2]-kin.radii[2]).max())))
        np.savez_compressed(folder / 'reference.npz', time_s=t, fps=50,
                            joint_names=np.array(JOINTS), foot_names=np.array(FEET),
                            foot_pos_w=pos, **motion)
    print(f'{len(DESIGNS)} programs written to {out}')


if __name__ == '__main__':
    main()
