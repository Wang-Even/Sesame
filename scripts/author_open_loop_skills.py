"""Generate Codex-authored, phase-only Sesame motion programs and their reference arrays.

Usage: python3 scripts/author_open_loop_skills.py --output runs/example/candidates
The NumPy evaluator is kinematic only. Physical rollouts use the frozen eight
joint targets, independently of these planned base poses and contact schedules.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_trajectory_agent.mimic_prompts import validate_plan
from sesame_trajectory_agent.motion_program import parse_program, run_program

JOINTS = ("R1", "R3", "R2", "R4", "L1", "L3", "L2", "L4")
FEET = ("right_front", "right_rear", "left_front", "left_rear")
FOOT_LINKS = ("r3_foot", "r4_foot", "l3_foot", "l4_foot")
HOME = np.deg2rad([135., 180., 45., 0., 45., 0., 135., 180.])
URDF = ROOT / "assets/isaac/sesame/import_source/sesame.urdf"

# The slowest timing is independent of motion amplitude to test both separately.
POSE_VARIANTS = {
    "squat": [
        (.47, 0, .28), (.53, 0, .28), (.59, 0, .28),
        (.55, .12, .31), (.61, .18, .31), (.65, 0, .31)],
    "bow": [
        (.81, 0, .28), (.91, 0, .28), (1.01, 0, .28),
        (.88, .12, .31), (.96, .16, .31), (1.05, .16, .31)],
}
# hip excursion, swing knee flexion, inward turning from the wide home stance,
# one pass through the declared swing groups, active interval (phase).
STEP_VARIANTS = [
    (.48, .48, .46, [[0], [3], [2], [1]], (.23, .73)),
    (.62, .60, .53, [[0], [3], [2], [1]], (.23, .73)),
    (.56, .57, .50, [[2], [1], [0], [3]], (.23, .73)),
    (.62, .62, .57, [[1], [0], [3], [2]], (.23, .73)),
    (.58, .53, .61, [[0, 3], [1, 2]], (.27, .66)),
    (.67, .66, .67, [[2, 1], [0, 3]], (.27, .66)),
]


def vector(element, key):
    return np.fromstring(element.attrib[key], sep=" ")


class FootKinematics:
    """Transform the URDF's four fixed foot centers into the body frame."""
    def __init__(self):
        robot = ET.parse(URDF).getroot()
        self.frames = []
        for j in robot.findall("joint"):
            origin = j.find("origin")
            self.frames.append((j.attrib["name"], j.find("parent").attrib["link"],
                                j.find("child").attrib["link"], vector(origin, "xyz"),
                                Rotation.from_euler("xyz", vector(origin, "rpy")),
                                vector(j.find("axis"), "xyz") if j.find("axis") is not None else None))
        radii = []
        for foot in FOOT_LINKS:
            parent_joint = next(j for j in robot.findall("joint") if j.find("child").attrib["link"] == foot)
            parent = parent_joint.find("parent").attrib["link"]
            sphere = robot.find(f"link[@name='{parent}']/collision[@name='{foot}_collision']/geometry/sphere")
            radii.append(float(sphere.attrib["radius"]))
        self.radii = np.asarray(radii)

    def __call__(self, q):
        bodies = {"base": (np.zeros((len(q), 3)), Rotation.identity())}
        for name, parent, child, xyz, origin, axis in self.frames:
            pos, rot = bodies[parent]
            child_pos = pos + rot.apply(xyz)
            child_rot = rot * origin
            if axis is not None:
                child_rot = child_rot * Rotation.from_rotvec(q[:, JOINTS.index(name), None] * axis)
            bodies[child] = child_pos, child_rot
        return np.stack([bodies[foot][0] for foot in FOOT_LINKS], axis=1)


def phase(start, end, name, contacts, motion, limbs):
    return dict(start=start, end=end, name=name, contacts=list(contacts), base_motion=motion, limb_motion=limbs)


def smooth(lines, name, start, end):
    """A one-way quintic interpolation with exactly stationary boundary phases."""
    lines.extend([f"    u = (phase - {start!r}) / {end-start!r}",
                  "    u = m.where(u <= 0, zero, m.where(u >= 1, one, u))",
                  f"    {name} = u**3 * (10 - 15*u + 6*u**2)"])


def pose(skill, index):
    amplitude, hip_adjust, ramp = POSE_VARIANTS[skill][index]
    a, b, c, d = .12, .12 + ramp, .54, .54 + ramp
    lines = initial()
    smooth(lines, "down", a, b)
    smooth(lines, "up", c, d)
    lines.append("    bend = down - up")
    knees = [amplitude, amplitude if skill == "squat" else 0.,
             amplitude, amplitude if skill == "squat" else 0.]
    for i, k in enumerate(knees):
        lines += [f"    knee{i} = {k!r} * bend",
                  f"    hip{i} = {hip_adjust if k else 0.!r} * bend"]
    # Hip offset at front/rear is mirrored across the sagittal and lateral axes.
    lines += ["    q = home['joint_pos'] + m.stack([hip0,-knee0,-hip1,knee1,-hip2,knee2,hip3,-knee3], dim=-1)",
              "    feet = m.feet(q)",
              "    front_x = .5*(feet[:,0,0] + feet[:,2,0])",
              "    rear_x = .5*(feet[:,1,0] + feet[:,3,0])",
              "    front_z = .5*(feet[:,0,2] + feet[:,2,2])",
              "    rear_z = .5*(feet[:,1,2] + feet[:,3,2])",
              # Approximate arctan(z/x) through fifth order (<1e-6 rad for these bows).
              "    slope = (front_z-rear_z)/(front_x-rear_x)",
              "    pitch = slope - slope**3/3 + slope**5/5",
              "    base_z = home['foot_radius'][0] + m.sin(pitch)*(.5*(front_x+rear_x)) - m.cos(pitch)*(.5*(front_z+rear_z))",
              "    pos = m.stack([zero,zero,base_z],dim=-1)",
              "    rpy = m.stack([zero,pitch,zero],dim=-1)",
              "    contacts = m.stack([one>0,one>0,one>0,one>0],dim=-1)"]
    suffix(lines)
    plan = {"intent": "Lower the body vertically and recover" if skill == "squat" else
                      "Bow forward, hold the positive nose-down pitch, then recover",
            "cyclic":False, "phases":[
                phase(0,a,"stand",FEET,"steady","hold home"),
                phase(a,b,"descend",FEET,"lower at constant horizontal position","smooth mirrored knee flexion"),
                phase(b,c,"hold",FEET,"maintain requested pose","hold the joint targets"),
                phase(c,d,"recover",FEET,"return to level stand","smooth mirrored knee extension"),
                phase(d,1,"stand",FEET,"steady","hold home")],
            "coding_notes":"The root reference is derived from the support plane of the authored knees. Actual motion is measured from dynamics."}
    return plan, lines, dict(knee_flexion_rad=amplitude, hip_adjust_rad=hip_adjust, transition_phase=ramp)


def initial():
    return ["def generate(t, home, m):", "    zero = t*0", "    one = zero+1", "    phase = t/home['duration']"]


def suffix(lines):
    lines.append("    return {'root_pos_w':pos, 'root_rpy':rpy, 'joint_pos':q, 'contacts':contacts}")


def step(index, *, swing_groups=None):
    stride, lift, bias, groups, (b, c) = STEP_VARIANTS[index]
    if swing_groups is not None:
        if sorted(leg for group in swing_groups for leg in group) != list(range(4)) or not all(swing_groups):
            raise ValueError('Each leg must appear in exactly one nonempty swing group')
        groups = swing_groups
    lines = initial()
    a, d = .08, .86
    smooth(lines, "prepare", a, b)
    smooth(lines, "recover", c, d)
    lines.append("    stance = prepare - recover")
    # All stance legs sweep back together. Their individual recovery pulses
    # lift/reposition them sequentially so each foot swings exactly once.
    lines.append(f"    progress_u = (phase - {b!r})/{c-b!r}")
    lines.append("    progress = m.where(progress_u <= 0, zero, m.where(progress_u >= 1, one, progress_u))")
    phases = [phase(0,a,"stand",FEET,"steady","hold home"),phase(a,b,"prepare",FEET,"maintain level stand","turn hips to gait center")]
    for j, group in enumerate(groups):
        start, end = b+j*(c-b)/len(groups), b+(j+1)*(c-b)/len(groups)
        smooth(lines, f"reposition{j}", start, end)
        lines += [f"    v = (phase-{start!r})/{end-start!r}",
                  f"    swing{j} = (phase > {start!r}) & (phase < {end!r})",
                  f"    clearance{j} = m.where(swing{j}, m.sin(3.141592653589793*v)**2,zero)"]
        for leg in group:
            lines += [f"    hip{leg} = {stride!r}*(reposition{j}-progress)",
                      f"    knee{leg} = {lift!r}*clearance{j}",
                      f"    foot{leg} = ~swing{j}"]
        phases.append(phase(start,end,"place_"+"_".join(FEET[i] for i in group),
                          [foot for i,foot in enumerate(FEET) if i not in group],
                          "advance along +X","lift and advance the named foot or feet; other hips sweep backward"))
    phases.extend([phase(c,d,"recover",FEET,"stop","return to home"),phase(d,1,"stand",FEET,"steady","hold home")])
    target = .04*stride # approximately stride times the projected 4 cm stance lever
    lines += [f"    b = {bias!r}*stance",
              "    q = home['joint_pos'] + m.stack([-b+hip0,-knee0,b+hip1,knee1,b-hip2,knee2,-b-hip3,-knee3],dim=-1)",
              f"    pos = m.stack([{target!r}*progress,zero,home['base_height']+zero],dim=-1)",
              "    rpy = m.stack([zero,zero,zero],dim=-1)",
              "    contacts = m.stack([foot0,foot1,foot2,foot3],dim=-1)"]
    suffix(lines)
    plan = {"intent":"Perform one forward gait cycle then stand still","cyclic":False,"phases":phases,
            "coding_notes":"Normalized time indexes a single full gait cycle. Swing order is written explicitly; no wraparound or feedback."}
    return plan, lines, dict(hip_excursion_rad=stride,swing_knee_rad=lift,hip_center_shift_rad=bias,forward_target_m=target,
                             swing_groups=[[FEET[i] for i in g] for g in groups])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration",default=4.,type=float)
    parser.add_argument("--fps",default=50,type=int)
    args=parser.parse_args()
    if args.duration <= 0 or args.fps < 1:
        parser.error("Positive duration and fps required")
    t = np.arange(round(args.duration*args.fps)+1, dtype=np.float64)/args.fps
    if not np.isclose(t[-1], args.duration): parser.error("duration must contain an integral number of sample intervals")
    fk = FootKinematics()
    homefoot = fk(HOME[None])[0]
    home = dict(duration=args.duration, joint_pos=HOME, feet_b=homefoot, speed=0.,
                foot_radius=fk.radii, base_height=np.mean(fk.radii-homefoot[:,2]))
    maths = dict(where=np.where, sin=np.sin, cos=np.cos, stack=lambda values,dim=-1:np.stack(values,axis=dim), feet=fk)
    args.output.mkdir(parents=True,exist_ok=True)
    folders=[args.output/skill/f"candidate_{i:03}" for skill in ("squat","bow","step") for i in range(6)]
    if any(folder.exists() for folder in folders): raise FileExistsError("Choose a fresh candidate output directory")
    for folder in folders:
        skill, index = folder.parent.name, int(folder.name.split("_")[1])
        plan,lines,params = step(index) if skill == "step" else pose(skill,index)
        validate_plan(plan)
        source="\n".join(lines)+"\n"
        parse_program(source)
        motion=run_program(source,t,home,maths)
        q=motion["joint_pos"]
        if not np.isfinite(q).all() or not np.allclose(q[[0,-1]],HOME) or q.shape!=(len(t),8):
            raise ValueError(f"Invalid joint trajectory: {folder}")
        folder.mkdir(parents=True)
        (folder/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
        (folder/"motion.py").write_text(source)
        (folder/"design.json").write_text(json.dumps(dict(task=skill,author="Codex",api_calls=0,parameters=params,open_loop=True,
            joint_order=JOINTS,duration_s=args.duration,fps=args.fps),indent=2)+"\n")
        np.savez_compressed(folder/"reference.npz",time_s=t,joint_names=np.array(JOINTS),fps=args.fps,
                            foot_names=np.array(FEET),**motion)
        (folder/"READY").write_text("Reference program, plan and frozen targets complete\n")
    print(f"Saved {len(folders)} candidate programs and {len(t)}-frame trajectories to {args.output}")


if __name__ == "__main__":
    main()
