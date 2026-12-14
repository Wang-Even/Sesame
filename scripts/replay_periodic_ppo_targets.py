"""Paired cross-simulator stress test of commands issued by four Isaac policies.

Use the first nominal evaluation environment of the preregistered representative
training seed. Neither the reference nor a policy runs during these replays.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sesame_trajectory_agent.open_loop_physics import JOINTS, replay


def measurements(tr):
    t=tr['time_s']; xyz=tr['root_pos_w']; q=tr['root_quat_w']
    w,x,y,z=q.T
    yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
    yaw-=yaw[0]
    up=1-2*(x*x+y*y)
    failure=np.flatnonzero((up<.5)|(xyz[:,2]<.023))
    k=int(failure[0]) if len(failure) else len(t)-1
    return dict(playback_duration_s=float(t[-1]-t[0]),first_fall_s=float(t[k]) if len(failure) else None,
                fall=bool(len(failure)),forward_m=float(xyz[k,0]-xyz[0,0]),
                lateral_m=float(xyz[k,1]-xyz[0,1]),final_yaw_deg=float(yaw[k]),
                yaw_rms_deg=float(np.sqrt(np.mean(yaw[:k+1]**2))),
                until_fall_or_end_s=float(t[k]),end_forward_m=float(xyz[-1,0]-xyz[0,0]),
                end_yaw_deg=float(yaw[-1]))


def plot_forward_motion(run, out, sources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"source":"Isaac rollout", "sync":"MuJoCo, synchronous", "serial":"MuJoCo, sequential"}
    colors = {"source":"#515c68", "sync":"#216aa3", "serial":"#bb632e"}
    with plt.rc_context({"font.family":"serif", "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42}):
        fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.8), layout="constrained", sharex=True, sharey=True)
        for ax, arm, (name, src) in zip(axes.flat, "ABCD", sources.items()):
            paths = {"source":run/src["path"], "sync":out/f"{arm}_sync.npz", "serial":out/f"{arm}_serial.npz"}
            for kind,path in paths.items():
                with np.load(path) as tr:
                    t = tr["time_s"]
                    pos = tr["root_pos_w"][:, 0]
                    fall = measurements(tr)["first_fall_s"]
                    valid = t <= (t[-1] if fall is None else fall)
                    ax.plot(t[valid],pos[valid]-pos[0], c=colors[kind], label=labels[kind], lw=1.8)
            ax.set_title({"A":"(a) PPO", "B":"(b) PPO with phase", "C":"(c) Fixed reference", "D":"(d) Reference + residual PPO"}[arm],loc="left")
            if arm in "AC":
                ax.set_ylabel("Forward displacement (m)")
            if arm in "CD":
                ax.set_xlabel("Simulation time (s)")
        handles, texts = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, texts, ncol=3, loc="outside upper center", frameon=False)
        for ext in ("pdf","png"):
            fig.savefig(out/("forward_displacement."+ext),dpi=200)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    out=args.run/'transfer_replay'
    out.mkdir(exist_ok=True)
    rows=[];sources={}
    for arm,name in zip("ABCD",["A_seed42","B_seed42","C","D_seed42"]):
        path=args.run/'evaluation'/'traces'/f'{name}_nominal.npz'
        with np.load(path,allow_pickle=False) as tr:
            if int(tr["evaluation_seed"]) != 35042 or int(tr["env_id"]) != 0:
                raise ValueError(f"{path}: expected the preregistered rollout")
            times=np.array(tr['time_s'])
            if times[0]!=0 or not np.allclose(np.diff(times),.02,atol=3e-6):
                raise ValueError(f'{path}: expected a single contiguous first episode from reset')
            lookup=[list(tr['joint_names'].astype(str)).index(n) for n in JOINTS]
            outputs=tr['targets_rad'][:,lookup].copy()
            if not np.isfinite(outputs).all() or np.any(np.abs(outputs)>3.3):
                raise ValueError(f'{path}: invalid radian targets')
            targets=np.vstack([outputs[1:],outputs[-1]])
            start=outputs[0]
            isaac=measurements(tr)
            rows.append(dict(arm=arm,backend='Isaac',timing='source',**isaac))
        sources[name]={'path':str(path.relative_to(args.run)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        for timing in ('sync','serial'):
            physical=replay(targets,timing=timing,condition=None,initial_pose_rad=start)
            assert np.allclose(physical['time_s'],times,atol=3e-6)
            np.savez_compressed(out/f'{arm}_{timing}.npz',**physical)
            rows.append(dict(arm=arm,backend='MuJoCo',timing=timing,**measurements(physical)))
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    meta=dict(train_seed=42,test_seed=35042,env_id=0,test_condition='nominal',sources=sources,
              source_units='Physical joint position targets [rad], captured at interval end before Isaac auto-reset',
              replay='Targets shifted back one interval to account for acquisition. Final target repeated at terminal sample. No policy recomputation, additional normalization, clipping, random delay, or angle rounding.',
              servo_model='Native MuJoCo, 0.8 s initial settling using the source initial target. Nominal motor PD and effort/speed envelope; no extra randomized delay or lag.',
              sync='All target angles update at 50Hz.',serial='At each 160ms block start, sample all eight goals and update one channel every 20ms in firmware order.',
              metrics='World +X relative to initial pose and unwrapped change in yaw. Primary measures at first base height <0.023m or body up_z<0.5, otherwise episode end; end_forward_m/end_yaw_deg cover entire source duration.',
              interpretation='One fixed angle realization per arm. Cross-simulator timing sensitivity only. No hardware evaluation.')
    (out/'protocol.json').write_text(json.dumps(meta,indent=2)+'\n')
    plot_forward_motion(args.run, out, sources)
    for row in rows:
        print(row['arm'],row['backend'],row['timing'],round(row['forward_m'],3),round(row['final_yaw_deg'],2),row['fall'])


if __name__=='__main__':main()
