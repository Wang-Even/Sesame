"""Render a held-out left-foreleg lift from its recorded physics states."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from render_openloop_skills import font, read_record
from sesame_trajectory_agent.open_loop_physics import make_model

WIDTH, HEIGHT, FPS = 416, 270, 25
TRACKS = ("sync", "policy", "frozen_serial")
TITLES = ("参考轨迹 · 同步仿真", "SuperMimic · 闭环推理", "策略指令 · 开环逐舵机")
COLORS = ("#717c87", "#07549f", "#b85824")


def plot(records, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
    ax.axvspan(1.50, 2.45, alpha=.10, color="#ab9a59", label="Hold interval")
    handles = []
    for trial, label, color in zip(records, ("Physics reference","Closed-loop policy","Frozen commands, serial"), COLORS):
        handles.extend(ax.plot(trial["time_s"], trial["sole_mm"],color=color,lw=2,label=label))
    handles.append(ax.patches[0])
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    ax.set(xlabel="Simulation time (s)", ylabel="Left forefoot clearance (mm)", xlim=(0,4),
           title=name.replace("__", " / "))
    ax.spines[["top","right"]].set_visible(False)
    for ext in ("png","pdf"):
        fig.savefig(out / ("foot_clearance."+ext), dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference-only",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    tracker=run/"tracker"
    out=run/"media"
    out.mkdir(exist_ok=True)
    splits=json.loads((tracker/"split.json").read_text())
    first=min((r for r in splits["records"] if r["split"]=="test"),key=lambda r:r["name"])
    name=first["name"]
    targets=[run/first["source"]]
    if args.reference_only:
        name="selected integer-angle table"
        titles=("固定角表 · 逐舵机仿真",)
        targets=[run/"selected/nominal_serial_rounded.npz"]
    else:
        titles=TITLES
        if hashlib.sha256(targets[0].read_bytes()).hexdigest()!=first["trace_sha256"]:
            raise ValueError("Held-out reference changed")
        targets.extend(tracker/"evaluation"/name/(track+".npz") for track in TRACKS[1:])
    model=make_model()
    gid=model.geom("l3_foot_collision").id
    radius=float(model.geom_size[gid,0])
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,WIDTH)
    model.vis.global_.offheight=max(model.vis.global_.offheight,HEIGHT)
    for g in range(model.ngeom):
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_rgba[g]=[.52,.55,.57,1.]
        elif model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH and "visual" not in model.geom(g).name:
            model.geom_rgba[g,3]=0
    view=mujoco.MjvOption()
    view.geomgroup[:]=1
    cam=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:]=[.008,0,.038]
    cam.elevation=-13
    cam.azimuth=-124
    cam.distance=.255
    model.vis.headlight.ambient[:]=[.5,.5,.5]
    model.vis.headlight.diffuse[:]=[.65,.65,.65]
    data=mujoco.MjData(model)
    free=int(model.joint("root").qposadr[0])
    records=[]
    for path in targets:
        tr=read_record(path)
        idx=list(tr["foot_names"]).index("l3_foot")
        tr["sole_mm"]=(tr["foot_pos_w"][:,idx,2]-radius)*1000
        tr["others"]=np.delete(tr["foot_contact"],idx,axis=1).sum(1)
        tr["joint_ids"]=np.array([model.joint(str(j)).qposadr[0] for j in tr["joint_names"]])
        records.append(tr)
    if not args.reference_only:
        plot(records,out,name)
    movie=out/("reference.mp4" if args.reference_only else "leg_lift.mp4")
    width=WIDTH*len(records)
    height=HEIGHT+138
    fonts={s:font(s) for s in (15,18,20)}
    y_lim=max(6.,max(float(r["sole_mm"].max()) for r in records)*1.12)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r",str(FPS),
         "-i","-","-an","-c:v","libx264","-threads","3","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
    with mujoco.Renderer(model,height=HEIGHT,width=WIDTH) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for frame in range(4*FPS+1):
            t=frame/FPS
            canvas=Image.new("RGB",(width,height),"#f9faf8")
            draw=ImageDraw.Draw(canvas)
            for i,r in enumerate(records):
                x0=i*WIDTH
                j=min(len(r["time_s"])-1, int(np.searchsorted(r["time_s"],t+1e-8,side="right")-1))
                data.qpos[free:free+3]=r["root_pos_w"][j]
                data.qpos[free+3:free+7]=r["root_quat_w"][j]
                data.qpos[r["joint_ids"]]=r["joint_pos"][j]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=cam,scene_option=view)
                # By reusing the left paw's actual sphere center we can identify
                # it even when its URDF visual is partially occluded by a link.
                scene=renderer.scene
                geom=scene.geoms[scene.ngeom]
                color=np.array([.05,.65,.98,.85],dtype=np.float32)
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([radius*1.04]*3),data.geom_xpos[gid],np.eye(3).ravel(),color)
                scene.ngeom+=1
                canvas.paste(Image.fromarray(renderer.render()),(x0,55))
                draw.text((x0+12,3),titles[i],font=fonts[20],fill="#173548")
                draw.text((x0+12,33),f"蓝色标记为左前脚     {t:.2f} s",font=fonts[15],fill="#406070")
                y=HEIGHT+56
                draw.text((x0+12,y),f"足底离地 {r['sole_mm'][j]:.1f} mm   ·   其他足承重 {r['others'][j]}/3",
                          font=fonts[18],fill=COLORS[i])
                left=x0+12;span=WIDTH-24
                top=y+29
                draw.rectangle((left+span*1.5/4,top,left+span*2.45/4,top+37),fill="#edeada")
                draw.line((left,top+37,left+span,top+37),fill="#b9c0c4")
                pts=[(left+span*tt/4,top+37-36*max(0,hh)/y_lim) for tt,hh in zip(r["time_s"][:j+1],r["sole_mm"][:j+1])]
                if len(pts)>1: draw.line(pts,fill=COLORS[i],width=3)
                if i: draw.line((x0,2,x0,height-3),fill="#c5cdd2")
            proc.stdin.write(canvas.tobytes())
            if frame==2*FPS:
                canvas.save(movie.with_suffix(".jpg"),quality=93)
        proc.stdin.close()
        if proc.wait(): raise RuntimeError("ffmpeg failed")
    (movie.with_suffix(".json")).write_text(json.dumps(dict(test_program=name,frame_rate=FPS,selection="selected integer table" if args.reference_only else "lexicographically first held-out program",
                       inputs={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}),indent=2))


if __name__=="__main__":
    main()
