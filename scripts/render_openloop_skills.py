"""Render and plot recorded Sesame open-loop trials, using the original visual meshes.

Usage: .venv_supermimic_research/bin/python scripts/render_openloop_skills.py --run runs/codex_openloop_20261206
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")
TASKS = ("squat", "bow", "step")
TITLES = ("浅蹲起身", "慢鞠躬", "单周期慢步")
AXES = ("Base height change (mm)", "Body pitch (deg)", "Forward displacement (mm)")
METRICS = ("机身高度变化", "机身俯仰角", "前向位移")
UNITS = ("mm", "°", "mm")
NAMES = ("R1", "R3", "R2", "R4", "L1", "L3", "L2", "L4")
VIEWS = ("reference", "nominal_sync", "nominal_serial")
COLORS = ("#58616c", "#147794", "#c35926")
LABELS = ("Generated reference", "Synchronous commands", "Sequential commands")
WIDTH, FIELD_H, HEAD_H, PLOT_H = 448, 282, 98, 88


def read_record(path):
    with np.load(path, allow_pickle=False) as archive:
        record = dict(archive)
    times = record["time_s"]
    if times.ndim != 1 or not len(times) or not np.all(np.diff(times) > 0):
        raise ValueError(f"{path}: expected strictly increasing sample times")
    if not np.isclose(times[0], 0) or not np.isfinite(times).all():
        raise ValueError(f"{path}: invalid starting time")
    for field, width in [("root_pos_w", 3), ("joint_pos", 8)]:
        if record[field].shape != (len(times), width) or not np.isfinite(record[field]).all():
            raise ValueError(f"{path}: invalid {field}")
    if "root_quat_w" in record:
        quat = record["root_quat_w"]
        if quat.shape != (len(times), 4) or not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=2e-4):
            raise ValueError(f"{path}: invalid wxyz quaternion")
    return record


def measured(record, task):
    xyz = record["root_pos_w"]
    if task == "squat":
        return (xyz[:, 2] - xyz[0, 2])*1000
    if task == "step":
        return (xyz[:, 0] - xyz[0, 0])*1000
    if "root_quat_w" in record:
        w, x, y, z = record["root_quat_w"].T
        return np.rad2deg(np.arcsin(np.clip(2*(w*y - z*x), -1, 1)))
    rpy = record["root_rpy"]
    return np.rad2deg(rpy[:, 1])


def write_curves(out, records, views=VIEWS, labels=LABELS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with plt.rc_context({"font.family":"serif", "font.serif":["STIXGeneral", "DejaVu Serif"],
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.edgecolor":"#74808c", "axes.linewidth":.7, "pdf.fonttype":42}):
        fig, axs = plt.subplots(1, 3, figsize=(11.6, 3.5), layout="constrained")
        titles = ("(a) Shallow squat", "(b) Slow bow", "(c) Single gait cycle")
        rows = []
        for i, (ax, task) in enumerate(zip(axs, TASKS)):
            for view, color, label in zip(views, COLORS, labels):
                if view not in records[task]:
                    continue
                data = records[task][view]
                series = measured(data, task)
                ax.plot(data["time_s"], series, color=color, lw=1.9, label=label)
                rows.extend((task, view, float(t), AXES[i], float(v)) for t,v in zip(data["time_s"],series))
            ax.set_title(titles[i], loc="left", fontweight="bold", fontsize=13)
            ax.set_ylabel(AXES[i], fontsize=12)
            ax.set_xlabel("Simulation time (s)", fontsize=12)
            ax.set_xlim(left=0)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.xaxis.set_major_locator(MaxNLocator(6))
        used = {}
        for ax in axs:
            lines, names = ax.get_legend_handles_labels()
            used.update(zip(names,lines))
        fig.legend([used[n] for n in labels if n in used], [n for n in labels if n in used], loc="outside upper center", ncol=3, frameon=False)
        fig.savefig(out/"trajectory_comparison.png", dpi=230)
        fig.savefig(out/"trajectory_comparison.pdf")
        plt.close(fig)
    with (out/"trajectory_comparison.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["task", "source", "time_s", "quantity", "value"])
        writer.writerows(rows)


def font(size, bold=False):
    root = Path("/usr/share/fonts/opentype/noto")
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    if not (root/name).exists():
        return ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", size)
    return ImageFont.truetype(str(root/name), size, index=2)


def draw_panel_chart(canvas, index, task, records, idx, fonts, view_key):
    draw = ImageDraw.Draw(canvas)
    left, top = index*WIDTH, HEAD_H+FIELD_H
    serial = records[view_key]
    actual = measured(serial, task)
    target = measured(records["reference"], task)
    draw.text((left+15,top+3), f"{METRICS[index]}   {actual[idx]:+.1f} {UNITS[index]}",
              font=fonts[18], fill="#15394a")
    xleft, ytop, spanx, spany = left+15, top+38, WIDTH-30, PLOT_H-48
    lo, hi = min(float(min(actual)),float(min(target))), max(float(max(actual)),float(max(target)))
    dy = max(hi-lo,.2)
    lo,hi = lo-.09*dy, hi+.09*dy
    end = float(max(serial["time_s"][-1], records["reference"]["time_s"][-1]))
    def xy(t, values):
        return list(zip(xleft+spanx*np.asarray(t)/end, ytop+spany*(hi-values)/(hi-lo)))
    draw.line(xy(records["reference"]["time_s"],target),fill="#84939a",width=2)
    points = xy(serial["time_s"][:idx+1],actual[:idx+1])
    if len(points)>1:
        draw.line(points,fill="#bd5222",width=3)
    x,y=points[-1]
    draw.ellipse([x-2,y-2,x+2,y+2],fill="#bd5222")


def video(out, records, fps, view_key="nominal_serial", candidate_names=None, completed=None):
    labels = {
        "nominal_serial": ("Sesame  /  开环动作仿真", "逐通道写入 20 ms  ·  八通道一轮 160 ms  ·  标称参数",
                           "生成参考", "实际执行", "open_loop_skills", "sequential nominal"),
        "table": ("Sesame  /  整数角表开环回放", "逐通道写入 20 ms  ·  模型角度取整至 1°  ·  标称参数",
                  "动作参考", "角表执行", "replay", "integer CSV commands sequential nominal"),
        "policy": ("SuperMimic  /  策略推理", "留出测试轨迹  ·  状态反馈 50 Hz  ·  最终训练权重",
                   "测试参考", "策略执行", "policy_inference", "closed-loop learned policy"),
        "frozen_serial": ("SuperMimic  /  冻结指令回放", "策略导出关节指令  ·  每 20 ms 写一路  ·  标称参数",
                          "测试参考", "冻结回放", "policy_frozen_serial", "frozen policy commands sequential nominal"),
    }
    title, subtitle, reference_label, actual_label, file_stem, timing = labels[view_key]
    candidate_names = candidate_names or {}
    completed = completed or {}
    import mujoco
    from sesame_trajectory_agent.open_loop_physics import make_model

    model = make_model()
    root_id = model.joint("root").id
    free = model.jnt_qposadr[root_id]
    for geom in range(model.ngeom):
        gid = mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,geom) or ""
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_rgba[geom] = [.43,.50,.55,1.]
        elif model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH and "visual" not in gid:
            model.geom_rgba[geom,3] = 0.
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,WIDTH)
    model.vis.global_.offheight=max(model.vis.global_.offheight,FIELD_H)
    model.vis.headlight.ambient[:]=[.5,.5,.5]
    model.vis.headlight.diffuse[:]=[.65,.65,.65]
    data = mujoco.MjData(model)
    view=mujoco.MjvOption()
    view.geomgroup[:]=1
    cameras=[]
    angles_by_task=[]
    for task in TASKS:
        seq=records[task][view_key]
        pos=seq["root_pos_w"]
        names=tuple(str(s) for s in seq.get("joint_names",NAMES))
        if set(names)!=set(NAMES):
            raise ValueError(f"Unknown joint names: {names}")
        angles_by_task.append(np.array([model.jnt_qposadr[model.joint(n).id] for n in names]))
        cam=mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.azimuth=103
        cam.elevation=-23
        cam.lookat[:]=[(pos[:,0].min()+pos[:,0].max())*.5, pos[0,1], .043]
        cameras.append(cam)
    x_span=max(np.ptp(records[t][view_key]["root_pos_w"][:,0]) for t in TASKS)
    for cam in cameras:cam.distance=.255 + .65*x_span
    fonts={n:font(n, n in (22,26)) for n in (14,16,18,22,26)}
    duration=max(float(records[t][view_key]["time_s"][-1]) for t in TASKS)
    # Constant-rate video, including a frame for the final physical sample.
    frame_times=np.arange(int(np.ceil(duration*fps))+1)/fps
    size=(WIDTH*3,HEAD_H+FIELD_H+PLOT_H)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
         f"{size[0]}x{size[1]}","-r",str(fps),"-i","-","-c:v","libx264","-threads","3",
         "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart"]
    with tempfile.TemporaryDirectory(dir=out) as work:
        tmp_file=Path(work)/(file_stem+".mp4")
        with mujoco.Renderer(model,height=FIELD_H,width=WIDTH) as renderer:
            with subprocess.Popen(cmd+[str(tmp_file)],stdin=subprocess.PIPE) as writer:
                for t in frame_times:
                    canvas=Image.new("RGB",size,"#f7f8f6")
                    draw=ImageDraw.Draw(canvas)
                    draw.text((12,2),title,font=fonts[26], fill="#143647")
                    draw.text((WIDTH+16,8),subtitle,
                              font=fonts[16],fill="#354e5b")
                    draw.text((WIDTH*3-153,7),f"t = {min(t,duration):.2f} s",font=fonts[22],fill="#143647")
                    for i, task in enumerate(TASKS):
                        group=records[task]
                        seq=group[view_key]
                        ts=seq["time_s"]
                        idx=min(len(ts)-1,max(0,int(np.searchsorted(ts,t+1e-8,side="right")-1)))
                        data.qpos[free:free+3]=seq["root_pos_w"][idx]
                        data.qpos[free+3:free+7]=seq["root_quat_w"][idx]
                        data.qpos[angles_by_task[i]]=seq["joint_pos"][idx]
                        mujoco.mj_forward(model,data)
                        renderer.update_scene(data,camera=cameras[i],scene_option=view)
                        # Ground-fixed ruler. A tick every 20 mm of world X gives scale
                        # for small movements under a stationary camera.
                        scene = renderer.scene
                        x_mid = cameras[i].lookat[0]
                        y0 = cameras[i].lookat[1] - .072
                        for tick in range(int(np.floor((x_mid-.13)/.02)), int(np.ceil((x_mid+.13)/.02))+1):
                            x0 = tick*.02
                            g = scene.geoms[scene.ngeom]
                            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                                               np.zeros(3), np.eye(3).ravel(),
                                               np.array([.29,.38,.42,1], dtype=np.float32))
                            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE,.00032,
                                                 [x0,y0,.0004],[x0,y0+(.007 if tick%5==0 else .0035),.0004])
                            scene.ngeom += 1
                        canvas.paste(Image.fromarray(renderer.render()),(i*WIDTH,HEAD_H))
                        draw.text((i*WIDTH+15,45),TITLES[i]+("  ·  "+candidate_names[task] if task in candidate_names else ""),font=fonts[22],fill="#143647")
                        draw.text((i*WIDTH+15,76),f"灰：{reference_label}    橙：{actual_label}    地面刻度：2 cm",font=fonts[14],fill="#526870")
                        if t>=ts[-1]-1e-8 and view_key=="policy" and not completed.get(task,True):
                            draw.text((i*WIDTH+WIDTH-86,48),"提前终止",font=fonts[16],fill="#9a5437")
                        elif t > ts[-1]+1/fps:
                            draw.text((i*WIDTH+WIDTH-123,48),"回放结束 · 定格",font=fonts[16],fill="#526870")
                        draw_panel_chart(canvas,i,task,group,idx,fonts,view_key)
                        if i>0:draw.line([(i*WIDTH,46),(i*WIDTH,size[1]-4)],fill="#bdc7c9",width=1)
                    if int(round(t*fps)) == len(frame_times)//2:
                        canvas.save(out/(("open_loop" if view_key=="nominal_serial" else file_stem)+"_preview.jpg"),quality=91)
                    writer.stdin.write(canvas.tobytes())
                writer.stdin.close()
                if writer.wait()!=0:
                    raise RuntimeError("ffmpeg failed")
        tmp_file.replace(out/(file_stem+".mp4"))
    return {"fps":fps,"frame_count":len(frame_times),"simulation_duration_s":duration,
            "width":size[0],"height":size[1],"command_timing":timing, "playback_speed":1}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--fps",type=int,default=25)
    parser.add_argument("--plots-only",action="store_true")
    parser.add_argument("--tracker",action="store_true",help="Render the learned policy and its frozen sequential commands on held-out motion programs")
    args=parser.parse_args()
    if args.fps<1 or args.fps>100:
        raise ValueError("FPS must be between 1 and 100")
    out=args.output or (args.run/"tracker" if args.tracker else args.run)/"media"
    out.mkdir(parents=True,exist_ok=True)
    records={}
    hashes={}
    views = ("reference","policy","frozen_serial") if args.tracker else VIEWS
    labels = ("Held-out tracking target", "Policy inference", "Frozen commands (sequential)") if args.tracker else LABELS
    test_candidates={}
    evaluation = {}
    if args.tracker:
        evaluation = json.loads((args.run/"tracker/evaluation/summary.json").read_text())
        split=json.loads((args.run/"tracker/split.json").read_text())
        for row in split["records"]:
            if row["split"]=="test":
                task, candidate = row["name"].split("__")
                if task in test_candidates: raise ValueError(f"Expected one test program for {task}")
                test_candidates[task]=(candidate,args.run/row["source"],row["trace_sha256"])
    for task in TASKS:
        records[task]={}
        for condition in views:
            if args.tracker:
                path = (test_candidates[task][1] if condition == "reference"
                        else args.run/"tracker/evaluation"/task/(condition+".npz"))
            else:
                path=args.run/"selected"/task/(condition+".npz")
            if args.tracker and condition=="frozen_serial" and not path.exists():
                if evaluation["skills"][task]["completed"]:
                    raise FileNotFoundError(path)
                continue
            records[task][condition]=read_record(path)
            hashes[str(path.relative_to(args.run))]=hashlib.sha256(path.read_bytes()).hexdigest()
            if args.tracker and condition=="reference" and hashes[str(path.relative_to(args.run))]!=test_candidates[task][2]:
                raise ValueError("Reference differs from its held-out dataset record")
    write_curves(out,records,views,labels)
    metadata={"trial_sources_sha256":hashes,"rendering":"Recorded rigid-body and joint states using the Sesame URDF meshes; fixed camera per task, identical view angles and distance within each video.", "curves":"All original trial samples, no smoothing. Squat height and step X are relative to each trace's own first sample. Bow pitch is an absolute world-frame Euler Y angle."}
    if args.tracker:
        names = {task: rec[0] for task,rec in test_candidates.items()}
        metadata["held_out_programs"] = names
        if not args.plots_only:
            metadata["videos"]={}
            for key in views[1:]:
                missing = [t for t in TASKS if key not in records[t]]
                if missing:
                    metadata["videos"][key] = {"unavailable_for_tasks":missing, "reason":"early termination before a full policy command table was available"}
                    continue
                metadata["videos"][key] = video(out,records,args.fps,key,names,
                    {t:bool(evaluation["skills"][t]["completed"]) for t in TASKS})
    elif not args.plots_only:
        metadata["video"]=video(out,records,args.fps)
    (out/"media.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
    print(out)


if __name__=="__main__": main()
