"""Plot and animate paired ten-period traces under the two servo schedules."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from render_openloop_skills import font, read_record
from sesame_trajectory_agent.open_loop_physics import make_model

MODES = {"sync":"同步发令", "serial":"逐舵机发令"}
LABELS = {"sync":"All joints at 50 Hz", "serial":"One servo every 20 ms"}
COLOR = {"sync":"#195293","serial":"#ba5824"}


def plot_traces(out, period, records):
    with plt.rc_context({"font.family":"serif","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False}):
        fig, axes = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
        for mode,tr in records.items():
            sec=tr["time_s"]
            xyz=tr["root_pos_w"]-tr["root_pos_w"][:1]
            w,x,y,z=tr["root_quat_w"].T
            yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))))
            axes[0].plot(sec/period,100*xyz[:,0],c=COLOR[mode],lw=2.2,label=LABELS[mode])
            axes[1].plot(sec/period,yaw-yaw[0],c=COLOR[mode],lw=2.2)
        for ax,title,unit in zip(axes,['(a) Forward motion','(b) Heading'],['Forward displacement (cm)','Yaw relative to start (deg)']):
            ax.set(xlabel="Gait cycles",ylabel=unit,title=title,xlim=(0,10),xticks=[0,2,4,6,8,10])
        axes[0].legend(frameon=False)
        for ext in ("pdf","png"):
            fig.savefig(out/("ten_cycle_trajectories."+ext),dpi=220)
        plt.close(fig)


def add_ruler(scene):
    for i in range(-4,18):
        x=i*.02
        g=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),
                             np.array([.25,.34,.38,1.],dtype=np.float32))
        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0006,[x,-.072,.001],[x,-.072+(.014 if i%5==0 else .008),.001])
        scene.ngeom+=1


def video(folder, period, records):
    w,h,header,footer=512,260,85,64
    width,height=2*w,header+h+footer+1
    model=make_model()
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,w)
    model.vis.global_.offheight=max(model.vis.global_.offheight,h)
    model.vis.headlight.ambient[:]=[.48,.48,.48]
    for g in range(model.ngeom):
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_rgba[g]=[.49,.55,.58,1.]
        elif model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH and 'visual' not in model.geom(g).name:
            model.geom_rgba[g,3]=0
    cam=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance=.40
    cam.azimuth=91
    cam.elevation=-25
    cam.lookat[:]=[.082,0,.026]
    opt=mujoco.MjvOption()
    opt.geomgroup[:]=1
    data=mujoco.MjData(model)
    base=model.joint('root').qposadr[0]
    fname=folder/'ten_cycle_reference.mp4'
    tmp=folder/'.ten_cycle_partial.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}',
         '-framerate','25','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(tmp)]
    ticks=records["sync"]["time_s"]
    fs={n:font(n,bold=n>=20) for n in (15,18,20,24)}
    with mujoco.Renderer(model,height=h,width=w) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as wr:
        for k in range(0,len(ticks),2):
            canvas=Image.new('RGB',(width,height),'#faf9f6')
            draw=ImageDraw.Draw(canvas)
            draw.text((14,5),'Sesame  /  连续对角步态',font=fs[24],fill='#173b4e')
            draw.text((348,12),'固定参考  ·  MuJoCo 标称参数',font=fs[15],fill='#446673')
            draw.text((width-140,12),f'{ticks[k]:.2f} s   /   1×',font=fs[18],fill='#173b4e')
            for i,(mode,tr) in enumerate(records.items()):
                off=i*w
                draw.text((off+12,46),MODES[mode],font=fs[20],fill=COLOR[mode])
                draw.text((off+175,51),'地面固定刻度 2 cm',font=fs[15],fill='#446673')
                data.qpos[base:base+3]=tr['root_pos_w'][k]
                data.qpos[base+3:base+7]=tr['root_quat_w'][k]
                data.qpos[[model.joint(str(j)).qposadr[0] for j in tr['joint_names']]]=tr['joint_pos'][k]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=cam,scene_option=opt)
                add_ruler(renderer.scene)
                canvas.paste(Image.fromarray(renderer.render()),(off,header))
                dx=(tr['root_pos_w'][k,0]-tr['root_pos_w'][0,0])*100
                draw.text((off+16,header+h+12),f'前向位移 {dx:+.1f} cm   ·   周期 {ticks[k]/period:.1f} / 10',font=fs[18],fill='#173b4e')
                if i:draw.line((off,45,off,height-10),fill='#b8c8c9',width=1)
            wr.stdin.write(canvas.tobytes())
            if k==len(ticks)-1:canvas.save(folder/'ten_cycle_preview.jpg')
        wr.stdin.close()
        if wr.wait():raise RuntimeError('ffmpeg failed')
    tmp.replace(fname)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("folder",type=Path)
    folder=ap.parse_args().folder
    spec=json.loads((folder/'periodic_reference.json').read_text())
    sources={mode:folder/(mode+'_nominal.npz') for mode in MODES}
    records={mode:read_record(path) for mode,path in sources.items()}
    plot_traces(folder,spec['period_s'],records)
    video(folder,spec['period_s'],records)
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.values()}
    (folder/'media_sources.json').write_text(json.dumps(source_hashes,indent=2)+'\n')


if __name__=="__main__":main()
