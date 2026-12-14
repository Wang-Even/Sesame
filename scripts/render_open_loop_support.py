"""Render two recorded integer-degree serial posture trials with a shared real-time clock."""
import argparse
import json
from pathlib import Path
import subprocess

from render_openloop_skills import font, read_record, measured

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from sesame_trajectory_agent.open_loop_physics import make_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    selection=json.loads((folder/'selection.json').read_text())
    paths={t:folder/(t+'_'+selection[t]+'_nominal.npz') for t in ('squat','bow')}
    traces={t:read_record(p) for t,p in paths.items()}
    references={t:read_record(folder/'candidates'/t/selection[t]/'reference.npz') for t in paths}
    width, height, header, footer, fps=540,330,96,85,25
    model=make_model()
    model.vis.global_.offwidth=max(model.vis.global_.offwidth,width)
    model.vis.global_.offheight=max(model.vis.global_.offheight,height)
    model.vis.headlight.ambient[:]=[.5,.5,.5]
    model.vis.headlight.diffuse[:]=[.65,.65,.65]
    for g in range(model.ngeom):
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_rgba[g]=[.43,.50,.55,1.]
        elif model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH and 'visual' not in model.geom(g).name:
            model.geom_rgba[g,3]=0.
    free=model.jnt_qposadr[model.joint('root').id]
    data=mujoco.MjData(model)
    camera=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance=.23;camera.azimuth=103;camera.elevation=-16;camera.lookat[:]=[0,0,.034]
    view=mujoco.MjvOption(); view.geomgroup[:]=1
    size=(width*2,header+height+footer+1)
    duration=max(rec['time_s'][-1] for rec in traces.values())
    t_video=np.arange(int(np.ceil(duration*fps))+1)/fps
    output=folder/'postures_serial_nominal.mp4'
    tmp=folder/'.postures_serial_nominal.partial.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{size[0]}x{size[1]}','-framerate',str(fps),
         '-i','-','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(tmp)]
    fonts={n:font(n,n>=21) for n in (14,16,17,21,25)}
    names=['四足浅蹲','慢鞠躬']
    points={}
    for task in paths:
        seq=traces[task]
        metric=measured(seq,task)
        if task=='squat':metric=-metric
        points[task]=metric
    with mujoco.Renderer(model,height=height,width=width) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for i,t in enumerate(t_video):
            canvas=Image.new('RGB',size,'#f8faf9');draw=ImageDraw.Draw(canvas)
            draw.text((12,3),'Sesame  /  低速开环姿态',font=fonts[25],fill='#133747')
            draw.text((357,8),'标称参数仿真  ·  逐通道写入 20 ms  ·  目标取整 1°',font=fonts[17],fill='#314e5a')
            draw.text((width*2-128,8),f'{min(t,duration):.2f} s   1×',font=fonts[17],fill='#133747')
            for j,task in enumerate(paths):
                rec=traces[task]; ts=rec['time_s']
                k=int(np.minimum(len(ts)-1,np.searchsorted(ts,t+1e-8,side='right')-1))
                off=j*width
                data.qpos[free:free+3]=rec['root_pos_w'][k]
                data.qpos[free+3:free+7]=rec['root_quat_w'][k]
                joints=[model.jnt_qposadr[model.joint(n).id] for n in rec['joint_names']]
                data.qpos[joints]=rec['joint_pos'][k]
                mujoco.mj_forward(model,data)
                renderer.update_scene(data,camera=camera,scene_option=view)
                canvas.paste(Image.fromarray(renderer.render()),(off,header))
                draw.text((off+12,43),f'{names[j]}   0–{ts[-1]:.2f} s',font=fonts[21],fill='#133747')
                status='已结束，停在最后一帧' if t>ts[-1]+1e-8 else f'当前承重足数  {int(rec["foot_contact"][k].sum())} / 4'
                draw.text((off+12,75),status,font=fonts[14],fill='#3b6267')
                label='下蹲深度' if task=='squat' else '机身俯仰';unit='mm' if task=='squat' else '°'
                stream=points[task];v=stream[k];yk=header+height+6
                draw.text((off+12,yk),f'{label}  {v:.1f} {unit}',font=fonts[17],fill='#163f4e')
                ideal=measured(references[task],task)
                if task=='squat':ideal=-ideal
                draw.text((off+width-145,yk),'灰 参考  /  橙 执行',font=fonts[14],fill='#495d67')
                def xy(times,signal):
                    return list(zip(off+12+(width-24)*times/ts[-1],yk+68-37*signal/max(.1,float(ideal.max()),float(stream.max()))))
                draw.line(xy(ts,ideal),fill='#909ba4',width=2)
                if k:draw.line(xy(ts[:k+1],stream[:k+1]),fill='#b85627',width=3)
                if j:draw.line([(off,43),(off,size[1]-2)],fill='#adbab9')
            if i==len(t_video)//2:canvas.save(folder/'postures_preview.jpg',quality=90)
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():raise RuntimeError('ffmpeg failed')
    tmp.replace(output)
    print(output)


if __name__=='__main__':main()
