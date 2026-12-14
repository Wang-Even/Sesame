"""Render the two recorded gait schedules on the same camera and physical clock."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from render_openloop_skills import font, read_record
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from sesame_trajectory_agent.open_loop_physics import make_model


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    folder=ap.parse_args().folder
    titles={'diagonal_pairs':'对角成对迈步','four_beat':'四拍逐腿迈步'}
    paths={s:folder/(s+'.npz') for s in titles}
    records={s:read_record(p) for s,p in paths.items()}
    results=json.loads((folder/'summary.json').read_text())
    for name,r in records.items():
        assert np.allclose(r['time_s'],np.arange(201)/50)
        d=np.median(r['root_pos_w'][-10:,0])-np.median(r['root_pos_w'][:10,0])
        assert abs(1000*d - results[name]['nominal']['forward_mm']) < .05
    w,h,header,footer=512,294,85,95
    size=2*w,header+h+footer
    body=make_model()
    body.vis.global_.offwidth=max(body.vis.global_.offwidth,w)
    body.vis.global_.offheight=max(body.vis.global_.offheight,h)
    body.vis.headlight.ambient[:]=[.5,.5,.5]
    body.vis.headlight.diffuse[:]=[.65,.65,.65]
    for g in range(body.ngeom):
        if body.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
            body.geom_rgba[g]=[.43,.50,.55,1.]
        elif body.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH and 'visual' not in body.geom(g).name:
            body.geom_rgba[g,3]=0
    cam=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance=.276
    cam.azimuth=112
    cam.elevation=-25
    cam.lookat[:]=[.009,0,.035]
    opt=mujoco.MjvOption()
    opt.geomgroup[:]=1
    data=mujoco.MjData(body)
    base=body.joint('root').qposadr[0]
    addresses={task:[body.joint(j).qposadr[0] for j in rec['joint_names']] for task,rec in records.items()}
    labels={'l3_foot':'左前','r3_foot':'右前','l4_foot':'左后','r4_foot':'右后'}
    src_indices={task:[list(rec['foot_names']).index(j) for j in labels] for task,rec in records.items()}
    fonts={n:font(n,bold=n>=20) for n in (14,16,18,20,24)}
    tmp=folder/'.gaits.partial.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{size[0]}x{size[1]}',
         '-framerate','25','-i','-','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(tmp)]
    with mujoco.Renderer(body,height=h,width=w) as renderer,subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for frame,k in enumerate(range(0,201,2)):
            t=k/50
            canvas=Image.new('RGB',size,'#f8faf9')
            draw=ImageDraw.Draw(canvas)
            draw.text((14,5),'Sesame  /  单周期步态',font=fonts[24],fill='#15394a')
            draw.text((303,12),'固定角度表  ·  逐通道写入  ·  标称仿真',font=fonts[16],fill='#3d5962')
            draw.text((2*w-142,11),f'{t:.2f} s   /   1×',font=fonts[18],fill='#15394a')
            for i,(task,rec) in enumerate(records.items()):
                off=i*w
                draw.text((off+14,48),titles[task],font=fonts[20],fill='#15394a')
                data.qpos[base:base+3]=rec['root_pos_w'][k]
                data.qpos[base+3:base+7]=rec['root_quat_w'][k]
                data.qpos[addresses[task]]=rec['joint_pos'][k]
                mujoco.mj_forward(body,data)
                renderer.update_scene(data,camera=cam,scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()),(off,header))
                y=header+h
                dx=1000*(rec['root_pos_w'][k,0]-rec['root_pos_w'][0,0])
                draw.text((off+14,y+6),f'前向位移   {dx:+.1f} mm',font=fonts[20],fill='#15394a')
                draw.text((off+241,y+11),'实心 承重    空心 未承重',font=fonts[14],fill='#3e5b66')
                for j,local_name in enumerate(labels.values()):
                    loaded=bool(rec['foot_contact'][k,src_indices[task][j]])
                    x=off+17+j*119
                    draw.ellipse([x,y+54,x+16,y+70],fill='#14687a' if loaded else '#f8faf9',outline='#14687a',width=2)
                    draw.text((x+24,y+44),local_name,font=fonts[18],fill='#15394a')
                if i:draw.line([(off,43),(off,size[1]-5)],fill='#c3cfd2',width=1)
            if frame==52:canvas.save(folder/'gaits_preview.jpg',quality=90)
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():raise RuntimeError('ffmpeg failed')
    tmp.replace(folder/'gaits.mp4')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (folder/'gaits_video.json').write_text(json.dumps(dict(
        source_sha256={p.name:sha(p) for p in paths.values()},
        video_sha256=sha(folder/'gaits.mp4'),fps=25,nframes=101,
        render='Each even source sample at 50 Hz, including the terminal sample. Same camera for both panels. Body states from recorded physics, actual loaded feet from foot_contact.',
        contact_threshold_N=.01, physical_duration_s=4
    ),indent=2)+'\n')


if __name__=='__main__':
    main()
