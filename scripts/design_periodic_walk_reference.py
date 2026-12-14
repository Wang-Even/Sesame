"""Fit a continuous walking reference on development simulations and verify ten periods."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_trajectory_agent.open_loop_physics import JOINTS, SERIAL_ORDER, make_conditions, replay

FIRMWARE = tuple(SERIAL_ORDER)
STAND = np.deg2rad([135,45,45,135,0,180,0,180])
ORDER = [FIRMWARE.index(j) for j in JOINTS]
REFERENCE_SCALE=0.58
DT=0.02
RAMP=0.40


def source_cadence():
    path=ROOT/'datasets/supermimic_sesame_20261110/episodes/train/train_ppo_seed42_nominal'
    stats=[]
    for f in sorted(path.glob('straight_010*.npz')):
        with np.load(f) as z:
            a=z['executed_action'][50:]; a=a-a.mean(0)
            series=[np.mean(a[:-n]*a[n:]) for n in range(3,25)]
            peaks=[n for n in range(1,len(series)-1) if series[n]>series[n-1] and series[n]>=series[n+1]]
            if not peaks:continue
            displacement=z['state_root_state'][-1,0]-z['state_root_state'][50,0]
            stats.append({'file':str(f.relative_to(ROOT)), 'first_autocorrelation_peak_frames':3+peaks[0],
                          'forward_speed_m_s':float(displacement/((len(a))*DT))})
    return stats


def make_table(period_frames,hip,bias,lift,shift):
    angle=np.arange(64)*2*np.pi/64
    # Feet in right fore, right hind, left fore, left hind order.
    phi=angle[:,None]+np.array([np.pi,0.,0.,np.pi])
    sweep=hip*np.sin(phi)
    knee=lift*np.maximum(0.,np.cos(phi-2*np.pi*shift))
    a,b,c,d=sweep.T
    e,f,g,h=knee.T
    q=np.column_stack([-bias+a,bias+b,bias-c,-bias-d,f,-e,g,-h])
    if np.abs(q).max()>REFERENCE_SCALE+1e-6:
        raise ValueError('Reference outside action envelope')
    return dict(period_s=period_frames*DT,ramp_s=RAMP,control_dt_s=DT,joint_names=list(FIRMWARE),
                normalized_actions=(q/REFERENCE_SCALE).tolist(),design=dict(hip_rad=hip,bias_rad=bias,lift_rad=lift,
                knee_phase_lag_cycles=shift,period_frames=period_frames),
                phase="phase = (t / period_s) % 1; linear interpolation including final-to-first interval",
                ramp="x=clip(t/ramp_s,0,1); multiplier=x*x*(3-2*x)",
                family="Continuous diagonal joint oscillator; right-hind & left-fore share swing phase")


def trace_input(spec):
    n=round(spec['period_s']/DT); t=np.arange(10*n+1)*DT
    table=np.asarray(spec['normalized_actions'])
    pos=(np.arange(len(t))%n)*len(table)/n
    lo=pos.astype(int); mix=(pos-lo)[:,None]
    u=table[lo]*(1-mix)+table[(lo+1)%len(table)]*mix
    ramp=np.minimum(t/RAMP,1); ramp=ramp**2*(3-2*ramp)
    desired=STAND+REFERENCE_SCALE*u*ramp[:,None]
    # Same course target slew limiter, prior to replaying the native PD motor.
    cmd=np.empty_like(desired); prev=STAND.copy()
    for i,line in enumerate(desired):
        prev=prev+np.clip(line-prev,-10.471975512*DT,10.471975512*DT)
        cmd[i]=prev
    return cmd[:,ORDER],n


def score(job):
    key,spec,mode,cond,cond_id,save=job
    commands,n=trace_input(spec)
    tr=replay(commands,timing=mode,condition=cond)
    if save:
        np.savez_compressed(save,**tr)
    pos=tr['root_pos_w']-tr['root_pos_w'][:1]
    quat=tr['root_quat_w']
    eul=Rotation.from_quat(quat[:,[1,2,3,0]]).as_euler('xyz',degrees=True)
    # Use a cycle-end displacement and phase-matched increments to avoid
    # conflating body sway within the gait and net locomotion.
    total=10*spec['period_s']
    yaw=np.rad2deg(np.unwrap(np.deg2rad(eul[:,2]))); yaw-=yaw[0]
    upright=(1-2*(quat[:,1]**2+quat[:,2]**2)); fall=np.any((upright<.5)|(tr['root_pos_w'][:,2]<.023))
    sampled=pos[::n]
    return dict(id=key,mode=mode,condition=cond_id,period_s=spec['period_s'],cycles=10,
                total_s=total,forward_m=pos[-1,0],mean_forward_m_s=pos[-1,0]/total,lateral_m=pos[-1,1],
                yaw_final_deg=yaw[-1],yaw_rms_deg=np.sqrt(np.mean(yaw**2)),fall=bool(fall),
                min_cycle_dx_mm=np.min(np.diff(sampled[:,0]))*1000,
                final5_speed_m_s=(pos[-1,0]-pos[5*n,0])/(5*spec['period_s']))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')


def ranking(rows,names,skip=()):
    # Favor forward-speed tracking and cumulative yaw. Do not use held-out draws.
    scores={}
    for name in names:
        if name in skip:continue
        cases=[r for r in rows if r['id']==name]
        losses=[abs(r['final5_speed_m_s']-0.10)/0.10+
                .30*abs(r['mean_forward_m_s']-.10)/.10+
                .50*r['yaw_rms_deg']/10 + .1*abs(r['lateral_m'])/(.01+r['total_s']*.1)
                + 5*float(r['fall']) + 1.*(r['min_cycle_dx_mm'] < -3) for r in cases]
        scores[name]=float(np.mean(losses))
    return sorted(scores,key=scores.get)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    write_json(out/'design_protocol.json',dict(target_speed_m_s=.10,cycles=10,train_target_mode='sync',
            first_screen='deterministic nominal',second_screen='top 8 with same three development draws',dev_seed=62107,
            held_seed=78023,held_count=12,angle_units='rad',action_scale_rad=.58,torque_limit_nm=.18,
            forward='world +X',fall='base height <.023 m or upright <.5',
            timing='50Hz sync is training deployment in Isaac. Extra serial test uses 20ms per channel, sample once each 160ms.',
            ranking='absolute last-five speed error + 0.30*all-cycle speed error, normalized by .10 m/s, plus .50*yaw_RMS/10 degrees, .1*relative lateral displacement, penalty for falls or strongly backward cycles'))
    cadence=source_cadence();write_json(out/'ppo_cadence.json',cadence)
    choices={}
    for n in [8,10,12,14,16,20,24]:
        for hip,bias in [(.24,.32),(.38,.18),(.49,.08)]:
            for lift in [.37,.57]:
                for shift in [0.,.12,-.12]:
                    tag=f'p{n}_h{round(100*hip)}_k{round(100*lift)}_s{round(100*shift)}'
                    choices[tag]=make_table(n,hip,bias,lift,shift)
    jobs=[(k,v,'sync',None,'nominal',None) for k,v in choices.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        nominal=list(pool.map(score,jobs,chunksize=1));write_csv(out/'screen_nominal.csv',nominal)
        shortlist=ranking(nominal,choices)[:8]; conds=make_conditions(3,62107)
        extra=list(pool.map(score,[(k,choices[k],'sync',c,f'dev{i}',None) for k in shortlist for i,c in enumerate(conds)]))
        dev=[r for r in nominal if r['id'] in shortlist]+extra
        write_csv(out/'screen_development.csv',dev)
        chosen=ranking(dev,shortlist)[0]
        spec=choices[chosen] | {'id':chosen,'training_source':'hand-authored diagonal oscillator; training-set PPO traces inform cadence range only'}
        frozen=out/'periodic_reference.json'
        # Atomic publication for any process waiting to launch training.
        temp=out/'periodic_reference.tmp';write_json(temp,spec);temp.replace(frozen)
        print('FROZEN',chosen,flush=True)
        conds=[None,*make_conditions(12,78023)]
        validation=list(pool.map(score,[(chosen,spec,m,c,'nominal' if i==0 else f'held_{i:02}',out/f'{m}_nominal.npz' if i==0 else None) for m in ['sync','serial'] for i,c in enumerate(conds)]))
    write_csv(out/'ten_cycle_validation.csv',validation)
    write_json(out/'validation_protocol.json',dict(reference_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
                 held_out_conditions=conds[1:],selected_id=chosen,dev_finalists=shortlist))
    print(validation[0],validation[len(conds)], flush=True)


if __name__=='__main__':main()
