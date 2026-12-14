"""Retiming and integer-degree open-loop posture trials on the 8-channel serial schedule."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sesame_trajectory_agent.open_loop_physics import JOINTS, SERIAL_ORDER, make_conditions, replay
from test_codex_openloop_skills import assess

DEV_SEED, TEST_SEED = 512260, 130673
TASKS = ('squat', 'bow')
VARIANTS = [('baseline', 1., False),('4s_phase',1.,True),('moderate',1.7,False),
            ('moderate_phase',1.7,True),('slow',2.6,False),('slow_phase',2.6,True),
            ('slowest',3.3,False),('slowest_phase',3.3,True)]
CHANNELS = [JOINTS.index(k) for k in SERIAL_ORDER]


def dump(path, d):
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze(base, out, task, variant):
    name, scale, align = variant
    src = base/'selected'/task
    with np.load(src/'reference.npz') as orig:
        phase0 = np.array([0.,.12,.12+json.loads((src/'design.json').read_text())['parameters']['transition_phase'],
                           .54,.54+json.loads((src/'design.json').read_text())['parameters']['transition_phase'],1.])*4
        changes = np.diff(phase0)*[1, scale, 1, scale, 1]
        real_times = np.r_[0,np.cumsum(changes)]
        ts = np.arange(int(np.ceil(real_times[-1]*50-1e-9))+1)/50
        orig_t = np.interp(ts,real_times,phase0)
        qref = orig['joint_pos']
        joint=np.stack([np.interp(orig_t,orig['time_s'],col) for col in qref.T],axis=1)
        rounded = np.empty_like(joint,dtype=int)
        for channel,i in enumerate(CHANNELS):
            # The hardware reads one row at block start and transmits the eight
            # values serially. Precompute each column for its known latch time.
            tcol = np.interp(ts + (channel/50 if align else 0.),real_times,phase0)
            degrees = np.rad2deg(np.interp(tcol,orig['time_s'],qref[:,i]))
            rounded[:,i] = np.rint(degrees)
        qtable=np.deg2rad(rounded)
        dst=out/'candidates'/task/name
        dst.mkdir(parents=True)
        root={k:np.stack([np.interp(orig_t,orig['time_s'],v) for v in orig[k].T],axis=1)
              for k in ('root_pos_w','root_rpy')}
    np.savez_compressed(dst/'reference.npz',joint_pos=qtable,ideal_joint_pos=joint,time_s=ts,
                        joint_names=np.array(JOINTS),contacts=np.ones((len(ts),4),bool),
                        fps=50,phase_times_s=real_times,**root)
    np.savetxt(dst/'serial_frame_degrees.csv',np.column_stack([ts[::8],rounded[::8][:,CHANNELS]]),
               fmt=['%.3f']+['%d']*8,delimiter=',',header='block_start_s,'+','.join(SERIAL_ORDER),comments='')
    dump(dst/'design.json',dict(task=task,candidate=name,source_sha256=hashlib.sha256((src/'reference.npz').read_bytes()).hexdigest(),
        ramp_scale=scale,scheduled_phase_compensation=align,quantization_degrees=1,
        quantization='nearest integer, ties to even; positive model angles in this table',duration_s=ts[-1],
        last_block='For the final partial block, hold the last target after its scheduled start.',
        csv_channels='Upstream ServoNames order; model angles in degrees, before per-unit physical calibration',
        column_offset_ms=[20*i if align else 0 for i in range(8)]))
    return dst/'reference.npz'


def run(job):
    path, task, variant, condition, label, record=job
    with np.load(path) as f:
        result=replay(f['joint_pos'],timing='serial',condition=condition)
        phases=f['phase_times_s']; t=result['time_s']
        active=((t>=phases[1]) & (t<phases[2])) | ((t>=phases[3]) & (t<phases[4]))
    score=assess(task,result)
    score['four_feet_during_transitions']=float(result['foot_contact'][active].all(axis=1).mean())
    if record:
        np.savez_compressed(record,**result)
    return dict(task=task,variant=variant,condition=label,**score)


def summary(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in [
        'all_feet_contact_fraction','four_feet_during_transitions','drop_mm','bow_deg','max_planar_drift_mm']} | {
        'passes':sum(r['passed'] for r in rows),'total':len(rows),
        'worst_four_foot_fraction':min(r['all_feet_contact_fraction'] for r in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    base=args.run.resolve();out=base/'support_followup'
    out.mkdir()
    dump(out/'protocol.json',dict(development_seed=DEV_SEED,held_out_seed=TEST_SEED,development_randomized=5,
        held_out_randomized=16,variants=VARIANTS,criteria='Same physical task criteria as first trial. Primary support on recorded 50 Hz motion frames. An independent 16-draw paired holdout is run only after selection.',
        schedule='20 ms per firmware channel, single block latched every 160 ms; all targets discretized to integer degrees.',
        ranking='Max number task passes first; then average four-foot fraction in lowering/raising phases; then worst and mean whole-trial support; shortest version as tie-breaker.',
        paired_baseline='Original winning angle curves at 4s, now replayed at the same one-degree resolution used for follow-up candidates.',
        hold_duration='Only lowering and raising intervals are lengthened; original resting and pose-hold durations retained.'))
    files={(task,v[0]):freeze(base,out,task,v) for task in TASKS for v in VARIANTS}
    dev=[None,*make_conditions(5,DEV_SEED)]
    jobs=[(path,task,name,c,'nominal' if i==0 else f'dev{i}',None) for (task,name),path in files.items() for i,c in enumerate(dev)]
    with ProcessPoolExecutor(args.workers) as pool:
        screen=list(pool.map(run,jobs))
        write_csv(out/'development.csv',screen)
        selected={}
        for task in TASKS:
            def ranking(name):
                s=summary([r for r in screen if r['task']==task and r['variant']==name])
                return (-s['passes'],-s['four_feet_during_transitions'],-s['worst_four_foot_fraction'],
                        -s['all_feet_contact_fraction'],next(v[1] for v in VARIANTS if v[0]==name))
            selected[task]=min([v[0] for v in VARIANTS],key=ranking)
        dump(out/'selection.json',selected)
        holdout=[None,*make_conditions(16,TEST_SEED)]
        dump(out/'held_out_conditions.json',holdout)
        jobs=[]
        for task in TASKS:
            for name in dict.fromkeys(['baseline',selected[task]]):
                for i,c in enumerate(holdout):
                    jobs.append((files[task,name],task,name,c,'nominal' if i==0 else f'test{i}',
                                 out/f'{task}_{name}_nominal.npz' if i==0 else None))
        held=list(pool.map(run,jobs))
    report={}
    for task in TASKS:
        report[task]={'selected':selected[task]}
        for name in dict.fromkeys(['baseline',selected[task]]):
            rr=[r for r in held if r['task']==task and r['variant']==name]
            report[task][name]={'nominal':summary(rr[:1]),'held_out':summary(rr[1:]),
                                'reference':str(files[task,name].relative_to(out)),
                                'playback_table':str((files[task,name].parent/'serial_frame_degrees.csv').relative_to(out))}
    write_csv(out/'held_out.csv',held)
    dump(out/'summary.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
