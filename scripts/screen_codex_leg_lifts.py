"""Assess generated poses and export one quantized, channel-staggered motion."""
import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sesame_trajectory_agent.leg_lift_metrics import assess_lift
from sesame_trajectory_agent.open_loop_physics import JOINTS, SERIAL_ORDER, make_conditions, replay, scheduled_targets

DEV_SEED = 26317
TEST_SEED = 963316
GOAL_MM = 12.0


def write_csv(path, rows):
    tmp = path.with_suffix('.building')
    with tmp.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def job(info):
    source,timing,cond,condition,label,cap=info
    with np.load(source) as f:
        q = f['joint_pos']
    if label=='integer_degrees':
        q = np.deg2rad(np.rint(np.rad2deg(q)))
    if label=='standstill':
        q = np.tile(q[:1], (len(q),1))
    trace = replay(q, timing=timing, condition=cond)
    if cap:
        cap.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(cap, **trace)
    return dict(task='leg_lift',candidate=source.parent.name,timing=timing,condition=condition,
                angle_mode=label, **assess_lift(trace))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args=parser.parse_args()
    run=args.run.resolve()
    sources=sorted((run/'candidates/leg_lift').glob('candidate_*/reference.npz'))
    assert sources
    selected=run/'selected'
    selected.mkdir(exist_ok=False)
    (run/'selection_protocol.json').write_text(json.dumps(dict(
        development_seed=DEV_SEED, held_out_seed=TEST_SEED, empirical_angles='nearest whole model degrees for deployed table',
        training='allow each program only if both synchronous and serial nominal continuous-angle trials pass',
        select='among eligible programs maximize number of 3 perturbed and one nominal whole-degree serial trials passed, then closest mean held clearance to illustrative 12 mm target, ties by candidate ID',
        verification='16 fresh randomized physical configurations after selection frozen, entire controller sequence fixed'
    ),indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(p,t,None,'nominal','continuous',run/'screen_traces/leg_lift'/p.parent.name/f'{t}.npz')
              for p in sources for t in ['sync','serial']]
        rows=list(pool.map(job,jobs))
        write_csv(run/'screening.csv',rows)
        allowed = [p for p in sources if all(r['passed'] for r in rows if r['candidate']==p.parent.name)]
        print(f'SCREENING READY: {len(allowed)}/{len(sources)} eligible',flush=True)
        if not allowed:
            raise RuntimeError('No candidates passed the paired nominal playback')
        dev=[None,*make_conditions(3,DEV_SEED)]
        jobs=[(p,'serial',c,'nominal' if i==0 else f'dev{i}','integer_degrees',None)
              for p in allowed for i,c in enumerate(dev)]
        trials=list(pool.map(job,jobs))
        write_csv(run/'development.csv',trials)
        def rank(p):
            tests=[r for r in trials if r['candidate']==p.parent.name]
            return (-sum(int(r['passed']) for r in tests),
                    abs(np.mean([r['hold_median_clearance_mm'] for r in tests])-GOAL_MM), p.parent.name)
        chosen=min(allowed,key=rank)
        with np.load(chosen) as data:
            t=data['time_s']; qdeg=np.rint(np.rad2deg(data['joint_pos'])).astype(int)
        angles=selected/'servo_table.csv'
        order=[JOINTS.index(s) for s in SERIAL_ORDER]
        np.savetxt(angles,np.column_stack([t[::8],qdeg[::8][:,order]]),
                   fmt=['%.3f']+['%d']*8,delimiter=',',header='block_start_s,'+','.join(SERIAL_ORDER),comments='')
        with angles.open() as fd:
            saved=np.array([[int(r[j]) for j in JOINTS] for r in csv.DictReader(fd)])
        np.testing.assert_array_equal(scheduled_targets(qdeg,'serial'),scheduled_targets(np.repeat(saved,8,axis=0)[:len(t)],'serial'))
        (selected/'selection.json').write_text(json.dumps(dict(candidate=chosen.parent.name,
            source=str(chosen.relative_to(run)), sha256_csv=hashlib.sha256(angles.read_bytes()).hexdigest(),
            unit='model degrees', block_duration_s=.16, offsets_ms=list(range(0,160,20)),
            serial_order=SERIAL_ORDER),indent=2)+'\n')
        jobs=[(chosen,'serial',None,'nominal','integer_degrees', selected/'nominal_serial_rounded.npz'),
              (chosen,'serial',None,'nominal','standstill', None)]
        for i,cond in enumerate(make_conditions(16,TEST_SEED)):
            jobs.append((chosen,'serial',cond,f'test{i+1}','integer_degrees',None))
        results=list(pool.map(job,jobs))
        write_csv(run/'held_out.csv',results)
    final = results[2:]
    fields=['hold_median_clearance_mm','continuous_hold_s','continuous_tripod_hold_s','tripod_support_fraction',
            'peak_clearance_mm','final_lf_contact_fraction','end_xy_displacement_mm','max_tilt_deg']
    summary=dict(eligible_count=len(allowed),total_count=len(sources), selected=chosen.parent.name,
                 nominal=results[0], standstill=results[1], passed=sum(r['passed'] for r in final), total=len(final),
                 held_out_statistics={k:dict(min=min(r[k] for r in final),mean=float(np.mean([r[k] for r in final])),max=max(r[k] for r in final)) for k in fields})
    (selected/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(chosen.parent.name, summary['passed'],len(final),results[0],flush=True)


if __name__=='__main__':
    main()
