"""Pair the selected lift with the same left-front swing and stationary support hips."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from screen_codex_leg_lifts import TEST_SEED, write_csv
from sesame_trajectory_agent.leg_lift_metrics import assess_lift
from sesame_trajectory_agent.open_loop_physics import make_conditions, replay


def run(job):
    q, condition, condition_name, name = job
    return dict(variant=name,condition=condition_name,**assess_lift(replay(q,timing='serial',condition=condition)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    b=p.parse_args().root
    s=json.loads((b/'selected/selection.json').read_text())
    with np.load(b/s['source']) as f:
        q=np.deg2rad(np.rint(np.rad2deg(f['joint_pos'])))
        names=list(f['joint_names'])
    steady=q.copy()
    for joint in ['R1','R2','L2']:
        i=names.index(joint)
        steady[:,i]=steady[0,i]
    data=[None,*make_conditions(16,TEST_SEED)]
    jobs=[(goals,cond,'nominal' if i==0 else f'test{i}',name)
          for name,goals in [('moving_support_hips',q),('fixed_support_hips',steady)]
          for i,cond in enumerate(data)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows=list(ex.map(run,jobs))
    write_csv(b/'support_hip_ablation.csv',rows)
    for name in ('moving_support_hips','fixed_support_hips'):
        held=[r for r in rows if r['variant']==name and r['condition']!='nominal']
        print(name,sum(r['passed'] for r in held),len(held),np.mean([r['tripod_support_fraction'] for r in held]),np.mean([r['hold_median_clearance_mm'] for r in held]))


if __name__=='__main__':
    main()
