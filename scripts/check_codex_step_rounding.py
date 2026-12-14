"""Check the selected step under firmware angle quantization and a standstill control."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_trajectory_agent.open_loop_physics import make_conditions, replay
from test_codex_openloop_skills import TASKS, assess, csv_write


def trial(job):
    task, mode, targets, cond, label = job
    if mode=='constant_stand':
        targets=np.repeat(targets[:1], len(targets), axis=0)
    else:
        targets=np.deg2rad(np.rint(np.rad2deg(targets)))
    result=replay(targets,timing='serial',condition=cond)
    return dict(task=task,mode=mode,condition=label,**assess(task,result))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);args=ap.parse_args()
    conditions=[None,*make_conditions(12,614322)]
    jobs=[]
    for task in TASKS:
        with np.load(args.run/'selected'/task/'reference.npz') as data: targets=data['joint_pos']
        jobs.append((task,'constant_stand',targets,None,'nominal'))
        if task=='step':
            for i,c in enumerate(conditions):
                jobs.append((task,'rounded_degrees',targets,c,'nominal' if i==0 else f'new_random_{i}'))
    with ProcessPoolExecutor(max_workers=4) as ex: rows=list(ex.map(trial,jobs))
    csv_write(args.run/'additional_controls.csv',rows)
    print([(r['task'],r['mode'],r['condition'],r['passed']) for r in rows])


if __name__=='__main__': main()
