"""Screen authored Sesame skills in MuJoCo and test frozen 8-joint commands on held-out conditions."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TASKS = ('squat', 'bow', 'step')
TIMINGS = ('sync', 'serial')
PROTOCOL = {
 'source':'Codex-authored MimicAgent-style phase plans and restricted motion programs',
 'task_criteria': {
  'all':'finite; maximum absolute roll/pitch < 35 deg; non-foot contact on <=5% of recorded frames; final 0.4s planar drift <=4 mm; final abs roll/pitch relative to start <=4 deg',
  'squat':'largest sustained downward height change >=3 mm, median final height within 2 mm of start; maximum planar displacement <=12 mm',
  'bow':'largest sustained nose-down pitch change >=5 deg; maximum planar displacement <=18 mm',
  'step':'final forward displacement >=10 mm, abs lateral <=10 mm, abs final yaw relative to start <=10 deg; each foot unloaded for consecutive >=40 ms in action interval',
 },
 'notes':'Exploratory task definitions, selected before seeing simulation results. No foot tracking error or joint-limit scores. Support fractions are descriptive. Start is median first 0.2s, end median last 0.2s. Sustained = 0.2s moving mean.',
 'selection':'4 paired development conditions per timing (one nominal, three randomized, RNG seed 171). Rank by weaker timing pass count, total pass count, nominal passes, smaller normalized task errors; candidate ID breaks ties. Held-out samples are only evaluated for the frozen selection.',
 'held_out':'12 new randomized parameter draws, seed 92741, paired across timing and tasks. Candidate must pass both nominal timings to be shortlisted for hardware-style playback.',
 'random_draws_independent_of_training_seeds':True
}

def json_dump(path, data):
 path.write_text(json.dumps(data, indent=2, ensure_ascii=False,allow_nan=False)+'\n')

def smooth_peak(x,n=10):
 return float(np.convolve(x, np.ones(n)/n,'valid').max())

def assess(task, trace):
 p = np.asarray(trace['root_pos_w'])
 q = np.asarray(trace['root_quat_w'])
 if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(trace['joint_pos']).all():
  return dict(passed=False, violations='nonfinite', rank_error=1e6)
 w,x,y,z=q.T
 angles=np.rad2deg(np.unwrap(np.stack([np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
          np.arcsin(np.clip(2*(w*y-z*x),-1.,1.)),np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))],axis=1),axis=0))
 angle_delta=angles-np.median(angles[:10],axis=0)
 pos=(p-np.median(p[:10],axis=0))*1000
 dx,dy,dz=np.median(pos[-10:],axis=0)
 endroll,endpitch,endyaw=np.median(angle_delta[-10:],axis=0)
 end_drift=np.ptp(pos[-20:,:2],axis=0)
 drop=smooth_peak(-pos[:,2]); bow=smooth_peak(angle_delta[:,1])
 foot=np.asarray(trace['foot_contact'],dtype=bool)
 off=~foot[10:-10]; lifted=int(np.count_nonzero(np.any(off[:-1]&off[1:],axis=0)))
 drift=float(np.linalg.norm(pos[:,:2],axis=1).max())
 body=float(np.mean(trace['nonfoot_contact']))
 checks={'tilt':abs(angles[:,:2]).max()<35, 'body_contact':body<=.05,
         'end_settled':np.linalg.norm(end_drift)<=4, 'return_attitude':max(abs(endpitch),abs(endroll))<=4}
 if task=='squat':
  checks.update(visible_drop=drop>=3,return_height=abs(dz)<=2,stationary=drift<=12)
  rank=abs(drop-5)/5+drift/12+abs(dz)/2
 elif task=='bow':
  checks.update(visible_bow=bow>=5,stationary=drift<=18)
  rank=abs(bow-8)/8+abs(endpitch)/4+drift/18
 else:
  checks.update(forward=dx>=10,lateral=abs(dy)<=10,heading=abs(endyaw)<=10,four_legs_move=lifted==4)
  rank=max(0.,20-dx)/20+abs(dy)/10+abs(endyaw)/10+(4-lifted)
 return dict(passed=bool(all(checks.values())),violations=','.join(k for k,v in checks.items() if not v),
     forward_mm=float(dx),lateral_mm=float(dy),end_height_error_mm=float(dz),drop_mm=drop,bow_deg=bow,
     final_pitch_deg=float(endpitch),final_yaw_deg=float(endyaw),max_planar_drift_mm=drift,
     all_feet_contact_fraction=float(foot.all(1).mean()),nonfoot_contact_fraction=body,
     lifted_feet=lifted,end_drift_mm=float(np.linalg.norm(end_drift)),rank_error=float(rank))

def execute(job):
 from sesame_trajectory_agent.open_loop_physics import replay
 ref_path, task, timing, condition, label, capture = job
 with np.load(ref_path, allow_pickle=False) as f: targets=f['joint_pos']
 trace=replay(targets,timing=timing,condition=condition,fps=50)
 if capture:
  dst=Path(capture);dst.parent.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(dst,**{k:v for k,v in trace.items() if np.asarray(v).dtype.kind in 'fiubUS'})
 return dict(task=task,candidate=ref_path.parent.name,timing=timing,condition=label,**assess(task,trace))

def csv_write(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(rows)

def main():
 from sesame_trajectory_agent.open_loop_physics import make_conditions
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--workers',type=int,default=6)
 args=ap.parse_args(); base=args.run.resolve()
 refs=sorted((base/'candidates').glob('*/candidate_*/reference.npz'))
 if {p.parent.parent.name for p in refs}!=set(TASKS): raise ValueError('Missing task reference inputs')
 dev=[None,*make_conditions(3,171)];test=make_conditions(12,92741)
 json_dump(base/'replay_protocol.json',dict(PROTOCOL,dev_conditions=dev,test_conditions=test))
 scores=[]; summary={};selections={}
 jobs=[]
 for ref in refs:
  task=ref.parent.parent.name
  for timing in TIMINGS:
   for i,condition in enumerate(dev):
    capture=base/'screen_traces'/task/ref.parent.name/(timing+'.npz') if i==0 else None
    jobs.append((ref,task,timing,condition,'nominal' if i==0 else f'dev{i}',capture))
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  for result in pool.map(execute,jobs):scores.append(result)
  csv_write(base/'screening.csv',scores); jobs=[]
  for task in TASKS:
   candidates=sorted({r['candidate'] for r in scores if r['task']==task})
   def get_scores(name):return [r for r in scores if r['task']==task and r['candidate']==name]
   def rank(name):
    rr=get_scores(name); counts=[sum(r['passed'] for r in rr if r['timing']==s) for s in TIMINGS]
    return -min(counts),-sum(counts),-sum(r['passed'] for r in rr if r['condition']=='nominal'),sum(r['rank_error'] for r in rr),name
   best=min(candidates,key=rank);selections[task]=best
   folder=base/'selected'/task;folder.mkdir(parents=True,exist_ok=True)
   src=base/'candidates'/task/best
   for file in ['reference.npz','motion.py','plan.json','design.json']:
    if (src/file).exists():shutil.copyfile(src/file,folder/file)
   with np.load(src/'reference.npz') as f:
    table=np.column_stack([f['time_s'], f['joint_pos']])
   np.savetxt(folder/'model_joint_targets_rad.csv',table,fmt='%.8f',delimiter=',',header='time_s,R1,R3,R2,R4,L1,L3,L2,L4',comments='')
   for timing in TIMINGS:
    shutil.copyfile(base/'screen_traces'/task/best/(timing+'.npz'),folder/('nominal_'+timing+'.npz'))
    for i,condition in enumerate(test):
     jobs.append((src/'reference.npz',task,timing,condition,f'test{i+1}',None))
  json_dump(base/'selection.json',selections)
  held=list(pool.map(execute,jobs))
 csv_write(base/'held_out.csv',held)
 for task,best in selections.items():
  summary[task]=dict(candidate=best,reference_sha256=hashlib.sha256((base/'selected'/task/'reference.npz').read_bytes()).hexdigest(),
    nominal={r['timing']:r for r in scores if r['task']==task and r['condition']=='nominal' and r['candidate']==best},
    held_out={m:sum(r['passed'] for r in held if r['task']==task and r['timing']==m) for m in TIMINGS})
 json_dump(base/'summary.json',summary)
 print(json.dumps({k:[v['candidate'],v['held_out']] for k,v in summary.items()}),flush=True)

if __name__=='__main__':main()
