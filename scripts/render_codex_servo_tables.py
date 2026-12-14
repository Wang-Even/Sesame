"""Verify and replay the three published integer model-angle command tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from render_openloop_skills import TASKS, read_record, video, write_curves
from sesame_trajectory_agent.open_loop_physics import JOINTS, SERIAL_ORDER, replay
from test_codex_openloop_skills import assess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args=parser.parse_args()
    run=args.run.resolve()
    out=run/"servo_tables"
    manifest=json.loads((out/"manifest.json").read_text())
    assert list(SERIAL_ORDER)==manifest["column_order"]
    variants=json.loads((run/"support_followup/selection.json").read_text())
    records={}
    metadata={}
    for task in TASKS:
        info=manifest["tables"][task]
        path=out/(task+".csv")
        checksum=hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != info["csv_sha256"]:
            raise ValueError(f"{task}: integer command table changed")
        with path.open() as f:
            rows=list(csv.DictReader(f))
        original=read_record(run/info["reference"])
        columns=np.array([[int(row[j]) for j in JOINTS] for row in rows])
        block_time=np.array([float(row["block_start_s"]) for row in rows])
        t=original["time_s"]
        np.testing.assert_allclose(block_time,t[::8],atol=1e-7)
        table=np.repeat(columns,8,axis=0)[:len(t)]
        trace=replay(np.deg2rad(table), timing="serial", condition=None)
        np.testing.assert_array_equal(t,trace["time_s"])
        score=assess(task,trace)
        if task in variants:
            archived=run/"support_followup"/(task+"_"+variants[task]+"_nominal.npz")
            with np.load(archived) as z:
                for field in ("time_s","joint_pos","executed_joint_target","root_pos_w","root_quat_w","foot_contact"):
                    np.testing.assert_allclose(trace[field],z[field],atol=1e-9,rtol=0)
            previous=str(archived.relative_to(run))
        else:
            previous="additional_controls.csv"
            with (run/previous).open() as f:
                archived=next(r for r in csv.DictReader(f) if (r["task"],r["mode"],r["condition"])==("step","rounded_degrees","nominal"))
            for k,value in score.items():
                if k in ("violations","passed"):
                    assert str(value)==archived[k]
                else:
                    np.testing.assert_allclose(float(value),float(archived[k]),atol=1e-8,rtol=0)
        records[task]={"reference":original,"table":trace}
        metadata[task]={"csv_sha256":checksum,"duration_s":info["duration_s"],"nominal_metrics":score,
                        "verified_against":previous,"frames":len(t)}
    write_curves(out,records,("reference","table"),("Motion reference","Integer table replay"))
    names={task:f'{manifest["tables"][task]["duration_s"]:.2f} s' for task in TASKS}
    result=video(out,records,25,view_key="table",candidate_names=names)
    (out/"replay.json").write_text(json.dumps({"tasks":metadata,"video":result,"shorter_clips":"Last recorded frame held after the displayed duration, until the longest trial ends."},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
