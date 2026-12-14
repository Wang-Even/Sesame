"""Controlled open-loop one-cycle experiment with two swing schedules."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from author_open_loop_skills import HOME, step, parse_program, run_program
from test_codex_openloop_skills import assess
from sesame_trajectory_agent.open_loop_physics import make_conditions, replay


def trial(args):
    name, q, hold, condition, number, path = args
    trace = replay(q, timing="serial", condition=condition)
    active = (trace["time_s"] >= 1.08) & (trace["time_s"] < 2.64)
    contact = trace["foot_contact"][active]
    report = assess("step", trace)
    if not number:
        np.savez_compressed(path / (name + ".npz"), **trace, scheduled_contact=hold)
    return dict(schedule=name, condition=number, passed=report["passed"],
                reason=report["violations"], forward_mm=report["forward_mm"],
                lateral_mm=report["lateral_mm"], yaw_deg=report["final_yaw_deg"],
                three_or_four_support_fraction=float(np.mean(contact.sum(1) >= 3)))


def chart(out, schedules):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 1, figsize=(7.8, 4.5), sharex=True, layout="constrained")
    for ax, name in zip(axes, schedules):
        with np.load(out / (name + ".npz")) as record:
            t, planned, physical = record["time_s"], record["scheduled_contact"], record["foot_contact"]
        for row in range(4):
            for y, flag, color in [(row+.15, planned[:,row], "#aeb7c0"),(row-.18, physical[:,row], "#175a96")]:
                changes = np.diff(np.r_[False, flag, False].astype(int))
                for start, stop in zip(np.flatnonzero(changes == 1),np.flatnonzero(changes == -1)):
                    ax.broken_barh([(t[start], min(t[-1], stop*.02)-t[start])], (y-.13,.26), facecolors=color)
        ax.set_title("Diagonal pairs" if name=="diagonal_pairs" else "Four-beat sequence",loc="left",fontsize=13)
        ax.set_yticks(range(4),["Right fore","Right hind","Left fore","Left hind"])
        ax.set_xlim(.9, 2.9)
        ax.invert_yaxis()
        ax.spines[["right","top"]].set_visible(False)
    axes[-1].set_xlabel("Simulation time (s)")
    axes[0].legend(handles=[Patch(color="#aeb7c0",label="Planned stance"), Patch(color="#175a96",label="Measured contact")],
                   ncol=2,frameon=False,loc="lower right",bbox_to_anchor=(1,1.01),fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(out / ("foot_contacts."+ext), dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    out = args.run / "gait_comparison"
    out.mkdir(parents=True,exist_ok=True)
    schedules = {"diagonal_pairs":[[2,1],[0,3]], "four_beat":[[2],[1],[0],[3]]}
    seed = 78444
    t = np.arange(201)/50
    home = dict(duration=4.,joint_pos=HOME,base_height=.05)
    math = dict(where=np.where,sin=np.sin,stack=lambda vals,dim:np.stack(vals,axis=dim))
    conditions = [None,*make_conditions(12,seed)]
    protocol = dict(schedules=schedules,source_variant=5,seed=seed,conditions=conditions,
                    active_interval_s=[1.08,2.64],timing="serial, nearest integer degree",
                    held_constant="4s motion, swing knee amplitude, hip excursion, initial stance, total swing window and actuator model")
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2))
    jobs = []
    for name,groups in schedules.items():
        plan, lines, design = step(5,swing_groups=groups)
        source="\n".join(lines)+"\n"
        parse_program(source)
        generated=run_program(source,t,home,math)
        q=np.deg2rad(np.rint(np.rad2deg(generated["joint_pos"])))
        for number,cond in enumerate(conditions):
            jobs.append((name,q,generated["contacts"],cond,number,out))
        (out/(name+"_plan.json")).write_text(json.dumps({"plan":plan,"design":design},indent=2))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(trial,jobs))
    with (out/"scores.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report={}
    for name in schedules:
        r=[row for row in rows if row["schedule"]==name]
        sampled=r[1:]
        report[name]=dict(nominal=r[0],random_count=len(sampled),
                          passed=sum(x["passed"] for x in sampled),
                          mean={key:float(np.mean([row[key] for row in sampled])) for key in (
                              "forward_mm","three_or_four_support_fraction")},
                          mean_abs_yaw_deg=float(np.mean([abs(row["yaw_deg"]) for row in sampled])))
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    chart(out,schedules)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
