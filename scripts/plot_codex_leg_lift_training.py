"""Plot validation return and report task-level tests for a Sesame leg lift run."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = args.run / "tracker"
    config = json.loads((out / "training/protocol.json").read_text())
    args_train = config["args"]
    records = [json.loads(line) for line in (out / "training/curve.jsonl").read_text().splitlines()]
    if not records or any(a["real_steps"] >= b["real_steps"] for a,b in zip(records,records[1:])):
        raise ValueError("Expected validation returns ordered by environment step")
    assert records[-1]["real_steps"] == args_train["steps"]
    steps = [s["real_steps"] for s in records]
    returns = [s["return"] for s in records]
    with (out / "validation_curve.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["environment_steps", "validation_return", "validation_episodes", "training_seed"])
        for r in records:
            writer.writerow([r["real_steps"], r["return"], r["episodes"], args_train["seed"]])
    with plt.rc_context({"font.family":"serif", "font.serif":["STIXGeneral","DejaVu Serif"],
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.7, "pdf.fonttype":42}):
        fig, ax = plt.subplots(figsize=(5.4,3.1), layout="constrained")
        ax.plot([x/1e6 for x in steps],returns,color="#164d92",lw=2.2)
        ax.set(xlabel="Environment steps (millions)",ylabel="Validation tracking return",
               xlim=(0,steps[-1]/1e6),ylim=(0,args_train["eval_steps"]*0.02*5))
        ax.xaxis.set_major_locator(MaxNLocator(6)); ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title("Left foreleg lift",loc="left",fontweight="bold")
        for ext in ["png","pdf"]:
            fig.savefig(out / ("validation_curve."+ext),dpi=240)
        plt.close(fig)

    tests = json.loads((out / "evaluation/summary.json").read_text())
    modes = ("reference","reference_serial","policy","frozen_sync","frozen_serial")
    report = []
    for skill, result in tests["skills"].items():
        for mode in modes:
            score = result.get(mode)
            if score is None:
                report.append({"program":result["candidate"],"mode":mode,"available":False,"passed":False})
                continue
            report.append({"program":result["candidate"],"mode":mode,"available":True,
                           **{k:score[k] for k in ("passed","peak_clearance_mm","hold_median_clearance_mm",
                                                   "continuous_hold_s","tripod_support_fraction","violations")}})
    keys = ["program","mode","available","passed","peak_clearance_mm","hold_median_clearance_mm",
            "continuous_hold_s","tripod_support_fraction","violations"]
    with (out / "heldout_task_results.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader(); writer.writerows(report)
    print(json.dumps({mode:sum(bool(r["passed"]) for r in report if r["mode"]==mode)
                      for mode in modes},indent=2))


if __name__ == "__main__":
    main()
