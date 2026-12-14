"""Summarize measured foot contacts in a common held-out randomized rollout."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba

METHODS = {
    "A": "PPO",
    "B": "PPO + phase",
    "C": "Fixed reference",
    "D": "Reference + residual PPO",
}
# Adjacent rows are anatomical diagonals.
FEET = {"RF": "r3_foot", "LH": "l4_foot", "LF": "l3_foot", "RH": "r4_foot"}
COLORS = ["#175e91", "#175e91", "#b75525", "#b75525"]


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(study, arm, seed, period):
    source = arm if seed is None else f"{arm}_seed{seed}"
    with np.load(study / "evaluation/traces" / f"{source}_randomized.npz") as data:
        time = data["time_s"]
        indices = [list(data["foot_names"]).index(foot) for foot in FEET.values()]
        contacts = data["foot_contact"][:, indices]
        valid = data["contact_valid"]
        assert int(data["evaluation_seed"]) == 35042 and int(data["env_id"]) == 0
    dt = float(np.median(np.diff(time)))
    ticks = round(period / dt)
    if not (np.allclose(time, np.arange(len(time)) * .02, atol=1e-6)
            and ticks == 14 and np.isclose(ticks * dt, period, atol=1e-6)):
        raise ValueError("Rollout and reference clocks must agree")
    # Omit two startup cycles and keep every available full cycle after that.
    start = 2 * ticks
    stop = ((len(time) - 1) // ticks) * ticks
    if stop <= start or not valid[start:stop].all():
        raise ValueError("Incomplete contact data in analysis window")
    selected = contacts[start:stop]
    n = len(selected)
    phase = selected.reshape(-1, ticks, 4).mean(0)
    counts = selected.sum(1)
    diagonal = (counts == 2) & ((selected[:, 0] & selected[:, 1])
                                | (selected[:, 2] & selected[:, 3]))
    associations = np.corrcoef(selected.T)
    phase_fraction = phase.var(0) / selected.var(0)
    summary = dict(
        method=arm, frames=n, cycles=n // ticks,
        diagonal_two_support_fraction=diagonal.mean(),
        two_support_fraction=(counts == 2).mean(),
        diagonal_given_two_support=diagonal.sum() / (counts == 2).sum(),
        RF_LH_correlation=associations[0, 1],
        LF_RH_correlation=associations[2, 3],
        mean_reference_phase_variance_fraction=phase_fraction.mean())
    return summary, phase, contacts[start:start + round(2 / dt)].T, time[start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--all-training-seeds", action="store_true",
                        help="Write a separate table for the full set of three training seeds")
    args = parser.parse_args()
    reference = json.loads((args.study / "reference/periodic_reference.json").read_text())
    period = reference["period_s"]
    out = args.study / "gait"
    out.mkdir(exist_ok=True)
    if args.all_training_seeds:
        full_stats = []
        for arm in METHODS:
            for seed in ([None] if arm == "C" else [42, 43, 44]):
                summary, *_ = summarize(args.study, arm, seed, period)
                full_stats.append(dict(training_seed=seed, evaluation_seed=35042, env_id=0, **summary))
        save_csv(out / "contact_summary_by_training_seed.csv", full_stats)
        lines = [
            "# 按训练种子比较足端接触时序",
            "",
            "各列使用相同的测试种子 35042、随机参数和环境 0。每个样例统计 0.56 秒至 9.80 秒之前的 33 个完整参考周期。固定参考没有训练种子。每个百分数来自一条轨迹。",
            "",
            "| 方法 | 训练种子 | 双足对角支撑的时间占比 | 参考相位解释的接触方差 |",
            "|---|---:|---:|---:|",
        ]
        labels = {"A": "普通 PPO", "B": "PPO 加相位", "C": "固定参考", "D": "参考加残差 PPO"}
        for row in full_stats:
            label = labels[row["method"]]
            seed = row["training_seed"] or "—"
            support = row["diagonal_two_support_fraction"]
            phase_var = row["mean_reference_phase_variance_fraction"]
            lines.append(f"| {label} | {seed} | {support:.1%} | {phase_var:.1%} |")
        lines.extend(["", "[各项统计量](contact_summary_by_training_seed.csv) · [接触时序与指标说明](README.md)"])
        (out / "by_training_seed.md").write_text("\n".join(lines) + "\n")
        return
    stats, phase_rows = [], []
    fig, axes = plt.subplots(4, 2, figsize=(11, 6.3), width_ratios=[3.1, 1.45],
                             sharex="col", layout="constrained")
    palette = ListedColormap(["#edf0f2", *dict.fromkeys(COLORS)])
    for (arm, name), (timing_ax, phase_ax) in zip(METHODS.items(), axes):
        summary, phase, show, start_time = summarize(args.study, arm, None if arm == "C" else 42, period)
        stats.append(summary)
        for j, probabilities in enumerate(phase):
            phase_rows.append(dict(method=arm, phase=j / len(phase), **dict(zip(FEET, probabilities))))
        codes = show.astype(int) * np.array([1, 1, 2, 2])[:, None]
        timing_ax.imshow(codes, aspect="auto", interpolation="nearest", cmap=palette, vmin=0,
                         vmax=2, extent=(start_time, start_time + 2, 3.5, -.5))
        # Apply the same color to a given anatomical diagonal in both panels.
        rgb = np.array([to_rgba(color)[:3] for color in COLORS])
        shade = phase.T[:, :, None] * rgb[:, None] + (1 - phase.T[:, :, None]) * np.array([.96, .97, .97])
        phase_ax.imshow(shade, aspect="auto", interpolation="nearest", extent=(0, 1, 3.5, -.5))
        for ax in (timing_ax, phase_ax):
            ax.set_yticks(np.arange(4), list(FEET), fontsize=8)
            for y in (.5, 2.5):
                ax.axhline(y, color="white", lw=.3)
            ax.axhline(1.5, color="white", lw=1.5)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=2, color="#808080")
        timing_ax.set_title(f"{arm}   {name}", loc="left", fontsize=10, fontweight="semibold")
    axes[0, 1].set_title("Contact frequency across 33 cycles", fontsize=10)
    axes[-1, 0].set_xlabel("Simulation time (s)   •   colored = contact")
    axes[-1, 1].set_xlabel("Reference phase   •   pale = 0%, full color = 100%")
    axes[-1, 0].set_xticks([.56, 1.06, 1.56, 2.06, 2.56])
    axes[-1, 1].set_xticks([0, .25, .5, .75, 1])
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"contact_timing.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    save_csv(out / "contact_summary.csv", stats)
    save_csv(out / "contact_by_phase.csv", phase_rows)


if __name__ == "__main__":
    main()
