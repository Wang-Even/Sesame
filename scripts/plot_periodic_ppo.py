"""Plot actual training episodes and the preregistered example rollout."""

import argparse
from bisect import bisect_left
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABEL = {
    "A": "PPO",
    "B": "PPO + phase",
    "C": "Reference only",
    "D": "Reference + residual PPO",
}
COLOR = {"A": "#9a4d20", "B": "#33806c", "C": "#717b82", "D": "#07549c"}


def save(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=210, bbox_inches="tight")
    plt.close(fig)


def training(root, output):
    fig, (absolute, difference) = plt.subplots(
        1, 2, figsize=(9.2, 3.5), layout="constrained", sharex=True
    )
    # One point per ten seconds of nominal rollout per environment. Each bin
    # ends on the first PPO update that reaches that interaction count.
    update_edges = np.ceil(np.arange(1, 17) * 500 / 32).astype(int)
    steps = update_edges * 32 * 256
    xs = steps / 1e6
    data_rows = []
    means = {}
    for arm in ("A", "B", "D"):
        seed_traces = []
        for seed in (42, 43, 44):
            source = root / "training" / f"{arm}_seed{seed}"
            totals = json.loads((source / "result.json").read_text())
            if totals["environment_transitions_total"] != int(steps[-1]):
                raise ValueError(f"Incomplete learning curve in {source}")
            bins = [[] for _ in update_edges]
            with (source / "training_episodes.jsonl").open() as f:
                for line in f:
                    episode = json.loads(line)
                    i = bisect_left(update_edges, episode["iteration"])
                    bins[i].append(episode["return"])
            if any(not completed for completed in bins):
                raise ValueError(
                    f"No completed episodes in a plotting interval for {source}"
                )
            averages = [np.mean(completed) for completed in bins]
            seed_traces.append(averages)
            for step, completed, avg in zip(steps, bins, averages):
                data_rows.append([arm, seed, int(step), len(completed), avg])
        means[arm] = np.mean(seed_traces, axis=0)
        absolute.plot(xs, means[arm], color=COLOR[arm], label=LABEL[arm], lw=2)
        if arm != "A":
            difference.plot(
                xs, means[arm] - means["A"], color=COLOR[arm], label=LABEL[arm], lw=2
            )
    absolute.set(title="(a) Training return", ylabel="Mean episode return")
    difference.set(title="(b) Difference from ordinary PPO", ylabel="Return difference")
    difference.axhline(0, color="#999999", linewidth=0.6, zorder=0)
    for ax in (absolute, difference):
        ax.set_xlabel("Environment interactions (millions)")
        ax.set_xlim(xs[0], xs[-1])
    absolute.legend(frameon=False, fontsize=9)
    with (output / "training_return.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "arm",
                "training_seed",
                "environment_interactions",
                "completed_episodes",
                "mean_episode_return",
            ]
        )
        writer.writerows(data_rows)
    save(fig, output, "training_return")


def trajectory_files(root, condition):
    return {
        a: root
        / "evaluation"
        / "traces"
        / f"{a}{'' if a == 'C' else '_seed42'}_{condition}.npz"
        for a in LABEL
    }


def example(root, output, condition):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for arm, path in trajectory_files(root, condition).items():
        with np.load(path, allow_pickle=False) as r:
            t, pos, quat = r["time_s"], r["root_pos_w"], r["root_quat_w"]
        d = pos - pos[:1]
        w, x, y, z = quat.T
        yaw = np.rad2deg(
            np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        )
        axes[0].plot(t, d[:, 0], lw=1.9, label=LABEL[arm], color=COLOR[arm])
        axes[1].plot(t, yaw, lw=1.9, color=COLOR[arm])
    axes[0].set_ylabel("Forward displacement (m)")
    axes[1].set_ylabel("Heading relative to world +X (deg)")
    for ax in axes:
        ax.set_xlabel("Simulation time (s)")
        ax.set_xlim(left=0)
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, output, f"example_{condition}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    out = args.run / "figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        training(args.run, out)
        for condition in ("nominal", "randomized"):
            example(args.run, out, condition)


if __name__ == "__main__":
    main()
