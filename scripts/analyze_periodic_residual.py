"""Compare the clipped composite commands with the shared clock reference on saved rollouts."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sesame_rl.periodic_policy import PeriodicActionMap


def rms(x):
    return float(np.sqrt(np.square(x).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    mapping = PeriodicActionMap.from_file(
        root / "reference/periodic_reference.json", "C"
    ).eval()
    rows = []
    example = None
    for condition in ("nominal", "randomized"):
        for model in ("C", "D_seed42", "D_seed43", "D_seed44"):
            with np.load(
                root / "evaluation/traces" / f"{model}_{condition}.npz"
            ) as trace:
                # Trace at t_(i+1) stores the command that acted from t_i.
                observed = trace["applied_actions"][1:].copy()
                time = trace["time_s"][:-1]
                ref = mapping.reference(torch.arange(len(time))).numpy()
                names = list(trace["joint_names"].astype(str))
            if model == "C":
                np.testing.assert_allclose(observed, ref, atol=8e-5, rtol=0)
            residual = observed - ref
            # Compare the oscillation after removing the mean command of each joint.
            # A controller can preserve the pattern while changing its standing pose.
            steady = time >= mapping.ramp_s
            correlation = None
            if steady.sum() > 1:
                fixed = ref[steady] - ref[steady].mean(axis=0)
                actual = observed[steady] - observed[steady].mean(axis=0)
                scale = np.linalg.norm(fixed) * np.linalg.norm(actual)
                if scale > 0:
                    correlation = float(np.clip(np.sum(fixed * actual) / scale, -1, 1))
            rows.append(
                dict(
                    controller=model,
                    condition=condition,
                    eval_seed=35042,
                    env_id=0,
                    frames=len(time),
                    post_ramp_command_correlation=correlation,
                    reference_rms=rms(ref),
                    effective_correction_rms=rms(residual),
                    composed_action_rms=rms(observed),
                    saturation_fraction=float((abs(observed) >= 1 - 1e-6).mean()),
                )
            )
            if condition == "randomized" and model == "D_seed42":
                example = time, names, ref, observed
    with (folder / "residual_command_diagnostics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    time, names, ref, observed = example
    indices = (time >= 2.0 - 1e-6) & (time <= 2.0 + 4 * mapping.period_s + 1e-6)
    if indices.sum() < 3:
        return
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(8.1, 3.1), layout="constrained", sharey=True
        )
        for ax, name, label in zip(
            axes, ["L1", "L3"], ["Left fore hip", "Left fore knee"]
        ):
            k = names.index(name)
            ax.plot(
                time[indices], ref[indices, k], color="#78828a", lw=2, label="Reference"
            )
            ax.plot(
                time[indices],
                observed[indices, k],
                color="#07549c",
                lw=1.75,
                label="Reference + PPO",
            )
            ax.set(
                title=f"{label} ({name})",
                xlabel="Simulation time (s)",
                ylim=(-1.07, 1.07),
            )
        axes[0].set_ylabel("Normalized joint command")
        axes[0].legend(frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"residual_example.{ext}", dpi=200)
        plt.close(fig)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
