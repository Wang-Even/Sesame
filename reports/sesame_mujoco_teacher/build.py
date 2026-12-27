"""Offline graphs and verified archive for the recorded MuJoCo PPO teacher."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
RUN = ROOT / "runs/mujoco_ppo_teacher_20261227" if not (D / "release").exists() else D
V = (0.1, 0.3, 0.5)
TAGS = ("010", "030", "050")
INK = "#142f46"
GRAY = "#526677"
COLOR = ("#036b81", "#315ec4", "#ad481a")
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Droid Sans Fallback"],
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbdae5",
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csvfile(name, data):
    with (D / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def load():
    runs = []
    stats = []
    checkpoints = []
    summary = read(RUN / "release/summary.json")
    for v, tag in zip(V, TAGS, strict=True):
        folder = RUN / "training" / tag
        protocol = read(folder / "protocol.json")
        status = read(folder / "status.json")
        row = summary[tag]
        motion = RUN / "release/references/teacher" / tag / "motion.npz"
        assert status["status"] == "complete" and status["steps"] == 435456 and protocol["speed"] == v
        assert (
            sha(folder / "best.pt") == row["checkpoint_sha256"] and sha(motion) == row["reference_sha256"]
        )
        curve = lines(folder / "curve.jsonl")
        updates = lines(folder / "updates.jsonl")
        assert (
            len(updates) == 144
            and len(curve) == 37
            and all(p["steps"] == 3024 * p["iteration"] for p in curve + updates)
        )
        assert (
            min(curve[1:], key=lambda z: z["cost"])["iteration"]
            == status["best_iteration"]
            == row["iteration"]
        )
        assert all(np.isfinite(list(x.values())).all() for x in updates)
        for x in curve:
            checkpoints.append(
                dict(
                    target_m_s=v,
                    iteration=x["iteration"],
                    control_steps=x["steps"],
                    selected=x["iteration"] == row["iteration"],
                    cost=x["cost"],
                    all_valid=x["all_valid"],
                    **x["nominal"],
                )
            )
        with np.load(motion, allow_pickle=False) as f:
            tr = f["state"]
            assert tr.shape == (501, 46) and f["board"].shape == (500, 8)
            assert float(f["speed"]) == v and str(f["checkpoint_sha256"]) == row["checkpoint_sha256"]
        pos = tr[:, :2] - tr[:1, :2]
        assert abs(pos[-1, 0] / 10 - row["nominal"]["vx"]) < 1e-10 and row["max_replay_error"] < 1e-8
        stats.append(
            dict(
                target_m_s=v,
                selected_step=row["iteration"] * 3024,
                steps=status["steps"],
                training_s=status["training_s"],
                nominal_m_s=pos[-1, 0] / 10,
                dx_m=pos[-1, 0],
                dy_cm=pos[-1, 1] * 100,
                yaw_rms_deg=row["nominal"]["yaw_deg"],
                gap_min_deg=row["nominal"]["gap"],
                nonfoot=row["nominal"]["nonfoot"],
                fall=row["nominal"]["fall"],
                **{
                    f"{mode}_{k}": val
                    for mode in ("closed", "frozen")
                    for k, val in row["heldout"][mode].items()
                },
            )
        )
        runs.append((row, pos, curve, updates))
    csvfile("summary.csv", stats)
    csvfile("checkpoints.csv", checkpoints)
    return runs


def txt(fig, x, y, msg, size=11, c=INK, align="left"):
    fig.text(x, y, msg, ha=align, va="center", fontsize=size, color=c)


def draw(runs, page, pdf):
    fig = plt.figure(figsize=(14.4, 8.35), facecolor="white")
    txt(
        fig,
        0.04,
        0.948,
        ["PPO 教师   /   从静止起步的 10 秒轨迹", "PPO 教师   /   训练奖励与验证速度"][page],
        21,
    )
    txt(fig, 0.954, 0.946, "SESAME     /     MuJoCo       ·       0" + str(page + 1), 11, GRAY, "right")
    txt(
        fig,
        0.04,
        0.89,
        [
            "上排为过去 0.5 秒的前进均速，虚线为目标速度。下排为相对起点的有符号侧偏，纵轴单位为厘米。",
            "上排为每轮训练的平均决策奖励和最近 8 轮均值。下排为标称条件下每次验证的 10 秒均速。空心圈标记最终入选权重。",
        ][page],
        12,
        GRAY,
    )
    for r in range(2):
        datasets = []
        for _meta, pos, curve, updates in runs:
            if page == 0:
                x = np.arange(501) * 0.02
                y = pos[:, 1] * 100 if r else (pos[25:, 0] - pos[:-25, 0]) * 2
                if not r:
                    x = x[25:]
            else:
                x = np.array([e["steps"] / 1000 for e in (curve if r else updates)])
                y = np.array([e["nominal"]["vx"] for e in curve] if r else [e["reward"] for e in updates])
            datasets.append((x, y))
        all_y = np.r_[0, np.concatenate([y for x, y in datasets])]
        velocity = page == r
        if velocity:
            all_y = np.r_[all_y, V]
        lo, hi = all_y.min(), all_y.max()
        pad = (hi - lo) * 0.08
        for j, ((x, y), color, v, (meta, _, curve, _)) in enumerate(
            zip(datasets, COLOR, V, runs, strict=True)
        ):
            left = 0.08 + j * 0.306
            if r == 0:
                txt(fig, left + 0.124, 0.818, f"{v:.1f} m/s", 15.5, color, "center")
            ax = fig.add_axes([left, 0.555 - r * 0.325, 0.247, 0.22])
            ax.grid(True, color="#dfe9ef", lw=0.85)
            ax.tick_params(length=0, pad=6, labelsize=10)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim((0, 10) if not page else (-9, 448))
            ax.set_xticks([0, 2, 4, 6, 8, 10] if not page else [0, 100, 200, 300, 400])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if velocity:
                ax.axhline(v, ls=(0, (4, 3)), color="#738393", lw=1.4)
            if page == 0 and r:
                ax.axhline(0, lw=1, color="#738393")
            if page == 1 and not r:
                ax.plot(x, y, color=color, alpha=0.35, lw=1)
                ax.plot(x[7:], np.convolve(y, np.ones(8) / 8, "valid"), color=color, lw=2.1)
            else:
                ax.plot(x, y, color=color, lw=1.9, marker="." if page else None)
            if page == 1 and r:
                idx = next(i for i, p in enumerate(curve) if p["iteration"] == meta["iteration"])
                ax.plot(x[idx], y[idx], marker="o", ms=10, mfc="white", mec=color, mew=2)
            if not j:
                ax.set_ylabel(
                    [["均速   m/s", "侧偏   cm"], ["平均奖励", "均速   m/s"]][page][r],
                    color=GRAY,
                    fontsize=11,
                    labelpad=8,
                )
            if r:
                ax.set_xlabel(["时间   s", "控制步数   /   千步"][page], color=GRAY, labelpad=6)
            if not r:
                q = meta["nominal"]
                msg = (
                    f"全程 {q['vx']:.4f} m/s     ·     终点侧偏 {q['y'] * 100:+.2f} cm"
                    if not page
                    else f"入选第 {meta['iteration']} 轮     ·     {meta['iteration'] * 3024:,} 步"
                )
                txt(fig, left + 0.124, 0.473, msg, 11, color, "center")
    txt(
        fig,
        0.041,
        0.085,
        [
            "每档为入选权重在标称环境中的确定性输出，50 Hz 共 500 帧关节指令。所有位移来自自由基座物理仿真。",
            "每档 144 轮、435,456 个控制步。按速度、侧偏、航向、接触和关节间距综合选模。第 0 步为解析小跑初值。",
        ][page],
        12,
        INK,
    )
    txt(
        fig,
        0.041,
        0.042,
        [
            "不同起姿下的闭环推理与冻结动作回放另见 paired_starts.csv。标称单次结果不代表实机表现。",
            "解析步态参数和状态反馈同时学习。训练中逐步降低策略探索噪声。每档单次训练，种子 42。",
        ][page],
        10.7,
        GRAY,
    )
    fig.savefig(D / ["trajectories.png", "training.png"][page], dpi=146)
    pdf.savefig(fig)
    plt.close(fig)


def bundle():
    files = {p.name: p for p in D.iterdir() if p.suffix in (".md", ".pdf", ".png", ".csv", ".py")}
    for name in ("release", "training"):
        for p in (RUN / name).rglob("*"):
            if p.is_file():
                files[p.relative_to(RUN).as_posix()] = p
    for p in (RUN / "train.log", RUN / "resources.jsonl", RUN / "collect.log"):
        files[p.name] = p
    for name in (
        "velocity_ppo.py",
        "collect_teacher.py",
        "pack_teacher.py",
        "train_gpu.py",
        "physics.py",
        "native.c",
    ):
        files["sources/sesame_research/walking/" + name] = ROOT / "sesame_research/walking" / name
    assert (
        sha(files["sources/sesame_research/walking/velocity_ppo.py"])
        == read(RUN / "training/050/protocol.json")["code_sha256"]
    )
    path = D / "mujoco_ppo_teacher.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=4) as out:
        sums = []
        for name, p in sorted(files.items()):
            out.write(p, name)
            sums.append(sha(p) + "  " + name)
        out.writestr("SHA256SUMS", "\n".join(sums) + "\n")
    with ZipFile(path) as z:
        assert z.testzip() is None and all(
            hashlib.sha256(z.read(n)).hexdigest() == sha(f) for n, f in files.items()
        )
    print(path.name, len(files), path.stat().st_size, sha(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", action="store_true")
    args = ap.parse_args()
    data = load()
    with PdfPages(D / "teacher.pdf") as pdf:
        for j in range(2):
            draw(data, j, pdf)
    if args.bundle:
        bundle()
