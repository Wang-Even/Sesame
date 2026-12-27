"""Independent velocity PPO on the native Sesame robot, no demonstration inputs.

A Gaussian policy specifies a short block of rhythmic motor targets. Policy
log probabilities are for the raw sampled coefficients, before any projection.
The free base is only advanced by MuJoCo. No board I/O.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sesame_deploy.mujoco_model import URDF

from .design import measures
from .physics import (
    DEFAULT_PROFILE,
    HZ,
    SPEEDS,
    STAND,
    Batch,
    N,
    check_targets,
    deg,
    project,
    rad,
    save_json,
    up,
    yaw,
)
from .references import disturbed, initials

BLOCK = 12
ACT = 17
OBS = 14


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(speed):
    return f"{round(speed * 100):03d}"


def guard(folder, iteration, initial=False):
    while True:
        host = (
            next(
                int(x.split()[1])
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
            // 1024
        )
        f, u = map(
            int,
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            .strip()
            .split(","),
        )
        load = os.getloadavg()[0]
        with (folder / "resources.jsonl").open("a") as h:
            print(
                json.dumps(
                    dict(
                        unix=time.time(),
                        iteration=iteration,
                        mem_available_mib=host,
                        gpu_free_mib=f,
                        load=load,
                        util_pct=u,
                    )
                ),
                file=h,
            )
        if host >= 9216 and f >= (12288 if initial else 8192) and load < 13 and (not initial or u < 45):
            return
        print("Waiting for capacity", host, f, load, flush=True)
        time.sleep(20)


def basis(speed):
    # Editable analytical trot initialization. Bias, sine and cosine coefficients
    # are all trainable. The two sides share a half-period phase shift.
    i = SPEEDS.index(speed)
    h = (35, 30, 25)[i]
    k = (10, 20, 32)[i]
    amp = (12, 17, 22)[i]
    center = [h, -h, k, k]
    a = np.array([amp, amp, amp, amp])
    offsets = np.pi * np.array([0, 1.2, 0.35, -0.25])
    base = np.r_[center, a * np.cos(offsets), a * np.sin(offsets), np.zeros(4), [12.0, 6.0, 6.0][i]]
    scale = np.r_[[6, 6, 8, 8], np.full(8, 6.0), np.full(4, 1.8), [0.44, 0.21, 0.18][i]]
    return base, scale


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(ACT))
        self.feedback = nn.Sequential(nn.Linear(OBS, 32), nn.Tanh(), nn.Linear(32, ACT), nn.Tanh())
        nn.init.zeros_(self.feedback[-2].weight)
        nn.init.zeros_(self.feedback[-2].bias)

    def forward(self, x):
        return self.offset + self.feedback(x) * 0.55


class Locomotion:
    def __init__(self, speed, initial, workers, conditions=None):
        self.v = speed
        self.initial = initial
        self.n = len(initial)
        self.batch = Batch(self.n, workers, conditions)
        if not np.all(initial == STAND):
            self.batch.reset(initial)
        self.base, self.scale = basis(speed)
        self.reset()

    def reset(self):
        self.tick = 0
        self.phase = np.zeros(self.n)
        self.frame = self.batch.rewind()
        self.prev = self.initial.copy()
        self.origin = self.frame[:, :2].copy()
        self.vel = np.zeros((self.n, 3))
        return self.obs()

    def obs(self):
        s = self.frame
        w, x, y, z = s[:, 3:7].T
        pos = s[:, :2] - self.origin
        obs = np.column_stack(
            (
                self.v * 2 * np.ones(self.n),
                (self.vel[:, 0] - self.v) * 6,
                self.vel[:, 1] * 12,
                (pos[:, 0] - self.v * self.tick / HZ) * 10,
                pos[:, 1] * 18,
                yaw(s) * 6,
                self.vel[:, 2] * 1.8,
                (s[:, 2] - 0.045) * 100,
                12 * (x * z - w * y),
                12 * (y * z + w * x),
                s[:, 18:20] * 0.2,
                np.sin(self.phase),
                np.cos(self.phase),
            )
        )
        return np.clip(obs, -2.5, 2.5).astype(np.float32)

    def advance(self, action, length=BLOCK):
        # All motor angles are generated here from the current policy output.
        p = self.base + self.scale * action
        bias, sn, cs, asym = np.split(p[:, :16, None].transpose(0, 2, 1), 4, axis=2)
        t = np.arange(length)
        dt = 2 * np.pi / np.clip(p[:, 16], 4.8, 20.0)
        a = (self.phase[:, None] + dt[:, None] * t)[..., None]
        self.phase = (self.phase + length * dt) % (2 * np.pi)
        wave = np.sin(a) * sn + np.cos(a) * cs + asym
        raw = np.concatenate((bias + wave, bias - wave), axis=-1)
        r = np.minimum(1.0, (t + 1 + self.tick) / 12.0)[None, :, None]
        board = project(STAND + (raw - STAND) * r * r * (3 - 2 * r), self.prev, gap=24.0)
        tr = self.batch.run(rad(board), details=True)
        end = tr[:, -1]
        delta = yaw(end) - yaw(self.frame)
        self.vel = np.column_stack(
            (end[:, :2] - self.frame[:, :2], np.arctan2(np.sin(delta), np.cos(delta)))
        ) * (HZ / length)
        self.tick += length
        self.frame = end
        self.prev = board[:, -1]
        return board, tr

    def reward(self, board, tr):
        # Use displacement over a decision interval, not instantaneous leg impulses.
        pos = self.frame[:, :2] - self.origin
        ex = pos[:, 0] - self.v * self.tick / HZ
        dv = self.vel[:, 0] - self.v
        angle = yaw(tr)
        height = tr[:, :, 2]
        vertical = up(tr)
        q = deg(tr[..., 7:15])
        gap = (q[..., ::4] - q[..., 1::4]).min(axis=(1, 2))
        fallen = (height.min(1) < 0.023) | (vertical.min(1) < 0.5)
        loss = (
            np.hypot(dv, 0.012) * 5.5
            + np.hypot(ex, 0.02) * 1.3
            + np.abs(pos[:, 1]) * 1.65
            + np.abs(self.vel[:, 1]) * 0.44
            + np.abs(angle).mean(1) * 0.72
            + np.abs(self.vel[:, 2]) * 0.061
            + np.maximum(0.033 - height, 0).mean(1) * 20
            + np.maximum(0.97 - vertical, 0).mean(1) * 2
            + np.maximum(21.0 - gap, 0) * 0.17
            + 2 * tr[:, :, 45].mean(1)
            + 0.014 * np.square(np.diff(board, axis=1) / 12).mean((1, 2))
        )
        return 1.0 - np.minimum(loss, 6) - fallen * 4


def rollout(env, actor):
    observation = env.reset()
    tr = [env.frame[:, None]]
    board = []
    with torch.no_grad():
        for tick in range(0, N, BLOCK):
            action = actor(torch.from_numpy(observation)).numpy()
            b, s = env.advance(action, min(BLOCK, N - tick))
            board.append(b)
            tr.append(s)
            observation = env.obs()
    board = np.concatenate(board, axis=1)
    check_targets(board, env.initial)
    return board, np.concatenate(tr, axis=1)


def metrics(tr, v):
    m = measures(tr)
    q = deg(tr[..., 7:15])
    m["gap"] = (q[..., ::4] - q[..., 1::4]).min(axis=(1, 2))
    m["yaw_deg"] = np.degrees(m["yaw_rms"])
    m["error"] = np.abs(m["vx"] - v)
    m["valid"] = (~m["fall"]) & (m["gap"] >= 20) & (m["nonfoot"] <= 0.01)
    return m


def subset(m, j):
    return {k: z[j].item() for k, z in m.items()}


def score(m):
    loss = (
        2.4 * m["error"]
        + 0.25 * abs(m["cruise"] - m["vx"])
        + 0.25 * m["jitter"]
        + 0.22 * m["y_max"]
        + 0.20 * m["yaw_rms"]
        + 0.04 * m["yaw_max"]
        + 0.02 * np.maximum(21.0 - m["gap"], 0)
        + m["nonfoot"]
        + 10 * (~m["valid"])
    )
    return float(0.56 * loss[0] + 0.44 * loss.mean())


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def train(folder, v, seed, workers, iterations, n, device):
    folder.mkdir(parents=True, exist_ok=False)
    guard(folder, 0, True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    actor = Actor().to(device)
    cpu = Actor().eval()
    critic = nn.Sequential(
        nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
    ).to(device)
    opt = torch.optim.Adam(
        [
            dict(params=[actor.offset]),
            dict(params=actor.feedback.parameters()),
            dict(params=critic.parameters()),
        ],
        lr=0.003,
    )
    initial = initials(n, seed + 33, 1.1)
    initial[: n // 3] = STAND
    env = Locomotion(v, initial, workers, [{}] * (n * 3 // 4) + disturbed(n - n * 3 // 4, seed + 75, 0.32))
    dev = np.vstack([STAND, initials(3, 728543)])
    validation = Locomotion(v, dev, workers)
    playback = Batch(3, workers)
    playback.reset(dev[1:])
    cfg = dict(
        speed=v,
        seed=seed,
        source="MuJoCo free-base forward simulation; no tracking data",
        method="clipped PPO with a Gaussian rhythmic action policy",
        device=torch.cuda.get_device_name(0),
        urdf=str(URDF),
        urdf_sha256=digest(URDF),
        mapping_sha256=digest(DEFAULT_PROFILE),
        physics_dt=0.0005,
        control_hz=HZ,
        block=BLOCK,
        obs=OBS,
        act=ACT,
        envs=n,
        workers=workers,
        iterations=iterations,
        blocks_per_update=7,
        epochs=5,
        clip=0.2,
        gamma=0.96,
        gae_lambda=0.83,
        basis=[x.tolist() for x in basis(v)],
        initialization="analytical trot, all coefficients trainable",
        dev=dev.tolist(),
        trigger="every four iterations plus initial and final",
        selection="minimum Paired score, exclude initialization",
        torch_version=str(torch.__version__),
        code_sha256=digest(Path(__file__)),
    )
    save_json(folder / "protocol.json", cfg)
    obs = env.reset()
    best = math.inf
    t0 = time.monotonic()
    traintime = 0.0
    steps = 0
    with (folder / "curve.jsonl").open("x") as curve, (folder / "updates.jsonl").open("x") as updates:
        for i in range(iterations + 1):
            if i % 4 == 0:
                guard(folder, i)
            if i:
                tick = time.monotonic()
                fraction = (i - 1) / iterations
                sigma = max(0.055, 0.92 * (1 - fraction) ** 1.5 + 0.035)
                lr = (0.034 * sigma, 0.0055 * sigma, 0.003)
                for par, x in zip(opt.param_groups, lr, strict=True):
                    par["lr"] = x
                buf = []
                with torch.no_grad():
                    if i <= 36 or env.tick >= BLOCK * 35:
                        obs = env.reset()
                    for _ in range(7):
                        x = tensor(obs, device)
                        mean = actor(x)
                        act = mean + sigma * torch.randn_like(mean)
                        b, tr = env.advance(act.cpu().numpy())
                        reward = env.reward(b, tr)
                        buf.append((x, act, mean, critic(x).flatten(), tensor(reward, device)))
                        steps += n * BLOCK
                        obs = env.obs()
                    X, A, old, V, R = (torch.stack(z) for z in zip(*buf, strict=True))
                    nv = critic(tensor(obs, device)).flatten()
                    adv = torch.zeros_like(R)
                    carry = 0.0
                    for j in reversed(range(len(buf))):
                        carry = R[j] + 0.96 * nv - V[j] + 0.96 * 0.83 * carry
                        adv[j] = carry
                        nv = V[j]
                    ret = (V + adv).flatten()
                    adv = (adv.flatten() - adv.mean()) / (adv.std() + 1e-6)
                    X, A, old = (x.flatten(0, 1) for x in (X, A, old))
                    oldp = -0.5 * ((A - old) / sigma).square().sum(-1)
                for epoch in range(5):
                    mean = actor(X)
                    kl = 0.5 * ((mean - old) / sigma).square().sum(-1).mean()
                    if epoch and kl.item() > 0.033:
                        break
                    logp = -0.5 * ((A - mean) / sigma).square().sum(-1)
                    ratio = (logp - oldp).exp()
                    policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    value = torch.nn.functional.smooth_l1_loss(critic(X).flatten(), ret)
                    opt.zero_grad(set_to_none=True)
                    (policy + 0.5 * value).backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
                torch.cuda.synchronize()
                traintime += time.monotonic() - tick
                update = dict(
                    iteration=i,
                    steps=steps,
                    training_s=traintime,
                    std=sigma,
                    kl=kl.item(),
                    reward=R.mean().item(),
                    surrogate_loss=policy.item(),
                    critic_loss=value.item(),
                    mean_velocity=float(env.vel[:, 0].mean()),
                )
                print(json.dumps(update, allow_nan=False), file=updates, flush=True)
            if i % 4 and i != iterations:
                continue
            cpu.load_state_dict(actor.state_dict())
            board, tr = rollout(validation, cpu)
            closed = metrics(tr, v)
            frozen = metrics(playback.trajectory(np.repeat(board[:1], 3, axis=0)), v)
            combined = {k: np.r_[closed[k], frozen[k]] for k in closed}
            cost = score(combined)
            row = dict(
                iteration=i,
                steps=steps,
                training_s=traintime,
                elapsed=time.monotonic() - t0,
                cost=cost,
                all_valid=bool(combined["valid"].all()),
                nominal=subset(closed, 0),
                closed=[subset(closed, j) for j in range(1, 4)],
                frozen=[subset(frozen, j) for j in range(3)],
            )
            print(json.dumps(row, allow_nan=False), file=curve, flush=True)
            record = dict(actor=cpu.state_dict(), speed=v, iteration=i, steps=steps, protocol=cfg)
            torch.save(record, folder / f"actor_{i:04d}.pt")
            if i and cost < best:
                best = cost
                best_i = i
                shutil.copyfile(folder / f"actor_{i:04d}.pt", folder / "best.pt")
                save_json(folder / "best.json", row)
            if i == iterations:
                shutil.copyfile(folder / f"actor_{i:04d}.pt", folder / "final.pt")
            print(
                f"{v:.1f} i={i:3} steps={steps} vx={closed['vx'][0]:.4f} y={closed['y'][0]:.3f} yaw={closed['yaw_deg'][0]:.2f} gap={closed['gap'][0]:.1f} nonfoot={closed['nonfoot'][0]:.3f} valid={combined['valid'].sum()}/7 cost={cost:.4f} best={best:.4f} {row['elapsed']:.1f}s",
                flush=True,
            )
            status = dict(
                status="complete" if i == iterations else "training",
                iteration=i,
                steps=steps,
                best_iteration=best_i if i else None,
                training_s=traintime,
                elapsed=row["elapsed"],
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
            save_json(folder / "status.json", status)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--speeds", type=float, nargs="+", choices=SPEEDS, default=[0.5, 0.3, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    ap.add_argument("--iterations", type=int, default=144)
    ap.add_argument("--envs", type=int, choices=range(12, 73), default=36)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or a.iterations <= 0:
        raise ValueError("Requires GPU 0 and a positive budget")
    a.root.mkdir(exist_ok=True, parents=True)
    guard(a.root, -1, True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    for v in a.speeds:
        train(a.root / "training" / key(v), v, a.seed, a.workers, a.iterations, a.envs, "cuda:0")


if __name__ == "__main__":
    main()
