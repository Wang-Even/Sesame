"""Settled start, predictor-state feedback, and complete synchronous 20 ms transitions."""

import numpy as np
import torch
from tensordict import TensorDict

from .design import measures
from .physics import HZ, STAND, Batch, N, check_targets, deg, rad, resources
from .references import disturbed, initials
from .task import HISTORY, SENSOR, tensor


def td(history, goal):
    return TensorDict(
        {"history": history, "goal_motion": goal, "critic": torch.cat((history[:, -1], goal), -1)},
        batch_size=[len(goal)],
    )


class WalkingEnv:
    def __init__(self, task, initial, conditions=None, workers=3):
        self.task = task
        self.n = len(initial)
        self.initial = np.asarray(initial, dtype=float)
        check_targets(self.initial[:, None])
        self.batch = Batch(self.n, workers, conditions)
        if not np.all(self.initial == STAND):
            self.batch.reset(self.initial)
        self.origin = tensor(self.batch.start[:, :2].copy())
        raw = tensor(self.batch.start.copy())
        raw[:, :2] -= self.origin
        raw[:, 29:41].view(-1, 4, 3)[:, :, :2] -= self.origin[:, None, :]
        self.s0 = torch.cat((self.task.pose(raw), torch.zeros(self.n, 3)), 1)
        self.restart()

    def restart(self):
        self.batch.rewind()
        self.s = self.s0.clone()
        self.ema = torch.zeros(self.n, 3)
        self.prev = tensor(self.initial)
        self.tick = torch.zeros(self.n, dtype=torch.long)
        self.history, self.goal = self.task.update_history(
            self.s, self.tick, self.prev, self.ema, torch.zeros(self.n, HISTORY, SENSOR)
        )
        return self.observe()

    def observe(self):
        return td(self.history, self.goal)

    def step(self, action, reset=True):
        b, r = self.task.command(action, self.tick, self.prev)
        board = np.round(b.detach().numpy().astype(float), 1)
        q = rad(board)
        frame = self.batch.run(q[:, None])[:, 0]
        raw = tensor(frame)
        raw[:, :2] -= self.origin
        raw[:, 29:41].reshape(-1, 4, 3)[:, :, :2] -= self.origin[:, None, :]
        pose = self.task.pose(raw)
        s = torch.cat((pose, self.task.velocity(pose, self.s)), 1)
        ema = self.task.filtered(self.ema, s)
        tick = self.tick + 1
        fallen = (s[:, 3] < 0.023) | (s[:, 6] < 0.5)
        rew = self.task.reward(s, ema, tick, b, r, self.prev) - fallen.float()
        done = fallen | (tick >= N)
        if reset and done.any():
            ids = done.nonzero().flatten().tolist()
            self.batch.rewind(ids)
            s[done] = self.s0[done]
            ema[done] = 0
            tick[done] = 0
            b[done] = tensor(self.initial[ids])
        self.s, self.prev, self.ema, self.tick = s, b, ema, tick
        self.history, self.goal = self.task.update_history(s, tick, b, ema, self.history)
        return rew, done, frame, board, r


def training_env(task, n, seed, workers):
    ini = initials(n, seed, 1.2)
    ini[0] = STAND
    conditions = [{}] * (n // 2) + disturbed(n - n // 2, seed + 100, 0.6)
    return WalkingEnv(task, ini, conditions, workers)


def validation_env(task, workers):
    # Split by reset/perturbation seed. The final three starts are never used here.
    starts = np.vstack([STAND, initials(5, 844301)])
    return WalkingEnv(task, starts, [{}] * 4 + disturbed(2, 844302, 0.35), workers)


def scores(tr, board, initial, request, task):
    check_targets(board, initial)
    m = measures(tr)
    actual = deg(tr[..., 7:15])
    gap = actual[..., ::4] - actual[..., 1::4]
    m["min_gap_deg"] = gap.min(axis=(1, 2))
    m["gap_frames"] = (gap[:, 1:].min(2) < 20.0 - 1e-7).sum(1)
    m["command_min_gap_deg"] = (board[..., ::4] - board[..., 1::4]).min(axis=(1, 2))
    m["request_guard_frames"] = ((request[..., ::4] - request[..., 1::4]).min(2) < 20.0 - 1e-5).sum(1)
    m["repair_deg"] = np.abs(request - board).mean((1, 2))
    m["max_step_deg"] = np.abs(
        np.diff(np.concatenate((initial[:, None, :], board), axis=1), axis=1)
    ).max((1, 2))
    m["mean_step_deg"] = np.abs(np.diff(board, axis=1)).mean((1, 2))
    m["residual_deg"] = np.abs(board - task.ref[:N].numpy()[None]).mean((1, 2))
    m["dx"] = tr[:, -1, 0] - tr[:, 0, 0]
    m["v_after_1s"] = (tr[:, -1, 0] - tr[:, HZ, 0]) / 9.0
    x = tr[:, :, 0] - tr[:, :1, 0]
    m["path_rmse_m"] = np.sqrt(np.square(x - task.speed * np.arange(N + 1) / HZ).mean(1))
    m["velocity_window_rmse"] = np.sqrt((((x[:, 25:] - x[:, :-25]) * 2 - task.speed) ** 2).mean(1))
    m["yaw_rms_deg"] = np.degrees(m["yaw_rms"])
    m["yaw_max_deg"] = np.degrees(m["yaw_max"])
    m["speed_error"] = abs(m["vx"] - task.speed)
    m["late_speed_error"] = abs(m["v_after_1s"] - task.speed)
    m["joint_rmse_rad"] = np.sqrt(
        np.square(tr[:, :, 7:15] - rad(task.target.numpy()[None, :, 10:18])).mean((1, 2))
    )
    return m


def summarize(m):
    def avg(k):
        return np.mean(m[k])

    return dict(
        speed=float(avg("vx")),
        speed_mae=float(avg("speed_error")),
        abs_side_m=float(np.abs(m["y"]).mean()),
        yaw_deg=float(avg("yaw_rms_deg")),
        falls=int(m["fall"].sum()),
        min_gap_deg=float(m["min_gap_deg"].min()),
        gap_frames=int(m["gap_frames"].sum()),
        avg_repair_deg=float(avg("repair_deg")),
        residual_deg=float(avg("residual_deg")),
        nonfoot=float(avg("nonfoot")),
        rmse_500ms=float(avg("velocity_window_rmse")),
        path_rmse_m=float(avg("path_rmse_m")),
        after_1s=float(avg("v_after_1s")),
    )


def selection_cost(m):
    # A separate research model selection criterion, not a course score.
    w = np.array([2.0, 1.0, 1.0, 1.0, 0.45, 0.45])
    w /= w.sum()
    loss = (
        m["speed_error"]
        + 0.25 * m["late_speed_error"]
        + 0.12 * m["velocity_window_rmse"]
        + 0.05 * m["path_rmse_m"]
        + 0.22 * m["yaw_rms"]
        + 0.10 * m["y_max"]
        + 0.05 * abs(m["y"])
        + 0.002 * m["repair_deg"]
        + 1.5 * m["nonfoot"]
    )
    safety = (
        10 * m["fall"].sum() + 0.80 * np.sum(m["gap_frames"] > 0) + 0.8 * np.sum(m["nonfoot"] > 0.01)
    )
    return float(w @ loss + safety)


@torch.no_grad()
def run_episode(env, actor, deterministic_batch=False):
    resources()
    env.restart()
    data = [env.batch.start.copy()]
    boards, requests, acts = [], [], []
    ret = torch.zeros(env.n)
    live = torch.ones(env.n, dtype=torch.bool)
    for _ in range(N):
        if actor is None:
            a = torch.zeros(env.n, 8)
        elif deterministic_batch:
            a = torch.cat([actor(env.observe()[i : i + 1]) for i in range(env.n)])
        else:
            a = actor(env.observe())
        rew, done, frame, b, r = env.step(a, reset=False)
        ret += rew * live
        live = live & ~done
        data.append(frame)
        boards.append(b)
        requests.append(r.numpy())
        acts.append(a.numpy())
    data, boards, requests, acts = [np.stack(x, 1) for x in (data, boards, requests, acts)]
    metrics = scores(data, boards, env.initial, requests, env.task)
    metrics["return"] = ret.numpy()
    return metrics, dict(state=data, board=boards, request=requests, action=acts)
