"""Official SuperMimic BPTT/GAE and RSL-RL PPO on the identical walking task.

CPU adapter. All task-specific models, replay, observation and motor logic live
here or in the walking package. No edits to the pinned upstream packages.
"""

from __future__ import annotations

import sys
from collections import deque

import torch
from tensordict import TensorDict
from torch import nn

from .env import td
from .physics import ROOT
from .task import CRITIC, GOAL, HISTORY, SENSOR, STATE

sys.path.insert(0, str(ROOT / "third_party/supermimic_official_5efbf114/src"))
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.tasks.task_spec import TaskSpec

from sesame_research.ppo import OfficialActorDistribution, OfficialCritic


def training_goal(task, tick, sensor):
    """Goal adapter for the walking task's normalized current sensor frame."""
    if sensor.shape[-1] != SENSOR:
        raise ValueError("Expected current walking sensor frame")
    return torch.cat((task.preview[tick], sensor[..., :5]), -1)


class Actor(MultiEncoderAE):
    def __init__(self):
        super().__init__(
            SENSOR,
            8,
            [TaskSpec("motion", GOAL, training_goal)],
            {"motion": 1.0},
            latent_dim=32,
            hidden_dims=(128, 64),
            latent_bc_weight=0.0,
            history_length=HISTORY,
        )
        # A zero residual already tracks the physically feasible motion. Start
        # near that solution, then learn the correction from predictor state.
        nn.init.normal_(self.decoder[-1].weight, std=0.001)
        nn.init.zeros_(self.decoder[-1].bias)

    def update_normalization(self, obs_td):
        # Fixed physical scales in task.py on both simulator and deployed actor.
        return None


class TrackingPPO:
    def __init__(self, actor, env, steps, lr, noise):
        policy = OfficialActorDistribution(actor, 8)
        with torch.no_grad():
            policy.distribution.log_std_param.fill_(float(torch.tensor(noise).log()))
        critic = OfficialCritic(CRITIC, (128, 64))
        storage = RolloutStorage("rl", env.n, steps, env.observe(), [8], device="cpu")
        self.actor = actor
        self.env = env
        self.steps = steps
        self.alg = PPO(
            policy,
            critic,
            storage,
            num_learning_epochs=4,
            num_mini_batches=4,
            clip_param=0.2,
            gamma=0.99,
            lam=0.95,
            learning_rate=lr,
            entropy_coef=0.001,
            desired_kl=0.012,
            schedule="adaptive",
            device="cpu",
        )
        self.lr = lr

    def update(self):
        self.alg.train_mode()
        env = self.env
        rewards = []
        with torch.no_grad():
            for _ in range(self.steps):
                action = self.alg.act(env.observe())
                r, done, *_ = env.step(action)
                self.alg.process_env_step(env.observe(), r, done, {})
                rewards.append(r.mean())
            self.alg.compute_returns(env.observe())
        result = self.alg.update()
        if not torch.isfinite(torch.stack(rewards)).all():
            raise ValueError("Nonfinite PPO rollout")
        return {
            **result,
            "reward": float(torch.stack(rewards).mean() * 50),
            "lr": float(self.alg.learning_rate),
        }, 0

    def extras(self):
        return dict(
            critic=self.alg.critic.state_dict(), distribution=self.alg.actor.distribution.state_dict()
        )


class WalkingRepresentation(nn.Module):
    """Task-local dynamics basis for the upstream differentiable model.

    XYZ progress is reconstructed as world X/Y and yaw from local increments.
    Servo and foot motion are learned from native simulation transitions.
    """

    dt = 0.02
    rep_state_dim = STATE - 3
    prediction_dim = rep_state_dim
    LOSS_WEIGHT_CONFIG = {
        "pose": "nominal_error_root_pose_pos",
        "att": "nominal_error_root_pose_ori",
        "joint": "nominal_error_joint_pos",
        "rates": "nominal_error_joint_vel",
        "foot": "nominal_error_body_pos",
        "velocity": "nominal_error_body_vel",
    }

    def __init__(self, task):
        super().__init__()
        data = self.represent(task.target)
        self.register_buffer("offset", data.mean(0))
        minimum = torch.tensor(
            [0.004, 0.05, 0.05, 0.02, 2.0, 2.0, 2.0]
            + [4.0] * 8
            + [4.0] * 8
            + [0.004] * 12
            + [0.06, 0.05, 0.8]
        )
        self.register_buffer("scale", torch.maximum(data.std(0), minimum))

    @staticmethod
    def represent(state):
        # Remove global translation and yaw to keep the model stationary.
        x, y, a = state[..., 38], state[..., 39], state[..., 2]
        c, s = a.cos(), a.sin()
        return torch.cat(
            (
                state[..., 3:38],
                (c * x + s * y)[..., None],
                (c * y - s * x)[..., None],
                state[..., 40:41],
            ),
            -1,
        )

    @staticmethod
    def extract_aux_state(state):
        return state[..., :3]

    @staticmethod
    def reconstruct(aux, rep):
        x, y = rep[..., 35], rep[..., 36]
        c, s = aux[..., 2].cos(), aux[..., 2].sin()
        return torch.cat(
            (
                aux,
                rep[..., :35],
                (c * x - s * y)[..., None],
                (c * y + s * x)[..., None],
                rep[..., 37:38],
            ),
            -1,
        )

    def apply_prediction(self, aux, rep, pred, dt):
        nxt = self.offset + self.scale * pred
        angle = aux[..., 2] + nxt[..., 37] * dt
        x, y = nxt[..., 35], nxt[..., 36]
        vx = x * angle.cos() - y * angle.sin()
        vy = y * angle.cos() + x * angle.sin()
        return aux + dt * torch.stack((vx, vy, nxt[..., 37]), -1), nxt

    @staticmethod
    def loss_blocks(rep, aux):
        return {
            "pose": torch.cat((aux[..., :2], rep[..., :1]), -1),
            "att": torch.cat((aux[..., 2:3], rep[..., 1:4]), -1),
            "joint": torch.deg2rad(rep[..., 7:15]),
            "rates": torch.cat((rep[..., 4:7], rep[..., 15:23], rep[..., 37:38]), -1),
            "foot": rep[..., 23:35],
            "velocity": rep[..., 35:37],
        }


class Replay:
    """Bounded online buffer. Sequences never cross environment resets."""

    def __init__(self, capacity, block, wm_length, horizon):
        self.q = deque(maxlen=max(1, capacity // block))
        self.length = wm_length
        self.horizon = horizon

    def append(self, data):
        # B x T episode indices. Discard the last possible window if it
        # includes a reset (the state at the reset belongs to the next clip).
        ind = data["tick"]
        h = self.length - 1
        starts = (ind[:, h:] == ind[:, :-h] + h).nonzero()
        imagined = (ind <= 500 - self.horizon).nonzero()
        if len(starts) and len(imagined):
            self.q.append((data, starts, imagined))

    def sample(self, n, imagine=False):
        if not self.q:
            raise ValueError("Insufficient within-episode replay")
        data, wm, policy = self.q[int(torch.randint(len(self.q), ()))]
        options = policy if imagine else wm
        b, t = options[torch.randint(len(options), (n,))].T
        if imagine:
            return TensorDict(
                {k: data[k][b, t] for k in ("state", "tick", "history", "prev", "ema")}, batch_size=[n]
            )
        times = t[:, None] + torch.arange(self.length)
        return TensorDict(
            {
                "state": data["state"][b[:, None], times],
                "action": data["action"][b[:, None], times],
                "sim_ctx": torch.empty(n, self.length, 0),
            },
            batch_size=[n, self.length],
        )


class Imagination:
    max_step_reward = 0.02 * 6.0

    def __init__(self, task, replay, batch):
        self.task = task
        self.replay = replay
        self.batch = batch
        self.representation = WalkingRepresentation(task)
        self.dynamics = Dynamics(
            self.representation, 8, 0, torch.ones(8), torch.zeros(8), (128, 128, 96)
        )

    def sample_initial_states(self):
        return self.replay.sample(self.batch, True)

    def reset(self, start):
        self.tick = start["tick"]
        self.prev, self.ema = start["prev"], start["ema"]
        self.history = start["history"]
        self.rep = self.representation.represent(start["state"])
        self.aux = self.representation.extract_aux_state(start["state"])
        self.ctx = self.rep.new_empty(self.batch, 0)
        _, goal = self.task.sensors(start["state"], self.tick, self.prev, self.ema)
        return td(self.history, goal)

    def step(self, action):
        target, request = self.task.command(action, self.tick, self.prev)
        self.aux, self.rep = self.dynamics(self.rep, target, self.aux, self.ctx)
        state = self.representation.reconstruct(self.aux, self.rep)
        self.ema = self.task.filtered(self.ema, state)
        self.tick = self.tick + 1
        r = self.task.reward(state, self.ema, self.tick, target, request, self.prev)
        self.prev = target
        self.history, goal = self.task.update_history(state, self.tick, target, self.ema, self.history)
        fail = torch.maximum(
            torch.sigmoid((0.023 - state[:, 3]) / 0.0015), torch.sigmoid((0.5 - state[:, 6]) / 0.03)
        )
        end = torch.maximum(fail, (self.tick >= 500).float())
        return td(self.history, goal), r - fail, end, {}


def cpu_adam(opts, lr, group):
    # Upstream builds a capturable Adam, which only works on supported accelerators.
    # Keep gradients, objectives, and rollouts from the pinned learners on the CPU.
    return [torch.optim.Adam(group, lr=lr, betas=opts[0].param_groups[0]["betas"], foreach=True)]


class TrackingSuperMimic:
    def __init__(self, actor, env, steps, lr, noise, horizon=12, batch=128):
        self.actor, self.env, self.steps = actor, env, steps
        self.noise, self.horizon, self.batch = noise, horizon, batch
        self.replay = Replay(65536, env.n * steps, 6, horizon)
        self.wm = Imagination(env.task, self.replay, batch)
        self.world = WorldModelLearner(
            self.wm.dynamics,
            self.wm.representation,
            WorldModelLearnerCfg(
                lr=8e-4,
                num_batches=6,
                batch_size=192,
                horizon=5,
                nominal_error_root_pose_pos=0.008,
                nominal_error_root_pose_ori=0.045,
                nominal_error_joint_pos=0.065,
                nominal_error_joint_vel=4.0,
                nominal_error_body_pos=0.006,
                nominal_error_body_vel=0.068,
            ),
            device="cpu",
        )
        self.world.optimizers = cpu_adam(self.world.optimizers, 8e-4, self.wm.dynamics.parameters())
        # Avoid inductor compilation and GPU graphs on a shared machine.
        self.world._compiled_rollout = self.world._rollout
        self.world._compiled_compute_losses = self.world._compute_losses
        self.world._compiled_represent = self.wm.representation.represent
        critic = build_mlp(CRITIC, (128, 64), 1)
        cfg = ActorCriticPolicyLearnerCfg(
            lr=lr, noise=noise, batch_size=batch, horizon=horizon, gamma=0.99, lam=0.95
        )
        self.policy = ActorCriticPolicyLearner(actor, critic, self.wm, cfg, device="cpu")
        self.policy.actor_optimizers = cpu_adam(self.policy.actor_optimizers, lr, actor.parameters())
        self.policy.critic_optimizers = cpu_adam(
            self.policy.critic_optimizers, 4e-4, critic.parameters()
        )
        self.iteration = 0

    def update(self):
        self.iteration += 1
        self.actor.eval()
        env = self.env
        transitions = []
        rewards = []
        with torch.no_grad():
            for _ in range(self.steps):
                obs = env.observe()
                a = self.actor(obs)
                a = a + self.noise * torch.randn_like(a)
                record = dict(
                    state=env.s, tick=env.tick, history=env.history, prev=env.prev, ema=env.ema
                )
                r, _, _, board, _ = env.step(a)
                record["action"] = torch.from_numpy(board).float()
                transitions.append(record)
                rewards.append(r.mean())
            data = {k: torch.stack([r[k] for r in transitions], 1) for k in transitions[0]}
            self.replay.append(data)
            self.world.update_normalization(data["state"], data["action"])
        stats = {}
        # The first few blocks train only dynamics, before trusting predictions.
        for _ in range(3 if self.iteration <= 4 else 1):
            stats = self.world.update(self.replay.sample(192) for _ in range(6))
        imagined = 0
        if self.iteration > 4:
            stats.update(self.policy.update())
            imagined = self.batch * self.horizon
        out = {k: float(v) for k, v in stats.items()}
        out["reward"] = float(torch.stack(rewards).mean() * 50)
        return out, imagined

    def extras(self):
        return dict(
            critic=self.policy.critic.state_dict(),
            world_model=self.wm.dynamics.state_dict(),
            representation=self.wm.representation.state_dict(),
        )
