"""CUDA learners for the native MuJoCo walking task.

Collection still calls the existing CPU environment at every control step. Both
actors, PPO storage, SuperMimic replay, dynamics and gradient updates run on the
actor's CUDA device. Keep TORCH_COMPILE_DISABLE=1 in the shared-host launcher.
"""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from tensordict import TensorDict

from . import learners as base
from .task import CRITIC


def _device(actor):
    device = next(actor.parameters()).device
    if device.type != "cuda":
        raise ValueError("Move the actor to CUDA before constructing a GPU learner")
    return device


class TrackingPPO(base.TrackingPPO):
    """RSL-RL PPO-Sim. All sampled transitions come directly from MuJoCo."""

    def __init__(self, actor, env, steps, lr, noise):
        self.device = _device(actor)
        self.actor, self.env, self.steps, self.lr = actor, env, steps, lr
        policy = base.OfficialActorDistribution(actor, 8).to(self.device)
        with torch.no_grad():
            policy.distribution.log_std_param.fill_(math.log(noise))
        critic = base.OfficialCritic(CRITIC, (128, 64)).to(self.device)
        storage = base.RolloutStorage("rl", env.n, steps, env.observe(), [8], device=str(self.device))
        self.alg = base.PPO(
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
            device=str(self.device),
        )

    def update(self):
        self.alg.train_mode()
        rewards = []
        with torch.no_grad():
            obs = self.env.observe().to(self.device)
            for _ in range(self.steps):
                action = self.alg.act(obs)
                reward, done, *_ = self.env.step(action.cpu())
                obs = self.env.observe().to(self.device)
                self.alg.process_env_step(obs, reward.to(self.device), done.to(self.device), {})
                rewards.append(reward.mean())
            self.alg.compute_returns(obs)
        result = self.alg.update()
        reward = float(torch.stack(rewards).mean() * 50)
        if not math.isfinite(reward):
            raise ValueError("Nonfinite PPO rollout")
        return {**result, "reward": reward, "lr": float(self.alg.learning_rate)}, 0


class _CudaReplay(base.Replay):
    """Keep the archived within-episode window and block sampling rules."""

    def sample(self, n, imagine=False):
        if not self.q:
            raise ValueError("Insufficient within-episode replay")
        data, wm, policy = self.q[int(torch.randint(len(self.q), ()))]
        options = policy if imagine else wm
        device = options.device
        b, t = options[torch.randint(len(options), (n,), device=device)].T
        if imagine:
            return TensorDict(
                {k: data[k][b, t] for k in ("state", "tick", "history", "prev", "ema")},
                batch_size=[n],
                device=device,
            )
        times = t[:, None] + torch.arange(self.length, device=device)
        return TensorDict(
            {
                "state": data["state"][b[:, None], times],
                "action": data["action"][b[:, None], times],
                "sim_ctx": torch.empty(n, self.length, 0, device=device),
            },
            batch_size=[n, self.length],
            device=device,
        )


class _CudaImagination(base.Imagination):
    def __init__(self, task, replay, batch, device):
        # WalkingRepresentation derives scales from CPU reference tensors.
        super().__init__(task, replay, batch)
        self.task = deepcopy(task).to(device)
        self.representation.to(device)
        self.dynamics.to(device)
        self.device = device

    def reset(self, start):
        # MultiEncoderAE allocates an auxiliary loss on the TensorDict's device.
        return super().reset(start).to(self.device)

    def step(self, action):
        obs, reward, done, extras = super().step(action)
        return obs.to(self.device), reward, done, extras


def _adam(module, lr, betas, capture):
    # Match the CPU experiment's all-parameter Adam and per-network betas.
    device = next(module.parameters()).device
    rate = torch.tensor(lr, device=device) if capture else lr
    return [torch.optim.Adam(module.parameters(), lr=rate, betas=betas, fused=True, capturable=capture)]


class TrackingSuperMimic(base.TrackingSuperMimic):
    """Official differentiated rollout and actor-critic updates on CUDA."""

    def __init__(self, actor, env, steps, lr, noise, horizon=12, batch=128, *, capture=False):
        self.device = _device(actor)
        self.actor, self.env, self.steps = actor, env, steps
        self.noise, self.horizon, self.batch = noise, horizon, batch
        self.capture = capture
        self.replay = _CudaReplay(65536, env.n * steps, 6, horizon)
        self.wm = _CudaImagination(env.task, self.replay, batch, self.device)
        self.world = base.WorldModelLearner(
            self.wm.dynamics,
            self.wm.representation,
            base.WorldModelLearnerCfg(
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
            device=str(self.device),
        )
        self.world.optimizers = _adam(self.wm.dynamics, self.world.cfg.lr, (0.9, 0.999), capture)
        self.world._compiled_rollout = self.world._rollout
        self.world._compiled_compute_losses = self.world._compute_losses
        self.world._compiled_represent = self.wm.representation.represent
        critic = base.build_mlp(CRITIC, (128, 64), 1).to(self.device)
        cfg = base.ActorCriticPolicyLearnerCfg(
            lr=lr, noise=noise, batch_size=batch, horizon=horizon, gamma=0.99, lam=0.95
        )
        self.policy = base.ActorCriticPolicyLearner(actor, critic, self.wm, cfg, device=str(self.device))
        self.policy._rollout_actor = actor
        self.policy.actor_optimizers = _adam(actor, lr, (0.9, cfg.beta2), capture)
        self.policy.critic_optimizers = _adam(critic, 4e-4, (0.9, 0.999), capture)
        if not capture:
            # The upstream wrappers otherwise capture on their fourth call.
            self.world._captured_update = self.world._update_from
            self.policy._captured_update = self.policy._update_from
        self.iteration = 0

    def update(self):
        self.iteration += 1
        self.actor.eval()
        env = self.env
        transitions, rewards = [], []
        with torch.no_grad():
            for _ in range(self.steps):
                action = self.actor(env.observe().to(self.device))
                action = action + self.noise * torch.randn_like(action)
                record = dict(state=env.s, tick=env.tick, history=env.history, prev=env.prev, ema=env.ema)
                reward, _, _, board, _ = env.step(action.cpu())
                record["action"] = torch.from_numpy(board).float()
                transitions.append(record)
                rewards.append(reward.mean())
            # Transfer each field once per block, including the actual projected commands.
            data = {k: torch.stack([r[k] for r in transitions], 1).to(self.device) for k in transitions[0]}
            self.replay.append(data)
            self.world.update_normalization(data["state"], data["action"])
        cfg = self.world.cfg
        for _ in range(3 if self.iteration <= 4 else 1):
            stats = self.world.update(self.replay.sample(cfg.batch_size) for _ in range(cfg.num_batches))
        imagined = 0
        if self.iteration > 4:
            # Captured updates share a CUDA pool. Preserve stats before the next replay.
            stats = {k: v.clone() for k, v in stats.items()} if self.capture else dict(stats)
            stats.update(self.policy.update())
            imagined = self.batch * self.horizon
        out = {k: float(v) for k, v in stats.items()}
        out["reward"] = float(torch.stack(rewards).mean() * 50)
        if not all(math.isfinite(v) for v in out.values()):
            raise ValueError("Nonfinite SuperMimic metrics")
        return out, imagined
