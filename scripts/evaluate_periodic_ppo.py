"""Paired, ten-second local Isaac walking evaluation for the periodic PPO study.

Each condition uses exactly the first rollout of 64 environments from each
of two resets.  The deterministic actor emits standard firmware-ordered joint
actions through the same adapter used in training.  A trace of environment 0
from the first reset includes the terminal state before Isaac auto-resets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import traceback
from pathlib import Path

from train_ppo import ROOT, disable_git_imports, write_json
from train_heading_ppo import require_runtime
from evaluate_heading_ppo import sha256

DEFAULT_RUN = ROOT / "runs/codex_periodic_ppo_20261207"
EVAL_SEEDS = (35042, 36042)
CONDITIONS = ("nominal", "randomized")
TRAIN_SEEDS = (42, 43, 44)
NUM_ENVS = 256
FIRST_N = 64
SECONDS = 10.
STAT_FIELDS = (
    "return", "forward_m", "mean_speed_m_s", "speed_rmse_m_s", "heading_rms_deg",
    "abs_final_yaw_deg", "abs_lateral_displacement_m", "joint_acceleration_rms_rad_s2",
    "target_acceleration_rms_rad_s2", "target_rate_rms_rad_s",
    "fell", "outside", "invalid", "duration_s",
)
FLAGS = {"fell", "outside", "invalid", "timeout"}


def file_id(arm, seed):
    return arm if arm == "C" else f"{arm}_seed{seed}"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_trace(out, arm, seed, condition, episodes):
    """Independently check the first assigned episode against its measured states."""
    import numpy as np
    sample = next(r for r in episodes if int(r["evaluation_seed"]) == EVAL_SEEDS[0] and int(r["env_id"]) == 0)
    with np.load(out / "traces" / f"{file_id(arm, seed)}_{condition}.npz") as trace:
        times = trace["time_s"]
        if int(sample["control_steps"]) != len(times) - 1 or not np.allclose(np.diff(times), 0.02):
            raise RuntimeError("Trace length or sampling interval differs from the rollout")
        q = trace["root_quat_w"][1:].astype(float)
        yaw = np.arctan2(2 * (q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1 - 2 * (q[:, 2]**2 + q[:, 3]**2))
        def rms(data):
            return np.sqrt(np.mean(np.square(data)))
        metrics = {
            "forward_m": trace["root_pos_w"][-1, 0] - trace["root_pos_w"][0, 0],
            "speed_rmse_m_s": rms(trace["root_lin_vel_w"][1:, 0] - 0.1),
            "heading_rms_deg": np.degrees(rms(yaw)),
            "joint_acceleration_rms_rad_s2": rms(np.diff(trace["joint_vel"], axis=0) / .02),
            "target_rate_rms_rad_s": rms(np.diff(trace["targets_rad"], axis=0) / .02),
        }
        if len(times) >= 3:
            metrics["target_acceleration_rms_rad_s2"] = rms(np.diff(trace["targets_rad"], n=2, axis=0) / .02**2)
        for metric, measured in metrics.items():
            if not np.isclose(float(sample[metric]), measured, rtol=5e-5, atol=1e-5):
                raise RuntimeError(f"{arm} ({condition}) {metric} disagrees with measured rollout")


def aggregate(out):
    paths = sorted((out / "cases").glob("*.csv"))
    rows = [r for f in paths for r in read_csv(f)]
    if not rows:
        return
    keys = set()
    cases = {}
    for r in rows:
        ident = (r["arm"], r["training_seed"], r["condition"])
        key = (*ident, r["evaluation_seed"], r["env_id"])
        if key in keys:
            raise RuntimeError(f"Duplicate paired test episode {key}")
        keys.add(key)
        cases.setdefault(ident, []).append(r)
    write_csv(out / "episodes.csv", rows)
    seeds = []
    for (arm, training_seed, condition), parts in cases.items():
        expected = FIRST_N * len(EVAL_SEEDS)
        if len(parts) != expected:
            raise RuntimeError(f"Incomplete condition for {arm}, seed {training_seed}: {len(parts)}")
        check_trace(out, arm, training_seed, condition, parts)
        row = dict(arm=arm, training_seed=training_seed, condition=condition, episodes=len(parts))
        for field in STAT_FIELDS:
            row[field] = statistics.mean(float(r[field]) for r in parts)
        seeds.append(row)
    write_csv(out / "seed_summary.csv", seeds)
    summary = []
    for arm, condition in sorted(set((r["arm"], r["condition"]) for r in seeds)):
        group = [r for r in seeds if r["arm"] == arm and r["condition"] == condition]
        row = dict(arm=arm, condition=condition,
                   training_seeds=len(group) if arm != "C" else 0,
                   episodes=sum(r["episodes"] for r in group))
        for field in STAT_FIELDS:
            values = [r[field] for r in group]
            row[field] = statistics.mean(values)
            row[field + "_train_seed_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(row)
    write_csv(out / "summary.csv", summary)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--arms", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    p.add_argument("--train-seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
    p.add_argument("--aggregate-only", action="store_true")
    return p.parse_args()


def make_env_class():
    import torch
    import xml.etree.ElementTree as ET
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.utils.math import quat_apply
    from sesame_rl.heading_environment import SesameHeadingEnv

    class TraceEnv(SesameHeadingEnv):
        def _setup_scene(self):
            super()._setup_scene()
            self.contacts = ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_.*/Robot/.*", update_period=0.,
                history_length=0, track_air_time=False, debug_vis=False,
            ))
            self.scene.sensors["evaluation_contacts"] = self.contacts

        def __init__(self, cfg):
            self.capture = False
            super().__init__(cfg)
            self.foot_names = ["r3_foot", "r4_foot", "l3_foot", "l4_foot"]
            xml = ET.parse(ROOT / "assets/isaac/sesame/import_source/sesame.urdf").getroot()
            parents, offsets = [], []
            for name in self.foot_names:
                fixed = next(j for j in xml.findall("joint") if j.find("child").get("link") == name)
                parents.append(fixed.find("parent").get("link"))
                offsets.append([float(x) for x in fixed.find("origin").get("xyz").split()])
            self.contact_indices = [self.contacts.body_names.index(name) for name in parents]
            self.foot_parent_ids = [self.robot.body_names.index(name) for name in parents]
            self.offsets = torch.tensor(offsets, device=self.device)
            self.frames = []

        def record(self, initial=False):
            data = self.robot.data
            poses = data.body_link_state_w[0, self.foot_parent_ids]
            foot_pos = poses[:, :3] + quat_apply(poses[:, 3:7], self.offsets) - self.scene.env_origins[0]
            # Distal links include the shin and toe collision shapes. Requiring
            # the sole to be near the known flat floor reduces shin-only false positives.
            force = torch.zeros(4, device=self.device) if initial else self.contacts.data.net_forces_w[0,self.contact_indices,2]
            contact = (force > .01) & (foot_pos[:, 2] <= .007 + self.cfg.contact_offset)
            self.frames.append(torch.cat((
                data.root_pos_w[0] - self.scene.env_origins[0],
                data.root_quat_w[0], data.root_lin_vel_w[0], data.root_ang_vel_w[0],
                data.joint_pos[0,self.firmware_joint_ids], data.joint_vel[0,self.firmware_joint_ids],
                self._targets[0], self._actions[0], data.applied_torque[0,self.firmware_joint_ids],
                foot_pos.flatten(), force, contact.float(),
            )).detach())

        def _get_rewards(self):
            reward = super()._get_rewards()
            if self.capture:
                self.record()
            return reward

        def save_trace(self, path, seed):
            import numpy as np
            frame = torch.stack(self.frames).cpu().numpy()
            limits = [3,7,10,13,21,29,37,45,53,65,69]
            (pos, quat, linear, angular, q, dq, targets, u, torque, feet, force, contact) = np.split(frame, limits, axis=1)
            n = len(frame)
            np.savez_compressed(
                path, time_s=np.arange(n)*self.step_dt, root_pos_w=pos, root_quat_w=quat,
                root_lin_vel_w=linear, root_ang_vel_w=angular, joint_pos=q, joint_vel=dq,
                targets_rad=targets, applied_actions=u, joint_torque_Nm=torque,
                foot_names=np.array(self.foot_names), foot_pos_w=feet.reshape(n,4,3),
                foot_link_force_z_N=force, foot_contact=contact.astype(bool),
                contact_valid=np.arange(n) > 0, joint_names=np.array(self.firmware_joint_names),
                evaluation_seed=seed, env_id=0,
            )

    return TraceEnv


def pair_initial(env, ids, out, condition, seed):
    env.verify_domain_parameters(env_ids=ids)
    data = env.robot.data
    snapshot = {
        "root_state_w": data.root_state_w[ids].cpu().tolist(),
        "joint_pos": data.joint_pos[ids].cpu().tolist(),
        "joint_vel": data.joint_vel[ids].cpu().tolist(),
        "domain": env.get_domain_snapshot(env_ids=ids),
    }
    # Preserve the full deposited batch of physical reset states and parameters.
    path = out/"paired_resets"/f"{condition}_{seed}.json"
    if path.exists():
        if json.loads(path.read_text()) != snapshot:
            raise ValueError(f"Initial state or dynamics differ from paired rollout: {path}")
    else:
        write_json(path, snapshot)
    return sha256(path)


def load_actor(env, mapper, arm, folder):
    import torch
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict
    if arm == "C":
        return None, None
    result = json.loads((folder/"result.json").read_text())
    if result["status"] != "completed" or result["environment_transitions_total"] != 2_048_000:
        raise ValueError(f"Expected completed final-budget training in {folder}")
    checkpoint = folder/"final.pt"
    checksum = sha256(checkpoint)
    if checksum != result["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {folder}")
    config = json.loads((folder/"ppo_config.json").read_text())
    kwargs = dict(config["policy"])
    if kwargs.pop("class_name") != "ActorCritic":
        raise ValueError("Unsupported actor architecture")
    obs = mapper.actor_input(torch.zeros(env.num_envs,36,device=env.device), env.episode_length_buf)
    td = TensorDict({"policy":obs},batch_size=[env.num_envs],device=env.device)
    with torch.device(env.device):
        actor = ActorCritic(td, config["obs_groups"], 8, **kwargs).to(env.device)
    actor.load_state_dict(torch.load(checkpoint,map_location=env.device,weights_only=False)["model_state_dict"])
    actor.eval()
    return actor, checksum


def evaluate(env, mapper, actor, seed, arm, training_seed, condition, out):
    import torch
    from tensordict import TensorDict
    env.set_domain_randomization(condition == "randomized")
    obs, _ = env.reset(seed=seed)
    env.episode_records.clear()
    pair_hash = pair_initial(env, list(range(FIRST_N)), out, condition, seed)
    env.frames.clear()
    env.capture = seed == EVAL_SEEDS[0]
    if env.capture:
        env.record(initial=True)
    seen, rows = set(), []
    zeros = torch.zeros(env.num_envs,8,device=env.device)
    for _ in range(env.max_episode_length+1):
        if actor is None:
            raw = zeros
        else:
            state = mapper.actor_input(obs["policy"], env.episode_length_buf)
            td = TensorDict({"policy":state},batch_size=[env.num_envs],device=env.device)
            raw = actor.act_inference(td)
        actions = mapper.joint_actions(raw, env.episode_length_buf)
        if not torch.isfinite(actions).all():
            raise ValueError(f"Nonfinite final joint action in {arm}")
        obs, _, _, _, _ = env.step(actions)
        while env.episode_records:
            r = env.episode_records.popleft()
            i = int(r["env_id"])
            if i >= FIRST_N or i in seen:
                continue
            seen.add(i)
            study = r["study_metrics"]
            rows.append(dict(
                arm=arm, training_seed="" if arm == "C" else training_seed, condition=condition,
                evaluation_seed=seed, env_id=i, return_value=r["return"],
                forward_m=r["distance_x_m"], mean_speed_m_s=r["avg_speed_m_s"],
                speed_rmse_m_s=study["velocity_x_rmse_m_s"],
                heading_rms_deg=math.degrees(study["heading_rms_rad"]),
                abs_final_yaw_deg=abs(math.degrees(r["final_heading_yaw_rad"])),
                abs_lateral_displacement_m=abs(r["lateral_displacement_m"]),
                joint_acceleration_rms_rad_s2=study["actual_joint_acceleration_rms_rad_s2"],
                target_acceleration_rms_rad_s2=study["applied_target_acceleration_rms_rad_s2"],
                target_rate_rms_rad_s=study["applied_target_rate_rms_rad_s"],
                fell=int(r["fell"]), outside=int(r["out_of_bounds"]), invalid=int(r["invalid_state"]),
                timeout=int(r["timeout"]), duration_s=r["duration_s"], control_steps=study["samples"],
                initial_batch_sha256=pair_hash,
            ))
            if i == 0 and env.capture:
                if len(env.frames) != study["samples"]+1:
                    raise RuntimeError("Trace excludes part of the first episode")
                path=out/"traces"/f"{file_id(arm,training_seed)}_{condition}.npz"
                env.save_trace(path, seed)
                env.capture = False
        if len(seen) == FIRST_N:
            break
    if len(seen) != FIRST_N:
        raise RuntimeError("An assigned environment did not complete its first episode")
    for row in rows:
        row["return"] = row.pop("return_value")
    return sorted(rows,key=lambda row:row["env_id"])


def main():
    args = parse_args()
    run = args.run.resolve()
    out = run / "evaluation"
    if args.aggregate_only:
        aggregate(out)
        return
    for sub in ["cases","traces","paired_resets"]:
        (out/sub).mkdir(parents=True,exist_ok=True)
    runtime = ROOT/".runtime"/"periodic_ppo_evaluation"
    for key,sub in [("XDG_CACHE_HOME","cache"),("XDG_CONFIG_HOME","config"),("XDG_DATA_HOME","data"),("CUDA_CACHE_PATH","cuda_cache")]:
        p = runtime/sub
        p.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(p)
    require_runtime()
    disable_git_imports()
    import torch
    from isaaclab.app import AppLauncher
    sys.argv=[sys.argv[0]]
    app = AppLauncher(headless=True,device="cuda:0",kit_args=f"--portable-root {runtime}/kit --/log/file={out}/kit_{os.getpid()}.log --/app/settings/persistent=false --/app/telemetry/enabled=false --/renderer/multiGpu/enabled=false").app
    env=None
    succeeded=False
    try:
        import warp as wp
        wp.config.kernel_cache_dir = str(runtime/"warp_cache")
        from sesame_rl.heading_environment import make_heading_env_cfg
        from sesame_rl.periodic_policy import PeriodicActionMap
        ref = run/"reference/periodic_reference.json"
        protocol = dict(backend="local Isaac Sim PhysX / SesameHeadingEnv",
                        scoring="Local heading reward and rollout. Instructor scoring interface is not available in this checkout.",
                        seconds=SECONDS, dt_s=.02, envs=NUM_ENVS, first_envs=FIRST_N,
                        eval_seeds=list(EVAL_SEEDS), command_world_x_m_s=.10,
                        reference_sha256=sha256(ref),
                        preselected_video="evaluation seed 35042, env 0; first episode including terminal state",
                        foot_contact_measure="Measured distal-link vertical net contact force > 0.01 N AND measured toe sphere bottom <= configured PhysX contact offset. Toe and shin share a rigid body. Initial frame has no valid contact sample.",
                        training_seeds=list(TRAIN_SEEDS), trainable_arms=list("ABD"),
                        mean_method="Average held-out episodes within each training seed, then average training seeds equally. C has no training seed.",
                        environment_source_sha256={p:sha256(ROOT/p) for p in (
                            "sesame_rl/environment.py","sesame_rl/dr_environment.py","sesame_rl/heading_environment.py",
                            "sesame_rl/study_environment.py","sesame_rl/periodic_policy.py")})
        spec=out/"protocol.json"
        if spec.exists() and json.loads(spec.read_text())!=protocol:
            raise RuntimeError("Evaluation protocol changed across batches")
        write_json(spec,protocol)
        cfg=make_heading_env_cfg(num_envs=NUM_ENVS,seed=EVAL_SEEDS[0],episode_length_s=SECONDS)
        cfg.command_forward_m_s=.10
        cfg.action_rate_penalty_scale=.08
        cfg.robot.spawn.activate_contact_sensors=True
        env=make_env_class()(cfg)
        write_json(out/"environment_config.json",cfg.to_dict())
        with torch.inference_mode():
            for arm in args.arms:
                mapper=PeriodicActionMap.from_file(ref,arm).to(env.device)
                for training_seed in ((None,) if arm=="C" else args.train_seeds):
                    name=file_id(arm,training_seed)
                    actor,ck_hash=load_actor(env,mapper,arm,run/"training"/name)
                    for condition in CONDITIONS:
                        path=out/"cases"/f"{name}_{condition}.csv"
                        if path.exists():
                            prev=read_csv(path)
                            if len(prev)!=FIRST_N*len(EVAL_SEEDS) or prev[0]["checkpoint_sha256"] != (ck_hash or ""):
                                raise RuntimeError(f"Invalid existing case {path}")
                            continue
                        rows=[]
                        for seed in EVAL_SEEDS:
                            rows.extend(evaluate(env,mapper,actor,seed,arm,training_seed,condition,out))
                        for r in rows: r["checkpoint_sha256"]=ck_hash or ""
                        write_csv(path,rows)
                        aggregate(out)
                        print("PERIODIC_EVAL",name,condition,len(rows),statistics.mean(r["return"] for r in rows),flush=True)
        succeeded=True
    finally:
        timer=threading.Timer(12.,lambda:os._exit(0 if succeeded else 1))
        timer.daemon=True
        timer.start()
        if env is not None:
            env.close()
        app.close(wait_for_replicator=False)
        timer.cancel()


if __name__=="__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
