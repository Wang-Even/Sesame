"""Reproduce or verify the three trained arms of the periodic-reference experiment.

    python scripts/run_periodic_ppo.py --study-dir runs/my_replication \
        --reference runs/codex_periodic_ppo_20261207/reference/periodic_reference.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONDA = Path("/home/ubuntu/miniforge3/bin/conda")
ARMS = ("A", "B", "D")
SEEDS = (42, 43, 44)
UPDATES = 250
ROLLOUT_SIZE = 256 * 32


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def command(conda, arm, seed, study, reference):
    cmd = [
        str(conda), "run", "-n", "env_isaaclab", "--no-capture-output",
        "python", "-u", str(ROOT / "scripts/train_ppo_motion_study.py"),
        "--experiment", "baseline", "--seed", str(seed),
        "--run-dir", str(study / "training" / f"{arm}_seed{seed}"),
    ]
    if arm in ("B", "D"):
        cmd.extend(["--periodic-arm", arm, "--reference", str(reference)])
    return cmd


def verify(study, arms, seeds, reference):
    audit = []
    reference_sha = digest(reference)
    expected_steps = [ROLLOUT_SIZE * i for i in range(1, UPDATES + 1)]
    for seed in seeds:
        shared_records = set()
        phase_networks = set()
        for arm in arms:
            folder = study / "training" / f"{arm}_seed{seed}"
            record = read_json(folder / "result.json")
            if record["status"] != "completed" or record["environment_transitions_total"] != expected_steps[-1]:
                raise ValueError(f"Incomplete training in {folder}")
            if record["reload_max_abs_action_error"] != 0 or record["checkpoint_sha256"] != digest(folder / "final.pt"):
                raise ValueError(f"Final checkpoint verification failed for {folder}")
            common = record["initial_network_sha256"]
            if arm in ("B", "D"):
                if record.get("periodic_arm") != arm or record.get("reference_sha256") != reference_sha:
                    raise ValueError(f"Incorrect reference or treatment in {folder}")
                common = record["common_36d_initial_network_sha256"]
                phase_networks.add(record["initial_network_sha256"])
            shared_records.add((
                common, record["initial_condition_sha256"], digest(folder / "environment_config.json"),
                digest(folder / "ppo_config.json"), digest(folder / "reward_config.json"),
            ))
            steps = [json.loads(line)["environment_transitions"]
                     for line in (folder / "training.jsonl").read_text().splitlines()]
            if steps != expected_steps:
                raise ValueError(f"Incomplete training curve in {folder}")
            audit.append({
                "arm": arm,
                "seed": seed,
                "common_initial_weight_sha256": common,
                "initial_physics_sha256": record["initial_condition_sha256"],
                "final_weight_sha256": record["checkpoint_sha256"],
                "transitions": record["environment_transitions_total"],
            })
        if len(shared_records) != 1 or len(phase_networks) > 1:
            raise ValueError(f"Paired initialization or task configuration mismatch for seed {seed}")
    retries = []
    for path in sorted((study / "interrupted_attempts").glob("*/interruption.json")):
        attempt = read_json(path)
        partial = read_json(path.parent / "result.json")
        folder = study / "training" / Path(partial["run_dir"]).name
        retry = read_json(folder / "result.json")
        if any(partial[k] != retry[k] for k in ("train_seed", "initial_network_sha256", "initial_condition_sha256")):
            raise ValueError(f"Restart used a different initialization in {folder}")
        rows = [json.loads(line) for line in (path.parent / "training.jsonl").read_text().splitlines()]
        if len(rows) != attempt["completed_updates"]:
            raise ValueError(f"Interrupted attempt has inconsistent update count in {path.parent}")
        retries.append({
            "attempt": path.parent.name,
            "completed_updates": attempt["completed_updates"],
            "logged_transitions_excluded_from_final_models": attempt["completed_updates"] * ROLLOUT_SIZE,
            "logged_collection_and_update_seconds": sum(row["collection_seconds"] + row["update_seconds"] for row in rows),
            "reason": attempt["signal"],
        })
    return {"verified_models": audit, "reference_sha256": reference_sha, "excluded_attempts": retries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--conda", type=Path, default=shutil.which("conda") or DEFAULT_CONDA)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    study = args.study_dir.resolve()
    reference = study / "reference" / "periodic_reference.json"
    if not args.verify_only:
        reference.parent.mkdir(parents=True, exist_ok=True)
        if args.reference and args.reference.resolve() != reference:
            if reference.exists() and digest(reference) != digest(args.reference):
                raise ValueError("Destination already uses a different reference")
            if not reference.exists():
                shutil.copyfile(args.reference, reference)
        if not reference.exists():
            parser.error("Pass --reference or populate the study's reference/periodic_reference.json")
        env = {**os.environ, "CONDA_NO_PLUGINS": "true", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        for seed in args.seeds:
            for arm in args.arms:
                folder = study / "training" / f"{arm}_seed{seed}"
                if (folder / "result.json").exists():
                    if read_json(folder / "result.json").get("status") == "completed":
                        continue
                    raise FileExistsError(f"Existing active or incomplete run in {folder}")
                with (study / f"train_{arm}_seed{seed}.log").open("w") as log:
                    subprocess.run(command(args.conda, arm, seed, study, reference), check=True,
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    audit = verify(study, args.arms, args.seeds, reference)
    report = json.dumps(audit, indent=2)
    if set(args.arms) == set(ARMS) and set(args.seeds) == set(SEEDS):
        (study / "training_audit.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
