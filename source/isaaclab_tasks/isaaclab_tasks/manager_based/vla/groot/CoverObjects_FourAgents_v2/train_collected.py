"""Aggregate existing successes, audit all 40, convert, and train eight server policies."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from collections import Counter

from .collect_and_train import PI_PYTHON, process_identity
from .convert_dataset import file_hash
from .dataset_contract import validate_dataset, validate_manifest
from .paths import RUN_ROOT, SERVER_REPO, GROOT_PYTHON, artifact_path, configure_caches
from .task_contract import AGENTS, SCHEMA, FPS, STATE_DIM, ACTION_DIM, TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE


def validate_inventory_metadata(entries, metadata):
    """Validate independently recorded metadata, not the inventory's claimed totals."""
    if len(entries) != 40 or len(metadata) != 40:
        raise ValueError("Training requires 40 distinct full successes: 20 rectangle and 20 cylinder")
    episodes, profiles = [], []
    for entry, meta in zip(entries, metadata):
        for key in ("episode_id", "shape", "spawn_seed", "source_sha256", "frames"):
            if entry.get(key) != meta.get(key) or key not in meta:
                raise ValueError(f"Inventory and episode metadata disagree: {key}")
        if (meta.get("schema") != SCHEMA or meta.get("fps") != FPS
                or meta.get("object_attachment") is not False
                or meta.get("action_representation") != "relative_ee_cartesian_axis_angle_10hz"
                or meta.get("action_label_source") != "executed_relative_ee_command"
                or meta.get("joint_label_source") is not None
                or meta.get("result", {}).get("object_scale") != 1.0
                or meta.get("result", {}).get("task_success_measured") is not True):
            raise ValueError("Inventory includes an unsupported or partial episode")
        profiles.append({"initialization": meta.get("initialization"),
                         "control_configuration": meta.get("control_configuration"),
                         "object_scale": meta.get("result", {}).get("object_scale")})
        episodes.append({key: meta[key] for key in
                         ("episode_id", "shape", "spawn_seed", "source_sha256", "success", "dispatch_verified")}
                        | {"split": "train"})
    if any(not profile["initialization"] or not profile["control_configuration"]
           or profile["object_scale"] != 1.0
           or profile != profiles[0] for profile in profiles):
        raise ValueError("All episodes must share the same initialization and actuator profile")
    if Counter(row["shape"] for row in episodes) != Counter(
            dict.fromkeys(TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE)):
        raise ValueError("Training inventory must contain exactly 20 rectangle and 20 cylinder episodes")
    for key in ("episode_id", "source_sha256"):
        if len({row[key] for row in episodes}) != len(episodes):
            raise ValueError(f"Duplicate inventory identity: {key}")
    if len({(row["shape"], row["spawn_seed"]) for row in episodes}) != len(episodes):
        raise ValueError("Duplicate inventory shape/spawn seed")
    if any(row.get("success") is not True or row.get("dispatch_verified") is not True for row in episodes):
        raise ValueError("Inventory contains an unverified episode")
    return dict(episodes=episodes, environment_profile=profiles[0])


def load_inventory(path):
    path = artifact_path(path)
    raw = path.read_bytes()
    entries = json.loads(raw).get("episodes", [])
    # Reject incomplete collections before creating logs, datasets or checkpoints.
    if len(entries) != 40:
        raise ValueError("Training requires 40 distinct full successes: 20 rectangle and 20 cylinder")
    sources = [artifact_path(entry["source"]) for entry in entries]
    if len(set(sources)) != 40:
        raise ValueError("Repeated raw episode directories")
    metadata, hashes = [], []
    for entry, source in zip(entries, sources):
        content = (source / "episode.json").read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if entry.get("metadata_sha256", digest) != digest:
            raise ValueError("Episode metadata changed after the inventory was written")
        metadata.append(json.loads(content))
        hashes.append(digest)
    validate_inventory_metadata(entries, metadata)
    return sources, hashes, hashlib.sha256(raw).hexdigest()


def verify_training_outputs(dataset_digest, groot, pi, pi_steps):
    """Require final training steps and nonempty weights for all eight policies."""
    groot_record = json.loads((groot / "training_complete.json").read_text())
    schedule = {row["agent"]: row for row in json.loads((groot / "schedule.json").read_text())}
    if (groot_record.get("dataset_manifest_sha256") != dataset_digest
            or set(groot_record.get("checkpoints", {})) != set(AGENTS) or set(schedule) != set(AGENTS)):
        raise ValueError("Missing GR00T agents or mismatched training dataset")
    verified = {"groot": {}, "pi05": {}}
    for agent in AGENTS:
        checkpoint = artifact_path(groot_record["checkpoints"][agent])
        if not checkpoint.is_relative_to(groot / agent):
            raise ValueError("Unexpected GR00T checkpoint location")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state.get("global_step") != schedule[agent]["steps"] or not (checkpoint / "config.json").is_file():
            raise ValueError("GR00T training did not reach its scheduled final step")
        index = checkpoint / "model.safetensors.index.json"
        files = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not files:
            raise ValueError("Empty GR00T weight index")
        for relative in files:
            weights = artifact_path(checkpoint / relative)
            if not weights.is_relative_to(groot / agent) or not weights.is_file() or weights.stat().st_size == 0:
                raise ValueError("Missing GR00T weight shard")
        verified["groot"][agent] = str(checkpoint)
        record = json.loads((pi / f"{agent}_training_complete.json").read_text())
        checkpoint = artifact_path(record["checkpoint"])
        if (record.get("agent") != agent or record.get("completed") is not True
                or record.get("steps") != pi_steps or record.get("dataset_manifest_sha256") != dataset_digest
                or not checkpoint.is_relative_to(pi / agent) or checkpoint.name != str(pi_steps - 1)):
            raise ValueError("Missing PI0.5 completion or incorrect final step/dataset")
        for directory in ("params", "assets"):
            if not any(path.is_file() and path.stat().st_size for path in (checkpoint / directory).rglob("*")):
                raise ValueError("Empty PI0.5 checkpoint parameters/assets")
        verified["pi05"][agent] = str(checkpoint)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 4), default=4)
    parser.add_argument("--groot-epochs", type=int, default=10)
    parser.add_argument("--pi-steps", type=int, default=24000)
    parser.add_argument("--handoff-plan", help="Captured exact owned GPU4 Qwen retirement plan")
    parser.add_argument("--collection-runs", nargs="+", help="Explicit collectors to drain before retiring Qwen")
    parser.add_argument("--dry-run", action="store_true", help="Check counts/metadata and paths only; no media audit or writes")
    args = parser.parse_args()
    if not args.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_name):
        raise ValueError("Run name must be a simple identifier")
    if min(args.groot_epochs, args.pi_steps) < 1:
        raise ValueError("Positive training limits are required")
    if bool(args.handoff_plan) != bool(args.collection_runs):
        raise ValueError("Handoff requires both an ownership plan and explicit collector runs")
    if args.collection_runs and (len(set(args.collection_runs)) != len(args.collection_runs) or any(
            not run or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run)
            for run in args.collection_runs)):
        raise ValueError("Collector run names must be unique simple identifiers")
    sources, metadata_hashes, inventory_digest = load_inventory(args.inventory)
    logs = artifact_path(RUN_ROOT / "logs" / args.run_name)
    evaluation = artifact_path(RUN_ROOT / "evaluations" / args.run_name)
    dataset = artifact_path(RUN_ROOT / "datasets/lerobot" / args.run_name)
    checkpoints = artifact_path(RUN_ROOT / "checkpoints" / args.run_name)
    if any(path.exists() for path in (logs, evaluation, dataset, dataset.with_name(dataset.name + ".partial"), checkpoints)):
        raise FileExistsError("Use a fresh run name; existing runs are preserved")
    if args.dry_run:
        print(json.dumps(dict(inventory_sha256=inventory_digest, joint_episodes=40,
            full_media_audit_performed=False, dataset=str(dataset), checkpoints=str(checkpoints), gpu=args.gpu)))
        return
    configure_caches()
    logs.mkdir(parents=True, exist_ok=False)
    evaluation.mkdir(parents=True, exist_ok=False)
    state = dict(owner=process_identity(os.getpid()), phase="auditing", configuration=vars(args),
                 inventory_sha256=inventory_digest, sources=list(map(str, sources)), audited=0,
                 completed=False, training_started=False, worker=None)
    groot_package = SERVER_REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
    pi_package = SERVER_REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05"
    audit_receipts = []
    handoff_plan = None

    def save():
        temporary = logs / "progress.tmp"
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(logs / "progress.json")

    def stopped():
        if (logs / "STOP").exists():
            state.update(phase="stopped", completed=False)
            save()
            return True
        return False

    def run(command, name, *, package=groot_package, gpu=None):
        env = dict(os.environ, PYTHONPATH=str(package), PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE="false")
        with (logs / f"{name}.log").open("x") as log:
            child = subprocess.Popen(list(map(str, command)), cwd=SERVER_REPO, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            state["worker"] = process_identity(child.pid) | {"command": list(map(str, command)), "log": str(logs / f"{name}.log")}
            save()
            code = child.wait()
        state.update(worker=None, last_exit_code=code)
        save()
        if code:
            raise RuntimeError(f"{name} failed with exit {code}; see its server log")

    def collection_handoff():
        if handoff_plan is None:
            return True
        from .training_handoff import poll_handoff
        while not stopped():
            if file_hash(artifact_path(args.handoff_plan)) != state["handoff_plan_sha256"]:
                raise ValueError("Captured Qwen ownership plan changed during handoff")
            collectors = []
            quiesced = True
            for run_name in args.collection_runs:
                directory = artifact_path(RUN_ROOT / "logs" / run_name)
                progress = json.loads((directory / "progress.json").read_text())
                if (progress["configuration"].get("collect_only") is not True
                        or progress["configuration"].get("run_name") != run_name):
                    raise ValueError("Handoff collector configuration changed")
                collectors.append(dict(run=run_name, **{key: progress.get(key)
                    for key in ("phase", "owner", "worker")}))
                quiesced = quiesced and (directory / "STOP").is_file()
            handoff = poll_handoff(audits=audit_receipts, collectors=collectors, plan=handoff_plan,
                                   launchers_quiesced=quiesced, previous=state.get("handoff"))
            state.update(phase=handoff["phase"], handoff=handoff)
            save()
            if handoff["phase"] == "handoff_complete":
                return True
            if handoff["phase"] == "identity_mismatch":
                raise RuntimeError("Qwen ownership changed; no replacement process was signalled")
            time.sleep(15)
        return False

    def training_memory():
        from .training_handoff import training_memory_status
        while not stopped():
            try:
                value = subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
                    "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True, timeout=10)
                gpu_uuid, free = next(csv.reader(value.splitlines(), skipinitialspace=True))
                processes = subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
                    "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True, timeout=10)
                rows = [dict(gpu=args.gpu, pid=int(pid), used_mib=int(used) if used.isdigit() else None)
                    for uuid, pid, used in csv.reader(processes.splitlines(), skipinitialspace=True) if uuid == gpu_uuid]
                memory = training_memory_status(gpu=args.gpu, free_mib=int(free), processes=rows, owned_pids=set())
            except (subprocess.SubprocessError, ValueError, StopIteration) as error:
                state.update(phase="waiting_for_gpu_observation", gpu_observation_error=str(error))
                save()
                time.sleep(15)
                continue
            state.update(phase=memory["phase"], training_gpu_free_mib=memory["free_mib"], gpu_memory=memory)
            state.pop("gpu_observation_error", None)
            save()
            if memory["phase"] == "training_gpu_ready":
                return True
            time.sleep(30)
        return False

    save()
    try:
        if args.handoff_plan:
            plan_path = artifact_path(args.handoff_plan)
            plan_content = plan_path.read_bytes()
            handoff_plan = json.loads(plan_content)
            state["handoff_plan_sha256"] = hashlib.sha256(plan_content).hexdigest()
            save()
        from .audit_raw_episode import audit_episode
        for source, expected_hash in zip(sources, metadata_hashes):
            if stopped():
                return
            audit = audit_episode(source)
            if audit["metadata_sha256"] != expected_hash:
                raise ValueError("Episode metadata changed between inventory validation and full audit")
            with (evaluation / f"raw_audit_{state['audited']:02d}.json").open("x") as output:
                json.dump(audit, output, indent=2)
            state["audited"] += 1
            audit_receipts.append(audit)
            save()
        # Bind conversion to precisely the inventory and metadata audited above.
        if file_hash(artifact_path(args.inventory)) != inventory_digest or any(
                file_hash(source / "episode.json") != digest for source, digest in zip(sources, metadata_hashes)):
            raise ValueError("The audited input changed before conversion")
        if stopped():
            return
        state["phase"] = "converting"
        save()
        run([PI_PYTHON, "-m", "CoverObjects_FourAgents_v2.convert_dataset", "--output", dataset,
             "--episodes", *sources], "convert")
        _, dataset_digest = validate_dataset(dataset)
        state.update(phase="preparing_pi", dataset_manifest_sha256=dataset_digest)
        save()
        for agent in AGENTS:
            if stopped():
                return
            run([PI_PYTHON, "-m", "CoverObjects_FourAgents_v2.prepare", "--dataset", dataset,
                 "--output", checkpoints / "pi05", "--agent", agent], f"prepare_{agent}", package=pi_package)
        if not collection_handoff() or not training_memory():
            return
        state.update(phase="training_groot", training_started=True)
        save()
        run([GROOT_PYTHON, "-m", "CoverObjects_FourAgents_v2.train", "--dataset", dataset,
             "--output", checkpoints / "groot", "--gpu", args.gpu, "--epochs", args.groot_epochs],
            "train_groot", gpu=args.gpu)
        for agent in AGENTS:
            if not training_memory():
                return
            state.update(phase="training_pi", training_agent=agent)
            save()
            run([PI_PYTHON, "-m", "CoverObjects_FourAgents_v2.train", "--dataset", dataset,
                 "--output", checkpoints / "pi05", "--agent", agent, "--gpu", args.gpu, "--steps", args.pi_steps],
                f"train_pi_{agent}", package=pi_package, gpu=args.gpu)
        _, digest = validate_dataset(dataset)
        if digest != dataset_digest:
            raise ValueError("Dataset changed during training")
        verified = verify_training_outputs(digest, checkpoints / "groot", checkpoints / "pi05", args.pi_steps)
        from .checkpoint_validation import verify_saved_receipt
        smoke_receipts = {"groot": {}, "pi05": {}}
        for backend, python, package in (("groot", GROOT_PYTHON, groot_package),
                                          ("pi05", PI_PYTHON, pi_package)):
            for agent in AGENTS:
                if not training_memory():
                    return
                state.update(phase="validating_policy", validation_backend=backend,
                             validation_agent=agent, policy_validation=smoke_receipts)
                save()
                result = evaluation / f"{backend}_{agent}_smoke.json"
                run([python, "-m", "CoverObjects_FourAgents_v2.smoke_checkpoint",
                     "--training-output", checkpoints / backend, "--dataset", dataset,
                     "--agent", agent, "--gpu", args.gpu, "--result", result],
                    f"smoke_{backend}_{agent}", package=package, gpu=args.gpu)
                verify_saved_receipt(result, backend=backend, agent=agent,
                                     training_output=checkpoints / backend, dataset=dataset)
                smoke_receipts[backend][agent] = dict(result=str(result), sha256=file_hash(result))
                save()
        # Completion binds all eight actual restored policies to unchanged artifacts.
        for backend, agents in smoke_receipts.items():
            for agent, receipt in agents.items():
                result = Path(receipt["result"])
                if file_hash(result) != receipt["sha256"]:
                    raise ValueError("Policy validation receipt changed before completion")
                verify_saved_receipt(result, backend=backend, agent=agent,
                                     training_output=checkpoints / backend, dataset=dataset)
        state.update(phase="complete", completed=True, checkpoints=verified,
                     trained_policy_count=8, validated_policy_count=8,
                     policy_validation=smoke_receipts, task_success_measured=False)
        save()
    except Exception as error:
        state.update(phase="failed", completed=False, error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
