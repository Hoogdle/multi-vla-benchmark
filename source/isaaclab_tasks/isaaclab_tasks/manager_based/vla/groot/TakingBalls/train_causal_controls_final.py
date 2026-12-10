#!/usr/bin/env python3
"""Train TakingBalls GR00T from base with causal binary-control targets."""
from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time


AGENTS = ("north", "south")
MAX_DONE_POSITIVE_WEIGHT = 25.0
DONE_WINDOW_STEPS = 16
EXPECTED_MANIFEST_SHA256 = "5f1ec8007eb30fcfc2bec221c2d6cd3c85976a35792e54f01fcbef4c09e52688"
DENSE_CONTROL_COUNTS = {
    "north": {
        "gripper": {"positive": 55250, "negative": 78588},
        "access_initiation": {"positive": 28792, "negative": 67622},
        "access_release": {"positive_hold": 37371, "negative_release": 53},
    },
    "south": {
        "gripper": {"positive": 35312, "negative": 98526},
        "access_initiation": {"positive": 1013, "negative": 95976},
        "access_release": {"positive_hold": 36797, "negative_release": 52},
    },
}


def committed_checkpoint(path: Path, *, require_head: bool = True) -> bool:
    state_path = path / "trainer_state.json"
    index_path = path / "model.safetensors.index.json"
    single_path = path / "model.safetensors"
    if not state_path.is_file() or not (path / "config.json").is_file() or not (path / "experiment_cfg/metadata.json").is_file():
        return False
    try:
        if int(json.loads(state_path.read_text())["global_step"]) != int(path.name.removeprefix("checkpoint-")):
            return False
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            if not weight_map or any(not (path / name).is_file() for name in set(weight_map.values())):
                return False
            has_head = any(key.startswith("discrete_head.") for key in weight_map)
        elif single_path.is_file():
            from safetensors import safe_open
            with safe_open(single_path, framework="pt", device="cpu") as handle:
                has_head = any(key.startswith("discrete_head.") for key in handle.keys())
        else:
            return False
    except Exception:
        return False
    return has_head or not require_head


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs=2, default=(0, 3))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--official-repo", type=Path, default=Path(_mavla_path('groot', '')))
    parser.add_argument("--official-python", type=Path,
                        default=Path(_mavla_path('groot_python', '')))
    args = parser.parse_args()
    if len(set(args.gpus)) != 2 or any(gpu not in (0, 3, 4) for gpu in args.gpus):
        parser.error("two distinct GPUs from 0, 3, and 4 are required")
    if min(args.epochs, args.batch_size, args.gradient_accumulation_steps) <= 0:
        parser.error("epochs and batch values must be positive")
    effective_batch = args.batch_size * args.gradient_accumulation_steps
    if effective_batch != 32:
        parser.error("the final experiment requires effective batch size 32 per agent")
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_sha256 != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"unexpected immutable dataset manifest: {manifest_sha256}")
    required = {
        "schema": "takingballs_relative_ee_rotvec_final",
        "environment": "TakingBalls_CenterStop",
        "physical_episodes": 40,
        "diffusion_action_dim": 6,
        "dataset_action_dim": 10,
        "cross_phase_and_memory_loss_masking": True,
        "vlm_outputs_in_training_language": False,
    }
    for key, value in required.items():
        if manifest.get(key) != value:
            raise ValueError(f"dataset contract mismatch: {key}={manifest.get(key)!r}")
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parent.parent
    args.output.mkdir(parents=True)
    schedule = []
    for agent, gpu in zip(AGENTS, args.gpus):
        info = json.loads((args.dataset / agent / "meta/info.json").read_text())
        frames = int(info["total_frames"])
        dense_counts = DENSE_CONTROL_COUNTS[agent]
        if (dense_counts["gripper"]["positive"] + dense_counts["gripper"]["negative"] != frames
                or dense_counts["access_initiation"]["positive"]
                + dense_counts["access_initiation"]["negative"]
                + dense_counts["access_release"]["positive_hold"]
                + dense_counts["access_release"]["negative_release"] != frames):
            raise ValueError(f"{agent}: causal-control count contract does not cover every frame")
        steps_per_epoch = math.ceil(frames / effective_batch)
        counts = manifest["agents"][agent]
        done = counts["done_pre_latch_counts"]
        gripper_counts = dense_counts["gripper"]
        gripper_positive_weight = max(
            1.0, gripper_counts["negative"] / gripper_counts["positive"]
        )
        dense_positive = int(manifest["physical_episodes"]) * DONE_WINDOW_STEPS
        dense_negative = int(done["negative"]) - int(manifest["physical_episodes"]) * (
            DONE_WINDOW_STEPS - 1
        )
        if dense_negative <= 0:
            raise ValueError(f"{agent}: dense DONE window leaves no negative samples")
        dense_inverse_weight = dense_negative / dense_positive
        # Access is balanced by the transform within initiation/hold/release
        # regimes, so its global positive multiplier remains one.
        positive_weights = [
            gripper_positive_weight,
            1.0,
            min(dense_inverse_weight, MAX_DONE_POSITIVE_WEIGHT),
        ]
        command = [
            str(args.official_python), "-u", "-m", "TakingBalls.train_discrete_head_bootstrap",
            "--dataset-path", str((args.dataset / agent).resolve()),
            "--output-dir", str((args.output / agent).resolve()),
            "--data-config", f"TakingBalls.dense_controls_data_config:TakingBalls{agent.title()}DenseControlsDataConfig",
            "--batch-size", str(args.batch_size), "--gradient-accumulation-steps",
            str(args.gradient_accumulation_steps), "--max-steps", str(steps_per_epoch * args.epochs),
            "--save-steps", str(steps_per_epoch), "--num-gpus", "1",
            "--base-model-path", "nvidia/GR00T-N1.5-3B", "--no-tune-llm", "--no-tune-visual",
            "--tune-projector", "--tune-diffusion-model", "--learning-rate", "0.0001",
            "--weight-decay", "0.00001", "--warmup-ratio", "0.05",
            "--dataloader-num-workers", "4", "--report-to", "tensorboard",
            "--embodiment-tag", "new_embodiment", "--video-backend", "decord", "--no-resume",
        ]
        schedule.append({"agent": agent, "gpu": gpu, "frames": frames,
                         "steps_per_epoch": steps_per_epoch, "max_steps": steps_per_epoch * args.epochs,
                         "micro_batch": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps,
                         "effective_batch": effective_batch, "positive_weights": positive_weights,
                         "done_candidate_window_steps": DONE_WINDOW_STEPS,
                         "done_dense_positive_count": dense_positive,
                         "done_dense_negative_count": dense_negative,
                         "done_inverse_frequency_weight": dense_inverse_weight,
                         "done_positive_weight_cap": MAX_DONE_POSITIVE_WEIGHT,
                         "done_transition_weight": 1.0,
                         "gripper_causal_window_steps": 16,
                         "gripper_dense_counts": gripper_counts,
                         "gripper_measured_closed_threshold_m": 0.0373,
                         "access_dense_counts": dense_counts,
                         "access_global_positive_weight": 1.0,
                         "access_initiation_positive_weight": min(
                             dense_counts["access_initiation"]["negative"] /
                             dense_counts["access_initiation"]["positive"], 25.0),
                         "access_release_negative_weight": 25.0,
                         "data_config": command[command.index("--data-config") + 1], "command": command})
    (args.output / "schedule.json").write_text(json.dumps(schedule, indent=2))
    (args.output / "provenance.json").write_text(json.dumps({
        "dataset": str(args.dataset.resolve()),
        "dataset_manifest_sha256": manifest_sha256,
        "training_language": "ground_truth_TaskPlan.instruction",
        "vlm_outputs_in_dataset": False,
        "runtime_action": "relative_EE_translation3_plus_axis_angle_rotvec3_plus_learned_binary_controls3",
        "teacher_only_ik": True, "runtime_high_level_ik": False,
        "done_supervision": "first_DONE_within_current_16_frame_causal_action_chunk",
        "done_post_latch_loss_masked": True,
        "done_positive_weight_cap": MAX_DONE_POSITIVE_WEIGHT,
        "done_transition_weight": 1.0,
        "gripper_supervision": "next_jaw_state_transition_within_current_16_frame_chunk",
        "gripper_state_input": "measured_finger_gap_unmasked",
        "gripper_measured_closed_threshold_m": 0.0373,
        "access_supervision": "pre_latch_16_frame_candidate_plus_latched_hold_release",
        "access_weighting": "separate_initiation_hold_release_regimes_cap_25",
        "motion_training": "fresh_from_nvidia_GR00T_N1.5_3B_with_clean_6D_labels",
        "checkpoint_every": "one_exact_dataset_epoch", "early_stop": "paired_eval_at_least_3_of_20",
    }, indent=2))
    processes = []
    logs = []
    try:
        for item in schedule:
            log = (args.output / f"{item['agent']}.log").open("x")
            logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(item["gpu"]), HF_HUB_OFFLINE="1",
                       NO_ALBUMENTATIONS_UPDATE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       PYTHONPATH=os.pathsep.join((str(root), str(args.official_repo.resolve()))),
                       TAKINGBALLS_GROOT_REPO=str(args.official_repo.resolve()),
                       TAKINGBALLS_MASK_MEASURED_GRIPPER="0",
                       TAKINGBALLS_DISCRETE_POSITIVE_WEIGHTS=json.dumps(item["positive_weights"]))
            process = subprocess.Popen(item["command"], cwd=root, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            processes.append((item, process))
        owners = [{"agent": item["agent"], "gpu": item["gpu"], "pid": process.pid,
                   "start_ticks": Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]}
                  for item, process in processes]
        (args.output / "training_processes.json").write_text(json.dumps(owners, indent=2))
        while processes:
            early_path = args.output / "early_stop_request.json"
            if early_path.is_file():
                request = json.loads(early_path.read_text())
                if request.get("passed", 0) < 3 or request.get("prescribed") != 20:
                    raise ValueError("invalid early-stop request")
                for _, process in processes:
                    if process.poll() is None:
                        process.terminate()
                for _, process in processes:
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
                selected = {agent: Path(request["checkpoints"][agent]) for agent in AGENTS}
                if not all(committed_checkpoint(path) for path in selected.values()):
                    raise RuntimeError("early-stop checkpoint is incomplete")
                (args.output / "training_early_stopped.json").write_text(json.dumps(request, indent=2))
                return
            for item, process in list(processes):
                code = process.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"{item['agent']} trainer failed with exit code {code}")
                processes.remove((item, process))
            if processes:
                time.sleep(5)
        final = {}
        for item in schedule:
            path = args.output / item["agent"] / f"checkpoint-{item['max_steps']}"
            if not committed_checkpoint(path):
                raise RuntimeError(f"final checkpoint is incomplete: {path}")
            final[item["agent"]] = str(path.resolve())
        (args.output / "training_complete.json").write_text(json.dumps({"checkpoints": final,
            "epochs": args.epochs, "schedule": schedule}, indent=2))
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
