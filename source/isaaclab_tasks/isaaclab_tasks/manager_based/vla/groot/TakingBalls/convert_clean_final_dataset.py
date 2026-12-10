"""Convert the retry-free final TakingBalls collection with training-only stage guards."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agent_contract import AGENTS, STATE_DIM, CAMERAS, FPS, split_sample
from task_contract import TaskPlan
from video_conversion import VerifiedVideoTranscoder


POLICY_ACTION_DIM = 9
DATASET_ACTION_DIM = 10


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def stats(array):
    return {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist(),
            "mean": array.mean(axis=0).tolist(), "std": array.std(axis=0).tolist(),
            "q01": np.quantile(array, 0.01, axis=0).tolist(),
            "q99": np.quantile(array, 0.99, axis=0).tolist()}


def modality():
    def segment(start, end, absolute):
        return {"start": start, "end": end, "absolute": absolute, "dtype": "float32"}
    return {
        "state": {
            "arm_joints": segment(0, 7, True),
            "gripper_joints": segment(7, 9, True),
            "shared_memory": segment(9, 13, True),
        },
        "action": {
            "cartesian_translation": segment(0, 3, False),
            "cartesian_rotation": segment(3, 6, False),
            "gripper_target": segment(6, 7, True),
            "access_target": segment(7, 8, True),
            "done_target": segment(8, 9, True),
            "training_stage_guard": segment(9, 10, True),
        },
        "video": {key: {"original_key": f"observation.images.{key}"} for key in CAMERAS},
        "annotation": {"human.action.task_description": {
            "original_key": "annotation.human.action.task_description"}},
    }


def validate_source(path: Path) -> tuple[dict, list[dict]]:
    result = json.loads((path / "result.json").read_text())
    required = {
        "success": True, "failure": None, "controller": "physical_ik_expert",
        "environment": "TakingBalls_CenterStop", "policy_representation": "cartesian",
        "low_level_arm_controller": "TCPJacobianAction", "grasp_attachment": False,
        "button_pressed": True, "center_stop_completed": True,
        "completion_source": "diagnostic_oracle", "max_interarm_force_n": 0.0,
    }
    for key, value in required.items():
        if result.get(key) != value:
            raise ValueError(f"{path}: invalid {key}={result.get(key)!r}")
    if result.get("teacher_terminal_hold_completed_steps", 0) < 25:
        raise ValueError(f"{path}: incomplete terminal hold")
    trace = (path / "trace.jsonl").read_text()
    if '"event": "grasp_retry"' in trace:
        raise ValueError(f"{path}: retry episode is not clean training data")
    samples = json.loads((path / "samples.json").read_text())
    if len(samples) != result["steps"] or [row["step"] for row in samples] != list(range(len(samples))):
        raise ValueError(f"{path}: invalid sample timeline")
    for before, after in zip(samples, samples[1:]):
        if before["memory_next"] != after["memory"]:
            raise ValueError(f"{path}: noncausal memory timeline")
    plan = TaskPlan.from_dict(result["plan"])
    for agent in AGENTS:
        normal = plan.instruction(agent, button_authorized=False)
        button = plan.instruction(agent, button_authorized=True)
        language = [row["language"][agent] for row in samples]
        if language[0] != normal or any(text not in {normal, button} for text in language):
            raise ValueError(f"{path}: {agent} language is not a ground-truth TaskPlan instruction")
        if any(row["phase"][agent].startswith("button_") and row["language"][agent] != button
               for row in samples):
            raise ValueError(f"{path}: {agent} button phase lacks the authorized ground-truth instruction")
    drop_rows = [row for row in samples if row["phase"]["south"] in
                 {"drop_lower", "release", "drop_retreat"}]
    if not drop_rows:
        raise ValueError(f"{path}: no South drop phase")
    for row in drop_rows:
        joints = row["joints"]["south"]
        rotation = row["action"][10:13]
        if joints[1] <= -1.76 or abs(joints[6]) >= 2.895:
            raise ValueError(f"{path}: South drop reaches a joint limit")
        if math.sqrt(sum(value * value for value in rotation)) >= 0.159:
            raise ValueError(f"{path}: South drop rotation is saturated")
    return result, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [Path(path) for path in json.loads(args.accepted_manifest.read_text())]
    if len(sources) != 40 or len(set(sources)) != 40:
        raise ValueError("exactly 40 unique accepted episodes are required")
    validated = [validate_source(path) for path in sources]
    results = [item[0] for item in validated]
    rows_by_episode = [item[1] for item in validated]
    quotas = Counter((r["plan"]["remove"]["red"], r["plan"]["remove"]["blue"]) for r in results)
    if quotas != Counter({(1, 1): 15, (1, 2): 12, (2, 1): 13}):
        raise ValueError(f"wrong quota distribution: {quotas}")
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=False)

    stage_keys = {agent: sorted({(row["phase"][agent], tuple(row["memory"]))
        for rows in rows_by_episode for row in rows}) for agent in AGENTS}
    stage_codes = {agent: {key: index for index, key in enumerate(keys)}
                   for agent, keys in stage_keys.items()}
    video_converter = VerifiedVideoTranscoder([
        "-vf", "scale=224:224", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"])
    manifest = {
        "schema": "takingballs_relative_ee_rotvec_final",
        "environment": "TakingBalls_CenterStop",
        "representation": "relative_ee_translation_plus_axis_angle_rotvec",
        "rotation_parameterization": "axis_angle_rotation_vector_radians",
        "coordinate_frame": "each_robot_base_frame",
        "command_scale": 0.5,
        "control_hz": FPS,
        "physical_episodes": 40,
        "quota_distribution": {f"{a},{b}": count for (a, b), count in sorted(quotas.items())},
        "state_dim": STATE_DIM,
        "policy_action_dim": POLICY_ACTION_DIM,
        "dataset_action_dim": DATASET_ACTION_DIM,
        "diffusion_action_dim": 6,
        "binary_head_targets": ["gripper_closed", "access_request", "done_candidate"],
        "action_horizon": 16,
        "cross_phase_and_memory_loss_masking": True,
        "language_source": "ground_truth_TaskPlan.instruction",
        "vlm_outputs_in_training_language": False,
        "teacher_completion_source": "diagnostic_oracle",
        "memory_bank_in_policy_state": True,
        "clean_demonstration_contract": {
            "grasp_retries": 0,
            "south_drop_joint_limit_frames": 0,
            "south_drop_rotation_saturated_frames": 0,
        },
        "source_episodes": [str(path.resolve()) for path in sources],
        "source_result_sha256": [sha256(path / "result.json") for path in sources],
        "source_samples_sha256": [sha256(path / "samples.json") for path in sources],
        "seeds": [result["spawn_seed"] for result in results],
        "plans": [result["plan"] for result in results],
        "stage_codes": {agent: {f"{phase}|{','.join(map(str, memory))}": code
                         for (phase, memory), code in mapping.items()}
                        for agent, mapping in stage_codes.items()},
        "agents": {},
    }

    for agent_index, agent in enumerate(AGENTS):
        root = temporary / agent
        (root / "meta").mkdir(parents=True)
        tasks, episodes, all_states, all_actions, episode_stats = {}, [], [], [], []
        total_frames = 0
        binary_counts = {name: {"negative": 0, "positive": 0}
                         for name in ("gripper_closed", "access_request", "done_candidate")}
        done_valid_counts = {"negative": 0, "positive": 0}
        for episode_index, (path, result, samples) in enumerate(zip(sources, results, rows_by_episode)):
            state_action = [split_sample(row, agent) for row in samples]
            states = np.asarray([item[0] for item in state_action], dtype=np.float32)
            policy_actions = np.asarray([item[1] for item in state_action], dtype=np.float32)
            # Store closed as a 0/1 target; access and done are already 0/1.
            policy_actions[:, 6] = (policy_actions[:, 6] < 0).astype(np.float32)
            guards = np.asarray([stage_codes[agent][(row["phase"][agent], tuple(row["memory"]))]
                                 for row in samples], dtype=np.float32)[:, None]
            actions = np.concatenate((policy_actions, guards), axis=1)
            all_states.append(states)
            all_actions.append(actions)
            for column, name in zip((6, 7, 8), binary_counts):
                values = policy_actions[:, column] >= 0.5
                binary_counts[name]["positive"] += int(values.sum())
                binary_counts[name]["negative"] += int((~values).sum())
            own_done_before = states[:, 11 + agent_index] >= 0.5
            done_positive = policy_actions[:, 8] >= 0.5
            valid = ~own_done_before
            done_valid_counts["positive"] += int((done_positive & valid).sum())
            done_valid_counts["negative"] += int((~done_positive & valid).sum())
            language_ids = []
            for row in samples:
                text = row["language"][agent]
                if text not in tasks:
                    tasks[text] = len(tasks)
                language_ids.append(tasks[text])
            n = len(samples)
            table = pa.table({
                "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), STATE_DIM)),
                "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), DATASET_ACTION_DIM)),
                "timestamp": pa.array(np.arange(n, dtype=np.float32) / FPS),
                "frame_index": np.arange(n, dtype=np.int64),
                "episode_index": np.full(n, episode_index, dtype=np.int64),
                "index": np.arange(total_frames, total_frames + n, dtype=np.int64),
                "task_index": pa.array(language_ids, type=pa.int64()),
                "annotation.human.action.task_description": pa.array(language_ids, type=pa.int64()),
            })
            data_dir = root / f"data/chunk-{episode_index // 1000:03d}"
            data_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, data_dir / f"episode_{episode_index:06d}.parquet")
            for camera in CAMERAS:
                source = path / (f"{agent}_wrist.mp4" if camera == "own_wrist" else f"{camera}.mp4")
                video_dir = root / f"videos/chunk-{episode_index // 1000:03d}/observation.images.{camera}"
                video_dir.mkdir(parents=True, exist_ok=True)
                video_converter.convert(source, video_dir / f"episode_{episode_index:06d}.mp4", n)
            episodes.append({"episode_index": episode_index, "length": n,
                             "tasks": list(dict.fromkeys(row["language"][agent] for row in samples))})
            episode_stats.append({"episode_index": episode_index,
                                  "stats": {"observation.state": stats(states), "action": stats(actions)}})
            total_frames += n

        states = np.concatenate(all_states)
        actions = np.concatenate(all_actions)
        numeric = {"observation.state": ("float32", STATE_DIM), "action": ("float32", DATASET_ACTION_DIM),
                   "timestamp": ("float32", 1), **{key: ("int64", 1) for key in
                   ("index", "frame_index", "episode_index", "task_index",
                    "annotation.human.action.task_description")}}
        features = {key: {"dtype": dtype, "shape": [size], "names": None}
                    for key, (dtype, size) in numeric.items()}
        for camera in CAMERAS:
            features[f"observation.images.{camera}"] = {
                "dtype": "video", "shape": [224, 224, 3], "names": ["height", "width", "channel"],
                "video_info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                               "video.is_depth_map": False, "has_audio": False}}
        info = {"codebase_version": "v2.0", "robot_type": "franka", "total_episodes": 40,
                "total_frames": total_frames, "total_tasks": len(tasks), "total_videos": 120,
                "total_chunks": 1, "chunks_size": 1000, "fps": FPS, "splits": {"train": "0:40"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features}
        for name, value in {"info": info, "modality": modality(),
                            "stats": {"observation.state": stats(states), "action": stats(actions)}}.items():
            (root / "meta" / f"{name}.json").write_text(json.dumps(value, indent=2))
        for name, rows in {"episodes": episodes, "episodes_stats": episode_stats,
                           "tasks": [{"task_index": index, "task": text}
                                     for text, index in tasks.items()]}.items():
            (root / "meta" / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))
        manifest["agents"][agent] = {"frames": total_frames, "tasks": len(tasks),
                                      "binary_counts": binary_counts,
                                      "done_pre_latch_counts": done_valid_counts}
    manifest["video_conversion"] = video_converter.report()
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
