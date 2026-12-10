"""Convert 40 verified Chair episodes to three synchronized LeRobot datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import traceback
from collections import Counter

import numpy as np

from .a100_paths import configure, inside
from .task_contract import BUTTON_AGENT, LEGS, SPATIAL_LEGS, distance_rank_grounding
from .training_contract import (
    AGENTS,
    CAMERA_FPS,
    CONTROLLER_PHASES,
    DATASET_FPS,
    RAW_DATASET_SCHEMA,
    PREPARED_INSTRUCTION_LABEL_SOURCE,
    RUNTIME_ACTION_DIM,
    STATE_DIM,
    STORED_ACTION_DIM,
    TRAINING_SCHEMA,
    digest,
    load_raw_manifest,
    load_verified_episode,
)


LEGACY_SPATIAL_FOR_AGENT = {
    "north_left": "LEG_NEAREST_NORTH_LEFT",
    "south_left": "LEG_NEAREST_SOUTH_LEFT",
    "south_right": "LEG_NEAREST_SOUTH_RIGHT",
}


def distance_rank_assignment(metadata: dict, rows: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """Return public-to-private grounding and the public target for each agent."""

    objects = rows[0].get("objects", {})
    grounding = distance_rank_grounding(
        objects.get("frame", []),
        {leg: objects.get(leg, []) for leg in LEGS},
    )
    internal_to_spatial = {internal: spatial for spatial, internal in grounding.items()}
    assignments = metadata.get("oracle_plan", {}).get("assignments", {})
    if set(assignments) != set(AGENTS):
        raise ValueError("Raw episode has no complete oracle assignment")
    agent_labels = {
        agent: internal_to_spatial[assignments[agent]["source_leg"]]
        for agent in AGENTS
    }
    if set(agent_labels.values()) != set(SPATIAL_LEGS):
        raise ValueError("Distance-rank labels must form one assignment permutation")
    return grounding, agent_labels


BUTTON_RETURN_INSTRUCTION = (
    f"You are robot {BUTTON_AGENT}. Return from the completion button to your "
    "episode-start home pose, then hold there."
)


def relabel_instruction(
    instruction: str,
    agent: str,
    public_leg: str,
    *,
    memory_phase: str,
) -> str:
    if memory_phase == "done" and agent == BUTTON_AGENT:
        return BUTTON_RETURN_INSTRUCTION
    legacy = LEGACY_SPATIAL_FOR_AGENT[agent]
    if legacy not in instruction:
        if any(label in instruction for label in LEGACY_SPATIAL_FOR_AGENT.values()):
            raise ValueError("Instruction contains another agent's legacy source label")
        return instruction
    return instruction.replace(legacy, public_leg)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def statistics(values: np.ndarray) -> dict:
    values = values.astype(np.float64)
    return {
        key: value.tolist()
        for key, value in {
            "mean": values.mean(0),
            "std": values.std(0),
            "min": values.min(0),
            "max": values.max(0),
            "q01": np.quantile(values, 0.01, axis=0),
            "q99": np.quantile(values, 0.99, axis=0),
        }.items()
    }


def video_frames(path: Path) -> int:
    import av

    with av.open(str(path), mode="r") as container:
        return sum(1 for _ in container.decode(video=0))


def densify_video(source: Path, destination: Path, frames: int) -> dict:
    """Repeat each decoded 10 Hz frame exactly five times on the 50 Hz grid."""

    import av

    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    decoded = 0
    with av.open(str(source), mode="r") as input_container:
        with av.open(str(destination), mode="w") as output_container:
            stream = output_container.add_stream("libx264", rate=DATASET_FPS)
            stream.width = 224
            stream.height = 224
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            for frame in input_container.decode(video=0):
                decoded += 1
                pixels = frame.reformat(width=224, height=224).to_ndarray(format="rgb24")
                for _ in range(5):
                    if written >= frames:
                        break
                    output_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    output_frame.pts = written
                    for packet in stream.encode(output_frame):
                        output_container.mux(packet)
                    written += 1
                if written >= frames:
                    break
            for packet in stream.encode():
                output_container.mux(packet)
    if written != frames:
        raise ValueError(
            f"Only wrote {written} dense frames from {decoded} source frames, expected {frames}"
        )
    actual = video_frames(destination)
    if actual != frames:
        raise ValueError(f"Dense video has {actual} frames, expected {frames}: {destination}")
    return {
        "source": str(source),
        "source_sha256": digest(source),
        "source_fps": CAMERA_FPS,
        "source_frames": video_frames(source),
        "destination": str(destination),
        "destination_sha256": digest(destination),
        "destination_fps": DATASET_FPS,
        "destination_frames": actual,
        "mapping": "destination_frame_i_uses_source_frame_floor_i_div_5",
    }


def convert_episode(job: tuple[int, str, str]) -> dict:
    index, source_string, output_string = job
    import pandas as pd

    source = Path(source_string)
    output = Path(output_string)
    metadata, rows = load_verified_episode(source)
    grounding, agent_labels = distance_rank_assignment(metadata, rows)
    phase_ids = {phase: phase_index for phase_index, phase in enumerate(CONTROLLER_PHASES)}
    per_agent = {agent: [] for agent in AGENTS}
    for frame, row in enumerate(rows):
        guard = float(phase_ids[row["controller_phase"]])
        for agent in AGENTS:
            record = row["agents"][agent]
            state = np.asarray(record["state"], dtype=np.float32)
            runtime_action = np.asarray(record["action"], dtype=np.float32)
            action = np.r_[runtime_action, np.float32(guard)].astype(np.float32)
            if state.shape != (STATE_DIM,) or action.shape != (STORED_ACTION_DIM,):
                raise ValueError("Chair state/action shape changed during conversion")
            per_agent[agent].append(
                {
                    "observation.state": state,
                    "action": action,
                    "timestamp": np.float32(frame / DATASET_FPS),
                    "frame_index": np.int64(frame),
                    "episode_index": np.int64(index),
                    "task": relabel_instruction(
                        record["instruction"],
                        agent,
                        agent_labels[agent],
                        memory_phase=row["phase"],
                    ),
                }
            )
    for agent, records in per_agent.items():
        destination = output / "intermediate" / agent / f"episode_{index:06d}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_parquet(destination, index=False)
        decoded = pd.read_parquet(destination)
        if len(decoded) != len(rows):
            raise ValueError("Parquet conversion lost Chair control rows")

    video_records = {}
    for camera in (*AGENTS, "overhead"):
        source_name = f"{camera}_wrist.mp4" if camera in AGENTS else "overhead.mp4"
        destination = output / "dense_videos" / camera / f"episode_{index:06d}.mp4"
        video_records[camera] = densify_video(source / source_name, destination, len(rows))
        if video_records[camera]["source_frames"] != metadata["camera_frames"]:
            raise ValueError("Raw 10 Hz video count differs from episode metadata")
    audit = {
        "episode_index": index,
        "episode_id": metadata["episode_id"],
        "spawn_seed": metadata["spawn_seed"],
        "source": str(source),
        "episode_json_sha256": digest(source / "episode.json"),
        "frames": len(rows),
        "camera_frames": metadata["camera_frames"],
        "communication_counts": metadata["communication_counts"],
        "spatial_label_scheme": "chair_planar_distance_rank_v1",
        "spatial_to_internal": grounding,
        "agent_public_assignment": agent_labels,
        "videos": video_records,
        "physical_success": True,
    }
    atomic_json(output / "episode_audits" / f"episode_{index:06d}.json", audit)
    return audit


def modality() -> dict:
    result = {
        "state": {
            "arm_joints": {"start": 0, "end": 7},
            "gripper_joints": {"start": 7, "end": 9},
            "shared_memory": {"start": 9, "end": STATE_DIM},
        },
        "action": {
            "cartesian_translation": {"start": 0, "end": 3},
            "cartesian_rotation": {"start": 3, "end": 6},
            "gripper": {"start": 6, "end": 7},
            "request": {"start": 7, "end": 8},
            "ready": {"start": 8, "end": 9},
            "done": {"start": 9, "end": 10},
            "training_phase_guard": {"start": 10, "end": 11},
        },
        "video": {
            "own_wrist": {"original_key": "observation.images.own_wrist"},
            "overhead": {"original_key": "observation.images.overhead"},
        },
        "annotation": {
            "human.action.task_description": {
                "original_key": "annotation.human.action.task_description"
            }
        },
    }
    for group in ("state", "action"):
        for segment in result[group].values():
            segment.update(absolute=True, dtype="float32")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    configure()
    raw_root, output = inside(args.raw_dataset), inside(args.output)
    manifest = load_raw_manifest(raw_root)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": TRAINING_SCHEMA, "stage": "converting", "pid": os.getpid()}
    atomic_json(output / "status.json", status)
    try:
        sources = [raw_root / row["path"] for row in manifest["successful_episodes"]]
        jobs = [(index, str(source), str(output)) for index, source in enumerate(sources)]
        records = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for record in pool.map(convert_episode, jobs):
                records.append(record)
                status["completed_episodes"] = len(records)
                atomic_json(output / "status.json", status)
                print(f"CHAIR_CONVERT {len(records)}/40", flush=True)

        import pandas as pd

        agent_reports = {}
        for agent in AGENTS:
            target = output / "groot" / agent
            (target / "meta").mkdir(parents=True)
            (target / "data/chunk-000").mkdir(parents=True)
            tasks: dict[str, int] = {}
            episodes = []
            states, actions = [], []
            global_index = 0
            for index, record in enumerate(records):
                table = pd.read_parquet(output / "intermediate" / agent / f"episode_{index:06d}.parquet")
                for task in table["task"]:
                    if task not in tasks:
                        tasks[task] = len(tasks)
                task_indices = np.asarray([tasks[task] for task in table.pop("task")], dtype=np.int64)
                episode_task_indices = list(dict.fromkeys(map(int, task_indices)))
                table["task_index"] = task_indices
                table["annotation.human.action.task_description"] = task_indices
                table["index"] = np.arange(global_index, global_index + len(table), dtype=np.int64)
                global_index += len(table)
                states.append(np.stack(table["observation.state"]).astype(np.float32))
                actions.append(np.stack(table["action"]).astype(np.float32))
                if agent == "north_left":
                    pi05_episode = output / "pi05/north_left" / f"episode_{index:06d}.npz"
                    pi05_episode.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        pi05_episode,
                        state=np.stack(table["observation.state"]).astype(np.float32),
                        action=np.stack(table["action"]).astype(np.float32),
                        task_index=task_indices,
                    )
                table.to_parquet(target / "data/chunk-000" / f"episode_{index:06d}.parquet", index=False)
                episodes.append(
                    {
                        "episode_index": index,
                        "length": len(table),
                        "tasks": [list(tasks)[task_index] for task_index in episode_task_indices],
                    }
                )
                for key, source_camera in (("own_wrist", agent), ("overhead", "overhead")):
                    destination = (
                        target / "videos/chunk-000" / f"observation.images.{key}"
                        / f"episode_{index:06d}.mp4"
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    source_video = output / "dense_videos" / source_camera / f"episode_{index:06d}.mp4"
                    destination.symlink_to(os.path.relpath(source_video, destination.parent))
            state_array = np.concatenate(states)
            action_array = np.concatenate(actions)
            features = {
                "observation.state": {
                    "dtype": "float32", "shape": [STATE_DIM],
                    "names": [*(f"joint_{index}" for index in range(9)), *(f"memory_{index}" for index in range(32))],
                },
                "action": {
                    "dtype": "float32", "shape": [STORED_ACTION_DIM],
                    "names": ["dx", "dy", "dz", "rx", "ry", "rz", "gripper", "REQUEST", "READY", "DONE", "training_phase_guard"],
                },
            }
            for key in ("timestamp", "frame_index", "episode_index", "index", "task_index", "annotation.human.action.task_description"):
                features[key] = {"dtype": "float32" if key == "timestamp" else "int64", "shape": [1], "names": None}
            for key in ("own_wrist", "overhead"):
                features[f"observation.images.{key}"] = {
                    "dtype": "video", "shape": [224, 224, 3], "names": ["height", "width", "channels"],
                    "info": {
                        "video.fps": float(DATASET_FPS), "video.height": 224, "video.width": 224,
                        "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False, "has_audio": False,
                    },
                }
            info = {
                "codebase_version": "v2.0",
                "robot_type": f"chair_franka_{agent}_relative_ee_communication",
                "total_episodes": len(records), "total_frames": global_index,
                "total_tasks": len(tasks), "total_videos": 2 * len(records),
                "total_chunks": 1, "chunks_size": 1000, "fps": float(DATASET_FPS),
                "splits": {"train": f"0:{len(records)}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features,
            }
            atomic_json(target / "meta/info.json", info)
            atomic_json(target / "meta/modality.json", modality())
            atomic_json(
                target / "meta/stats.json",
                {"observation.state": statistics(state_array), "action": statistics(action_array)},
            )
            write_jsonl(target / "meta/tasks.jsonl", [{"task_index": value, "task": key} for key, value in tasks.items()])
            write_jsonl(target / "meta/episodes.jsonl", episodes)
            agent_reports[agent] = {
                "dataset": str(target), "frames": global_index, "episodes": len(records),
                "state_dim": STATE_DIM, "stored_action_dim": STORED_ACTION_DIM,
                "runtime_action_dim": RUNTIME_ACTION_DIM,
            }

        prepared_manifest = {
            "schema": TRAINING_SCHEMA,
            "raw_dataset_schema": RAW_DATASET_SCHEMA,
            "raw_dataset": str(raw_root),
            "raw_manifest_sha256": digest(raw_root / "manifest.json"),
            "physical_episodes": len(records),
            "dataset_fps": DATASET_FPS,
            "source_camera_fps": CAMERA_FPS,
            "video_alignment": "10_hz_latest_frame_repeated_on_50_hz_grid",
            "state_dim": STATE_DIM,
            "runtime_action_dim": RUNTIME_ACTION_DIM,
            "stored_action_dim": STORED_ACTION_DIM,
            "action_label_source": "every_executed_50hz_relative_ee_command",
            "instruction_label_source": PREPARED_INSTRUCTION_LABEL_SOURCE,
            "spatial_label_scheme": "chair_planar_distance_rank_v1",
            "assignment_permutation_counts": [
                {"assignment": list(assignment), "count": count}
                for assignment, count in sorted(
                    Counter(
                        tuple(record["agent_public_assignment"][agent] for agent in AGENTS)
                        for record in records
                    ).items()
                )
            ],
            "vlm_output_in_vla_dataset": False,
            "agents": agent_reports,
            "pi05": {
                "agent": "north_left",
                "episodes": len(records),
                "frames": agent_reports["north_left"]["frames"],
                "storage": "compressed_npz_per_episode",
            },
            "episodes": records,
            "training_ready": True,
        }
        atomic_json(output / "manifest.json", prepared_manifest)
        file_hashes = {
            str(path.relative_to(output)): digest(path)
            for path in output.rglob("*")
            if path.is_file() and path.name not in {"status.json", "audit.json"}
        }
        atomic_json(
            output / "audit.json",
            {"schema": "chair_groot_dataset_audit_v1", "passed": True, "files_sha256": file_hashes},
        )
        status.update(stage="completed", completed_episodes=len(records), agents=agent_reports)
        atomic_json(output / "status.json", status)
    except BaseException:
        status.update(stage="failed", error=traceback.format_exc())
        atomic_json(output / "status.json", status)
        raise


if __name__ == "__main__":
    main()
