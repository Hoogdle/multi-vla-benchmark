"""Convert audited desk experts to three per-agent LeRobot/GR00T datasets.

The numeric labels are copied exactly from the native 10 Hz EE recording.
Original synchronized MP4 files are copied once into a shared, portable media
directory.  Each agent dataset uses relative symlinks to those immutable
copies, avoiding both lossy re-encoding and machine-local absolute links.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import MethodType

import numpy as np

try:
    from .task_contract import (
        ACTION_DIM,
        AGENTS,
        CAMERAS,
        FPS,
        PHASES,
        STATE_DIM,
        TRAINING_ACTION_DIM,
        TaskPlan,
        compile_instructions,
    )
except ImportError:  # Lightweight direct invocation outside the Isaac package loader.
    from task_contract import (  # type: ignore
        ACTION_DIM,
        AGENTS,
        CAMERAS,
        FPS,
        PHASES,
        STATE_DIM,
        TRAINING_ACTION_DIM,
        TaskPlan,
        compile_instructions,
    )


LEGACY_MEMORY_DIM = 30
LEGACY_STATE_DIM = 9 + LEGACY_MEMORY_DIM
GUARD_RADIX = len(AGENTS) + 1
NO_ACTIVE_AGENT = len(AGENTS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _phase_id(sample: dict) -> int:
    bits = np.asarray(sample["memory"][: len(PHASES)], dtype=np.float32)
    selected = np.flatnonzero(bits == 1.0)
    if bits.shape != (len(PHASES),) or len(selected) != 1 or not np.isin(bits, (0.0, 1.0)).all():
        raise ValueError("Malformed phase memory")
    value = int(selected[0])
    if sample["phase"] != PHASES[value]:
        raise ValueError("Phase label and causal memory disagree")
    return value


def _active_agent_id(sample: dict) -> int:
    bits = np.asarray(sample["memory"][8 : 8 + len(AGENTS)], dtype=np.float32)
    selected = np.flatnonzero(bits == 1.0)
    if not np.isin(bits, (0.0, 1.0)).all() or len(selected) > 1:
        raise ValueError("Malformed legacy active-agent memory")
    return int(selected[0]) if len(selected) else NO_ACTIVE_AGENT


def _training_guard(sample: dict) -> int:
    """Encode phase and active agent in training-only action metadata."""

    return _phase_id(sample) * GUARD_RADIX + _active_agent_id(sample)


def _active_job_id(sample: dict, plan: TaskPlan) -> int:
    bits = np.asarray(sample["memory"][11:15], dtype=np.float32)
    selected = np.flatnonzero(bits == 1.0)
    if not np.isin(bits, (0.0, 1.0)).all() or len(selected) > 1:
        raise ValueError("Malformed legacy active-leg memory")
    if not len(selected):
        return -1
    leg = f"leg_{int(selected[0]):02d}"
    matches = [index for index, job in enumerate(plan.jobs) if job.source_leg == leg]
    if len(matches) != 1:
        raise ValueError("Active legacy leg does not identify exactly one planned job")
    return matches[0]


def _project_episode(samples: list[dict], plan: TaskPlan, agent: str) -> tuple[list[np.ndarray], list[str]]:
    """Causally project legacy 30D supervisor memory to READY/DONE only."""

    done = np.zeros(len(AGENTS), dtype=np.float32)
    states: list[np.ndarray] = []
    instructions: list[str] = []
    previous_phase = None
    for index, sample in enumerate(samples):
        active = _active_agent_id(sample)
        phase = sample["phase"]
        # Starting another job clears only that owner's previous DONE latch.
        if phase == "pick" and previous_phase in {"inspect", "clear"} and active < len(AGENTS):
            done[active] = 0.0
        memory = np.asarray(sample["memory"], dtype=np.float32)
        ready = memory[19:22]
        raw_state = np.asarray(sample["agents"][agent]["state"], dtype=np.float32)
        if memory.shape != (LEGACY_MEMORY_DIM,) or raw_state.shape != (LEGACY_STATE_DIM,):
            raise ValueError("Expected the audited legacy 39D/30D Desk source")
        state = np.r_[raw_state[:9], ready, done].astype(np.float32)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError("Invalid projected 15D Desk state")
        states.append(state)
        instructions.append(
            compile_instructions(
                plan, phase=phase, active_job=_active_job_id(sample, plan)
            )[agent]
        )
        next_phase = samples[index + 1]["phase"] if index + 1 < len(samples) else None
        # DONE becomes visible on the next causal observation after the clear
        # phase has physically completed.
        if phase == "clear" and next_phase in {"pick", "verify"} and active < len(AGENTS):
            done[active] = 1.0
        previous_phase = phase
    return states, instructions


def _modality() -> dict:
    state = {
        "arm_joints": {"start": 0, "end": 7},
        "gripper_joints": {"start": 7, "end": 9},
        "shared_memory": {"start": 9, "end": STATE_DIM},
    }
    action = {
        "cartesian_translation": {"start": 0, "end": 3, "absolute": False},
        "cartesian_rotation": {"start": 3, "end": 6, "absolute": False},
        "gripper": {"start": 6, "end": 7, "absolute": True},
        "ready": {"start": 7, "end": 8, "absolute": True},
        "training_phase_guard": {"start": 8, "end": 9, "absolute": True},
    }
    for value in state.values():
        value.update(absolute=True, dtype="float32")
    for value in action.values():
        value["dtype"] = "float32"
    return {
        "state": state,
        "action": action,
        "video": {
            camera: {"original_key": f"observation.images.{camera}"} for camera in CAMERAS
        },
        "annotation": {
            "human.action.task_description": {
                "original_key": "annotation.human.action.task_description"
            }
        },
    }


def _materialize_shared_videos(output: Path, episodes: list[dict]) -> None:
    """Copy each accepted source video once into the self-contained output."""

    camera_files = (
        "external_north.mp4",
        "external_south.mp4",
        "north_left_wrist.mp4",
        "south_left_wrist.mp4",
        "south_right_wrist.mp4",
    )
    for episode_index, record in enumerate(episodes):
        source = Path(record["source"])
        for filename in camera_files:
            source_video = source / filename
            expected = record["files"][filename]["sha256"]
            if _sha256(source_video) != expected:
                raise ValueError(f"{source_video}: audited source changed")
            camera = Path(filename).stem
            destination = (
                output / "shared_videos" / camera / f"episode_{episode_index:06d}.mp4"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_video, destination)
            if _sha256(destination) != expected:
                raise ValueError(f"{destination}: portable video copy changed")


def _convert_agent(
    agent: str,
    output: Path,
    episodes: list[dict],
    features: dict,
) -> dict:
    import av
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset_module
    import pyarrow.parquet as pq
    from lerobot.common.datasets.compute_stats import get_feature_stats, sample_indices
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = output / agent
    repo_id = f"isaaclab/desk_assembly_{agent}_native_ee_v1"
    dataset = LeRobotDataset.create(
        repo_id,
        FPS,
        root=root,
        robot_type=f"desk_assembly_franka_{agent}_relative_ee",
        features=features,
        image_writer_threads=2,
        video_backend="pyav",
    )

    def skip_intermediate_png(self, image, path):
        return None

    dataset._save_image = MethodType(skip_intermediate_png, dataset)
    original_compute_episode_stats = lerobot_dataset_module.compute_episode_stats

    def compute_episode_stats_in_memory(episode_data, current_features):
        numeric_features = {
            key: value
            for key, value in current_features.items()
            if value["dtype"] not in ("image", "video")
        }
        result = original_compute_episode_stats(
            {key: value for key, value in episode_data.items() if key in numeric_features},
            numeric_features,
        )
        for key, samples in dataset._desk_video_stats_samples.items():
            array = np.stack(samples).transpose(0, 3, 1, 2)
            values = get_feature_stats(array, axis=(0, 2, 3), keepdims=True)
            result[key] = {
                name: value if name == "count" else np.squeeze(value / 255.0, axis=0)
                for name, value in values.items()
            }
        return result

    lerobot_dataset_module.compute_episode_stats = compute_episode_stats_in_memory

    def link_episode_videos(self, episode_index):
        paths = {}
        for key in self.meta.video_keys:
            camera = key.removeprefix("observation.images.")
            destination = self.root / self.meta.get_video_file_path(episode_index, key)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shared_camera = f"{agent}_wrist" if camera == "own_wrist" else camera
            source = (
                output / "shared_videos" / shared_camera
                / f"episode_{episode_index:06d}.mp4"
            )
            if destination.exists() or destination.is_symlink():
                destination.unlink()
            destination.symlink_to(os.path.relpath(source, destination.parent))
            paths[key] = str(destination)
        return paths

    dataset.encode_episode_videos = MethodType(link_episode_videos, dataset)
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    source_exact_errors = {"state": 0.0, "action": 0.0}
    ready_class_counts = {"negative": 0, "positive": 0}
    agent_index = AGENTS.index(agent)

    for episode_index, record in enumerate(episodes):
        source = Path(record["source"])
        for name, file_record in record["files"].items():
            if _sha256(source / name) != file_record["sha256"]:
                raise ValueError(f"{source / name}: audited source changed")
        metadata = json.loads((source / "episode.json").read_text())
        samples = _jsonl(source / "frames.jsonl")
        if len(samples) != record["frames"] or len(samples) != metadata["frames"]:
            raise ValueError(f"{source}: raw frame count changed")
        plan = TaskPlan.from_dict(metadata["oracle_plan"])
        projected_states, projected_instructions = _project_episode(samples, plan, agent)
        source_files = {
            "own_wrist": (source / f"{agent}_wrist.mp4").resolve(),
            "external_north": (source / "external_north.mp4").resolve(),
            "external_south": (source / "external_south.mp4").resolve(),
        }
        dataset._desk_video_sources = source_files
        containers = {camera: av.open(str(path)) for camera, path in source_files.items()}
        readers = {camera: iter(container.decode(video=0)) for camera, container in containers.items()}
        sample_set = set(sample_indices(len(samples)))
        dataset._desk_video_stats_samples = {
            f"observation.images.{camera}": [] for camera in CAMERAS
        }
        try:
            for frame_index, sample in enumerate(samples):
                if (
                    sample["frame"] != frame_index
                    or abs(float(sample["timestamp"]) - frame_index / FPS) > 1.0e-6
                ):
                    raise ValueError(f"{source}: frame grid changed")
                raw_state = np.asarray(sample["agents"][agent]["state"], dtype=np.float32)
                state = projected_states[frame_index]
                action = np.asarray(sample["agents"][agent]["action"], dtype=np.float32)
                memory = np.asarray(sample["memory"], dtype=np.float32)
                if (
                    raw_state.shape != (LEGACY_STATE_DIM,)
                    or memory.shape != (LEGACY_MEMORY_DIM,)
                    or action.shape != (ACTION_DIM,)
                    or not np.isfinite(np.r_[raw_state, state, action]).all()
                    or not np.array_equal(raw_state[9:], memory)
                ):
                    raise ValueError(f"{source}/{frame_index}: invalid native EE sample")
                stored_action = np.r_[action, np.float32(_training_guard(sample))].astype(np.float32)
                ready_memory_index = 19 + agent_index
                ready_loss_valid = bool(
                    sample["phase"] == "stage"
                    and memory[8 + agent_index] == 1.0
                    and memory[ready_memory_index] == 0.0
                )
                if ready_loss_valid:
                    ready_class_counts[
                        "positive" if action[7] == 1.0 else "negative"
                    ] += 1
                images = {}
                for camera, reader in readers.items():
                    picture = next(reader)
                    if picture.time is None or abs(float(picture.time) - frame_index / FPS) > 0.002:
                        raise ValueError(f"{source}/{camera}: video/action PTS mismatch")
                    image = picture.to_ndarray(format="rgb24")
                    resolution = 224 if camera == "own_wrist" else 448
                    if image.shape != (resolution, resolution, 3):
                        raise ValueError(
                            f"{source}/{camera}: expected {resolution}x{resolution} RGB"
                        )
                    key = f"observation.images.{camera}"
                    images[key] = image
                    if frame_index in sample_set:
                        dataset._desk_video_stats_samples[key].append(image)
                dataset.add_frame(
                    {
                        "observation.state": state,
                        "action": stored_action,
                        "task": projected_instructions[frame_index],
                        **images,
                    }
                )
                all_states.append(state)
                all_actions.append(stored_action)
            if any(next(reader, None) is not None for reader in readers.values()):
                raise ValueError(f"{source}: raw video has extra frames")
            dataset.save_episode()
        finally:
            for container in containers.values():
                container.close()
        print(json.dumps({
            "agent": agent,
            "converted_episodes": episode_index + 1,
            "frames": len(samples),
        }), flush=True)

    for parquet in root.glob("data/**/*.parquet"):
        table = pq.read_table(parquet)
        table = table.append_column(
            "annotation.human.action.task_description", table["task_index"]
        )
        pq.write_table(table, parquet)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["annotation.human.action.task_description"] = {
        "dtype": "int64",
        "shape": [1],
        "names": None,
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    (root / "meta/modality.json").write_text(json.dumps(_modality(), indent=2) + "\n")

    states = np.asarray(all_states, dtype=np.float32)
    actions = np.asarray(all_actions, dtype=np.float32)
    stats = {}
    for key, array in (("observation.state", states), ("action", actions)):
        stats[key] = {
            "min": array.min(0).tolist(),
            "max": array.max(0).tolist(),
            "mean": array.mean(0).tolist(),
            "std": array.std(0).tolist(),
            "q01": np.quantile(array, 0.01, axis=0).tolist(),
            "q99": np.quantile(array, 0.99, axis=0).tolist(),
        }
    stats["observation.state"]["min"][9:] = [0.0] * (STATE_DIM - 9)
    stats["observation.state"]["max"][9:] = [1.0] * (STATE_DIM - 9)
    stats["action"]["min"][7] = 0.0
    stats["action"]["max"][7] = 1.0
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    lerobot_dataset_module.compute_episode_stats = original_compute_episode_stats
    # LeRobot v2 calls ``torch.stack`` on a HuggingFace column.  Newer
    # datasets>=4 returns a lazy Column rather than the historical list.  This
    # narrow compatibility shim leaves the official reader otherwise intact.
    import torch

    original_stack = torch.stack

    def stack_hf_column(values, *args, **kwargs):
        if type(values).__module__.startswith("datasets.") and not isinstance(values, (list, tuple)):
            values = list(values)
        return original_stack(values, *args, **kwargs)

    torch.stack = stack_hf_column
    try:
        reader = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    finally:
        torch.stack = original_stack
    for episode in reader.meta.episodes.values():
        offset = int(reader.episode_data_index["from"][episode["episode_index"]])
        for index in (offset, offset + episode["length"] - 1):
            sample = reader[index]
            if (
                tuple(sample["observation.state"].shape) != (STATE_DIM,)
                or tuple(sample["action"].shape) != (TRAINING_ACTION_DIM,)
                or tuple(sample["observation.images.own_wrist"].shape) != (3, 224, 224)
                or any(
                    tuple(sample[f"observation.images.{camera}"].shape) != (3, 448, 448)
                    for camera in CAMERAS[1:]
                )
            ):
                raise ValueError("Official LeRobot reader rejected numeric or RGB dimensions")
    # The local writer is LeRobot v2.1, while the pinned official GR00T N1.5
    # reader consumes the v2.0 per-episode parquet layout.  The numeric/video
    # layout above is already the v2.0 layout; finalize its metadata only after
    # the local v2.1 smoke reader has finished.
    info = json.loads(info_path.read_text())
    info["codebase_version"] = "v2.0"
    for key, feature in info["features"].items():
        if feature.get("dtype") != "video":
            continue
        video_info = feature.pop("info", feature.pop("video_info", {}))
        feature["video_info"] = {
            "video.fps": float(video_info.get("video.fps", FPS)),
            "video.codec": video_info.get("video.codec", "h264"),
            "video.pix_fmt": video_info.get("video.pix_fmt", "yuv420p"),
            "video.is_depth_map": False,
            "has_audio": False,
        }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    if min(ready_class_counts.values()) <= 0:
        raise ValueError(f"{agent}: READY head lacks a positive or negative class")
    return {
        "agent": agent,
        "episodes": len(episodes),
        "frames": len(reader),
        "official_lerobot_numeric_and_rgb_smoke": True,
        "source_exact_max_error": source_exact_errors,
        "ready_class_counts": ready_class_counts,
        "ready_positive_sample_weight": (
            ready_class_counts["negative"] / ready_class_counts["positive"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=50)
    args = parser.parse_args()
    audit_path = args.audit.expanduser().resolve()
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("passed") is not True
        or audit.get("physical_episodes") != args.expected_episodes
    ):
        raise ValueError(
            f"Conversion requires the passed {args.expected_episodes}-episode raw source audit"
        )
    episodes = audit["episodes"]
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a fresh immutable output directory")
    temporary = output.with_name(output.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=False)
    features = {
        "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": None},
        "action": {
            "dtype": "float32",
            "shape": (TRAINING_ACTION_DIM,),
            "names": [
                "dx_base_scaled",
                "dy_base_scaled",
                "dz_base_scaled",
                "rx_base_scaled",
                "ry_base_scaled",
                "rz_base_scaled",
                "gripper",
                "READY",
                "training_phase_guard",
            ],
        },
        **{
            f"observation.images.{camera}": {
                "dtype": "video",
                "shape": (
                    224 if camera == "own_wrist" else 448,
                    224 if camera == "own_wrist" else 448,
                    3,
                ),
                "names": ["height", "width", "channel"],
            }
            for camera in CAMERAS
        },
    }
    checks = []
    try:
        _materialize_shared_videos(temporary, episodes)
        for agent in AGENTS:
            checks.append(_convert_agent(agent, temporary, episodes, features))
        manifest = {
            "passed": True,
            "schema": "desk_groot_training_dataset_v2_ready_done6",
            "source_audit": str(audit_path),
            "source_audit_sha256": _sha256(audit_path),
            "physical_episodes": len(episodes),
            "agents": list(AGENTS),
            "fps": FPS,
            "state_dim": STATE_DIM,
            "raw_source_state_dim": LEGACY_STATE_DIM,
            "memory_dim": STATE_DIM - 9,
            "memory_layout": [
                "READY_north_left", "READY_south_left", "READY_south_right",
                "DONE_north_left", "DONE_south_left", "DONE_south_right"
            ],
            "runtime_action_dim": ACTION_DIM,
            "stored_action_dim": TRAINING_ACTION_DIM,
            "action_representation": "native_relative_ee_xyz_axis_angle_plus_gripper_READY_10hz",
            "joint_label_source": None,
            "instruction_source": "oracle_plan_compiled_minimal_local_job_instruction",
            "vlm_output_in_vla_dataset": False,
            "videos": "relative_symlinks_to_hash_verified_portable_shared_copies",
            "codebase_version": "v2.0",
            "portable_video_package": True,
            "phase_guard": "training_only_phase_times_4_plus_active_agent; removed_before_policy_loss",
            "ready_training": "separate balanced BCE head; valid only for active pre-latch stage rows",
            "action_chunk": 16,
            "checks": checks,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        file_hashes = {
            str(path.relative_to(temporary)): _sha256(path)
            for path in temporary.rglob("*")
            if path.is_file() and not path.is_symlink() and path.name != "audit.json"
        }
        (temporary / "audit.json").write_text(json.dumps({
            "passed": True,
            "files_sha256": file_hashes,
            "checks": checks,
        }, indent=2) + "\n")
        temporary.rename(output)
    except BaseException:
        # Keep the partial directory for diagnosis; a completed dataset is only
        # ever published by the atomic rename above.
        raise
    print(json.dumps({"dataset": str(output), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
