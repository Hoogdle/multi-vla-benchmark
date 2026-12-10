"""Simulator-independent gates for Chair raw and LeRobot training datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .task_contract import SPATIAL_LEGS


AGENTS = ("north_left", "south_left", "south_right")
CAMERAS = ("north_left_wrist", "south_left_wrist", "south_right_wrist", "overhead")
CONTROLLER_PHASES = (
    "SETTLE", "REQUEST", "ABOVE", "DESCEND", "CLOSE", "LIFT", "ROTATE",
    "TRANSFER", "STAGE", "INSERT", "OPEN", "RETREAT", "RETURN_HOME",
    "VERIFY", "BUTTON_ABOVE", "BUTTON_PRESS", "BUTTON_RETURN_HOME",
    "OUTFIELD_VERIFY", "DONE", "FAILED",
)
RAW_DATASET_SCHEMA = "chair_unmarked_spatial_dataset_v2_50hz"
RAW_EPISODE_SCHEMA = "chair_native_ee_demonstration_v3"
TRAINING_SCHEMA = "chair_groot_lerobot_v3_distance_rank_button_return"
PREPARED_INSTRUCTION_LABEL_SOURCE = (
    "simulator_oracle_plan_compiler_distance_rank_button_return_v2"
)
DATASET_FPS = 50
CAMERA_FPS = 10
CAMERA_STRIDE = 5
STATE_DIM = 41
RUNTIME_ACTION_DIM = 10
STORED_ACTION_DIM = 11


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_raw_manifest(root: Path, *, expected_episodes: int = 40) -> dict:
    root = root.expanduser().resolve()
    quarantine = root.with_name(root.name + ".QUARANTINED_DO_NOT_TRAIN.json")
    if quarantine.exists():
        raise ValueError(f"Dataset is explicitly quarantined: {quarantine}")
    manifest = json.loads((root / "manifest.json").read_text())
    required = {
        "schema": RAW_DATASET_SCHEMA,
        "episode_schema": RAW_EPISODE_SCHEMA,
        "dataset_fps": DATASET_FPS,
        "camera_fps": CAMERA_FPS,
        "camera_alignment": "latest_frame_zero_order_hold",
        "training_quarantine": False,
        "complete": True,
        "successful_count": expected_episodes,
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("Raw Chair dataset manifest is incomplete or has the wrong timing contract")
    episodes = manifest.get("successful_episodes", [])
    if len(episodes) != expected_episodes or len({row.get("seed") for row in episodes}) != expected_episodes:
        raise ValueError("Chair training requires 40 distinct successful physical episodes")
    return manifest


def load_verified_episode(path: Path) -> tuple[dict, list[dict]]:
    path = path.expanduser().resolve()
    metadata = json.loads((path / "episode.json").read_text())
    rows = [
        json.loads(line)
        for line in (path / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    result = metadata.get("result", {})
    required = {
        "schema": RAW_EPISODE_SCHEMA,
        "dataset_fps": DATASET_FPS,
        "control_fps": DATASET_FPS,
        "camera_fps": CAMERA_FPS,
        "camera_stride_control_steps": CAMERA_STRIDE,
        "camera_alignment": "latest_frame_zero_order_hold",
        "native_ee_execution": True,
        "action_label_source": "executed_relative_ee_command",
        "instruction_label_source": "simulator_oracle_plan_compiler",
        "vlm_output_in_vla_dataset": False,
        "learned_vlm_called_during_collection": False,
        "object_attachment": False,
        "object_pose_replay": False,
        "success": True,
    }
    if any(metadata.get(key) != value for key, value in required.items()):
        raise ValueError(f"Unsupported Chair episode contract: {path}")
    result_required = {
        "success": True,
        "all_robots_home": True,
        "button_pressed": True,
        "outfeed_verified": True,
        "final_phase": "DONE",
    }
    if any(result.get(key) != value for key, value in result_required.items()):
        raise ValueError(f"Chair episode lacks full-cycle physical success: {path}")
    if len(result.get("inserted_sockets", [])) != 3:
        raise ValueError("All three sockets must be physically inserted")
    if not rows or metadata.get("frames") != len(rows):
        raise ValueError("Chair episode row count mismatch")
    if metadata.get("camera_frames") != (len(rows) + CAMERA_STRIDE - 1) // CAMERA_STRIDE:
        raise ValueError("Chair episode camera frame count mismatch")
    for index, row in enumerate(rows):
        if (
            row.get("frame") != index
            or row.get("camera_frame") != index // CAMERA_STRIDE
            or row.get("camera_is_new") is not (index % CAMERA_STRIDE == 0)
            or row.get("controller_phase") not in CONTROLLER_PHASES
        ):
            raise ValueError(f"Invalid 50/10 Hz row alignment at {path}:{index}")
        if index and row["control_step"] - rows[index - 1]["control_step"] != 1:
            raise ValueError("A 50 Hz executed control command is missing")
        if len(row.get("memory", [])) != 32:
            raise ValueError("Chair memory observation must remain 32D")
        for agent in AGENTS:
            record = row.get("agents", {}).get(agent, {})
            action = record.get("action", [])
            state = record.get("state", [])
            if len(action) != RUNTIME_ACTION_DIM or len(state) != STATE_DIM:
                raise ValueError("Chair per-agent state/action shape changed")
            if state[9:] != row["memory"]:
                raise ValueError("Agent state does not contain the synchronized memory bank")
            if record.get("instruction_source") != "simulator_oracle_plan_compiler":
                raise ValueError("VLA instruction is not the simulator-oracle target")
    counts = {
        agent: {
            label: sum(int(bool(row["agents"][agent]["action"][7 + offset])) for row in rows)
            for offset, label in enumerate(("REQUEST", "READY", "DONE"))
        }
        for agent in AGENTS
    }
    if counts != metadata.get("communication_counts") or any(
        counts[agent][label] < CAMERA_STRIDE
        for agent in AGENTS for label in ("READY", "DONE")
    ):
        raise ValueError("READY/DONE is not latched in the 50 Hz training rows")
    hashes = metadata.get("files_sha256", {})
    required_files = {"frames.jsonl", "vlm_sft.jsonl", *(f"{camera}.mp4" for camera in CAMERAS)}
    if not required_files.issubset(hashes):
        raise ValueError("Chair episode is missing synchronized training files")
    for relative, expected in hashes.items():
        file_path = (path / relative).resolve()
        if not file_path.is_relative_to(path) or not file_path.is_file() or digest(file_path) != expected:
            raise ValueError(f"Chair episode file changed: {relative}")
    return metadata, rows


def validate_prepared_dataset(root: Path) -> dict:
    root = root.expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    required = {
        "schema": TRAINING_SCHEMA,
        "physical_episodes": 40,
        "dataset_fps": DATASET_FPS,
        "source_camera_fps": CAMERA_FPS,
        "video_alignment": "10_hz_latest_frame_repeated_on_50_hz_grid",
        "state_dim": STATE_DIM,
        "runtime_action_dim": RUNTIME_ACTION_DIM,
        "stored_action_dim": STORED_ACTION_DIM,
        "action_label_source": "every_executed_50hz_relative_ee_command",
        "instruction_label_source": PREPARED_INSTRUCTION_LABEL_SOURCE,
        "vlm_output_in_vla_dataset": False,
        "training_ready": True,
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("Prepared Chair dataset failed its training contract")
    if set(manifest.get("agents", {})) != set(AGENTS):
        raise ValueError("Prepared Chair dataset must contain all three synchronized agents")
    if manifest.get("spatial_label_scheme") != "chair_planar_distance_rank_v1":
        raise ValueError("Prepared Chair dataset still uses the shortcut robot-relative labels")
    permutations = manifest.get("assignment_permutation_counts", [])
    if (
        len(permutations) != 6
        or sum(item.get("count", 0) for item in permutations) != 40
        or any(set(item.get("assignment", [])) != set(SPATIAL_LEGS) for item in permutations)
    ):
        raise ValueError("Chair VLM/VLA training requires all six distance-rank permutations")
    if manifest.get("pi05") != {
        "agent": "north_left",
        "episodes": 40,
        "frames": manifest["agents"]["north_left"]["frames"],
        "storage": "compressed_npz_per_episode",
    }:
        raise ValueError("Prepared Chair dataset has no audited π0.5 episode view")
    audit = json.loads((root / "audit.json").read_text())
    if audit.get("passed") is not True or not audit.get("files_sha256"):
        raise ValueError("Prepared Chair dataset has no passing immutable audit")
    for relative, expected in audit["files_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Prepared Chair dataset changed: {relative}")
    for agent, report in manifest["agents"].items():
        info = json.loads((root / "groot" / agent / "meta/info.json").read_text())
        if (
            info.get("total_episodes") != 40
            or info.get("total_frames") != report.get("frames")
            or info.get("fps") != float(DATASET_FPS)
            or info.get("features", {}).get("action", {}).get("shape") != [STORED_ACTION_DIM]
        ):
            raise ValueError(f"Prepared {agent} LeRobot metadata is inconsistent")
    pi05_rows = 0
    for episode_index in range(40):
        path = root / "pi05/north_left" / f"episode_{episode_index:06d}.npz"
        with np.load(path, allow_pickle=False) as payload:
            states = payload["state"]
            actions = payload["action"]
            tasks = payload["task_index"]
            if (
                states.ndim != 2
                or states.shape[1] != STATE_DIM
                or actions.shape != (len(states), STORED_ACTION_DIM)
                or tasks.shape != (len(states),)
            ):
                raise ValueError(f"Prepared π0.5 arrays are inconsistent: {path}")
            pi05_rows += len(states)
    if pi05_rows != manifest["pi05"]["frames"]:
        raise ValueError("Prepared π0.5 row count differs from the synchronized dataset")
    return manifest
