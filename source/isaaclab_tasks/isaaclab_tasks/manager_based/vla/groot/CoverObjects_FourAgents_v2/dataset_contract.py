"""Validate a prepared, audited 40-episode dataset before either model can train."""
from collections import Counter
import hashlib
import json

from .paths import artifact_path
from .ee_delta import EE_ACTION_SCALE, MAX_ROTATION_STEP_RAD, MAX_TRANSLATION_STEP_M
from .task_contract import (
    ACTION_DIM,
    AGENTS,
    COVER_ASSEMBLY_WARMUP_FRAMES,
    DEMONSTRATIONS_PER_SHAPE,
    FPS,
    SCHEMA,
    STATE_DIM,
    TRAINING_ACTION_DIM,
    TRAINING_SHAPES,
    VALIDATION_COUNTS,
)


def _validate_manifest(manifest, counts, split):
    expected = {"schema": SCHEMA, "representation": "relative_ee_cartesian_axis_angle_10hz", "fps": FPS,
                "state_dim": STATE_DIM, "action_dim": ACTION_DIM,
                "stored_action_dim": TRAINING_ACTION_DIM,
                "ee_label_source": "executed_relative_ee_command",
                "native_ee_execution": True,
                "ee_delta_frame": "robot_base", "ee_rotation": "axis_angle_rotation_vector_radians",
                "ee_action_scale": EE_ACTION_SCALE,
                "ee_translation_norm_limit_m": MAX_TRANSLATION_STEP_M,
                "ee_rotation_norm_limit_rad": MAX_ROTATION_STEP_RAD,
                "instruction_label_source": "recorded_simulator_oracle_phase_instruction",
                "vlm_output_in_vla_dataset": False,
                "object_scale": 1.0,
                "normalization_split": "train"}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Dataset motor/memory/timing contract mismatch")
    episodes = manifest.get("episodes", [])
    total = sum(counts.values())
    if len(episodes) != total:
        raise ValueError(f"Requires {total} distinct joint episodes for {split}, not agent copies")
    if Counter(e.get("shape") for e in episodes) != Counter(counts):
        raise ValueError(f"Requires exactly {counts} episodes for {split}; triangle is excluded")
    if len({e["episode_id"] for e in episodes}) != total or len({e["source_sha256"] for e in episodes}) != total:
        raise ValueError("Duplicate episodes or source hashes")
    if len({(e["shape"], e["spawn_seed"]) for e in episodes}) != total:
        raise ValueError("Duplicate shape/spawn seed")
    if any(e.get("success") is not True or e.get("split") != split
           or e.get("dispatch_verified") is not True for e in episodes):
        raise ValueError("Only verified complete training episodes are accepted")
    temporal = manifest.get("temporal_preprocessing", {})
    required_temporal = {
        "schema": "coverobjects_temporal_contract_v2",
        "training_phase_guard": "stored_last_dimension_not_model_output",
        "cross_phase_future_actions": "masked_from_loss",
        "cover_assembly_physics_settle_frames_removed": COVER_ASSEMBLY_WARMUP_FRAMES,
    }
    if any(temporal.get(key) != value for key, value in required_temporal.items()):
        raise ValueError("Missing corrected temporal preprocessing contract")
    for episode in episodes:
        ranges = episode.get("dropped_ranges", [])
        cover = [row for row in ranges if row.get("phase") == "cover_assembly"]
        if (len(cover) != 1 or cover[0].get("frames") != COVER_ASSEMBLY_WARMUP_FRAMES
                or episode.get("source_frames", 0) - sum(row.get("frames", 0) for row in ranges)
                   != episode.get("converted_frames")):
            raise ValueError("Episode temporal trim provenance mismatch")
    if set(manifest.get("agents", [])) != set(AGENTS):
        raise ValueError("All four synchronized agent datasets are required")
    return manifest


def validate_manifest(manifest):
    return _validate_manifest(manifest, dict.fromkeys(TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE), "train")


def validate_validation_manifest(manifest, training_manifest, training_digest):
    validate_manifest(training_manifest)
    _validate_manifest(manifest, VALIDATION_COUNTS, "validation")
    if (len(training_digest) != 64 or manifest.get("normalization_source_sha256") != training_digest
            or manifest.get("environment_profile") != training_manifest.get("environment_profile")):
        raise ValueError("Validation must use its pinned training normalization and environment profile")
    train, validation = training_manifest["episodes"], manifest["episodes"]
    for key in ("episode_id", "source_sha256", "source"):
        if {e[key] for e in train} & {e[key] for e in validation}:
            raise ValueError(f"Train/validation leakage: {key}")
    if {(e["shape"],e["spawn_seed"]) for e in train} & {(e["shape"],e["spawn_seed"]) for e in validation}:
        raise ValueError("Train/validation leakage: shape/spawn seed")
    return manifest


def validate_dataset(root, *, training_root=None):
    root = artifact_path(root)
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    validation = manifest.get("dataset_split") == "validation"
    if validation:
        if training_root is None:
            raise ValueError("Validation dataset requires an explicitly audited training root")
        training_root = artifact_path(training_root)
        training_manifest, training_digest = validate_dataset(training_root)
        validate_validation_manifest(manifest, training_manifest, training_digest)
    else:
        validate_manifest(manifest)
    audit = json.loads((root / "audit.json").read_text())
    if audit.get("passed") is not True or audit.get("manifest_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Missing/stale dataset audit")
    hashes = audit.get("files_sha256", {})
    if not hashes:
        raise ValueError("Audit must include dataset file checksums")
    for relative, expected in hashes.items():
        path = artifact_path(root / relative)
        if not path.is_relative_to(root):
            raise ValueError("Dataset checksum path escapes its root")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Dataset changed: {relative}")
    for agent in AGENTS:
        info_path = f"{agent}/meta/info.json"
        if info_path not in hashes:
            raise ValueError("Agent metadata must be included in the audit")
        info = json.loads((root / info_path).read_text())
        expected_frames = sum(episode["converted_frames"] for episode in manifest["episodes"])
        if (info["total_episodes"] != len(manifest["episodes"]) or info["fps"] != FPS
                or info["total_frames"] != expected_frames):
            raise ValueError(f"Invalid {agent} dataset size/timing")
        for pattern in ("data/**/*.parquet", "videos/**/*.mp4", "meta/*.json*"):
            files = list((root / agent).glob(pattern))
            if not files or any(str(p.relative_to(root)) not in hashes for p in files):
                raise ValueError(f"Missing/unaudited {agent} {pattern}")
        if validation and (root / agent / "meta/stats.json").read_bytes() != (training_root / agent / "meta/stats.json").read_bytes():
            raise ValueError("Validation normalization differs from training statistics")
    return manifest, hashlib.sha256(raw).hexdigest()
