"""Conservatively rebalanced causal DONE head for CoverObjects checkpoints."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature

from .task_contract import DONE_CANDIDATE_WINDOW_STEPS


DONE_LOSS_WEIGHT = 0.01
DONE_HEAD_PREFIX = "done_head."
DONE_COMPACT_MANIFEST = "causal_done_checkpoint.json"
DONE_COMPACT_WEIGHTS = "done_head.safetensors"
DONE_POSITIVE_BCE_WEIGHT = 8.0
DONE_TARGET_SAMPLING_PROBABILITY = 0.024
def causal_done_candidate_mask(action, episodes=None, frames=None):
    """Expand each causal publication pulse into its preceding evidence window."""
    import numpy as np

    action = np.asarray(action, dtype=np.float32)
    if action.ndim != 2 or action.shape[1] != 11 or not np.isfinite(action).all():
        raise ValueError(f"invalid CoverObjects action array: {action.shape}")
    count = len(action)
    episodes = (np.zeros(count, dtype=np.int64) if episodes is None
                else np.asarray(episodes, dtype=np.int64))
    frames = (np.arange(count, dtype=np.int64) if frames is None
              else np.asarray(frames, dtype=np.int64))
    if episodes.shape != (count,) or frames.shape != (count,):
        raise ValueError("DONE candidate episode/frame arrays have wrong shape")
    coordination = np.isin(action[:, 10], (1.0, 3.0))
    pulses = (action[:, 9] >= 0.5) & coordination
    candidate = np.zeros(count, dtype=bool)
    for index in np.flatnonzero(pulses):
        start = index - DONE_CANDIDATE_WINDOW_STEPS + 1
        if start < 0:
            raise ValueError("causal DONE pulse lacks its complete evidence window")
        rows = np.arange(start, index + 1)
        if (not np.all(episodes[rows] == episodes[index])
                or not np.array_equal(frames[rows], np.arange(
                    frames[index] - len(rows) + 1, frames[index] + 1))
                or not np.all(action[rows, 10] == action[index, 10])):
            raise ValueError("causal DONE evidence window crosses an episode or phase boundary")
        candidate[rows] = True
    return candidate, pulses


def causal_done_positive_weight(dataset_agent_root: Path) -> tuple[float, dict]:
    """Audit labels and return the fixed conservative BCE positive weight."""
    import numpy as np
    import pyarrow.parquet as pq

    paths = sorted((dataset_agent_root / "data").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet episodes below {dataset_agent_root}")
    frames = positives = pulses = excluded_post_task = 0
    for path in paths:
        table = pq.read_table(path, columns=["episode_index", "frame_index", "action"])
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        episodes = np.asarray(table["episode_index"], dtype=np.int64)
        frame_indices = np.asarray(table["frame_index"], dtype=np.int64)
        coordination = (action[:, 10] == 1) | (action[:, 10] == 3)
        excluded_post_task += int(((action[:, 9] >= 0.5) & ~coordination).sum())
        candidate, raw_pulses = causal_done_candidate_mask(
            action, episodes=episodes, frames=frame_indices)
        frames += len(candidate)
        positives += int(candidate.sum())
        pulses += int(raw_pulses.sum())
        indices = np.flatnonzero(np.diff(np.r_[False, raw_pulses, False]))
        if len(indices) and not np.all(indices[1::2] - indices[::2] == 1):
            raise ValueError(f"DONE must remain a one-frame causal publication pulse: {path}")
    if (positives <= 0 or pulses <= 0
            or positives != pulses * DONE_CANDIDATE_WINDOW_STEPS
            or positives >= frames):
        raise ValueError("invalid causal DONE label distribution")
    imbalance = float(frames - positives) / positives
    return DONE_POSITIVE_BCE_WEIGHT, {"frames": frames, "positive": positives,
                    "negative": frames - positives,
                    "publication_pulses": pulses, "all_raw_pulse_lengths_one": True,
                    "candidate_window_steps": DONE_CANDIDATE_WINDOW_STEPS,
                    "excluded_non_coordination_done_rows": excluded_post_task,
                    "raw_class_imbalance": imbalance,
                    "positive_bce_weight": DONE_POSITIVE_BCE_WEIGHT,
                    "target_sampling_probability": DONE_TARGET_SAMPLING_PROBABILITY}


def causal_done_sampling_weights(dataset_agent_root: Path, all_steps) -> tuple[torch.Tensor, dict]:
    """Return row weights whose total positive sampling mass is exactly 2.4%.

    The numeric weight on a rare terminal row is intentionally larger than one.
    It is only a sampler ratio; it is not multiplied into the BCE loss.  The
    auditable quantity is the resulting total positive probability.
    """
    import numpy as np
    import pyarrow.parquet as pq

    positive_locations = set()
    for path in sorted((dataset_agent_root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index", "action"])
        episodes = np.asarray(table["episode_index"], dtype=np.int64)
        frames = np.asarray(table["frame_index"], dtype=np.int64)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        positive, _ = causal_done_candidate_mask(
            action, episodes=episodes, frames=frames)
        for episode, frame in zip(episodes[positive], frames[positive], strict=True):
            positive_locations.add((int(episode), int(frame)))
    locations = [(int(episode), int(frame)) for episode, frame in all_steps]
    positive_indices = [index for index, location in enumerate(locations)
                        if location in positive_locations]
    if len(positive_indices) != len(positive_locations) or not positive_indices:
        raise ValueError("LeRobot row ordering did not cover every causal DONE location")
    positive = len(positive_indices)
    negative = len(locations) - positive
    target = DONE_TARGET_SAMPLING_PROBABILITY
    row_weight = target * negative / ((1.0 - target) * positive)
    weights = torch.ones(len(locations), dtype=torch.double)
    weights[positive_indices] = row_weight
    achieved = float(weights[positive_indices].sum() / weights.sum())
    if abs(achieved - target) > 1e-12:
        raise RuntimeError("Causal DONE sampler probability calculation drifted")
    return weights, {
        "strategy": "weighted_random_sampler_with_replacement",
        "epoch_draws": len(locations),
        "positive_rows": positive,
        "negative_rows": negative,
        "positive_row_sampler_weight": row_weight,
        "target_positive_sampling_probability": target,
        "achieved_positive_sampling_probability": achieved,
        "positive_dataset_indices": positive_indices,
    }


class DoneHead(nn.Module):
    """Predict the current causal DONE publication from vision and state."""

    def __init__(self, backbone_dim: int, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(backbone_dim + state_dim),
            nn.Linear(backbone_dim + state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, backbone_outputs: BatchFeature, state: torch.Tensor) -> torch.Tensor:
        features = backbone_outputs["backbone_features"]
        mask = backbone_outputs.get("backbone_attention_mask")
        if mask is None:
            pooled = features.mean(dim=1)
        else:
            weight = mask.to(dtype=features.dtype).unsqueeze(-1)
            pooled = (features * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        return self.network(torch.cat((pooled, state[:, -1]), dim=-1))


def _positive_weight_from_environment() -> float:
    raw = os.environ.get("COVEROBJECTS_DONE_POSITIVE_WEIGHT")
    if raw is None:
        return 1.0
    value = float(raw)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"invalid causal DONE positive weight: {value}")
    return value


def _checkpoint_has_done_head(checkpoint: Path) -> bool:
    if ((checkpoint / DONE_COMPACT_MANIFEST).is_file()
            and (checkpoint / DONE_COMPACT_WEIGHTS).is_file()):
        return True
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map", {})
        return any(key.startswith(DONE_HEAD_PREFIX) for key in mapping)
    single = checkpoint / "model.safetensors"
    if not single.is_file():
        return False
    with safe_open(single, framework="pt", device="cpu") as handle:
        return any(key.startswith(DONE_HEAD_PREFIX) for key in handle.keys())


def attach_done_head(model, *, loss_weight: float = DONE_LOSS_WEIGHT,
                     positive_weight: float | None = None):
    if hasattr(model, "done_head"):
        return model
    config = model.action_head.config
    model.done_head = DoneHead(int(config.backbone_embedding_dim), int(config.max_state_dim))
    # This is a correction of terminal communication, not another motion
    # fine-tune. Preserve every parent tensor bit-for-bit and train only the
    # small binary head.
    model.requires_grad_(False)
    model.done_head.requires_grad_(True)
    model.done_loss_weight = float(loss_weight)
    model.done_positive_weight = float(
        _positive_weight_from_environment() if positive_weight is None else positive_weight)
    if model.done_positive_weight < 1.0 or not math.isfinite(model.done_positive_weight):
        raise ValueError("DONE positive weight must be finite and at least one")
    print(f"CoverObjects causal DONE positive weight: {model.done_positive_weight}")
    print(f"CoverObjects causal DONE loss weight: {model.done_loss_weight}")

    def forward_with_done(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.done_head(backbone_outputs, action_inputs.state).float()
        required = ("done_target", "done_loss_valid", "done_transition_weight")
        if any(name not in action_inputs for name in required):
            raise KeyError("DONE-aware batch is missing target, validity, or transition weight")
        target = action_inputs.done_target.float().reshape_as(logits)
        valid = action_inputs.done_loss_valid.bool().reshape_as(logits)
        transition = action_inputs.done_transition_weight.float().reshape_as(logits)
        if torch.any(transition < 1.0):
            raise ValueError("DONE transition weights must be at least one")
        positive = target.new_tensor(self.done_positive_weight)
        sample_weight = torch.where(target >= 0.5, positive, torch.ones_like(target)) * transition
        per_value = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        done_loss = (per_value * sample_weight * valid.to(per_value.dtype)).sum() / valid.sum().clamp_min(1)
        if self.training:
            # The frozen diffusion head has no role in a DONE-only optimizer
            # update. Avoid its expensive denoising forward during training.
            action_outputs = BatchFeature(data={})
            action_loss = done_loss.new_zeros(())
        else:
            action_outputs = self.action_head(backbone_outputs, action_inputs)
            self.validate_data(action_outputs, backbone_outputs, is_training=True)
            action_loss = action_outputs["loss"]
        action_outputs["action_loss"] = action_loss.detach()
        action_outputs["done_loss"] = done_loss.detach()
        action_outputs["done_probability"] = torch.sigmoid(logits.detach())
        action_outputs["loss"] = action_loss + self.done_loss_weight * done_loss
        return action_outputs

    @torch.no_grad()
    def get_action_with_done(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.done_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=False)
        action_outputs["done_probability"] = torch.sigmoid(logits)
        return action_outputs

    model.forward = MethodType(forward_with_done, model)
    model.get_action = MethodType(get_action_with_done, model)
    return model


def load_done_head_weights(model, checkpoint: Path) -> None:
    checkpoint = checkpoint.expanduser().resolve()
    attach_done_head(model)
    compact = checkpoint / DONE_COMPACT_WEIGHTS
    index = checkpoint / "model.safetensors.index.json"
    if compact.is_file():
        with safe_open(compact, framework="pt", device="cpu") as handle:
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        model.done_head.load_state_dict(state, strict=True)
        return
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map", {})
        key_to_file = {key: checkpoint / filename for key, filename in mapping.items()
                       if key.startswith(DONE_HEAD_PREFIX)}
    else:
        single = checkpoint / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"no safetensors checkpoint in {checkpoint}")
        with safe_open(single, framework="pt", device="cpu") as handle:
            key_to_file = {key: single for key in handle.keys() if key.startswith(DONE_HEAD_PREFIX)}
    if not key_to_file:
        raise RuntimeError(f"checkpoint has no causal DONE head: {checkpoint}")
    state = {}
    for filename in sorted(set(key_to_file.values())):
        wanted = {key for key, value in key_to_file.items() if value == filename}
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for key in wanted:
                state[key.removeprefix(DONE_HEAD_PREFIX)] = handle.get_tensor(key)
    model.done_head.load_state_dict(state, strict=True)


def compact_done_checkpoint(checkpoint: Path, model, *, parent_model: Path,
                            parent_sha256: str) -> dict:
    """Replace duplicate frozen 3B tensors with a hash-bound DONE-head delta."""
    from safetensors.torch import save_file

    checkpoint = checkpoint.resolve()
    parent_model = parent_model.resolve()
    if (len(parent_sha256) != 64
            or any(character not in "0123456789abcdef" for character in parent_sha256)):
        raise ValueError("Invalid parent checkpoint digest")
    if not (checkpoint / "trainer_state.json").is_file():
        raise FileNotFoundError("Trainer checkpoint state is missing before compaction")
    metadata = checkpoint / "experiment_cfg/metadata.json"
    if not metadata.is_file():
        source_metadata = parent_model / "experiment_cfg/metadata.json"
        if not source_metadata.is_file():
            raise FileNotFoundError("Neither correction nor parent checkpoint has normalization metadata")
        metadata.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_metadata, metadata)
    state = {key: value.detach().cpu().contiguous()
             for key, value in model.done_head.state_dict().items()}
    temporary = checkpoint / (DONE_COMPACT_WEIGHTS + ".tmp")
    save_file(state, temporary)
    temporary.replace(checkpoint / DONE_COMPACT_WEIGHTS)
    manifest = {
        "schema": "coverobjects_causal_done_checkpoint_v1",
        "parent_model": str(parent_model),
        "parent_sha256": parent_sha256,
        "motion_tensors_stored_here": False,
        "motion_parameters_frozen": True,
        "trainable_module": "done_head",
        "done_positive_bce_weight": DONE_POSITIVE_BCE_WEIGHT,
        "done_target_sampling_probability": DONE_TARGET_SAMPLING_PROBABILITY,
        "done_candidate_window_steps": DONE_CANDIDATE_WINDOW_STEPS,
        "done_loss_coefficient": DONE_LOSS_WEIGHT,
    }
    target = checkpoint / DONE_COMPACT_MANIFEST
    temp_manifest = target.with_suffix(".tmp")
    temp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temp_manifest.replace(target)
    for path in checkpoint.glob("model*.safetensors"):
        path.unlink()
    for name in ("model.safetensors.index.json", "config.json", "generation_config.json"):
        (checkpoint / name).unlink(missing_ok=True)
    return manifest


def resolve_compact_done_parent(checkpoint: Path) -> tuple[Path, dict]:
    checkpoint = checkpoint.resolve()
    manifest_path = checkpoint / DONE_COMPACT_MANIFEST
    weights = checkpoint / DONE_COMPACT_WEIGHTS
    if not manifest_path.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Incomplete causal DONE checkpoint: {checkpoint}")
    manifest = json.loads(manifest_path.read_text())
    parent = Path(manifest.get("parent_model", "")).resolve()
    digest = manifest.get("parent_sha256", "")
    if (manifest.get("schema") != "coverobjects_causal_done_checkpoint_v1"
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or not (parent / "config.json").is_file()
            or not (parent / "model.safetensors.index.json").is_file()):
        raise ValueError(f"Invalid causal DONE checkpoint manifest: {manifest_path}")
    return parent, manifest


def install_from_pretrained_patch(model_class, *, positive_weight: float):
    """Attach a new head to a motion checkpoint or restore one from a correction checkpoint."""
    if getattr(model_class, "_coverobjects_done_patch_installed", False):
        return
    original = model_class.from_pretrained.__func__

    def patched(cls, *args, **kwargs):
        source = kwargs.get("pretrained_model_name_or_path", args[0] if args else None)
        model = original(cls, *args, **kwargs)
        attach_done_head(model, positive_weight=positive_weight)
        if source is not None:
            checkpoint = Path(str(source)).expanduser()
            if checkpoint.is_dir() and _checkpoint_has_done_head(checkpoint):
                load_done_head_weights(model, checkpoint)
        return model

    model_class.from_pretrained = classmethod(patched)
    model_class._coverobjects_done_patch_installed = True
