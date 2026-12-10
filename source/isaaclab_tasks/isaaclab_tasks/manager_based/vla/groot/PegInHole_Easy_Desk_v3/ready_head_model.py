"""Attach a balanced binary READY head to an official GR00T N1.5 model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature


READY_LOSS_WEIGHT = 0.01
READY_NEGATIVE_SAMPLE_WEIGHT = 1.0
# 15D state = 9 joints + READY3 + DONE3.
READY_MEMORY_START = 9
READY_MEMORY_END = 12


def balanced_ready_positive_sample_weight(class_counts: dict[str, int]) -> float:
    negative = int(class_counts.get("negative", 0))
    positive = int(class_counts.get("positive", 0))
    if negative <= 0 or positive <= 0:
        raise ValueError(f"READY needs positive and negative rows, got {class_counts}")
    return float(negative / positive)


def synchronize_saved_trainability_config(
    model,
    *,
    tune_llm: bool,
    tune_visual: bool,
    tune_projector: bool,
    tune_diffusion_model: bool,
) -> None:
    for section_name, values in (
        ("backbone_cfg", {"tune_llm": bool(tune_llm), "tune_visual": bool(tune_visual)}),
        (
            "action_head_cfg",
            {
                "tune_projector": bool(tune_projector),
                "tune_diffusion_model": bool(tune_diffusion_model),
            },
        ),
    ):
        section = getattr(model.config, section_name, None)
        if not isinstance(section, dict):
            raise TypeError(f"GR00T config.{section_name} must be a dict")
        section.update(values)


class DeskReadyBinaryHead(nn.Module):
    """Predict the current READY event from visual-language features and state."""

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
        attention = backbone_outputs.get("backbone_attention_mask")
        if attention is None:
            pooled = features.mean(dim=1)
        else:
            weight = attention.to(dtype=features.dtype).unsqueeze(-1)
            pooled = (features * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        current_state = state[:, -1].clone()
        if current_state.shape[-1] < READY_MEMORY_END:
            raise ValueError("Padded policy state is too short for desk READY memory")
        # Prevent the classifier from copying its own/peer latched READY bits.
        # DONE and physical observations remain available as causal inputs.
        current_state[:, READY_MEMORY_START:READY_MEMORY_END] = 0.0
        return self.network(torch.cat((pooled, current_state), dim=-1)).squeeze(-1)


def attach_ready_head(
    model,
    *,
    positive_sample_weight: float = 1.0,
    loss_weight: float = READY_LOSS_WEIGHT,
):
    if hasattr(model, "ready_head"):
        return model
    if not math.isfinite(positive_sample_weight) or positive_sample_weight <= 0.0:
        raise ValueError("READY positive sample weight must be finite and positive")
    action_cfg = model.action_head.config
    model.ready_head = DeskReadyBinaryHead(
        int(action_cfg.backbone_embedding_dim), int(action_cfg.max_state_dim)
    )
    model.ready_head.requires_grad_(True)
    if not any(parameter.requires_grad for parameter in model.ready_head.parameters()):
        raise RuntimeError("Desk READY head has no trainable parameters")
    model.ready_loss_weight = float(loss_weight)
    model.ready_positive_sample_weight = float(positive_sample_weight)

    def forward_with_ready(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        ready_logits = self.ready_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=True)
        if "ready_target" not in action_inputs or "ready_loss_valid" not in action_inputs:
            raise KeyError("Desk READY-aware batch lacks target/valid mask")
        target = action_inputs.ready_target.float().reshape_as(ready_logits)
        valid = action_inputs.ready_loss_valid.bool().reshape_as(ready_logits)
        sample_weight = torch.where(
            target >= 0.5,
            target.new_tensor(self.ready_positive_sample_weight),
            target.new_tensor(READY_NEGATIVE_SAMPLE_WEIGHT),
        )
        per_sample = F.binary_cross_entropy_with_logits(ready_logits, target, reduction="none")
        ready_loss = (
            per_sample * sample_weight * valid.to(sample_weight.dtype)
        ).sum() / valid.sum().clamp_min(1).to(sample_weight.dtype)
        action_loss = action_outputs["loss"]
        action_outputs["action_loss"] = action_loss.detach()
        action_outputs["ready_loss"] = ready_loss.detach()
        action_outputs["ready_probability"] = torch.sigmoid(ready_logits.detach())
        action_outputs["loss"] = action_loss + self.ready_loss_weight * ready_loss
        return action_outputs

    @torch.no_grad()
    def get_action_with_ready(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        ready_logits = self.ready_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=False)
        action_outputs["ready_probability"] = torch.sigmoid(ready_logits)
        return action_outputs

    model.forward = MethodType(forward_with_ready, model)
    model.get_action = MethodType(get_action_with_ready, model)
    return model


def install_from_pretrained_patch(model_class, *, positive_sample_weight: float) -> None:
    """Register the same READY head in official training and inference loads."""

    if getattr(model_class, "_desk_ready_patch_installed", False):
        return
    original = model_class.from_pretrained.__func__

    def from_pretrained_with_ready(cls, *args, **kwargs):
        trainability = {
            "tune_llm": bool(kwargs.get("tune_llm", False)),
            "tune_visual": bool(kwargs.get("tune_visual", True)),
            "tune_projector": bool(kwargs.get("tune_projector", True)),
            "tune_diffusion_model": bool(kwargs.get("tune_diffusion_model", True)),
        }
        model = original(cls, *args, **kwargs)
        synchronize_saved_trainability_config(model, **trainability)
        attach_ready_head(model, positive_sample_weight=positive_sample_weight)
        source = args[0] if args else kwargs.get("pretrained_model_name_or_path")
        if source is not None and Path(str(source)).is_dir():
            checkpoint = Path(str(source))
            index = checkpoint / "model.safetensors.index.json"
            if index.is_file() and any(
                key.startswith("ready_head.")
                for key in json.loads(index.read_text())["weight_map"]
            ):
                load_ready_head_weights(model, checkpoint)
        return model

    model_class.from_pretrained = classmethod(from_pretrained_with_ready)
    model_class._desk_ready_patch_installed = True


def load_ready_head_weights(model, checkpoint: Path) -> None:
    checkpoint = checkpoint.expanduser().resolve()
    attach_ready_head(model)
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        key_to_file = {
            key: checkpoint / filename
            for key, filename in weight_map.items()
            if key.startswith("ready_head.")
        }
    else:
        single = checkpoint / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No safetensors checkpoint in {checkpoint}")
        with safe_open(single, framework="pt", device="cpu") as handle:
            key_to_file = {
                key: single for key in handle.keys() if key.startswith("ready_head.")
            }
    if not key_to_file:
        raise RuntimeError(f"Checkpoint has no desk ready_head weights: {checkpoint}")
    state = {}
    for filename in sorted(set(key_to_file.values())):
        wanted = {key for key, path in key_to_file.items() if path == filename}
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for key in wanted:
                state[key.removeprefix("ready_head.")] = handle.get_tensor(key)
    model.ready_head.load_state_dict(state, strict=True)
