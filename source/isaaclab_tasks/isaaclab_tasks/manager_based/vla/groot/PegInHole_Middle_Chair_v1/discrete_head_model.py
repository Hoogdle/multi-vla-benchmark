"""Jointly trained Chair gripper/REQUEST/READY/DONE binary head."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature


DISCRETE_NAMES = ("gripper_closed", "request_candidate", "ready_candidate", "done_candidate")
DISCRETE_LOSS_WEIGHT = 0.01
HEAD_PREFIX = "chair_discrete_head."


class ChairDiscreteHead(nn.Module):
    def __init__(self, backbone_dim: int, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(backbone_dim + state_dim),
            nn.Linear(backbone_dim + state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(DISCRETE_NAMES)),
        )

    def forward(self, backbone_outputs: BatchFeature, state: torch.Tensor) -> torch.Tensor:
        features = backbone_outputs["backbone_features"]
        mask = backbone_outputs.get("backbone_attention_mask")
        if mask is None:
            pooled = features.mean(dim=1)
        else:
            weight = mask.to(dtype=features.dtype).unsqueeze(-1)
            pooled = (features * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        current_state = state[:, -1].clone()
        # Prevent the gripper classifier from solving its label by copying the
        # two measured finger joints. Motion diffusion still receives them.
        current_state[:, 7:9] = 0.0
        return self.network(torch.cat((pooled, current_state), dim=-1))


def _weights_from_environment() -> list[float]:
    raw = os.environ.get("CHAIR_DISCRETE_POSITIVE_WEIGHTS")
    if raw is None:
        raise RuntimeError("CHAIR_DISCRETE_POSITIVE_WEIGHTS is required")
    values = [float(value) for value in json.loads(raw)]
    if len(values) != len(DISCRETE_NAMES):
        raise ValueError("Chair requires four discrete positive weights")
    if any(not math.isfinite(value) or value < 1.0 for value in values):
        raise ValueError(f"Invalid Chair discrete positive weights: {values}")
    return values


def synchronize_saved_trainability_config(
    model, *, tune_llm: bool, tune_visual: bool,
    tune_projector: bool, tune_diffusion_model: bool,
) -> None:
    for section_name, values in (
        ("backbone_cfg", {"tune_llm": tune_llm, "tune_visual": tune_visual}),
        ("action_head_cfg", {
            "tune_projector": tune_projector,
            "tune_diffusion_model": tune_diffusion_model,
        }),
    ):
        section = getattr(model.config, section_name, None)
        if not isinstance(section, dict):
            raise TypeError(f"GR00T config.{section_name} must be a dict")
        section.update({key: bool(value) for key, value in values.items()})


def attach_discrete_head(
    model, *, positive_weights: list[float] | None = None,
    loss_weight: float = DISCRETE_LOSS_WEIGHT,
):
    if hasattr(model, "chair_discrete_head"):
        return model
    config = model.action_head.config
    model.chair_discrete_head = ChairDiscreteHead(
        int(config.backbone_embedding_dim), int(config.max_state_dim)
    )
    model.chair_discrete_head.requires_grad_(True)
    weights = _weights_from_environment() if positive_weights is None else positive_weights
    if len(weights) != len(DISCRETE_NAMES):
        raise ValueError("Chair requires four discrete positive weights")
    if any(not math.isfinite(float(value)) or float(value) < 1.0 for value in weights):
        raise ValueError(f"Invalid Chair discrete positive weights: {weights}")
    model.chair_discrete_positive_weights = [float(value) for value in weights]
    model.chair_discrete_loss_weight = float(loss_weight)

    def forward_with_discrete(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.chair_discrete_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=True)
        required = ("discrete_target", "discrete_loss_valid", "discrete_transition_weight")
        if any(name not in action_inputs for name in required):
            raise KeyError("Chair batch is missing discrete target metadata")
        target = action_inputs.discrete_target.float().reshape_as(logits)
        valid = action_inputs.discrete_loss_valid.bool().reshape_as(logits)
        transition = action_inputs.discrete_transition_weight.float().reshape_as(logits)
        if torch.any(transition < 1.0):
            raise ValueError("Chair discrete transition weights must be at least one")
        positive = target.new_tensor(self.chair_discrete_positive_weights).reshape(1, -1)
        sample_weight = torch.where(target >= 0.5, positive, torch.ones_like(target)) * transition
        per_value = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        denominator = valid.sum(dim=0).clamp_min(1).to(per_value.dtype)
        per_channel = (
            per_value * sample_weight * valid.to(per_value.dtype)
        ).sum(dim=0) / denominator
        discrete_loss = per_channel.mean()
        action_loss = action_outputs["loss"]
        action_outputs["action_loss"] = action_loss.detach()
        action_outputs["discrete_loss"] = discrete_loss.detach()
        action_outputs["discrete_probability"] = torch.sigmoid(logits.detach())
        action_outputs["loss"] = action_loss + self.chair_discrete_loss_weight * discrete_loss
        return action_outputs

    @torch.no_grad()
    def get_action_with_discrete(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.chair_discrete_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=False)
        action_outputs["discrete_probability"] = torch.sigmoid(logits)
        return action_outputs

    model.forward = MethodType(forward_with_discrete, model)
    model.get_action = MethodType(get_action_with_discrete, model)
    print(f"Chair discrete outputs: {DISCRETE_NAMES}")
    print(f"Chair discrete positive weights: {model.chair_discrete_positive_weights}")
    print(f"Chair discrete loss weight: {model.chair_discrete_loss_weight}")
    return model


def install_from_pretrained_patch(model_class, *, positive_weights: list[float]) -> None:
    if getattr(model_class, "_chair_discrete_patch_installed", False):
        return
    original = model_class.from_pretrained.__func__

    def from_pretrained_with_discrete(cls, *args, **kwargs):
        trainability = {
            "tune_llm": bool(kwargs.get("tune_llm", False)),
            "tune_visual": bool(kwargs.get("tune_visual", True)),
            "tune_projector": bool(kwargs.get("tune_projector", True)),
            "tune_diffusion_model": bool(kwargs.get("tune_diffusion_model", True)),
        }
        model = original(cls, *args, **kwargs)
        synchronize_saved_trainability_config(model, **trainability)
        return attach_discrete_head(model, positive_weights=positive_weights)

    model_class.from_pretrained = classmethod(from_pretrained_with_discrete)
    model_class._chair_discrete_patch_installed = True


def checkpoint_has_discrete_head(checkpoint: Path) -> bool:
    checkpoint = checkpoint.expanduser().resolve()
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map", {})
        return any(key.startswith(HEAD_PREFIX) for key in mapping)
    single = checkpoint / "model.safetensors"
    if not single.is_file():
        return False
    with safe_open(single, framework="pt", device="cpu") as handle:
        return any(key.startswith(HEAD_PREFIX) for key in handle.keys())


def load_discrete_head_weights(model, checkpoint: Path) -> None:
    checkpoint = checkpoint.expanduser().resolve()
    attach_discrete_head(model, positive_weights=[1.0] * len(DISCRETE_NAMES))
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text()).get("weight_map", {})
        key_to_file = {
            key: checkpoint / filename for key, filename in mapping.items()
            if key.startswith(HEAD_PREFIX)
        }
    else:
        single = checkpoint / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No safetensors checkpoint in {checkpoint}")
        with safe_open(single, framework="pt", device="cpu") as handle:
            key_to_file = {
                key: single for key in handle.keys() if key.startswith(HEAD_PREFIX)
            }
    if not key_to_file:
        raise RuntimeError(f"Checkpoint has no Chair discrete head: {checkpoint}")
    state = {}
    for filename in sorted(set(key_to_file.values())):
        wanted = {key for key, value in key_to_file.items() if value == filename}
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for key in wanted:
                state[key.removeprefix(HEAD_PREFIX)] = handle.get_tensor(key)
    model.chair_discrete_head.load_state_dict(state, strict=True)
