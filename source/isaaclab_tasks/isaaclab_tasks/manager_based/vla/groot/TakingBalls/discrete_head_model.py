"""Three binary control heads for gripper, access request, and done publication."""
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


DISCRETE_NAMES = ("gripper_closed", "access_request", "done_candidate")
DISCRETE_LOSS_WEIGHT = 0.01


class DiscreteControlHead(nn.Module):
    def __init__(self, backbone_dim: int, state_dim: int, hidden_dim: int = 256,
                 mask_measured_gripper: bool = True):
        super().__init__()
        self.mask_measured_gripper = bool(mask_measured_gripper)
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
        current_state = state[:, -1]
        # Do not let the classifier minimize gripper loss by copying the two
        # measured finger positions. The wrist/external images and arm pose
        # must determine when to close or open; the diffusion action expert
        # still receives the complete unmodified state.
        if self.mask_measured_gripper:
            current_state = current_state.clone()
            current_state[:, 7:9] = 0.0
        return self.network(torch.cat((pooled, current_state), dim=-1))


def synchronize_saved_trainability_config(model, *, tune_llm, tune_visual,
                                           tune_projector, tune_diffusion_model):
    for section_name, values in (
        ("backbone_cfg", {"tune_llm": bool(tune_llm), "tune_visual": bool(tune_visual)}),
        ("action_head_cfg", {"tune_projector": bool(tune_projector),
                             "tune_diffusion_model": bool(tune_diffusion_model)}),
    ):
        section = getattr(model.config, section_name, None)
        if not isinstance(section, dict):
            raise TypeError(f"GR00T config.{section_name} must be a dict")
        section.update(values)


def _weights_from_environment() -> list[float]:
    raw = os.environ.get("TAKINGBALLS_DISCRETE_POSITIVE_WEIGHTS")
    if raw is None:
        return [1.0] * len(DISCRETE_NAMES)
    values = json.loads(raw)
    if not isinstance(values, list) or len(values) != len(DISCRETE_NAMES):
        raise ValueError("TAKINGBALLS_DISCRETE_POSITIVE_WEIGHTS must be a three-value JSON list")
    values = [float(value) for value in values]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError(f"invalid discrete positive weights: {values}")
    return values


def attach_discrete_head(model, *, loss_weight: float = DISCRETE_LOSS_WEIGHT,
                         positive_weights: list[float] | None = None,
                         mask_measured_gripper: bool = True):
    if hasattr(model, "discrete_head"):
        return model
    cfg = model.action_head.config
    model.discrete_head = DiscreteControlHead(
        int(cfg.backbone_embedding_dim), int(cfg.max_state_dim),
        mask_measured_gripper=mask_measured_gripper,
    )
    model.discrete_head.requires_grad_(True)
    if not any(parameter.requires_grad for parameter in model.discrete_head.parameters()):
        raise RuntimeError("discrete head has no trainable parameters")
    positive_weights = _weights_from_environment() if positive_weights is None else positive_weights
    if len(positive_weights) != len(DISCRETE_NAMES):
        raise ValueError("three positive weights are required")
    model.discrete_loss_weight = float(loss_weight)
    model.discrete_positive_weights = [float(value) for value in positive_weights]
    print(f"TakingBalls discrete head positive weights: {model.discrete_positive_weights}")
    print(f"TakingBalls discrete loss weight: {model.discrete_loss_weight}")

    def forward_with_discrete(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.discrete_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=True)
        if ("discrete_target" not in action_inputs or "discrete_loss_valid" not in action_inputs
                or "discrete_transition_weight" not in action_inputs):
            raise KeyError("discrete-aware batch is missing target, validity, or transition weight")
        target = action_inputs.discrete_target.float().reshape_as(logits)
        valid = action_inputs.discrete_loss_valid.bool().reshape_as(logits)
        transition_weight = action_inputs.discrete_transition_weight.float().reshape_as(logits)
        if torch.any(transition_weight < 1.0):
            raise ValueError("discrete transition weights must be at least one")
        positive = target.new_tensor(self.discrete_positive_weights).reshape(1, -1)
        sample_weight = torch.where(target >= 0.5, positive, torch.ones_like(target)) * transition_weight
        per_value = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        denominator = valid.sum(dim=0).clamp_min(1).to(per_value.dtype)
        per_channel = (per_value * sample_weight * valid.to(per_value.dtype)).sum(dim=0) / denominator
        discrete_loss = per_channel.mean()
        action_loss = action_outputs["loss"]
        action_outputs["action_loss"] = action_loss.detach()
        action_outputs["discrete_loss"] = discrete_loss.detach()
        action_outputs["discrete_probability"] = torch.sigmoid(logits.detach())
        action_outputs["loss"] = action_loss + self.discrete_loss_weight * discrete_loss
        return action_outputs

    @torch.no_grad()
    def get_action_with_discrete(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        logits = self.discrete_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=False)
        action_outputs["discrete_probability"] = torch.sigmoid(logits)
        return action_outputs

    model.forward = MethodType(forward_with_discrete, model)
    model.get_action = MethodType(get_action_with_discrete, model)
    return model


def install_from_pretrained_patch(model_class, *, positive_weights: list[float],
                                  load_local_discrete_head: bool = False,
                                  mask_measured_gripper: bool = True):
    if getattr(model_class, "_takingballs_discrete_patch_installed", False):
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
        model = attach_discrete_head(
            model,
            positive_weights=positive_weights,
            mask_measured_gripper=mask_measured_gripper,
        )
        if load_local_discrete_head:
            source = kwargs.get("pretrained_model_name_or_path")
            if source is None and args:
                source = args[0]
            if source is None:
                raise ValueError("local discrete-head correction requires a checkpoint path")
            checkpoint = Path(source).expanduser()
            if not checkpoint.is_dir():
                raise FileNotFoundError(
                    f"local discrete-head correction checkpoint is missing: {checkpoint}"
                )
            load_discrete_head_weights(model, checkpoint)
            print(f"Loaded existing TakingBalls discrete head from {checkpoint.resolve()}")
        return model

    model_class.from_pretrained = classmethod(from_pretrained_with_discrete)
    model_class._takingballs_discrete_patch_installed = True


def load_discrete_head_weights(model, checkpoint: Path):
    checkpoint = checkpoint.expanduser().resolve()
    attach_discrete_head(model)
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        key_to_file = {key: checkpoint / filename for key, filename in weight_map.items()
                       if key.startswith("discrete_head.")}
    else:
        single = checkpoint / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"no safetensors checkpoint in {checkpoint}")
        with safe_open(single, framework="pt", device="cpu") as handle:
            key_to_file = {key: single for key in handle.keys() if key.startswith("discrete_head.")}
    if not key_to_file:
        raise RuntimeError(f"checkpoint has no discrete_head weights: {checkpoint}")
    state = {}
    for filename in sorted(set(key_to_file.values())):
        wanted = {key for key, path in key_to_file.items() if path == filename}
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for key in wanted:
                state[key.removeprefix("discrete_head.")] = handle.get_tensor(key)
    model.discrete_head.load_state_dict(state, strict=True)
