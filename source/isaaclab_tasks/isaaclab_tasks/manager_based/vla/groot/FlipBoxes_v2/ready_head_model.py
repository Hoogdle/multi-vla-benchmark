"""공식 GR00T N1.5에 등록형 binary READY head를 붙이는 최소 adapter.

공식 repository를 직접 수정하지 않는다. 학습 bootstrap과 inference server가 모두
``attach_ready_head``를 호출하므로 checkpoint의 ``ready_head.*`` weight를 같은 구조로
저장하고 다시 읽는다. 6D diffusion action loss는 공식 구현 그대로 유지하고,
READY만 BCEWithLogits loss로 더한다.
"""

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

from .communication_contract import (
    READY_NEGATIVE_SAMPLE_WEIGHT,
)


# pre-latch positive는 전체 row에서 희소하다. 정확한 positive weight는 각 agent
# dataset의 실제 pre-latch class count로 계산해 환경변수로 주입한다. 이를 action
# loss에 그대로 1.0배 더하면 positive batch에서 READY head grad norm이
# 60~95까지 튀고, Trainer의 전역 gradient clipping이 action expert gradient까지
# 함께 축소한다. Adam의 head update 방향은 loss scale에 거의 불변이므로 0.01배로
# 결합해 action expert를 보호하면서 READY classifier는 계속 학습한다.
READY_LOSS_WEIGHT = 0.01
READY_MEMORY_START = 9
READY_MEMORY_END = 11


def synchronize_saved_trainability_config(
    model,
    *,
    tune_llm: bool,
    tune_visual: bool,
    tune_projector: bool,
    tune_diffusion_model: bool,
) -> None:
    """실제 freeze 설정을 Hugging Face ``config.json`` metadata에도 반영한다.

    NVIDIA GR00T의 ``from_pretrained``는 전달받은 네 값을 각 module의
    ``requires_grad``에 올바르게 적용하지만, base checkpoint에서 읽은
    ``model.config.backbone_cfg``/``action_head_cfg`` dict는 갱신하지 않는다.
    그 결과 vision을 동결해 학습해도 저장된 config에 ``tune_visual=true``가 남을
    수 있다. 가중치나 optimizer 동작을 바꾸는 함수가 아니라, 이미 적용된 runtime
    설정과 저장 provenance를 일치시키는 함수다.
    """

    sections = (
        (
            "backbone_cfg",
            {
                "tune_llm": bool(tune_llm),
                "tune_visual": bool(tune_visual),
            },
        ),
        (
            "action_head_cfg",
            {
                "tune_projector": bool(tune_projector),
                "tune_diffusion_model": bool(tune_diffusion_model),
            },
        ),
    )
    for section_name, values in sections:
        section = getattr(model.config, section_name, None)
        if not isinstance(section, dict):
            raise TypeError(
                f"GR00T config.{section_name} must be a dict, got {type(section)!r}"
            )
        section.update(values)


class ReadyBinaryHead(nn.Module):
    """현재 VLM token mean과 현재 64D padded state에서 READY logit을 예측한다."""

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
        current_state = state[:, -1].clone()
        if current_state.shape[-1] < READY_MEMORY_END:
            raise ValueError(
                f"READY head state has {current_state.shape[-1]} dims, expected at least "
                f"{READY_MEMORY_END}"
            )
        # Action expert는 두 READY bit를 그대로 보지만 READY classifier에서는 둘 다
        # 일정한 0으로 가린다. 그렇지 않으면 이미 latch된 자기 bit를 정답으로 복사해
        # 최초 token을 영원히 내지 않는 label-leak shortcut이 생긴다.
        current_state[:, READY_MEMORY_START:READY_MEMORY_END] = 0.0
        return self.network(torch.cat((pooled, current_state), dim=-1)).squeeze(-1)


def attach_ready_head(
    model,
    *,
    loss_weight: float = READY_LOSS_WEIGHT,
    positive_sample_weight: float | None = None,
):
    """GR00T model instance에 head와 patched forward/get_action을 한 번만 등록한다."""

    if hasattr(model, "ready_head"):
        return model
    action_cfg = model.action_head.config
    backbone_dim = int(action_cfg.backbone_embedding_dim)
    state_dim = int(action_cfg.max_state_dim)
    model.ready_head = ReadyBinaryHead(backbone_dim, state_dim)
    # 공식 GR00T는 ``from_pretrained`` 안에서 backbone/action-head의 freeze 정책을
    # 먼저 적용한다. READY head는 그 뒤에 붙지만, 향후 공식 코드 순서가 바뀌어도
    # optimizer에서 조용히 빠지지 않도록 여기서 학습 가능 상태를 명시한다.
    model.ready_head.requires_grad_(True)
    trainable_ready_params = sum(
        parameter.numel() for parameter in model.ready_head.parameters() if parameter.requires_grad
    )
    if trainable_ready_params == 0:
        raise RuntimeError("READY head has no trainable parameters")
    print(f"READY head trainable parameters: {trainable_ready_params:,}")
    model.ready_loss_weight = float(loss_weight)
    if positive_sample_weight is None:
        # inference에서는 BCE를 계산하지 않으므로 값이 action/READY 출력에 영향을
        # 주지 않는다. 학습 bootstrap은 실제 dataset weight를 반드시 넘긴다.
        raw_weight = os.environ.get("FLIPBOXES_READY_POSITIVE_SAMPLE_WEIGHT")
        positive_sample_weight = 1.0 if raw_weight is None else float(raw_weight)
    if not math.isfinite(positive_sample_weight) or positive_sample_weight <= 0.0:
        raise ValueError(
            "READY positive sample weight must be finite and positive, got "
            f"{positive_sample_weight}"
        )
    model.ready_positive_sample_weight = float(positive_sample_weight)
    print(f"READY loss weight: {model.ready_loss_weight}")
    print(f"READY positive sample weight: {model.ready_positive_sample_weight}")

    def forward_with_ready(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        ready_logits = self.ready_head(backbone_outputs, action_inputs.state).float()
        action_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_outputs, backbone_outputs, is_training=True)
        if "ready_target" not in action_inputs or "ready_loss_valid" not in action_inputs:
            raise KeyError(
                "READY-aware training batch is missing ready_target/ready_loss_valid"
            )
        target = action_inputs.ready_target.float().reshape_as(ready_logits)
        valid = action_inputs.ready_loss_valid.bool().reshape_as(ready_logits)
        sample_weight = torch.where(
            target >= 0.5,
            target.new_tensor(self.ready_positive_sample_weight),
            target.new_tensor(READY_NEGATIVE_SAMPLE_WEIGHT),
        )
        ready_loss_per_sample = F.binary_cross_entropy_with_logits(
            ready_logits,
            target,
            reduction="none",
        )
        # 한 batch가 모두 post-latch row여도 action loss 학습은 계속한다. clamp는 0/0을
        # 막으며 numerator도 0이므로 READY gradient만 정확히 0이다.
        ready_loss = (
            ready_loss_per_sample * sample_weight * valid.to(sample_weight.dtype)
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


def install_from_pretrained_patch(
    model_class, *, positive_sample_weight: float
) -> None:
    """공식 fine-tune script가 load한 모든 GR00T model에 head를 자동 등록한다."""

    if getattr(model_class, "_flipboxes_ready_patch_installed", False):
        return
    original = model_class.from_pretrained.__func__

    def from_pretrained_with_ready(cls, *args, **kwargs):
        # 공식 ``from_pretrained`` 내부 default와 같은 값을 사용하되, 학습 CLI가
        # 넘긴 명시적 값은 그대로 보존한다. ``original``은 module freeze는 적용하지만
        # 저장 config dict는 갱신하지 않으므로 model을 받은 직후 동기화한다.
        trainability = {
            "tune_llm": bool(kwargs.get("tune_llm", False)),
            "tune_visual": bool(kwargs.get("tune_visual", True)),
            "tune_projector": bool(kwargs.get("tune_projector", True)),
            "tune_diffusion_model": bool(kwargs.get("tune_diffusion_model", True)),
        }
        model = original(cls, *args, **kwargs)
        synchronize_saved_trainability_config(model, **trainability)
        model = attach_ready_head(
            model, positive_sample_weight=positive_sample_weight
        )
        source = args[0] if args else kwargs.get("pretrained_model_name_or_path")
        if source is not None and Path(str(source)).is_dir():
            checkpoint = Path(str(source))
            index = checkpoint / "model.safetensors.index.json"
            if index.is_file() and any(
                key.startswith("ready_head.")
                for key in json.loads(index.read_text())["weight_map"]
            ):
                load_ready_head_weights(model, checkpoint)
                print(f"[READY warmstart] restored from {checkpoint}", flush=True)
        return model

    model_class.from_pretrained = classmethod(from_pretrained_with_ready)
    model_class._flipboxes_ready_patch_installed = True


def load_ready_head_weights(model, checkpoint: Path) -> None:
    """sharded/non-sharded safetensors에서 ``ready_head.*`` tensor만 읽는다."""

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
            raise FileNotFoundError(f"No safetensors checkpoint found in {checkpoint}")
        with safe_open(single, framework="pt", device="cpu") as handle:
            key_to_file = {
                key: single for key in handle.keys() if key.startswith("ready_head.")
            }
    if not key_to_file:
        raise RuntimeError(f"Checkpoint has no ready_head weights: {checkpoint}")
    state = {}
    for filename in sorted(set(key_to_file.values())):
        wanted = {key for key, path in key_to_file.items() if path == filename}
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for key in wanted:
                state[key.removeprefix("ready_head.")] = handle.get_tensor(key)
    missing, unexpected = model.ready_head.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"READY head state mismatch: missing={missing}, unexpected={unexpected}")
