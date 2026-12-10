"""FlipBoxes agent dataset key를 PI0.5의 세 camera 입력으로 바꾸는 transform."""

from __future__ import annotations

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as model_api

from .flipboxes_contract import ACTION_DIM, STATE_DIM


def _parse_image(image: np.ndarray) -> np.ndarray:
    """LeRobot float CHW와 Isaac uint8 HWC를 동일한 uint8 HWC로 통일한다."""

    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    if image.ndim != 3:
        raise ValueError(f"Camera image must be rank 3, got {image.shape}")
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"Camera image must have RGB channels, got {image.shape}")
    return image


@dataclasses.dataclass(frozen=True)
class FlipBoxesInputs(transforms.DataTransformFn):
    """own joint 9D와 RGB 세 장을 PI semantic slot에 넣는다."""

    model_type: model_api.ModelType

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected {STATE_DIM}D own state, got {state.shape}")
        own_wrist = _parse_image(data["observation/own_wrist_image"])
        external_north = _parse_image(data["observation/external_north_image"])
        external_south = _parse_image(data["observation/external_south_image"])
        inputs = {
            "state": state,
            "image": {
                # PI0.5가 제공하는 세 slot을 모두 실제 영상으로 사용한다.
                "base_0_rgb": external_north,
                "left_wrist_0_rgb": own_wrist,
                "right_wrist_0_rgb": external_south,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-1] != ACTION_DIM:
                raise ValueError(f"Expected (...,{ACTION_DIM}) action, got {actions.shape}")
            inputs["actions"] = actions
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class FlipBoxesOutputs(transforms.DataTransformFn):
    """PI의 32D padded 출력에서 실제 relative Cartesian 6D만 반환한다."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        return {"actions": actions[..., :ACTION_DIM]}
