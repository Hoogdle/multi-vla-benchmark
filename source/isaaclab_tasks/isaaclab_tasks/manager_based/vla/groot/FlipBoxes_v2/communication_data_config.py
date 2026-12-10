"""별도 binary READY head를 쓰는 FlipBoxes GR00T N1.5 data transform."""

from __future__ import annotations

import numpy as np

from gr00t.data.transform.base import ComposedModalityTransform, ModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
from gr00t.model.transforms import GR00TTransform

from .agent_contract import AGENT_ACTION_DIM
from .communication_contract import split_ready_training_chunk
from .flipboxes_data_config import FlipBoxesAgentDataConfig


# 기존 quality40 checkpoint는 세 영상을 모두 0.95 scale로 학습했다. 이 값과 기존
# class는 그대로 보존한다. 아래 focused profile만 wrist에는 같은 0.95를, 상자가 매우
# 작게 보이는 rear 두 영상에는 0.65 center/random crop을 적용한다.
STANDARD_VIDEO_CROP_SCALE = 0.95
FOCUSED_REAR_VIDEO_CROP_SCALE = 0.65
WRIST_VIDEO_KEYS = ["video.own_wrist"]
REAR_VIDEO_KEYS = ["video.external_north", "video.external_south"]


class ReadyHeadGR00TTransform(GR00TTransform):
    """8D 저장 action을 6D diffusion + READY BCE + stage mask로 분리한다."""

    # GR00T transform은 Pydantic model이므로 instance attribute를 __init__ 뒤에
    # 임의 대입하지 않고 schema field로 선언해야 checkpoint config 직렬화도 된다.
    own_memory_index: int
    motion_action_dim: int = AGENT_ACTION_DIM

    def apply_single(self, data: dict) -> dict:
        if self.own_memory_index not in (0, 1):
            raise ValueError(
                f"own_memory_index must be 0 or 1, got {self.own_memory_index}"
            )
        if not self.training or "action" not in data:
            return super().apply_single(data)
        state = np.asarray(data["state"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] < 11:
            raise ValueError(f"READY training state must be (T,>=11), got {state.shape}")
        # 자기 bit가 이미 1이면 READY head의 결정은 더 이상 runtime에 쓰이지 않는다.
        # 이 row들은 arm diffusion에는 계속 사용하되 READY BCE에서만 제외한다.
        ready_loss_valid = np.asarray(
            state[-1, 9 + self.own_memory_index] < 0.5, dtype=np.bool_
        )
        action, ready_target, stage_valid_steps = split_ready_training_chunk(
            data["action"], motion_action_dim=self.motion_action_dim
        )
        data_without_ready = dict(data)
        data_without_ready["action"] = action
        transformed = super().apply_single(data_without_ready)
        # max_action_dim 전체를 false로 만들어 경계 이후 timestep이 flow-matching
        # denominator에도 들어가지 않게 한다. 현재 timestep은 항상 valid라 0으로
        # 나누는 상황은 생기지 않는다.
        transformed["action_mask"][~stage_valid_steps, :] = False
        if not np.all(transformed["action_mask"][0, :self.motion_action_dim]):
            raise RuntimeError("current 6D action unexpectedly lost its training mask")
        transformed["ready_target"] = ready_target
        transformed["ready_loss_valid"] = ready_loss_valid
        return transformed


class _FlipBoxesCommunicationDataConfig(FlipBoxesAgentDataConfig):
    """3 RGB + 11D state, 6D diffusion action, 별도 READY binary label."""

    own_memory_index: int
    motion_action_dim = AGENT_ACTION_DIM

    state_keys = [
        "state.arm_joints",
        "state.gripper_joints",
        "state.shared_ready_memory",
    ]
    # Concat 직후 transform이 READY와 training-only stage guard를 diffusion에서 떼어낸다.
    action_keys = [
        "action.cartesian_translation",
        "action.cartesian_rotation",
        "action.publish_ready",
        "action.training_stage_guard",
    ]

    def transform(self) -> ModalityTransform:
        cartesian_keys = self.action_keys[:-2]
        return ComposedModalityTransform(
            transforms=[
                VideoToTensor(apply_to=self.video_keys),
                VideoCrop(
                    apply_to=self.video_keys,
                    scale=STANDARD_VIDEO_CROP_SCALE,
                ),
                VideoResize(
                    apply_to=self.video_keys,
                    height=224,
                    width=224,
                    interpolation="linear",
                ),
                VideoColorJitter(
                    apply_to=self.video_keys,
                    brightness=0.3,
                    contrast=0.4,
                    saturation=0.5,
                    hue=0.08,
                ),
                VideoToNumpy(apply_to=self.video_keys),
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={key: "min_max" for key in self.state_keys},
                ),
                # READY는 0/1 그대로 BCE target으로 써야 하므로 tensor 변환만 하고
                # min-max normalization은 Cartesian 6D에만 적용한다.
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=cartesian_keys,
                    normalization_modes={key: "min_max" for key in cartesian_keys},
                ),
                ConcatTransform(
                    video_concat_order=self.video_keys,
                    state_concat_order=self.state_keys,
                    action_concat_order=self.action_keys,
                ),
                ReadyHeadGR00TTransform(
                    state_horizon=len(self.state_indices),
                    action_horizon=len(self.action_indices),
                    max_state_dim=64,
                    max_action_dim=32,
                    own_memory_index=self.own_memory_index,
                    motion_action_dim=self.motion_action_dim,
                ),
            ]
        )


class FlipBoxesNorthCommunicationDataConfig(_FlipBoxesCommunicationDataConfig):
    """north policy: shared memory index 0이 latch된 뒤 READY BCE를 제외한다."""

    own_memory_index = 0


class FlipBoxesSouthCommunicationDataConfig(_FlipBoxesCommunicationDataConfig):
    """south policy: shared memory index 1이 latch된 뒤 READY BCE를 제외한다."""

    own_memory_index = 1


class FlipBoxesNorthJointCommunicationDataConfig(_FlipBoxesCommunicationDataConfig):
    """7D absolute joint drive targets, with the existing causal READY head."""
    own_memory_index = 0
    motion_action_dim = 7
    action_keys = ['action.joint_position_target', 'action.publish_ready', 'action.training_stage_guard']


class FlipBoxesSouthJointCommunicationDataConfig(FlipBoxesNorthJointCommunicationDataConfig):
    own_memory_index = 1


class FlipBoxesNorthJointDeltaCommunicationDataConfig(FlipBoxesNorthJointCommunicationDataConfig):
    """Per-interval joint drive increments, reconstructed against measured joints."""
    action_keys = ['action.joint_position_delta', 'action.publish_ready', 'action.training_stage_guard']


class FlipBoxesSouthJointDeltaCommunicationDataConfig(FlipBoxesNorthJointDeltaCommunicationDataConfig):
    own_memory_index = 1


class _FlipBoxesFocusedRearCommunicationDataConfig(
    _FlipBoxesCommunicationDataConfig
):
    """기존 wrist 문맥은 유지하고 두 rear view의 상자만 더 크게 보이게 한다.

    dataset의 원본 MP4와 episode 수는 바꾸지 않는다. 학습에서는 ``VideoCrop``이
    random crop, inference에서는 center crop으로 동작하므로 이 동일 class를 두
    단계에서 반드시 함께 사용해야 한다. 224px 원본의 0.65 crop은 약 145px 영역을
    다시 224px로 확대한다.
    """

    def transform(self) -> ModalityTransform:
        cartesian_keys = self.action_keys[:2]
        return ComposedModalityTransform(
            transforms=[
                VideoToTensor(apply_to=self.video_keys),
                VideoCrop(
                    apply_to=WRIST_VIDEO_KEYS,
                    scale=STANDARD_VIDEO_CROP_SCALE,
                ),
                VideoCrop(
                    apply_to=REAR_VIDEO_KEYS,
                    scale=FOCUSED_REAR_VIDEO_CROP_SCALE,
                ),
                VideoResize(
                    apply_to=WRIST_VIDEO_KEYS,
                    height=224,
                    width=224,
                    interpolation="linear",
                ),
                # 서로 다른 crop 크기를 한 VideoResize에 넘기면 내부 batch stack이
                # 212px wrist와 145px rear를 합치지 못한다. resize도 두 그룹으로
                # 분리하고, 이후 jitter부터 다시 동일 224px 묶음으로 처리한다.
                VideoResize(
                    apply_to=REAR_VIDEO_KEYS,
                    height=224,
                    width=224,
                    interpolation="linear",
                ),
                VideoColorJitter(
                    apply_to=self.video_keys,
                    brightness=0.3,
                    contrast=0.4,
                    saturation=0.5,
                    hue=0.08,
                ),
                VideoToNumpy(apply_to=self.video_keys),
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={key: "min_max" for key in self.state_keys},
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=cartesian_keys,
                    normalization_modes={key: "min_max" for key in cartesian_keys},
                ),
                ConcatTransform(
                    video_concat_order=self.video_keys,
                    state_concat_order=self.state_keys,
                    action_concat_order=self.action_keys,
                ),
                ReadyHeadGR00TTransform(
                    state_horizon=len(self.state_indices),
                    action_horizon=len(self.action_indices),
                    max_state_dim=64,
                    max_action_dim=32,
                    own_memory_index=self.own_memory_index,
                ),
            ]
        )


class FlipBoxesNorthFocusedRearCommunicationDataConfig(
    _FlipBoxesFocusedRearCommunicationDataConfig
):
    """north READY policy용 rear 0.65 crop profile."""

    own_memory_index = 0


class FlipBoxesSouthFocusedRearCommunicationDataConfig(
    _FlipBoxesFocusedRearCommunicationDataConfig
):
    """south READY policy용 rear 0.65 crop profile."""

    own_memory_index = 1
