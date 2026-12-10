"""FlipBoxes 두 agent가 공통으로 쓰는 GR00T N1.5 data transform.

north/south dataset은 wrist 영상과 language만 다르고 semantic key·shape는 같다.
따라서 data config를 복제하지 않고 동일 class를 두 번의 독립 학습에 사용한다.
"""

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
from gr00t.data.dataset import ModalityConfig
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform

from .agent_contract import STATE_HISTORY_INDICES


class FlipBoxesAgentDataConfig(BaseDataConfig):
    """현재 영상 3장, 두 시점의 own joint 9D, label action 6D."""

    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints"]
    action_keys = ["action.cartesian_translation", "action.cartesian_rotation"]
    language_keys = ["annotation.human.action.task_description"]

    # 영상은 현재 frame만 사용한다. state만 t-4/t 두 시점을 사용해 실제 관절
    # motion을 제공한다. 세 camera history까지 늘리면 VLM image token과 VRAM만
    # 두 배가 되므로 modality별 delta_indices를 명시적으로 분리한다.
    observation_indices = [0]
    state_indices = list(STATE_HISTORY_INDICES)
    # 50 Hz에서 0..15는 현재를 포함해 0.30초 길이의 relative command chunk다.
    action_indices = list(range(16))

    def modality_config(self) -> dict[str, ModalityConfig]:
        """공식 GR00T temporal state 경로를 사용하되 video는 현재 frame만 읽는다."""

        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.state_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        """공식 N1.5 예제와 같은 순서로 세 영상과 수치 modality를 처리한다."""

        return ComposedModalityTransform(
            transforms=[
                VideoToTensor(apply_to=self.video_keys),
                VideoCrop(apply_to=self.video_keys, scale=0.95),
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
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={key: "min_max" for key in self.action_keys},
                ),
                ConcatTransform(
                    video_concat_order=self.video_keys,
                    state_concat_order=self.state_keys,
                    action_concat_order=self.action_keys,
                ),
                GR00TTransform(
                    state_horizon=len(self.state_indices),
                    action_horizon=len(self.action_indices),
                    max_state_dim=64,
                    max_action_dim=32,
                ),
            ]
        )
