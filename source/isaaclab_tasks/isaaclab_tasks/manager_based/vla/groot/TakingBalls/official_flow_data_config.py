"""TakingBalls data config that leaves the official GR00T flow loss untouched."""
from __future__ import annotations

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToTensor, VideoResize, VideoColorJitter, VideoToNumpy
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform


class TakingBallsOfficialFlowTransform(GR00TTransform):
    """Use all nine policy actions in the official flow head; add DONE-only auxiliary labels."""
    own_memory_index: int

    def apply_single(self, data: dict) -> dict:
        action = np.asarray(data["action"], dtype=np.float32)
        state = np.asarray(data["state"], dtype=np.float32)
        if action.ndim != 2 or action.shape != (16, 9):
            raise ValueError(f"expected action (16,9), got {action.shape}")
        if state.ndim != 2 or state.shape[1] < 13:
            raise ValueError(f"expected state (T,>=13), got {state.shape}")
        transformed = super().apply_single(data)
        if not self.training:
            return transformed
        own_done_before = bool(state[-1, 11 + self.own_memory_index] >= 0.5)
        done_candidate = float(np.any(action[:, 8] >= 0.5))
        transformed["discrete_target"] = np.asarray(
            [action[0, 6], action[0, 7], done_candidate], dtype=np.float32
        )
        # GRIPPER and ACCESS are learned by the official flow head.  The
        # auxiliary classifier trains DONE only and cannot alter action loss.
        transformed["discrete_loss_valid"] = np.asarray(
            [False, False, not own_done_before], dtype=np.bool_
        )
        transformed["discrete_transition_weight"] = np.ones(3, dtype=np.float32)
        return transformed


class _TakingBallsOfficialFlowDataConfig(BaseDataConfig):
    own_memory_index: int
    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    # The dataset's tenth training-stage guard is deliberately omitted.
    action_keys = ["action.cartesian_translation", "action.cartesian_rotation",
                   "action.gripper_target", "action.access_target", "action.done_target"]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    state_indices = [-4, 0]
    action_indices = list(range(16))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys),
        }

    def transform(self):
        cartesian = self.action_keys[:2]
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(apply_to=self.video_keys, brightness=0.15, contrast=0.15,
                             saturation=0.15, hue=0.02),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                                 normalization_modes={key: "min_max" for key in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=cartesian,
                                 normalization_modes={key: "min_max" for key in cartesian}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys,
                            action_concat_order=self.action_keys),
            TakingBallsOfficialFlowTransform(state_horizon=2, action_horizon=16,
                                              max_state_dim=64, max_action_dim=32,
                                              own_memory_index=self.own_memory_index),
        ])


class TakingBallsNorthOfficialFlowDataConfig(_TakingBallsOfficialFlowDataConfig):
    own_memory_index: int = 0


class TakingBallsSouthOfficialFlowDataConfig(_TakingBallsOfficialFlowDataConfig):
    own_memory_index: int = 1
