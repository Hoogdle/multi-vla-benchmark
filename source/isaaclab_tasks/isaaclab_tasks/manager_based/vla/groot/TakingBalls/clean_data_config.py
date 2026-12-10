"""GR00T transforms for clean relative-EE data with discrete control heads."""
from __future__ import annotations

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToTensor, VideoResize, VideoColorJitter, VideoToNumpy
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform


DIFFUSION_ACTION_DIM = 6
DISCRETE_TARGET_DIM = 3
DATASET_ACTION_DIM = 10


class TakingBallsCleanGR00TTransform(GR00TTransform):
    """Split 10D stored labels into 6D diffusion, 3 BCE targets, and a loss guard."""

    own_memory_index: int

    def apply_single(self, data: dict) -> dict:
        if self.own_memory_index not in (0, 1):
            raise ValueError(f"own_memory_index must be 0 or 1, got {self.own_memory_index}")
        if not self.training or "action" not in data:
            return super().apply_single(data)
        action = np.asarray(data["action"], dtype=np.float32)
        state = np.asarray(data["state"], dtype=np.float32)
        if action.ndim != 2 or action.shape[1] != DATASET_ACTION_DIM:
            raise ValueError(f"expected action (T,{DATASET_ACTION_DIM}), got {action.shape}")
        if state.ndim != 2 or state.shape[1] < 13:
            raise ValueError(f"expected state (T,>=13), got {state.shape}")
        if not np.isfinite(action).all() or not np.isfinite(state).all():
            raise ValueError("training sample contains NaN or Inf")
        discrete_target = action[0, 6:9].copy()
        if np.any((discrete_target < 0) | (discrete_target > 1)):
            raise ValueError(f"binary target outside [0,1]: {discrete_target}")
        stage = action[:, 9]
        valid_steps = stage == stage[0]
        if not valid_steps[0]:
            raise RuntimeError("current action must remain valid")
        data_without_aux = dict(data)
        data_without_aux["action"] = action[:, :DIFFUSION_ACTION_DIM].copy()
        transformed = super().apply_single(data_without_aux)
        transformed["action_mask"][~valid_steps, :] = False
        if not np.all(transformed["action_mask"][0, :DIFFUSION_ACTION_DIM]):
            raise RuntimeError("current Cartesian action lost its training mask")
        # Exclude DONE BCE after the own done bit has latched; otherwise the
        # classifier can copy its input bit instead of learning first publication.
        own_done_before = state[-1, 11 + self.own_memory_index] >= 0.5
        measured_closed = float(state[-1, 7:9].mean()) < 0.02
        own_busy_before = state[-1, 9 + self.own_memory_index] >= 0.5
        transitions = np.asarray([
            bool(discrete_target[0] >= 0.5) != measured_closed,
            bool(discrete_target[1] >= 0.5) != own_busy_before,
            bool(discrete_target[2] >= 0.5),
        ])
        transformed["discrete_target"] = discrete_target
        transformed["discrete_loss_valid"] = np.asarray(
            [True, True, not own_done_before], dtype=np.bool_)
        # Opening/closing and reservation edges are much rarer than hold
        # frames. Upweight the actual decision edges without resampling or
        # modifying any physical trajectory.
        transformed["discrete_transition_weight"] = np.where(
            transitions, 5.0, 1.0).astype(np.float32)
        return transformed


class _TakingBallsCleanDataConfig(BaseDataConfig):
    own_memory_index: int

    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    action_keys = ["action.cartesian_translation", "action.cartesian_rotation",
                   "action.gripper_target", "action.access_target", "action.done_target",
                   "action.training_stage_guard"]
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
            TakingBallsCleanGR00TTransform(state_horizon=2, action_horizon=16,
                                           max_state_dim=64, max_action_dim=32,
                                           own_memory_index=self.own_memory_index),
        ])


class TakingBallsNorthCleanDataConfig(_TakingBallsCleanDataConfig):
    own_memory_index: int = 0


class TakingBallsSouthCleanDataConfig(_TakingBallsCleanDataConfig):
    own_memory_index: int = 1
