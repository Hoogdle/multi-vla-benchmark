"""GR00T N1.5 configuration for 50 Hz Chair EE and communication actions."""

from __future__ import annotations

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToTensor, VideoResize, VideoToNumpy
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform

from .training_contract import RUNTIME_ACTION_DIM


class ChairJointMotionDiscreteTransform(GR00TTransform):
    """Split 6D motion from causal binary targets and mask phase crossings.

    The four binary controls are learned by a BCE head in the same optimizer
    run as the motion diffusion model. READY and DONE become positive when a
    publication occurs anywhere in the current same-phase 16-step chunk. This
    supplies causal pre-publication supervision without inventing a trajectory.
    """

    runtime_action_dim: int = RUNTIME_ACTION_DIM

    def apply_single(self, data: dict) -> dict:
        if not self.training or "action" not in data:
            return super().apply_single(data)
        stored = np.asarray(data["action"], dtype=np.float32)
        if stored.ndim != 2 or stored.shape[1] != self.runtime_action_dim + 1:
            raise ValueError(f"Expected (T,{self.runtime_action_dim + 1}) Chair action")
        guards = stored[:, -1]
        if not np.isfinite(guards).all() or not np.all(guards == np.floor(guards)):
            raise ValueError("Chair phase guard must contain integer IDs")
        state = np.asarray(data.get("state"), dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != 41 or not np.isfinite(state).all():
            raise ValueError(f"Expected (T,41) Chair state, got {state.shape}")
        valid_steps = guards == guards[0]
        if not valid_steps[0]:
            raise RuntimeError("Current Chair action must remain valid")
        runtime = dict(data)
        runtime["action"] = stored[:, :6].copy()
        transformed = super().apply_single(runtime)
        transformed["action_mask"][~valid_steps, :] = False
        if not np.all(transformed["action_mask"][0, :6]):
            raise RuntimeError("Current Chair action lost its loss mask")
        current = stored[0]
        same_phase = stored[valid_steps]
        phase_values = state[-1, 9:19]
        phase_index = int(np.argmax(phase_values))
        if np.count_nonzero(phase_values >= 0.5) != 1:
            raise ValueError("Chair phase state is not one-hot")
        # Gripper uses -1=closed, +1=open in the native action. Communication
        # labels are 0/1. Causal candidates never cross the phase guard.
        targets = np.asarray([
            current[6] < 0.0,
            np.any(same_phase[:, 7] >= 0.5),
            np.any(same_phase[:, 8] >= 0.5),
            np.any(same_phase[:, 9] >= 0.5),
        ], dtype=np.float32)
        # The agent identity is encoded in language and dataset ownership. The
        # relevant publication phases are sufficient validity gates and avoid
        # training millions of trivial outside-phase negatives.
        transformed["discrete_target"] = targets
        transformed["discrete_loss_valid"] = np.asarray([
            True,
            phase_index == 1,  # await_access
            phase_index == 4,  # stage
            phase_index == 6,  # clear
        ], dtype=np.bool_)
        transformed["discrete_transition_weight"] = np.ones(4, dtype=np.float32)
        return transformed


class ChairDataConfig(BaseDataConfig):
    observation_indices = [0]
    state_indices = [-1, 0]
    action_indices = list(range(16))
    video_keys = ["video.own_wrist", "video.overhead"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    runtime_action_keys = [
        "action.cartesian_translation", "action.cartesian_rotation", "action.gripper",
        "action.request", "action.ready", "action.done",
    ]
    action_keys = [*runtime_action_keys, "action.training_phase_guard"]
    language_keys = ["annotation.human.action.task_description"]

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.runtime_action_keys[:2],
                normalization_modes={key: "min_max" for key in self.runtime_action_keys[:2]},
            ),
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            ChairJointMotionDiscreteTransform(
                state_horizon=len(self.state_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ])
