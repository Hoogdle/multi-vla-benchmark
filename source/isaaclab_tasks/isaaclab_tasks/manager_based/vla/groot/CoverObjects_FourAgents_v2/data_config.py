"""GR00T N1.5: three RGB views, own joints + memory, relative EE/communication outputs."""
import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToTensor, VideoResize, VideoToNumpy
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform

from .task_contract import ACTION_DIM


class PhaseGuardGR00TTransform(GR00TTransform):
    """Remove the training-only phase scalar and mask cross-phase targets."""

    motion_action_dim: int = ACTION_DIM

    def apply_single(self, data):
        if not self.training or "action" not in data:
            return super().apply_single(data)
        stored = np.asarray(data["action"], dtype=np.float32)
        if stored.ndim != 2 or stored.shape[1] != self.motion_action_dim + 1:
            raise ValueError(f"Expected (T,{self.motion_action_dim + 1}) stored action, got {stored.shape}")
        guard = stored[:, -1]
        if not np.isfinite(guard).all() or not np.all(guard == np.floor(guard)):
            raise ValueError("Training phase guard must contain finite integer phase IDs")
        runtime = dict(data)
        runtime["action"] = stored[:, :self.motion_action_dim]
        transformed = super().apply_single(runtime)
        valid_steps = guard == guard[0]
        transformed["action_mask"][~valid_steps, :] = False
        if not np.all(transformed["action_mask"][0, :self.motion_action_dim]):
            raise RuntimeError("Current CoverObjects action lost its training mask")
        return transformed


class CoverObjectsDataConfig(BaseDataConfig):
    observation_indices = [0]
    action_indices = list(range(16))
    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    runtime_action_keys = ["action.cartesian_translation", "action.cartesian_rotation",
                           "action.gripper", "action.ready", "action.clear", "action.done"]
    action_keys = [*runtime_action_keys, "action.training_phase_guard"]
    language_keys = ["annotation.human.action.task_description"]

    def modality_config(self):
        return {"video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
                "state": ModalityConfig(delta_indices=[-1, 0], modality_keys=self.state_keys),
                "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=self.action_keys),
                "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys)}

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                                 normalization_modes={k: "min_max" for k in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.runtime_action_keys,
                                 normalization_modes={k: "min_max" for k in self.runtime_action_keys}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys,
                            action_concat_order=self.action_keys),
            PhaseGuardGR00TTransform(state_horizon=2, action_horizon=16,
                                     max_state_dim=64, max_action_dim=32),
        ])
