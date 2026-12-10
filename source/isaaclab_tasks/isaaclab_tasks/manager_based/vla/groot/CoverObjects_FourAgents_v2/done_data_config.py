"""GR00T transform that gives causal DONE a separate conservative BCE loss."""
from __future__ import annotations

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToNumpy, VideoResize, VideoToTensor
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform

from .task_contract import ACTION_DIM
from .done_head_model import DONE_CANDIDATE_WINDOW_STEPS


def decode_normalized_done(value) -> np.ndarray:
    """Decode GR00T min-max binary values (-1/+1) into BCE labels (0/1)."""
    normalized = np.asarray(value, dtype=np.float32)
    if not np.all(np.isclose(np.abs(normalized), 1.0, atol=1e-6)):
        raise ValueError(f"normalized DONE must be binary -1/+1: {normalized}")
    return ((normalized + 1.0) * 0.5).astype(np.float32)


class CausalDoneGR00TTransform(GR00TTransform):
    """Mask DONE from diffusion and supervise its current publication separately."""

    def apply_single(self, data: dict) -> dict:
        if not self.training or "action" not in data:
            return super().apply_single(data)
        stored = np.asarray(data["action"], dtype=np.float32)
        if stored.ndim != 2 or stored.shape[1] != ACTION_DIM + 1:
            raise ValueError(f"expected stored action (T,{ACTION_DIM + 1}), got {stored.shape}")
        if not np.isfinite(stored).all():
            raise ValueError("DONE-aware action contains NaN or Inf")
        guard = stored[:, ACTION_DIM]
        if not np.all(guard == np.floor(guard)):
            raise ValueError("training phase guard must contain integer phase IDs")
        # Only object_transfer(1) and cover_assembly(3) DONE values cause a
        # team handoff. A north-left value retained in the final done phase is
        # post-task logging, not a causal communication target.
        coordination_phase = int(guard[0]) in (1, 3)
        # ConcatTransform runs after min-max normalization of the runtime
        # action fields.  Binary DONE is therefore -1 for false and +1 for
        # true here, while the phase guard remains an unnormalised integer.
        # Decode the current pulse before handing a [0, 1] target to BCE.
        decoded_done = decode_normalized_done(
            stored[:DONE_CANDIDATE_WINDOW_STEPS, 9])
        same_phase = guard[:DONE_CANDIDATE_WINDOW_STEPS] == guard[0]
        done_target = np.asarray([
            float(coordination_phase and np.any((decoded_done >= 0.5) & same_phase))
        ], dtype=np.float32)
        runtime = dict(data)
        runtime["action"] = stored[:, :ACTION_DIM].copy()
        transformed = super().apply_single(runtime)
        valid_steps = guard == guard[0]
        transformed["action_mask"][~valid_steps, :] = False
        # Dimension 9 is produced by the BCE head. Keep the legacy modality in
        # metadata so the existing dataset and inverse transform remain valid.
        transformed["action_mask"][:, 9] = False
        if not np.all(transformed["action_mask"][0, :9]):
            raise RuntimeError("current EE/gripper/READY/CLEAR action lost its training mask")
        transformed["done_target"] = done_target
        transformed["done_loss_valid"] = np.asarray([True], dtype=np.bool_)
        # Terminal exposure is controlled only by the 2.4% row sampler.  Do
        # not stack another transition multiplier on top of the 8x BCE weight.
        transformed["done_transition_weight"] = np.asarray([1.0], dtype=np.float32)
        return transformed


class CoverObjectsDoneDataConfig(BaseDataConfig):
    observation_indices = [0]
    action_indices = list(range(16))
    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    runtime_action_keys = ["action.cartesian_translation", "action.cartesian_rotation",
                           "action.gripper", "action.ready", "action.clear", "action.done"]
    action_keys = [*runtime_action_keys, "action.training_phase_guard"]
    language_keys = ["annotation.human.action.task_description"]

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=[-1, 0], modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                                 normalization_modes={key: "min_max" for key in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.runtime_action_keys,
                                 normalization_modes={key: "min_max" for key in self.runtime_action_keys}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys,
                            action_concat_order=self.action_keys),
            CausalDoneGR00TTransform(state_horizon=2, action_horizon=16,
                                     max_state_dim=64, max_action_dim=32),
        ])
