"""GR00T N1.5 data contract for the three desk-assembly agents.

This mirrors the proven FlipBoxes/CoverObjects visual Cartesian pipeline:
one current RGB frame from three views, two causal low-dimensional state
samples, and a 16-step future action chunk.  The final stored action scalar is
only a phase identifier used to mask targets that cross a task boundary; it is
removed before the policy loss and is never a runtime prediction target.
"""

from __future__ import annotations

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToNumpy, VideoResize, VideoToTensor
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform

from .task_contract import AGENTS, PHASES, STATE_DIM, TRAINING_ACTION_DIM


GUARD_RADIX = len(AGENTS) + 1


class DeskReadyHeadGR00TTransform(GR00TTransform):
    """Split 7D motor diffusion, current READY BCE, and phase masking."""

    agent_index: int
    motion_action_dim: int = 7  # EE pose6 + gripper1

    def apply_single(self, data):
        if not self.training or "action" not in data:
            return super().apply_single(data)
        stored = np.asarray(data["action"], dtype=np.float32)
        if stored.ndim != 2 or stored.shape[1] != TRAINING_ACTION_DIM:
            raise ValueError(
                f"Expected (T,{TRAINING_ACTION_DIM}) stored desk action, got {stored.shape}"
            )
        state = np.asarray(data["state"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != STATE_DIM:
            raise ValueError(f"Expected (T,{STATE_DIM}) desk state, got {state.shape}")
        guard = stored[:, -1]
        if not np.isfinite(guard).all() or not np.all(guard == np.floor(guard)):
            raise ValueError("Desk training guard must contain finite integer IDs")
        ready_target = stored[0, 7:8].copy()
        if not np.isin(ready_target, (0.0, 1.0)).all():
            raise ValueError("Desk READY target must be binary")
        current = state[-1]
        current_guard = int(guard[0])
        phase_stage = current_guard // GUARD_RADIX == PHASES.index("stage")
        active_agent = current_guard % GUARD_RADIX == self.agent_index
        before_latch = current[9 + self.agent_index] < 0.5
        # READY has meaning only for the active robot at its no-contact staged
        # pose. Inactive/other-phase rows still train motor hold actions but do
        # not overwhelm the binary event head with irrelevant negatives.
        ready_loss_valid = np.asarray(
            phase_stage and active_agent and before_latch, dtype=np.bool_
        )
        runtime = dict(data)
        runtime["action"] = stored[:, :self.motion_action_dim]
        transformed = super().apply_single(runtime)
        transformed["action_mask"][guard != guard[0], :] = False
        if not np.all(transformed["action_mask"][0, : self.motion_action_dim]):
            raise RuntimeError("Current desk action lost its training mask")
        transformed["ready_target"] = ready_target
        transformed["ready_loss_valid"] = ready_loss_valid
        return transformed


class DeskAssemblyDataConfig(BaseDataConfig):
    """Shared data config used independently by each of the three policies."""

    agent_index = 0

    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    motor_action_keys = [
        "action.cartesian_translation",
        "action.cartesian_rotation",
        "action.gripper",
    ]
    action_keys = [*motor_action_keys, "action.ready", "action.training_phase_guard"]
    language_keys = ["annotation.human.action.task_description"]
    # The current official N1.5 trainer reads these horizons directly before
    # it constructs modality_config(). Keep them identical to the delta
    # indices below so the preflight and transforms use one contract.
    observation_indices = [0]
    state_indices = [-1, 0]
    action_indices = list(range(16))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                # The wrist stream is 224x224 while the two external streams
                # are 448x448. Official VideoTransform concatenates every key
                # before applying its operation, so convert and resize each
                # view independently until their spatial shapes agree.
                *[VideoToTensor(apply_to=[key]) for key in self.video_keys],
                *[
                    VideoResize(
                        apply_to=[key],
                        height=224,
                        width=224,
                        interpolation="linear",
                    )
                    for key in self.video_keys
                ],
                VideoToNumpy(apply_to=self.video_keys),
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={key: "min_max" for key in self.state_keys},
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.motor_action_keys,
                    normalization_modes={key: "min_max" for key in self.motor_action_keys},
                ),
                ConcatTransform(
                    video_concat_order=self.video_keys,
                    state_concat_order=self.state_keys,
                    action_concat_order=self.action_keys,
                ),
                DeskReadyHeadGR00TTransform(
                    state_horizon=2,
                    action_horizon=16,
                    max_state_dim=64,
                    max_action_dim=32,
                    agent_index=self.agent_index,
                ),
            ]
        )


class DeskNorthLeftDataConfig(DeskAssemblyDataConfig):
    agent_index = 0


class DeskSouthLeftDataConfig(DeskAssemblyDataConfig):
    agent_index = 1


class DeskSouthRightDataConfig(DeskAssemblyDataConfig):
    agent_index = 2
