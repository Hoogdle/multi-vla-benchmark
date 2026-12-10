"""GR00T data config with a FlipBoxes-style causal DONE candidate window."""
from __future__ import annotations

import numpy as np

from .clean_data_config import (
    TakingBallsCleanGR00TTransform,
    TakingBallsNorthCleanDataConfig,
    TakingBallsSouthCleanDataConfig,
)
from .dense_done_contract import causal_done_target


class DenseDoneGR00TTransform(TakingBallsCleanGR00TTransform):
    """Keep the 6D motion labels and replace only the DONE classifier target."""

    def apply_single(self, data: dict) -> dict:
        raw_action = np.asarray(data.get("action"), dtype=np.float32) if "action" in data else None
        raw_state = np.asarray(data.get("state"), dtype=np.float32) if "state" in data else None
        transformed = super().apply_single(data)
        if not self.training or raw_action is None or raw_state is None:
            return transformed
        target, valid = causal_done_target(
            raw_action, raw_state, own_memory_index=self.own_memory_index
        )
        discrete = np.asarray(transformed["discrete_target"], dtype=np.float32).copy()
        validity = np.asarray(transformed["discrete_loss_valid"], dtype=np.bool_).copy()
        transition = np.asarray(
            transformed["discrete_transition_weight"], dtype=np.float32
        ).copy()
        discrete[2] = target
        validity[2] = valid
        # FlipBoxes balances the dense candidate classes without an additional
        # one-frame transition multiplier. Preserve transition weighting for
        # gripper/access only.
        transition[2] = 1.0
        transformed["discrete_target"] = discrete
        transformed["discrete_loss_valid"] = validity
        transformed["discrete_transition_weight"] = transition
        return transformed


class TakingBallsNorthDenseDoneDataConfig(TakingBallsNorthCleanDataConfig):
    def transform(self):
        pipeline = super().transform()
        for index, transform in enumerate(pipeline.transforms):
            if isinstance(transform, TakingBallsCleanGR00TTransform):
                pipeline.transforms[index] = DenseDoneGR00TTransform(
                    state_horizon=2,
                    action_horizon=16,
                    max_state_dim=64,
                    max_action_dim=32,
                    own_memory_index=0,
                )
                break
        else:
            raise RuntimeError("clean GR00T transform was not found")
        return pipeline


class TakingBallsSouthDenseDoneDataConfig(TakingBallsSouthCleanDataConfig):
    def transform(self):
        pipeline = super().transform()
        for index, transform in enumerate(pipeline.transforms):
            if isinstance(transform, TakingBallsCleanGR00TTransform):
                pipeline.transforms[index] = DenseDoneGR00TTransform(
                    state_horizon=2,
                    action_horizon=16,
                    max_state_dim=64,
                    max_action_dim=32,
                    own_memory_index=1,
                )
                break
        else:
            raise RuntimeError("clean GR00T transform was not found")
        return pipeline
