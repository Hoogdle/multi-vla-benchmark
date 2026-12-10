"""GR00T data config with causal gripper, access, and DONE targets."""
from __future__ import annotations

import numpy as np

from .clean_data_config import (
    TakingBallsCleanGR00TTransform,
    TakingBallsNorthCleanDataConfig,
    TakingBallsSouthCleanDataConfig,
)
from .dense_controls_contract import (
    MEASURED_CLOSED_THRESHOLD_M,
    access_regime_weight,
    causal_control_targets,
)


class DenseControlsGR00TTransform(TakingBallsCleanGR00TTransform):
    """Keep the 6D trajectory and replace only the three classifier targets."""

    access_initiation_positive_weight: float

    def apply_single(self, data: dict) -> dict:
        raw_action = np.asarray(data.get("action"), dtype=np.float32) if "action" in data else None
        raw_state = np.asarray(data.get("state"), dtype=np.float32) if "state" in data else None
        transformed = super().apply_single(data)
        if not self.training or raw_action is None or raw_state is None:
            return transformed
        targets, valid = causal_control_targets(
            raw_action, raw_state, own_memory_index=self.own_memory_index
        )
        measured_closed = (
            float(raw_state[-1, 7:9].mean()) < MEASURED_CLOSED_THRESHOLD_M
        )
        transformed["discrete_target"] = targets
        transformed["discrete_loss_valid"] = valid
        gripper_weight = 5.0 if bool(targets[0] >= 0.5) != measured_closed else 1.0
        access_weight = access_regime_weight(
            targets[1], raw_state,
            own_memory_index=self.own_memory_index,
            initiation_positive_weight=self.access_initiation_positive_weight,
        )
        # Access initiation, ownership hold, and release are separate regimes.
        # Weighting every `target != own_busy` row by five made North's long
        # wait behind South dominate the old loss and caused premature grants.
        transformed["discrete_transition_weight"] = np.asarray(
            [gripper_weight, access_weight, 1.0], dtype=np.float32
        )
        return transformed


class TakingBallsNorthDenseControlsDataConfig(TakingBallsNorthCleanDataConfig):
    def transform(self):
        return _replace(self, own_memory_index=0)


class TakingBallsSouthDenseControlsDataConfig(TakingBallsSouthCleanDataConfig):
    def transform(self):
        return _replace(self, own_memory_index=1)


def _replace(config, *, own_memory_index: int):
    pipeline = super(type(config), config).transform()
    for index, transform in enumerate(pipeline.transforms):
        if isinstance(transform, TakingBallsCleanGR00TTransform):
            # Exact counts from the immutable 40-episode dataset after the
            # 16-frame candidate transform.  Both agents are capped at 25.
            counts = {0: (28792, 67622), 1: (1013, 95976)}
            positive, negative = counts[own_memory_index]
            replacement = DenseControlsGR00TTransform(
                state_horizon=2,
                action_horizon=16,
                max_state_dim=64,
                max_action_dim=32,
                own_memory_index=own_memory_index,
                access_initiation_positive_weight=min(
                    negative / positive, 25.0
                ),
            )
            pipeline.transforms[index] = replacement
            return pipeline
    raise RuntimeError("clean GR00T transform was not found")
