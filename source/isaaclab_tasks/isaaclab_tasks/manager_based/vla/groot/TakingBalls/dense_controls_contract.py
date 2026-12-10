"""Causal targets for the three learned TakingBalls binary controls."""
from __future__ import annotations

import numpy as np

from .dense_access_contract import causal_access_target
from .dense_done_contract import causal_done_target


GRIPPER_ACTION_INDEX = 6
CAUSAL_WINDOW_STEPS = 16
# The demonstrated ball grasp leaves the Franka fingers around 0.026--0.037 m
# apart.  Across all 267,676 agent frames, 0.0373 m separates the recorded
# open/closed command regimes with 99.8% balanced accuracy.  The old 0.02 m
# threshold incorrectly called almost every ball-holding state open.
MEASURED_CLOSED_THRESHOLD_M = 0.0373
MAX_ACCESS_REGIME_WEIGHT = 25.0


def causal_gripper_target(action_chunk, state) -> tuple[float, bool]:
    """Predict the next jaw state change within the executed action horizon.

    The measured fingers select the current regime.  While open, any close
    label in the 16-frame chunk makes the observation a close candidate.  While
    closed, any open label makes it an open candidate.  This supplies a lead-in
    target for both transitions while retaining ordinary hold supervision.
    """
    action = np.asarray(action_chunk, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if action.ndim != 2 or action.shape != (CAUSAL_WINDOW_STEPS, 10):
        raise ValueError(f"expected action (16,10), got {action.shape}")
    if state.ndim != 2 or state.shape[1] < 9:
        raise ValueError(f"expected state (T,>=9), got {state.shape}")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("gripper inputs contain NaN or Inf")
    gripper = action[:, GRIPPER_ACTION_INDEX] >= 0.5
    measured_closed = bool(
        float(state[-1, 7:9].mean()) < MEASURED_CLOSED_THRESHOLD_M
    )
    target = not np.any(~gripper) if measured_closed else np.any(gripper)
    return float(target), True


def causal_control_targets(action_chunk, state, *, own_memory_index: int):
    """Return targets and validity for gripper, access, and DONE."""
    gripper = causal_gripper_target(action_chunk, state)
    access = causal_access_target(
        action_chunk, state, own_memory_index=own_memory_index
    )
    done = causal_done_target(
        action_chunk, state, own_memory_index=own_memory_index
    )
    targets = np.asarray([gripper[0], access[0], done[0]], dtype=np.float32)
    valid = np.asarray([gripper[1], access[1], done[1]], dtype=np.bool_)
    return targets, valid


def access_regime_weight(target: float, state, *, own_memory_index: int,
                         initiation_positive_weight: float,
                         release_negative_weight: float = MAX_ACCESS_REGIME_WEIGHT) -> float:
    """Balance access initiation and release without overweighting hold rows."""
    state = np.asarray(state, dtype=np.float32)
    if own_memory_index not in (0, 1) or state.ndim != 2 or state.shape[1] < 11:
        raise ValueError("invalid access regime state")
    values = (float(initiation_positive_weight), float(release_negative_weight))
    if any(not np.isfinite(value) or value < 1.0 for value in values):
        raise ValueError("access regime weights must be finite and at least one")
    own_busy = bool(state[-1, 9 + own_memory_index] >= 0.5)
    positive = bool(float(target) >= 0.5)
    if not own_busy and positive:
        return min(values[0], MAX_ACCESS_REGIME_WEIGHT)
    if own_busy and not positive:
        return min(values[1], MAX_ACCESS_REGIME_WEIGHT)
    return 1.0
