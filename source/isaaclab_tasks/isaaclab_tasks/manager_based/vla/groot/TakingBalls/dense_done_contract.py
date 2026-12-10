"""Causal DONE targets for motion-preserving GR00T head correction."""
from __future__ import annotations

import numpy as np


DONE_ACTION_INDEX = 8
STAGE_GUARD_INDEX = 9
DONE_MEMORY_START = 11
CAUSAL_WINDOW_STEPS = 16
# FlipBoxes READY used an empirical positive weight of about 24.6.  A literal
# inverse-frequency weight for TakingBalls would exceed 100 because its
# episodes are much longer; cap the head-only fallback in the validated range.
MAX_DENSE_DONE_POSITIVE_WEIGHT = 25.0


def causal_done_target(action_chunk, state, *, own_memory_index: int) -> tuple[float, bool]:
    """Return a pre-latch target that becomes positive before the first DONE publish.

    The current 16-frame chunk is the exact evidence horizon available to the
    policy.  A row is positive if the first causal DONE publish lies anywhere
    in that chunk.  Post-latch rows remain invalid so the head cannot learn to
    copy the shared DONE memory bit.
    """
    action = np.asarray(action_chunk, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if own_memory_index not in (0, 1):
        raise ValueError(f"own_memory_index must be 0 or 1, got {own_memory_index}")
    if action.ndim != 2 or action.shape != (CAUSAL_WINDOW_STEPS, 10):
        raise ValueError(f"expected action (16,10), got {action.shape}")
    if state.ndim != 2 or state.shape[1] < 13:
        raise ValueError(f"expected state (T,>=13), got {state.shape}")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("DONE inputs contain NaN or Inf")

    own_done_before = bool(state[-1, DONE_MEMORY_START + own_memory_index] >= 0.5)
    if own_done_before:
        return 0.0, False

    # DONE is a one-frame publication in the stored demonstration.  Looking
    # across the causal action horizon turns it into a dense lead-in target,
    # analogous to FlipBoxes' pre-publication READY candidate window.
    target = float(np.any(action[:, DONE_ACTION_INDEX] >= 0.5))
    return target, True


def dense_positive_weight(*, pre_latch_negative: int, episodes: int,
                          window_steps: int = CAUSAL_WINDOW_STEPS) -> float:
    """Balance dense causal positives and remaining pre-latch negatives."""
    negative = int(pre_latch_negative)
    episodes = int(episodes)
    window_steps = int(window_steps)
    if negative <= 0 or episodes <= 0 or window_steps <= 0:
        raise ValueError("class-count arguments must be positive")
    positive = episodes * window_steps
    remaining_negative = negative - episodes * (window_steps - 1)
    if remaining_negative <= 0:
        raise ValueError("dense DONE window leaves no negative samples")
    return float(min(remaining_negative / positive, MAX_DENSE_DONE_POSITIVE_WEIGHT))
