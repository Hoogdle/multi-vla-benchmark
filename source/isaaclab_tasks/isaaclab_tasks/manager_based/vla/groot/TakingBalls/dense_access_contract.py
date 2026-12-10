"""Causal access-candidate targets for TakingBalls diagnostics and training."""
from __future__ import annotations

import numpy as np


ACCESS_ACTION_INDEX = 7
ACCESS_MEMORY_START = 9
CAUSAL_WINDOW_STEPS = 16


def causal_access_target(action_chunk, state, *, own_memory_index: int) -> tuple[float, bool]:
    """Return access target using the future action chunk before ownership latches.

    While the agent does not own the shared region, an access publication
    anywhere in the 16-frame action horizon marks the current observation as a
    positive candidate. Once ownership is latched, the original current-frame
    target remains valid so the same learned signal can retain and release the
    grant.
    """
    action = np.asarray(action_chunk, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if own_memory_index not in (0, 1):
        raise ValueError(f"own_memory_index must be 0 or 1, got {own_memory_index}")
    if action.ndim != 2 or action.shape != (CAUSAL_WINDOW_STEPS, 10):
        raise ValueError(f"expected action (16,10), got {action.shape}")
    if state.ndim != 2 or state.shape[1] < 11:
        raise ValueError(f"expected state (T,>=11), got {state.shape}")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("access inputs contain NaN or Inf")

    own_busy = bool(state[-1, ACCESS_MEMORY_START + own_memory_index] >= 0.5)
    if own_busy:
        return float(action[0, ACCESS_ACTION_INDEX] >= 0.5), True
    return float(np.any(action[:, ACCESS_ACTION_INDEX] >= 0.5)), True


def initiation_positive_weight(*, positive: int, negative: int, cap: float = 100.0) -> float:
    """Return a bounded inverse-frequency weight for pre-latch candidates."""
    positive = int(positive)
    negative = int(negative)
    cap = float(cap)
    if positive <= 0 or negative <= 0 or not np.isfinite(cap) or cap <= 0:
        raise ValueError("class counts and cap must be positive")
    return float(min(negative / positive, cap))
