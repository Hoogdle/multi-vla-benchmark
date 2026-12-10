"""Event-preserving 10 Hz observation anchors over dense 50 Hz Chair rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np


ACTION_HORIZON = 16
ANCHOR_STRIDE = 5


def episode_anchors(state: np.ndarray, action: np.ndarray, *, stride: int) -> np.ndarray:
    """Keep the regular camera grid plus every observable/control transition."""

    state = np.asarray(state, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != 15:
        raise ValueError(f"Expected Chair state shaped (T,15), got {state.shape}")
    if action.shape != (len(state), 11):
        raise ValueError(f"Expected Chair action shaped (T,11), got {action.shape}")
    if stride not in (1, ANCHOR_STRIDE):
        raise ValueError("Chair anchor stride must be 1 or 5")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Chair anchor source contains nonfinite values")
    if stride == 1:
        return np.arange(len(state), dtype=np.int64)

    keep = np.zeros(len(state), dtype=bool)
    keep[::stride] = True
    keep[0] = True
    # The private phase guard only retains event rows in the sampler. It is
    # never part of the learned observation.
    phase_changed = action[1:, 10] != action[:-1, 10]
    memory_changed = np.any(state[1:, 9:15] != state[:-1, 9:15], axis=1)
    control_changed = np.any(action[1:, 6:10] != action[:-1, 6:10], axis=1)
    keep[1:] |= phase_changed | memory_changed | control_changed
    return np.flatnonzero(keep).astype(np.int64)


def audit_anchor_arrays(
    episodes: list[tuple[np.ndarray, np.ndarray]], *, stride: int
) -> tuple[dict[int, np.ndarray], dict]:
    """Build and audit anchors from already loaded state/action episodes."""

    if len(episodes) != 40:
        raise ValueError("Chair anchor audit requires exactly 40 episodes")
    result: dict[int, np.ndarray] = {}
    source_rows = regular = extra_events = uncovered = 0
    phase_starts = memory_events = control_events = 0
    for episode, (state, action) in enumerate(episodes):
        anchors = episode_anchors(state, action, stride=stride)
        result[episode] = anchors
        base_count = (len(state) + stride - 1) // stride
        source_rows += len(state)
        regular += base_count
        extra_events += len(anchors) - base_count
        phase_starts += int(np.count_nonzero(action[1:, 10] != action[:-1, 10]))
        memory_events += int(np.count_nonzero(np.any(state[1:, 9:15] != state[:-1, 9:15], axis=1)))
        control_events += int(np.count_nonzero(np.any(action[1:, 6:10] != action[:-1, 6:10], axis=1)))

        covered = np.zeros(len(action), dtype=bool)
        guard = action[:, 10]
        for anchor in anchors:
            stop = min(anchor + ACTION_HORIZON, len(action))
            indices = np.arange(anchor, stop)
            covered[indices[guard[indices] == guard[anchor]]] = True
        uncovered += int(np.count_nonzero(~covered))
    if uncovered:
        raise ValueError(f"10 Hz anchors leave {uncovered} Chair actions unsupervised")
    total = sum(len(value) for value in result.values())
    return result, {
        "schema": "chair_event_preserving_anchor_audit_v1",
        "passed": True,
        "source_rows_50hz": source_rows,
        "regular_10hz_anchors": regular,
        "additional_event_anchors": extra_events,
        "training_anchors": total,
        "anchor_stride": stride,
        "regular_observation_hz": 50 // stride,
        "action_target_hz": 50,
        "action_horizon": ACTION_HORIZON,
        "phase_transition_count": phase_starts,
        "memory_transition_count": memory_events,
        "control_transition_count": control_events,
        "uncovered_50hz_actions": uncovered,
        "event_selection_uses_private_labels_for_sampling_only": True,
        "private_labels_exposed_to_policy": False,
    }


def load_anchor_map(dataset_agent_root: Path, *, stride: int) -> tuple[dict[int, np.ndarray], dict]:
    """Build and audit base indices without removing any dense trajectory row."""

    import pyarrow.parquet as pq

    paths = sorted((Path(dataset_agent_root) / "data").rglob("*.parquet"))
    episodes = []
    for path in paths:
        table = pq.read_table(path, columns=["observation.state", "action"])
        episodes.append((
            np.asarray(table["observation.state"].to_pylist(), dtype=np.float32),
            np.asarray(table["action"].to_pylist(), dtype=np.float32),
        ))
    return audit_anchor_arrays(episodes, stride=stride)
