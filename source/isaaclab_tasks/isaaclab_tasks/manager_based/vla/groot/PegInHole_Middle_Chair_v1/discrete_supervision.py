"""Audit causal Chair binary labels and derive bounded BCE class weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np


ACTION_HORIZON = 16
MAX_POSITIVE_WEIGHT = 25.0
PHASE_INDEX = {"await_access": 1, "stage": 4, "clear": 6}


def _causal_candidate(signal: np.ndarray, guard: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    guard = np.asarray(guard, dtype=np.float32)
    if signal.ndim != 1 or guard.shape != signal.shape:
        raise ValueError("Chair signal/guard arrays must be aligned vectors")
    result = np.zeros(len(signal), dtype=bool)
    for index in range(len(signal)):
        stop = min(index + ACTION_HORIZON, len(signal))
        end = index
        while end < stop and guard[end] == guard[index]:
            end += 1
        result[index] = bool(np.any(signal[index:end] >= 0.5))
    return result


def audit_discrete_supervision(dataset_agent_root: Path) -> tuple[list[float], dict]:
    import pyarrow.parquet as pq

    totals = {
        name: {"valid": 0, "positive": 0}
        for name in ("gripper_closed", "request_candidate", "ready_candidate", "done_candidate")
    }
    frames = 0
    paths = sorted((dataset_agent_root / "data").rglob("*.parquet"))
    if len(paths) != 40:
        raise ValueError("Chair binary audit requires exactly 40 physical episodes")
    for path in paths:
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != 41 or action.shape != (len(state), 11):
            raise ValueError(f"Malformed Chair arrays: {path}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Nonfinite Chair arrays: {path}")
        phases = state[:, 9:19]
        if not np.all(phases.sum(axis=1) == 1.0):
            raise ValueError(f"Chair phase one-hot is malformed: {path}")
        phase_index = phases.argmax(axis=1)
        guard = action[:, 10]
        values = {
            "gripper_closed": action[:, 6] < 0.0,
            "request_candidate": _causal_candidate(action[:, 7], guard),
            "ready_candidate": _causal_candidate(action[:, 8], guard),
            "done_candidate": _causal_candidate(action[:, 9], guard),
        }
        valid = {
            "gripper_closed": np.ones(len(action), dtype=bool),
            "request_candidate": phase_index == PHASE_INDEX["await_access"],
            "ready_candidate": phase_index == PHASE_INDEX["stage"],
            "done_candidate": phase_index == PHASE_INDEX["clear"],
        }
        frames += len(action)
        for name in totals:
            totals[name]["valid"] += int(valid[name].sum())
            totals[name]["positive"] += int((values[name] & valid[name]).sum())

    weights = []
    for name, counts in totals.items():
        positive = counts["positive"]
        negative = counts["valid"] - positive
        if positive <= 0 or negative < 0:
            raise ValueError(f"Invalid Chair {name} label distribution: {counts}")
        counts["negative"] = negative
        counts["raw_inverse_frequency"] = negative / positive
        counts["positive_weight"] = min(
            MAX_POSITIVE_WEIGHT, max(1.0, negative / positive)
        )
        weights.append(counts["positive_weight"])
    return weights, {
        "schema": "chair_joint_motion_discrete_supervision_v1",
        "frames": frames,
        "physical_episodes": len(paths),
        "action_horizon": ACTION_HORIZON,
        "max_positive_weight": MAX_POSITIVE_WEIGHT,
        "targets": totals,
    }


def audit_discrete_supervision_ready_done6(
    dataset_agent_root: Path,
) -> tuple[list[float], dict]:
    """Audit identical action labels without exposing phase in model state."""

    import pyarrow.parquet as pq

    totals = {
        name: {"valid": 0, "positive": 0}
        for name in (
            "gripper_closed", "request_candidate", "ready_candidate", "done_candidate"
        )
    }
    frames = 0
    paths = sorted((dataset_agent_root / "data").rglob("*.parquet"))
    if len(paths) != 40:
        raise ValueError("Chair READY/DONE-6D audit requires 40 episodes")
    for path in paths:
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if state.shape != (len(action), 15) or action.ndim != 2 or action.shape[1] != 11:
            raise ValueError(f"Malformed Chair READY/DONE-6D arrays: {path}")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"Nonfinite Chair READY/DONE-6D arrays: {path}")
        guard = action[:, 10]
        if not np.all(guard == np.floor(guard)) or np.any((guard < 0) | (guard > 19)):
            raise ValueError(f"Malformed private training phase guard: {path}")
        phase_index = guard.astype(np.int64)
        values = {
            "gripper_closed": action[:, 6] < 0.0,
            "request_candidate": _causal_candidate(action[:, 7], guard),
            "ready_candidate": _causal_candidate(action[:, 8], guard),
            "done_candidate": _causal_candidate(action[:, 9], guard),
        }
        valid = {
            "gripper_closed": np.ones(len(action), dtype=bool),
            "request_candidate": phase_index == 1,
            "ready_candidate": phase_index == 8,
            "done_candidate": np.isin(phase_index, (10, 11, 12)),
        }
        frames += len(action)
        for name in totals:
            totals[name]["valid"] += int(valid[name].sum())
            totals[name]["positive"] += int((values[name] & valid[name]).sum())
    weights = []
    for name, counts in totals.items():
        positive = counts["positive"]
        negative = counts["valid"] - positive
        if positive <= 0 or negative < 0:
            raise ValueError(f"Invalid Chair READY/DONE-6D {name} labels: {counts}")
        counts.update(
            negative=negative,
            raw_inverse_frequency=negative / positive,
            positive_weight=min(MAX_POSITIVE_WEIGHT, max(1.0, negative / positive)),
        )
        weights.append(counts["positive_weight"])
    return weights, {
        "schema": "chair_ready_done6_joint_discrete_supervision_v1",
        "frames": frames,
        "physical_episodes": len(paths),
        "phase_guard_used_for_loss_mask_only": True,
        "phase_guard_exposed_to_policy_state": False,
        "action_horizon": ACTION_HORIZON,
        "max_positive_weight": MAX_POSITIVE_WEIGHT,
        "targets": totals,
    }
