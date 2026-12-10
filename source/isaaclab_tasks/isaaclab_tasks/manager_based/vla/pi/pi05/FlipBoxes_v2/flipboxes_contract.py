"""OpenPI venv와 Isaac Lab process가 함께 읽는 가벼운 FlipBoxes 계약."""

from __future__ import annotations


TASK_ID = "Flip-Boxes-Hybrid-Factory-v0"
MAX_DEMONSTRATIONS = 50
JOINT_STATE_DIM = 9
STATE_DIM = JOINT_STATE_DIM
ACTION_DIM = 6
ACTION_HORIZON = 16
STATE_REPRESENTATION = "own_franka_joint_position_relative_to_default_9d_v3"
ACTION_REPRESENTATION = "raw_relative_cartesian_ik_command_6d_scale_0.5_v1"

TASK_LANGUAGE = {
    "north": (
        "Use the north robot together with the south robot to flip the box "
        "so the barcode face points upward."
    ),
    "south": (
        "Use the south robot together with the north robot to flip the box "
        "so the barcode face points upward."
    ),
}


def assemble_environment_action(north_action, south_action):
    """GR00T contract와 동일한 6,-1,6,-1 env action을 만든다."""

    import numpy as np

    north = np.asarray(north_action, dtype=np.float32).reshape(-1)
    south = np.asarray(south_action, dtype=np.float32).reshape(-1)
    if north.shape != (ACTION_DIM,) or south.shape != (ACTION_DIM,):
        raise ValueError(f"Expected two 6D actions, got {north.shape}/{south.shape}")
    if not np.isfinite(north).all() or not np.isfinite(south).all():
        raise ValueError("Agent action contains NaN/Inf")
    result = np.zeros(14, dtype=np.float32)
    result[:6] = north
    result[6] = -1.0
    result[7:13] = south
    result[13] = -1.0
    return result
