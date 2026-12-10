"""TakingBalls GR00T numeric contract; no Isaac imports or FlipBoxes checkpoint reuse."""
from __future__ import annotations

import math

AGENTS = ("north", "south")
FPS = 50
STATE_DIM = 13  # absolute own joints 9 + shared busy/done memory 4
ACTION_DIM = 9  # relative IK 6 + gripper 1 + access-request candidate 1 + done candidate 1
CAMERAS = ("own_wrist", "external_north", "external_south")
BUSY_PHASES = {"request", "above", "descend", "grasp", "lift", "withdraw", "retry_lift", "retry_withdraw"}
DONE_PHASES = {"done", "button_above", "button_press"}


def split_sample(sample, agent):
    if agent not in AGENTS:
        raise ValueError("unknown agent")
    index = AGENTS.index(agent)
    state = list(sample["joints"][agent]) + list(sample["memory"])
    phase = sample["phase"][agent]
    action = list(sample["action"][7*index:7*index+7]) + [float(phase in BUSY_PHASES), float(phase in DONE_PHASES)]
    if len(state) != STATE_DIM or len(action) != ACTION_DIM or not all(math.isfinite(x) for x in state + action):
        raise ValueError("invalid TakingBalls numeric sample")
    if any(x not in (0, 1) for x in state[9:]):
        raise ValueError("memory must contain four binary observations")
    if sum(state[9:11]) > 1:
        raise ValueError("both agents occupied the shared area")
    return state, action


def modality():
    def segment(start, end, absolute):
        return {"start": start, "end": end, "absolute": absolute, "dtype": "float32"}
    return {
        "state": {"arm_joints": segment(0, 7, True), "gripper_joints": segment(7, 9, True),
                  "shared_memory": segment(9, 13, True)},
        "action": {"cartesian_translation": segment(0, 3, False), "cartesian_rotation": segment(3, 6, False),
                   "gripper": segment(6, 7, True), "access_request": segment(7, 8, True),
                   "done_candidate": segment(8, 9, True)},
        "video": {name: {"original_key": f"observation.images.{name}"} for name in CAMERAS},
        "annotation": {"human.action.task_description": {"original_key": "annotation.human.action.task_description"}},
    }
