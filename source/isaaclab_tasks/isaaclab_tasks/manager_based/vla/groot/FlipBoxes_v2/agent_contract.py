"""FlipBoxes 원본 recorder와 두 VLA agent 사이의 좌표·camera 계약.

이 파일은 Torch, Isaac Sim, GR00T를 import하지 않는다. 따라서 dataset converter와
Isaac runtime 양쪽이 정확히 같은 slice를 사용할 수 있다. 숫자 slice를 여러 파일에
복사하지 않는 이유는 north/south action이 바뀌는 조용한 오류를 막기 위해서다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TASK_ID = "Flip-Boxes-Hybrid-Factory-v0"
# 기존 StackCube/reasoning40 실험의 50개 상한과 달리, 현재 확장 yaw/conveyor
# 사용자가 지정한 physical demonstration 상한. SFT oversampling row는 새 physical
# episode가 아니지만 manifest에서 둘을 명확히 구분한다.
MAX_DEMONSTRATIONS = 50
FPS = 50
MODEL_ACTION_HORIZON = 16
# 현재 frame과 4 simulation step 전의 실제 관절 state를 함께 사용한다. 50 Hz에서
# 4 step은 80 ms이며, 예측 action을 다시 state로 넣지 않고 측정된 joint motion만으로
# lift->flip 같은 phase 전환 단서를 제공한다. GR00T의 공식 delta_indices 규약은
# 마지막 값이 0이고 모든 값이 0 이하여야 한다.
STATE_HISTORY_INDICES = (-4, 0)

# recorder의 obs_policy는 아래 세 term이 concatenate된 32D vector다.
# [north joint_pos_rel 9D, south joint_pos_rel 9D, previous full action 14D]
#
# 각 agent state 값 자체는 자기 joint 9D다. 시간 정보는 state 차원을 늘리지 않고
# 공식 GR00T ``delta_indices=(-4, 0)``로 두 시점을 읽어 제공한다. 예측 action을 state에
# 넣으면 작은 policy 오차가 다음 입력으로 되먹임되므로 사용하지 않는다.
RAW_OBSERVATION_DIM = 32
RAW_RECORDED_ACTION_DIM = 12
AGENT_JOINT_STATE_DIM = 9
AGENT_STATE_DIM = AGENT_JOINT_STATE_DIM
AGENT_ACTION_DIM = 6
ENV_ACTION_DIM = 14


@dataclass(frozen=True)
class AgentSpec:
    """한 agent가 원본 episode에서 읽을 slice와 wrist camera를 정의한다."""

    name: str
    state_slice: slice
    action_slice: slice
    wrist_source: str
    task_language: str


AGENTS = {
    "north": AgentSpec(
        name="north",
        state_slice=slice(0, 9),
        action_slice=slice(0, 6),
        wrist_source="north_wrist_camera",
        task_language=(
            "Use the north robot together with the south robot to flip the box "
            "so the barcode face points upward."
        ),
    ),
    "south": AgentSpec(
        name="south",
        state_slice=slice(9, 18),
        action_slice=slice(6, 12),
        wrist_source="south_wrist_camera",
        task_language=(
            "Use the south robot together with the north robot to flip the box "
            "so the barcode face points upward."
        ),
    ),
}

# 두 external view는 어느 agent에도 전용이 아니다. 같은 시각의 같은 frame을 양쪽
# dataset에 넣어 각 agent가 상대 로봇과 box를 공통 관찰할 수 있게 한다.
EXTERNAL_CAMERA_SOURCES = {
    "external_north": "north_rear_camera",
    "external_south": "south_rear_camera",
}

DATASET_IMAGE_KEYS = ("own_wrist", "external_north", "external_south")
RAW_CAMERA_NAMES = (
    "north_wrist_camera",
    "south_wrist_camera",
    "north_rear_camera",
    "south_rear_camera",
)


def groot_modality() -> dict:
    """GR00T v2 ``meta/modality.json``에 기록할 schema를 코드로 반환한다.

    사용자는 JSON을 손으로 편집하지 않는다. 공통 converter가 이 함수를 import해
    최종 dataset 안에 필요한 JSON을 자동으로 쓴다. slice는 위 차원 상수와 가까운
    곳에 두어 state/action contract 변경 시 함께 검토할 수 있게 한다.
    """

    return {
        "state": {
            "arm_joints": {
                "start": 0,
                "end": 7,
                "absolute": True,
                "dtype": "float32",
            },
            "gripper_joints": {
                "start": 7,
                "end": AGENT_JOINT_STATE_DIM,
                "absolute": True,
                "dtype": "float32",
            },
        },
        "action": {
            "cartesian_translation": {
                "start": 0,
                "end": 3,
                "absolute": False,
                "dtype": "float32",
            },
            "cartesian_rotation": {
                "start": 3,
                "end": AGENT_ACTION_DIM,
                "absolute": False,
                "dtype": "float32",
            },
        },
        "video": {
            key: {"original_key": f"observation.images.{key}"}
            for key in DATASET_IMAGE_KEYS
        },
        "annotation": {
            "human.action.task_description": {
                "original_key": "annotation.human.action.task_description"
            }
        },
    }


def _finite_vector(value, *, name: str, expected_dim: int) -> np.ndarray:
    """입력을 float32 1D로 바꾸면서 차원과 NaN/Inf를 즉시 검사한다."""

    # torch.Tensor도 CPU tensor라면 np.asarray 전에 detach가 필요하다.
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (expected_dim,):
        raise ValueError(f"{name} must have shape ({expected_dim},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def split_agent_sample(obs_policy, recorded_action, agent: str) -> tuple[np.ndarray, np.ndarray]:
    """한 raw step에서 own joint 9D와 label action 6D를 꺼낸다.

    상대 robot의 proprioception/action은 제외한다. 시간 정보는 dataset loader와
    runtime adapter가 같은 ``STATE_HISTORY_INDICES``로 실제 joint frame 두 개를
    선택해 제공하며, 상대 robot은 두 external camera로 관찰한다.
    """

    if agent not in AGENTS:
        raise KeyError(f"Unknown agent {agent!r}; choices={tuple(AGENTS)}")
    spec = AGENTS[agent]
    observation = _finite_vector(
        obs_policy, name="obs_policy", expected_dim=RAW_OBSERVATION_DIM
    )
    action = _finite_vector(
        recorded_action, name="recorded action", expected_dim=RAW_RECORDED_ACTION_DIM
    )
    state = observation[spec.state_slice].astype(np.float32, copy=False)
    if state.shape != (AGENT_STATE_DIM,):
        raise RuntimeError(f"Internal {agent} state assembly error: {state.shape}")
    return state.copy(), action[spec.action_slice].copy()


def assemble_environment_action(north_action, south_action) -> np.ndarray:
    """두 6D policy 출력을 Isaac action term 순서의 14D command로 합친다.

    환경 action 순서는 ``north arm 6, north gripper 1, south arm 6,
    south gripper 1``이다. yellow-pad task에서는 두 gripper가 학습 대상이 아니며
    항상 close command -1을 받는다.
    """

    north = _finite_vector(north_action, name="north action", expected_dim=AGENT_ACTION_DIM)
    south = _finite_vector(south_action, name="south action", expected_dim=AGENT_ACTION_DIM)
    full = np.zeros(ENV_ACTION_DIM, dtype=np.float32)
    full[0:6] = north
    full[6] = -1.0
    full[7:13] = south
    full[13] = -1.0
    return full


def validate_environment_action_terms(active_terms, term_dims) -> None:
    """실행 중인 env가 converter가 가정한 6+1+6+1 순서인지 확인한다."""

    expected_terms = (
        "north_right_arm",
        "north_right_gripper",
        "south_right_arm",
        "south_right_gripper",
    )
    actual_terms = tuple(active_terms)
    actual_dims = tuple(int(value) for value in term_dims)
    if actual_terms != expected_terms or actual_dims != (6, 1, 6, 1):
        raise RuntimeError(
            "FlipBoxes action contract mismatch: "
            f"terms={actual_terms}, dims={actual_dims}; "
            f"expected={expected_terms}/(6,1,6,1)"
        )
