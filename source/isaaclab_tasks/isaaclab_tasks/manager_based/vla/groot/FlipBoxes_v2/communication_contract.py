"""FlipBoxes reasoning/communication policy의 수치 modality 계약.

기존 성공 파이프라인의 9D proprioception/6D Cartesian action을 훼손하지 않고,
새 dataset에서만 아래 항목을 추가한다.

* observation.state 11D = own joint 9D + shared READY bank 2D
* policy label 7D = relative Cartesian IK 6D + debounced READY candidate label 1D
* stored training action 8D = 위 7D + four-state memory loss-mask guard 1D

READY bank 순서는 항상 ``[north, south]``다. GR00T transform은 6D 뒤의 READY candidate를
diffusion action에서 분리해 별도 binary head의 balanced BCE target으로 사용한다. 저장 action의
마지막 memory guard는 미래 chunk loss mask에만 사용한 뒤 제거한다. 이 파일에는
``both_ready``일 때 arm action을 차단하는 로직이 전혀 없다. 접촉 전 기다림은
trajectory와 language에서 학습한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .agent_contract import (
    AGENTS,
    AGENT_ACTION_DIM,
    AGENT_STATE_DIM,
    DATASET_IMAGE_KEYS,
    _finite_vector,
    split_agent_sample,
)


MEMORY_DIM = 2
READY_ACTION_DIM = 1
TRAINING_STAGE_GUARD_DIM = 1
COMMUNICATION_STATE_DIM = AGENT_STATE_DIM + MEMORY_DIM
COMMUNICATION_ACTION_DIM = AGENT_ACTION_DIM + READY_ACTION_DIM
COMMUNICATION_DATASET_ACTION_DIM = (
    COMMUNICATION_ACTION_DIM + TRAINING_STAGE_GUARD_DIM
)
MEMORY_ORDER = ("north_READY", "south_READY")
READY_ACTION_INDEX = {"north": 0, "south": 1}
MEMORY_STAGE_CODE = {"00": 0.0, "10": 1.0, "01": 2.0, "11": 3.0}
CONDITION_PHASE = {"reveal_approach": 0, "l_approach": 0, "reveal_turn": 1, "final_flip": 1,
                   "await_barcode": 2, "await_completion": 2, "button": 3, "done": 3}


def conditioning_stage_guard(memory_key: str, task_memory: dict | None = None) -> float:
    """Training-only condition ID; never fed to the robot or predicted as action.

    Separate grasp and instruction phases prevent a waiting sample from being
    supervised with future regrasp/flip/button actions under a different command.
    Legacy episodes retain the original four READY codes.
    """
    code = MEMORY_STAGE_CODE[memory_key]
    if not task_memory:
        return code
    grasp = task_memory.get('grasp_id', -1)
    if grasp == -1:
        # Initial-up episodes still switch from waiting for approval to button
        # motion. Their action chunks must not cross that instruction boundary.
        phase = task_memory.get('phase', 'initial')
        if code != 0 or phase not in {'initial', 'await_completion', 'button', 'done'}:
            raise ValueError('A no-grasp episode has an invalid instruction phase')
        return float(4 * CONDITION_PHASE.get(phase, 0) + code)
    if not isinstance(grasp, int) or grasp < 0 or grasp > 1000:
        raise ValueError("Invalid training grasp ID")
    phase = CONDITION_PHASE[task_memory["phase"]]
    return float(4 * (4 * grasp + phase) + code)

# Runtime은 8 environment step마다 READY probability를 새로 계산하고 3회 연속
# threshold를 넘은 뒤에만 token을 latch한다. Replan phase가 어느 frame에 걸려도 실제
# teacher publish 시점까지 세 번의 관측을 확보하려면 끝점을 포함한 24-frame candidate
# window가 필요하다. 이 window는 token 자체가 아니라 debounce 전의 READY candidate
# supervision이며, bank publish는 여전히 세 번째 확인 뒤에 한 번만 일어난다.
READY_RUNTIME_REPLAN_INTERVAL_STEPS = 8
READY_CONFIRMATION_REPLANS = 3
READY_CANDIDATE_WINDOW_STEPS = (
    READY_RUNTIME_REPLAN_INTERVAL_STEPS * READY_CONFIRMATION_REPLANS
)
READY_CANDIDATE_MAX_WINDOW_MOTION_M = 0.040
# READY BCE는 자기 memory가 아직 0인 row에서만 계산한다. 이미 latch된 뒤의 1 label은
# bank 유지 기록일 뿐 "최초 READY를 언제 낼지"의 supervision이 아니다. 양성 weight를
# 소스 코드에 고정하면 settle-prefix 제거처럼 dataset row 구성이 바뀌었을 때 곧바로
# 틀린 비율이 된다. 따라서 converter가 각 agent의 실제 pre-latch 음성/양성 수를 센 뒤
# 아래 함수로 정확한 weight를 계산하여 manifest와 trainer에 전달한다.
READY_NEGATIVE_SAMPLE_WEIGHT = 1.0


def validate_ready_runtime_schedule(
    *, action_horizon: int, confirmation_replans: int
) -> None:
    """READY head가 학습 때 본 24-frame 근거 길이를 runtime에서도 보존한다.

    재계획 간격 자체를 8 step으로 고정할 필요는 없다. 예를 들어 ``8 x 3``과
    ``4 x 6``은 모두 token을 latch하기 전에 24 environment step에 해당하는
    연속 양성 근거를 요구한다. 반대로 두 값의 곱이 학습용 candidate window와
    다르면 READY timing까지 동시에 바뀌므로, controller ablation으로 해석할 수
    없어서 즉시 거부한다.
    """

    action_horizon = int(action_horizon)
    confirmation_replans = int(confirmation_replans)
    if action_horizon <= 0 or confirmation_replans <= 0:
        raise ValueError(
            "READY runtime schedule values must be positive; "
            f"action_horizon={action_horizon}, "
            f"confirmation_replans={confirmation_replans}"
        )
    evidence_steps = action_horizon * confirmation_replans
    if evidence_steps != READY_CANDIDATE_WINDOW_STEPS:
        raise ValueError(
            "READY runtime schedule must preserve the training candidate window; "
            f"action_horizon={action_horizon} x "
            f"confirmation_replans={confirmation_replans} = {evidence_steps}, "
            f"expected {READY_CANDIDATE_WINDOW_STEPS} steps"
        )


def balanced_ready_positive_sample_weight(
    class_counts: dict[str, int],
) -> float:
    """pre-latch READY 양성·음성의 총 BCE 질량을 정확히 같게 만든다."""

    negative = int(class_counts.get("negative", 0))
    positive = int(class_counts.get("positive", 0))
    if negative <= 0 or positive <= 0:
        raise ValueError(
            "READY class counts must both be positive; "
            f"negative={negative}, positive={positive}"
        )
    return float(negative * READY_NEGATIVE_SAMPLE_WEIGHT / positive)


def ready_candidate_targets(demo_path: Path, demo: dict) -> tuple[np.ndarray, dict]:
    """Generate candidate labels separately for each real grasp's READY bank.

    A short re-approach starts its positive window at the new grasp boundary.
    Fast staged arrivals further restrict labels to the final contiguous 4 cm
    neighborhood; the original window still receives the early-contact audit.
    It must never borrow frames/contact from the previous grasp, or manufacture
    waiting motion merely to fill the nominal 24-frame debounce window.
    """
    steps = demo.get("steps", [])
    if not any(step.get("staged_task_memory") is not None for step in steps):
        return _single_grasp_ready_candidate_targets(demo_path, demo)
    grasp_ids = np.asarray([(step.get("staged_task_memory") or {}).get("grasp_id", -1)
                            for step in steps], dtype=np.int64)
    if np.any(np.diff(grasp_ids) < 0):
        raise RuntimeError(f"{demo_path.name}: grasp IDs regressed")
    targets = np.stack([np.asarray(s["communication_ready_tokens"], dtype=np.float32) for s in steps])
    memory = np.stack([np.asarray(s['communication_memory_bank'], dtype=np.float32) for s in steps])
    if np.any(targets[grasp_ids < 0] >= .5) or np.any(memory[grasp_ids < 0] >= .5):
        raise RuntimeError(f"{demo_path.name}: READY published before a grasp was assigned")
    ids = sorted(set(grasp_ids[grasp_ids >= 0].tolist()))
    report = {"window_steps": READY_CANDIDATE_WINDOW_STEPS, "grasp_ids": ids,
              "agents": {agent: {"grasp_events": [], "candidate_frames": 0} for agent in AGENTS}}
    for grasp_id in ids:
        indices = np.flatnonzero(grasp_ids == grasp_id)
        first, last = int(indices[0]), int(indices[-1]) + 1
        local = dict(demo, steps=steps[first:last])
        local_targets, local_report = _single_grasp_ready_candidate_targets(demo_path, local, allow_short_window=True)
        targets[first:last] = local_targets
        for agent in AGENTS:
            event = dict(local_report["agents"][agent], grasp_id=grasp_id)
            for key in ("publish_event", "candidate_start"):
                if event.get(key) is not None:
                    event[key] += first
            report["agents"][agent]["grasp_events"].append(event)
            report["agents"][agent]["candidate_frames"] += event["candidate_frames"]
    return targets, report


def _single_grasp_ready_candidate_targets(demo_path: Path, demo: dict, *, allow_short_window=False) -> tuple[np.ndarray, dict]:
    """실제 publish 직전 최대 24 frame을 READY debounce candidate=1로 만든다.

    Raw token과 memory의 인과 순서는 바꾸지 않는다. Runtime은 8 step마다 head를
    평가하고 세 번 연속 양성일 때만 bank에 publish하므로, 이 dense target은 replan
    phase와 무관하게 teacher publish 시점 부근에서 세 번째 확인이 끝나도록 한다.
    Staged motion/boundary truncation can delay runtime publish; no raw frames
    or bank events are changed to fabricate a full debounce window.
    """

    steps = demo.get("steps", [])
    raw = np.stack(
        [np.asarray(step["communication_ready_tokens"], dtype=np.float32) for step in steps]
    )
    memory = np.stack(
        [np.asarray(step["communication_memory_bank"], dtype=np.float32) for step in steps]
    )
    if raw.shape != (len(steps), len(AGENTS)) or memory.shape != raw.shape:
        raise RuntimeError(
            f"{demo_path.name}: bad READY arrays raw={raw.shape}, memory={memory.shape}"
        )
    targets = raw.copy()
    requires_flip = bool(
        demo.get("metadata", {})
        .get("face_assignment_oracle", {})
        .get("requires_flip")
    )
    report = {"window_steps": READY_CANDIDATE_WINDOW_STEPS, "agents": {}}
    for agent_index, agent in enumerate(AGENTS):
        publish_events = np.flatnonzero(
            (memory[:, agent_index] < 0.5) & (raw[:, agent_index] >= 0.5)
        )
        if not requires_flip:
            if publish_events.size or np.any(raw[:, agent_index] >= 0.5):
                raise RuntimeError(
                    f"{demo_path.name}: no-op episode unexpectedly publishes {agent} READY"
                )
            report["agents"][agent] = {"publish_event": None, "candidate_frames": 0}
            continue
        if publish_events.size != 1:
            raise RuntimeError(
                f"{demo_path.name}: expected one {agent} pre-latch publish, "
                f"got {publish_events.tolist()}"
            )
        publish_event = int(publish_events[0])
        start = publish_event - READY_CANDIDATE_WINDOW_STEPS + 1
        if start < 0 and not allow_short_window:
            raise RuntimeError(
                f"{demo_path.name}: {agent} publish event is too early for candidate window"
            )
        start = max(0, start)
        # Staged expert approaches can cover more than 4 cm in 24 frames.
        # Label only the contiguous near-arrival suffix; never slow the raw
        # motion or backdate READY into the distant approach. Runtime debounce
        # remains unchanged, so a short window may publish later than teacher.
        nominal_start = start
        positions = np.stack([
            np.asarray(steps[index]["agent_controlled_positions_w"][agent], dtype=np.float64).reshape(3)
            for index in range(start, publish_event + 1)
        ])
        if not np.isfinite(positions).all():
            raise RuntimeError(f"{demo_path.name}: non-finite {agent} READY positions")
        distances = np.linalg.norm(positions - positions[-1], axis=1)
        outside = np.flatnonzero(distances > READY_CANDIDATE_MAX_WINDOW_MOTION_M)
        if outside.size:
            if not allow_short_window:
                raise RuntimeError(
                    f"{demo_path.name}: {agent} moves {float(distances.max()):.6f} m inside READY "
                    f"candidate window, limit={READY_CANDIDATE_MAX_WINDOW_MOTION_M:.6f}"
                )
            start += int(outside[-1]) + 1
        window_motion = float(distances[start - nominal_start:].max())
        window_forces = [
            float(
                np.asarray(
                    steps[index]["pad_box_contact_forces_n"], dtype=np.float64
                ).reshape(-1)[agent_index]
            )
            for index in range(nominal_start, publish_event + 1)
        ]
        max_force = max(window_forces)
        if max_force >= 0.35:
            raise RuntimeError(
                f"{demo_path.name}: {agent} candidate window contains early contact "
                f"force={max_force:.6f} N"
            )
        targets[start : publish_event + 1, agent_index] = 1.0
        report["agents"][agent] = {
            "publish_event": publish_event,
            "candidate_start": start,
            "candidate_frames": publish_event - start + 1,
            "window_motion_m": window_motion,
            "nominal_candidate_frames": publish_event - nominal_start + 1,
            "motion_trimmed_frames": start - nominal_start,
            "max_contact_force_n": max_force,
        }
    return targets, report


def split_communication_sample(
    obs_policy,
    recorded_action,
    memory_bank,
    ready_tokens,
    agent: str,
) -> tuple[np.ndarray, np.ndarray]:
    """teacher step을 한 agent의 11D state와 6D+READY-candidate로 분리한다."""

    own_state, arm_action = split_agent_sample(obs_policy, recorded_action, agent)
    memory = _finite_vector(
        memory_bank, name="communication memory bank", expected_dim=MEMORY_DIM
    )
    tokens = _finite_vector(
        ready_tokens, name="communication READY actions", expected_dim=len(AGENTS)
    )
    if np.any((memory < 0.0) | (memory > 1.0)):
        raise ValueError(f"communication memory must be in [0,1], got {memory}")
    if np.any((tokens < 0.0) | (tokens > 1.0)):
        raise ValueError(f"communication READY actions must be in [0,1], got {tokens}")
    state = np.concatenate((own_state, memory)).astype(np.float32, copy=False)
    action = np.concatenate(
        (arm_action, tokens[READY_ACTION_INDEX[agent] : READY_ACTION_INDEX[agent] + 1])
    ).astype(np.float32, copy=False)
    if state.shape != (COMMUNICATION_STATE_DIM,) or action.shape != (
        COMMUNICATION_ACTION_DIM,
    ):
        raise RuntimeError(
            f"Internal communication sample error: state={state.shape}, action={action.shape}"
        )
    return state, action


def groot_communication_modality() -> dict:
    """새 communication dataset용 ``meta/modality.json``을 코드로 생성한다."""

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
                "end": AGENT_STATE_DIM,
                "absolute": True,
                "dtype": "float32",
            },
            "shared_ready_memory": {
                "start": AGENT_STATE_DIM,
                "end": COMMUNICATION_STATE_DIM,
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
            "publish_ready": {
                "start": AGENT_ACTION_DIM,
                "end": COMMUNICATION_ACTION_DIM,
                "absolute": True,
                "dtype": "float32",
            },
            # 모델이 예측하는 action이 아니다. 00/10/01/11을 각각 0/1/2/3으로
            # 저장한다. 공식 loader의 16-step chunk가 어떤 memory 전환이든 넘으면
            # custom transform이 경계 뒤 action loss를 mask한 후 이 scalar를 제거한다.
            "training_stage_guard": {
                "start": COMMUNICATION_ACTION_DIM,
                "end": COMMUNICATION_DATASET_ACTION_DIM,
                "absolute": True,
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


def split_ready_training_chunk(action_chunk, *, motion_action_dim=AGENT_ACTION_DIM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """저장된 8D chunk를 6D diffusion, 현재 READY, memory-valid mask로 분리한다.

    action horizon의 첫 frame이 현재 observation/task에 대응한다. 뒤 frame의 memory
    state가 달라지는 순간부터는 다른 조건의 미래 action이므로 loss에서 제외한다.
    따라서 00 sample은 미래 10/01 peer motion을, 10/01 sample은 미래 11 contact를
    label로 받지 않는다.
    """

    action = np.asarray(action_chunk, dtype=np.float32)
    if motion_action_dim not in (6, 7):
        raise ValueError('Supported motion actions are Cartesian 6D or joint target 7D')
    stored_dim, ready_end = motion_action_dim + 2, motion_action_dim + 1
    if action.ndim != 2 or action.shape[1] != stored_dim:
        raise ValueError(
            "READY training action must have shape "
            f"(T,{stored_dim}), got {action.shape}"
        )
    if not np.isfinite(action).all():
        raise ValueError("READY training action contains NaN or Inf")
    ready_target = action[0, motion_action_dim:ready_end].copy()
    stage = action[:, ready_end]
    if np.any((ready_target < 0.0) | (ready_target > 1.0)):
        raise ValueError(f"READY target must lie in [0,1], got {ready_target}")
    if np.any((stage < 0) | (stage != np.floor(stage))):
        raise ValueError(f"training condition guard must contain nonnegative integers, got {stage}")
    valid_steps = stage == stage[0]
    if not valid_steps[0]:
        raise RuntimeError("current action step must always be stage-valid")
    allowed_transitions = {
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, 2.0),
        # 거의 대칭인 spawn에서는 두 arm이 같은 step에 실제 목표점에
        # 도착하므로 00에서 11로 바로 latch되는 것이 정상이다.
        (0.0, 3.0),
        (1.0, 1.0),
        (1.0, 3.0),
        (2.0, 2.0),
        (2.0, 3.0),
        (3.0, 3.0),
    }
    invalid = set()
    for first, second in zip(stage[:-1].astype(int).tolist(), stage[1:].astype(int).tolist()):
        first_grasp, second_grasp = first // 16, second // 16
        first_phase, second_phase = (first // 4) % 4, (second // 4) % 4
        first_ready, second_ready = first % 4, second % 4
        if first_grasp == second_grasp and first_phase == second_phase:
            valid = (first_ready, second_ready) in allowed_transitions
        elif first_grasp == second_grasp:
            no_grasp_transition = (first, second) in {(0, 8), (0, 12), (8, 12)}
            valid = (first_phase < second_phase and second_ready == 3) or no_grasp_transition
        else:
            valid = (second_grasp == first_grasp + 1 and first_phase == 2
                     and first_ready == 3 and second_phase == 0)
        if not valid:
            invalid.add((first, second))
    if invalid:
        raise ValueError(
            f"training memory guard has invalid/regressed transitions {invalid}: {stage}"
        )
    return action[:, :motion_action_dim].copy(), ready_target, valid_steps
