#!/usr/bin/env python3
"""FlipBoxes raw PT+4 MP4를 동기화된 north/south LeRobot v3 dataset으로 변환한다.

한 물리 episode를 두 번 따로 탐색하지 않는다. 성공 episode 목록과 각 시각의 네
camera frame을 한 번만 읽고, 같은 frame index를 두 agent dataset에 동시에 넣는다.
최종 출력은 ``OUTPUT_ROOT/north``와 ``OUTPUT_ROOT/south``이며 둘 중 하나라도 실패하면
OUTPUT_ROOT 자체가 생기지 않는다. demonstration 수는 어떤 옵션으로도 50을 넘지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .agent_contract import (
    AGENTS,
    AGENT_ACTION_DIM,
    AGENT_STATE_DIM,
    DATASET_IMAGE_KEYS,
    EXTERNAL_CAMERA_SOURCES,
    FPS,
    MAX_DEMONSTRATIONS,
    RAW_CAMERA_NAMES,
    split_agent_sample,
)
from .communication_contract import (
    COMMUNICATION_DATASET_ACTION_DIM,
    COMMUNICATION_STATE_DIM,
    MEMORY_STAGE_CODE,
    conditioning_stage_guard,
    MEMORY_ORDER,
    READY_CANDIDATE_MAX_WINDOW_MOTION_M,
    READY_CANDIDATE_WINDOW_STEPS,
    READY_ACTION_INDEX,
    READY_NEGATIVE_SAMPLE_WEIGHT,
    balanced_ready_positive_sample_weight,
    ready_candidate_targets,
    split_communication_sample,
)
from .audit_reasoning_dataset import audit_demo
from .external_vlm_planner import canonical_agent_instructions
from .joint_action_contract import recorded_joint_target, JOINT_ACTION_REPRESENTATION
from .staged_coordination import recorded_staged_instructions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="flip_demo_*.pt와 MP4 폴더")
    parser.add_argument(
        "--output_root",
        type=Path,
        required=True,
        help="새 bundle root; 내부에 north/와 south/가 함께 생성됨",
    )
    parser.add_argument("--pattern", default="flip_demo_*.pt")
    parser.add_argument("--north_repo_id", default="isaaclab/flipboxes_north_max50")
    parser.add_argument("--south_repo_id", default="isaaclab/flipboxes_south_max50")
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=MAX_DEMONSTRATIONS,
        help="사용할 성공 episode 상한(1~50); 기본 50",
    )
    parser.add_argument(
        "--max_steps_per_episode",
        type=int,
        default=0,
        help="0이면 전 frame 유지; 양 agent에 같은 길이 적용",
    )
    parser.add_argument(
        "--skip_initial_steps",
        type=int,
        default=0,
        help=(
            "각 raw episode 앞에서 버릴 frame 수. PT와 네 MP4를 같은 source frame "
            "기준으로 함께 건너뛰며, 양 agent에 동일하게 적용한다."
        ),
    )
    parser.add_argument(
        "--skip_initial_steps_for_flip",
        type=int,
        default=0,
        help=(
            "side/down처럼 requires_flip=true인 episode에서만 추가로 버릴 초기 "
            "settle frame 수. barcode-up no-op episode는 정지 행동 자체가 정답이므로 "
            "이 값을 적용하지 않는다."
        ),
    )
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument('--joint_position_actions', action='store_true',
                        help='Use recorded executed joint drive targets with READY; requires new joint-policy data config.')
    parser.add_argument(
        "--allow_partial_ready_coverage", action="store_true",
        help="Small-data pilot: retain observed READY order without synthesizing missing roles; record missing coverage.",
    )
    parser.add_argument(
        "--image_width",
        type=int,
        default=224,
        help="LeRobot에 저장할 RGB width; VLA 입력 해상도에 맞춰 기본 224",
    )
    parser.add_argument("--image_height", type=int, default=224)
    parser.add_argument("--image_writer_threads", type=int, default=8)
    parser.add_argument('--video_codec', default='h264', help='LeRobot video codec supported by the conversion environment.')
    parser.add_argument(
        "--face_assignment_manifest",
        type=Path,
        default=None,
        help=(
            "label_face_assignments.py가 만든 sidecar JSON. 지정하면 episode별 "
            "agent L-face instruction을 LeRobot task language로 사용한다."
        ),
    )
    parser.add_argument(
        "--require_face_labels",
        action="store_true",
        help="모든 selected episode에 v2 face assignment가 없으면 변환을 중단한다.",
    )
    parser.add_argument(
        "--include_ready_memory",
        action="store_true",
        help=(
            "새 recorder의 shared READY bank를 state에, agent별 publish READY를 "
            "action에 포함한다. 저장 shape은 11D state/8D action이며 마지막 action "
            "1D는 cross-stage loss masking 전용 guard다. 실제 policy 출력은 "
            "6D arm+별도 READY이고 guard를 출력하지 않는다."
        ),
    )
    args = parser.parse_args()
    if args.joint_position_actions and not args.include_ready_memory:
        parser.error('Joint target collection requires READY communication')
    if not 1 <= args.max_episodes <= MAX_DEMONSTRATIONS:
        parser.error(f"--max_episodes must be in [1, {MAX_DEMONSTRATIONS}]")
    if args.max_steps_per_episode < 0:
        parser.error("--max_steps_per_episode must be non-negative")
    if args.skip_initial_steps < 0:
        parser.error("--skip_initial_steps must be non-negative")
    if args.skip_initial_steps_for_flip < 0:
        parser.error("--skip_initial_steps_for_flip must be non-negative")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.image_width <= 0 or args.image_height <= 0:
        parser.error("--image_width and --image_height must be positive")
    return args


def _load_sidecar_assignments(path: Path | None) -> tuple[dict[str, dict], str | None]:
    """source filename -> assignment을 읽고 schema를 검사한다."""

    if path is None:
        return {}, None
    resolved = path.expanduser().resolve()
    payload = json.loads(resolved.read_text())
    if payload.get("schema") != "flipboxes_face_label_manifest_v1":
        raise ValueError(f"Unsupported face label manifest schema: {payload.get('schema')}")
    assignments = {}
    for record in payload.get("episodes", []):
        name = record.get("source_name")
        assignment = record.get("assignment")
        if not name or not isinstance(assignment, dict):
            raise ValueError(f"Malformed face label record in {resolved}: {record}")
        if assignment.get("schema") not in {
            "flipboxes_face_assignment_v2",
            "flipboxes_face_assignment_v3",
            "flipboxes_face_assignment_v4",
            "flipboxes_face_assignment_v5",
            "flipboxes_face_assignment_v6",
        }:
            raise ValueError(
                f"{name}: expected a supported FlipBoxes face assignment, "
                f"got {assignment.get('schema')}"
            )
        if name in assignments:
            raise ValueError(f"Duplicate face label for {name} in {resolved}")
        assignments[name] = {
            "assignment": assignment,
            "source_sha256": record.get("source_sha256"),
        }
    return assignments, str(resolved)


def _episode_face_assignment(
    demo_path: Path,
    demo: dict,
    sidecar: dict[str, dict],
    *,
    required: bool,
) -> dict | None:
    """raw metadata 또는 sidecar에서 assignment를 읽고 source hash를 확인한다."""

    embedded = demo.get("metadata", {}).get("face_assignment_oracle")
    record = sidecar.get(demo_path.name)
    assignment = record["assignment"] if record is not None else embedded
    if record is not None and record.get("source_sha256"):
        actual = hashlib.sha256(demo_path.read_bytes()).hexdigest()
        if actual != record["source_sha256"]:
            raise RuntimeError(
                f"{demo_path.name}: face-label source hash mismatch; "
                f"manifest={record['source_sha256']}, actual={actual}"
            )
    if assignment is None:
        if required:
            raise RuntimeError(f"{demo_path.name}: required face assignment is missing")
        return None
    if assignment.get("schema") not in {
        "flipboxes_face_assignment_v2",
        "flipboxes_face_assignment_v3",
        "flipboxes_face_assignment_v4",
        "flipboxes_face_assignment_v5",
        "flipboxes_face_assignment_v6",
    }:
        raise ValueError(
            f"{demo_path.name}: unsupported embedded face schema {assignment.get('schema')}"
        )
    return assignment


def _agent_task_languages(
    agent: str,
    assignment: dict | None,
    *,
    require_two_stage: bool,
) -> dict[str, str]:
    """한 agent의 접근/flip language를 반환한다.

    communication dataset은 반드시 두 문장을 따로 가져야 한다. 기존 dataset 변환은
    호환성을 위해 같은 legacy 문장을 두 stage에 사용한다.
    """

    if assignment is None:
        if require_two_stage:
            raise ValueError("READY communication dataset requires a face assignment")
        return {"approach": AGENTS[agent].task_language, "flip": AGENTS[agent].task_language}
    if not bool(assignment.get("requires_flip")):
        no_op = (
            f"{agent.capitalize()} robot: the barcode face is already pointing upward. "
            "Do not approach or contact the box; hold the current pose."
        )
        return {"approach": no_op, "flip": no_op}
    if assignment.get("schema") == "flipboxes_face_assignment_v6":
        # Real commands are recorded per frame/grasp in the staged dataset.
        # Only the pre-plan prefix uses this hold instruction.
        hold = "Hold your current pose without moving."
        return {"approach": hold, "flip": hold}
    barcode_status = assignment.get("barcode_status")
    targets = assignment.get("targets", {})
    target = targets.get(agent)
    if require_two_stage and isinstance(target, dict):
        # Raw PT에 embedded된 문장은 수집 당시 provenance로 그대로 보존한다.
        # 학습 language는 현재 명시적 계약에서 다시 만들어 side=90도 한 번과
        # down=90도 두 번을 구분한다. 물리 trajectory나 demonstration 수는 바꾸지
        # 않으며 runtime oracle과 동일한 단일 함수를 사용해 문장 drift를 막는다.
        role, approach, flip = canonical_agent_instructions(
            agent,
            str(target["target_visual_key"]),
            first_ready_agent=None,
            barcode_status=str(barcode_status),
        )
        if role != target.get("coordination_role"):
            raise ValueError(
                f"{agent} regenerated role={role!r} does not match assignment "
                f"role={target.get('coordination_role')!r}"
            )
        return {"approach": approach, "flip": flip}
    instructions = target.get("instructions") if isinstance(target, dict) else None
    if isinstance(instructions, dict) and set(instructions) == {"approach", "flip"}:
        result = {stage: str(instructions[stage]).strip() for stage in instructions}
        if all(result.values()):
            return result
    if require_two_stage:
        raise ValueError(
            f"Face assignment is missing separate {agent} approach/flip instructions"
        )
    legacy = target.get("instruction") if isinstance(target, dict) else None
    if not legacy:
        raise ValueError(f"Face assignment is missing the {agent} instruction")
    return {"approach": str(legacy), "flip": str(legacy)}


def _load_successful_demos(input_dir: Path, pattern: str, limit: int) -> tuple[list, list[str]]:
    """정렬된 raw 파일에서 success만 고르고 limit 이후 파일은 명시적으로 보고한다."""

    selected: list[tuple[Path, dict]] = []
    rejected: list[str] = []
    for path in sorted(input_dir.glob(pattern)):
        demo = torch.load(path, map_location="cpu", weights_only=False)
        status = demo.get("metadata", {}).get("status")
        if status != "success" or not demo.get("steps"):
            rejected.append(f"{path.name}:{status or 'missing'}")
            continue
        if len(selected) < limit:
            selected.append((path, demo))
        else:
            rejected.append(f"{path.name}:success_beyond_limit")
    if not selected:
        raise RuntimeError(f"No successful raw demos matched {input_dir / pattern}")
    return selected, rejected


def _video_paths(demo_path: Path, demo: dict) -> dict[str, Path]:
    videos = demo.get("metadata", {}).get("videos", {})
    result: dict[str, Path] = {}
    for camera_name in RAW_CAMERA_NAMES:
        filename = videos.get(camera_name)
        if not filename:
            raise KeyError(f"{demo_path.name}: metadata.videos missing {camera_name}")
        path = demo_path.parent / filename
        if not path.is_file():
            raise FileNotFoundError(f"{demo_path.name}: missing video {path}")
        result[camera_name] = path
    return result


def _open_videos(paths: dict[str, Path]) -> dict[str, cv2.VideoCapture]:
    captures = {name: cv2.VideoCapture(str(path)) for name, path in paths.items()}
    failed = [name for name, capture in captures.items() if not capture.isOpened()]
    if failed:
        for capture in captures.values():
            capture.release()
        raise RuntimeError(f"Could not open raw videos: {failed}")
    return captures


def _read_rgb(capture: cv2.VideoCapture, source: Path) -> np.ndarray:
    ok, bgr = capture.read()
    if not ok or bgr is None:
        raise EOFError(f"Video ended before PT steps: {source}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _source_for(agent: str, feature: str) -> str:
    if feature == "own_wrist":
        return AGENTS[agent].wrist_source
    return EXTERNAL_CAMERA_SOURCES[feature]


def _features(height: int, width: int, *, include_ready_memory: bool, joint_position_actions=False) -> dict:
    state_names = [
        *(f"panda_joint_{index}" for index in range(1, 8)),
        "panda_finger_joint1",
        "panda_finger_joint2",
    ]
    action_names = ["dx", "dy", "dz", "droll", "dpitch", "dyaw"]
    state_dim = AGENT_STATE_DIM
    action_dim = AGENT_ACTION_DIM
    if include_ready_memory:
        state_names.extend(MEMORY_ORDER)
        action_names.extend(("READY_candidate", "training_stage_guard"))
        state_dim = COMMUNICATION_STATE_DIM
        action_dim = COMMUNICATION_DATASET_ACTION_DIM
    if joint_position_actions:
        action_names = [*(f'panda_joint_{i}_target_rad' for i in range(1, 8)), 'READY_candidate', 'training_stage_guard']
        action_dim = 9
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": action_names,
        },
    }
    for feature in DATASET_IMAGE_KEYS:
        features[f"observation.images.{feature}"] = {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    return features


def _first_image_shape(demo_path: Path, demo: dict) -> tuple[int, int]:
    paths = _video_paths(demo_path, demo)
    capture = cv2.VideoCapture(str(paths[AGENTS["north"].wrist_source]))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {paths[AGENTS['north'].wrist_source]}")
        image = _read_rgb(capture, paths[AGENTS["north"].wrist_source])
    finally:
        capture.release()
    return int(image.shape[0]), int(image.shape[1])


def _validate_communication_raw(selected: list[tuple[Path, dict]]) -> list[dict]:
    """영상 decode 전에 면·READY·contact 시간축 전체를 검사한다."""

    reports = []
    for demo_path, demo in selected:
        schema = demo.get("metadata", {}).get("communication_schema", {})
        if schema.get("memory_bank_order") != list(MEMORY_ORDER):
            raise RuntimeError(
                f"{demo_path.name}: missing/incompatible communication_schema; "
                "collect this episode with the READY-aware recorder"
            )
        if schema.get("runtime_contact_gate") is not False:
            raise RuntimeError(
                f"{demo_path.name}: communication data must not use a runtime contact gate"
            )
        for step_index, step in enumerate(demo.get("steps", [])):
            missing = [
                key
                for key in (
                    "communication_memory_bank",
                    "communication_ready_tokens",
                )
                if step.get(key) is None
            ]
            if missing:
                raise RuntimeError(
                    f"{demo_path.name} step {step_index}: missing communication keys {missing}"
                )
        # 단순 key/shape 검사로는 READY가 잘못된 시각에 latch되거나 contact가 11보다
        # 먼저 시작된 corruption을 잡지 못한다. 공용 auditor를 converter의 필수
        # preflight로 호출하여 잘못된 dataset 폴더가 생성되기 전에 중단한다.
        if demo.get("metadata", {}).get("face_assignment_oracle", {}).get("schema") == "flipboxes_face_assignment_v6":
            reports.append(_validate_staged_motion(demo_path.name, demo))
        else:
            reports.append(audit_demo(demo_path.name, demo))
    return reports


def _validate_staged_motion(source: str, demo: dict) -> dict:
    """Validate the per-grasp v6 contract rather than the legacy one-grasp v5 audit."""
    meta = demo["metadata"]
    # Validate READY/grasp consistency before opening video encoders, and in
    # the shared physical-recording audit rather than late in conversion.
    ready_candidate_targets(Path(source), demo)
    terminal = meta.get("staged_task_memory_at_terminal", {})
    button = meta.get("completion_button", {})
    if (meta.get("status") != "success" or meta.get("physics_mode") != "force_controlled_contact"
            or terminal.get("phase") != "done" or terminal.get("completion_approved") is not True
            or button.get("measured_press_depth_m_at_terminal", 0) < .01
            or button.get("north_max_position_error_m", float("inf")) > .003
            or button.get("north_max_rotation_rad", float("inf")) > np.deg2rad(3)
            or button.get("north_max_joint_error_rad", float("inf")) > np.deg2rad(.5)):
        raise ValueError(f"{source}: incomplete staged physical success")
    timing = meta["communication_schema"].get("arrival_timing", {})
    if timing.get("forced_token_delay_frames") != 0 or timing.get("forced_precontact_offset_m") != 0:
        raise ValueError(f"{source}: artificial READY timing")
    previous = {}
    for step in demo["steps"]:
        memory = np.asarray(step["communication_memory_bank"], dtype=float).reshape(-1)
        if memory.shape != (2,) or not np.isin(memory, [0, 1]).all():
            raise ValueError(f"{source}: invalid READY bank")
        staged = step.get("staged_task_memory")
        if not staged:
            continue
        grasp = int(staged["grasp_id"])
        if grasp in previous and np.any(memory < previous[grasp]):
            raise ValueError(f"{source}: READY unlatches within grasp {grasp}")
        previous[grasp] = memory
        instructions = step.get("staged_instruction_by_agent", {})
        if step["phase"] not in {"wait_box", "settle", "idle", "verify", "done"} and any(
                not instructions.get(agent) for agent in AGENTS):
            raise ValueError(f"{source}: missing staged instruction")
    return {"source": source, "schema": "staged_motion_v6", "grasp_count": len(previous),
            "physical_completion": True, "legacy_v5_audit_applied": False}


def _source_start_for_episode(args: argparse.Namespace, face_assignment: dict) -> int:
    """배포 warmup과 일치하도록 flip episode에만 settle prefix 제거량을 더한다."""

    source_start = int(args.skip_initial_steps)
    if bool(face_assignment.get("requires_flip")):
        source_start += int(args.skip_initial_steps_for_flip)
    return source_start


def convert(args: argparse.Namespace) -> Path:
    joint_actions = bool(getattr(args, 'joint_position_actions', False))
    if joint_actions and not args.include_ready_memory:
        raise ValueError('Joint target collection requires READY communication')
    input_dir = args.input_dir.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite bundle root: {output_root}")
    selected, rejected = _load_successful_demos(input_dir, args.pattern, args.max_episodes)
    if joint_actions:
        for path, demo in selected:
            if demo['metadata'].get('physics_mode') != 'force_controlled_contact':
                raise ValueError(f'{path.name}: joint labels require force-controlled data')
            for step in demo['steps']:
                for agent in AGENTS:
                    recorded_joint_target(step, agent)
    communication_audit = (
        _validate_communication_raw(selected) if args.include_ready_memory else None
    )
    sidecar_assignments, sidecar_source = _load_sidecar_assignments(
        args.face_assignment_manifest
    )
    source_height, source_width = _first_image_shape(*selected[0])
    height, width = int(args.image_height), int(args.image_width)
    state_dim = COMMUNICATION_STATE_DIM if args.include_ready_memory else AGENT_STATE_DIM
    action_dim = (
        COMMUNICATION_DATASET_ACTION_DIM
        if args.include_ready_memory
        else AGENT_ACTION_DIM
    )
    if joint_actions:
        action_dim = 9

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=output_root.name + ".tmp.", dir=output_root.parent)
    )
    datasets: dict[str, LeRobotDataset] = {}
    repo_ids = {"north": args.north_repo_id, "south": args.south_repo_id}
    try:
        for agent in AGENTS:
            datasets[agent] = LeRobotDataset.create(
                repo_id=repo_ids[agent],
                root=temporary / agent,
                fps=args.fps,
                robot_type=f"flipboxes_franka_{agent}_" + ('joint_position_target' if joint_actions else 'relative_ik'),
                use_videos=True,
                vcodec=getattr(args, 'video_codec', 'h264'),
                image_writer_threads=args.image_writer_threads,
                image_writer_processes=0,
                features=_features(
                    height, width, include_ready_memory=args.include_ready_memory,
                    joint_position_actions=joint_actions,
                ),
            )

        episode_lengths: list[int] = []
        source_records: list[dict] = []
        action_min = {agent: np.full(action_dim, np.inf) for agent in AGENTS}
        action_max = {agent: np.full(action_dim, -np.inf) for agent in AGENTS}
        communication_memory_counts: dict[str, int] = {}
        communication_action_counts: dict[str, int] = {}
        ready_class_counts = {
            agent: {"negative": 0, "positive": 0, "positive_while_own_memory_zero": 0}
            for agent in AGENTS
        }
        ready_valid_class_counts = {
            agent: {"negative": 0, "positive": 0} for agent in AGENTS
        }
        for episode_index, (demo_path, demo) in enumerate(selected):
            face_assignment = _episode_face_assignment(
                demo_path,
                demo,
                sidecar_assignments,
                required=args.require_face_labels,
            )
            episode_tasks = {
                agent: _agent_task_languages(
                    agent,
                    face_assignment,
                    require_two_stage=args.include_ready_memory,
                )
                for agent in AGENTS
            }
            source_steps = demo["steps"]
            ready_training_targets, ready_candidate_report = (
                ready_candidate_targets(demo_path, demo)
                if args.include_ready_memory
                else (None, None)
            )
            # VLA는 global timestep/teacher phase를 관측하지 않는다. 따라서 물리 안정화
            # 중의 정지 frame과 첫 접근 frame이 사실상 같은 image/state/language를
            # 가지면, 같은 입력에 서로 다른 action label(정지/이동)이 생긴다. 실제
            # 배포에서는 61 step을 외부에서 안정화한 뒤 첫 policy call을 하므로
            # requires_flip episode만 그 settle prefix를 학습 표본에서 제거한다.
            # 반대로 barcode-up은 hold가 task 정답이므로 모든 frame을 보존한다.
            source_start = _source_start_for_episode(args, face_assignment)
            if source_start >= len(source_steps):
                raise RuntimeError(
                    f"{demo_path.name}: --skip_initial_steps={source_start} leaves no "
                    f"frames in an episode of length {len(source_steps)}"
                )
            source_stop = len(source_steps)
            if args.max_steps_per_episode:
                source_stop = min(
                    source_stop, source_start + int(args.max_steps_per_episode)
                )
            retained_steps = source_steps[source_start:source_stop]
            paths = _video_paths(demo_path, demo)
            captures = _open_videos(paths)
            try:
                # PT만 slice하고 video를 frame seek하면 MP4 keyframe 위치에 따라 서로
                # 다른 시각을 읽을 수 있다. source frame 0부터 네 영상을 함께 decode한
                # 뒤 source_start 이전 frame만 버려 PT/action/camera 정렬을 보존한다.
                for source_step_index, step in enumerate(source_steps[:source_stop]):
                    # 네 source video는 한 번만 decode한다. 아래 두 add_frame은 같은
                    # 시각의 frame object를 사용하므로 agent 사이 time skew가 없다.
                    decoded_images = {
                        name: _read_rgb(captures[name], paths[name])
                        for name in RAW_CAMERA_NAMES
                    }
                    if source_step_index < source_start:
                        continue
                    step_index = source_step_index - source_start
                    for image in decoded_images.values():
                        if image.shape != (source_height, source_width, 3):
                            raise RuntimeError(
                                f"{demo_path.name} source frame {source_step_index} "
                                f"(dataset frame {step_index}): source image shape "
                                f"{image.shape}, expected {(source_height, source_width, 3)}"
                            )
                    # 세 view 모두 VLA가 실제 사용하는 224x224로 저장한다. 원본 MP4는
                    # 건드리지 않으므로 필요할 때 고해상도 영상을 다시 변환할 수 있다.
                    raw_images = {
                        name: np.ascontiguousarray(
                            cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                        )
                        for name, image in decoded_images.items()
                    }
                    if args.include_ready_memory:
                        memory = np.asarray(
                            step["communication_memory_bank"], dtype=np.float32
                        ).reshape(-1)
                        ready = np.asarray(
                            ready_training_targets[source_step_index], dtype=np.float32
                        ).reshape(-1)
                        memory_key = "".join(str(int(value >= 0.5)) for value in memory)
                        ready_key = "".join(str(int(value >= 0.5)) for value in ready)
                        communication_memory_counts[memory_key] = (
                            communication_memory_counts.get(memory_key, 0) + 1
                        )
                        communication_action_counts[ready_key] = (
                            communication_action_counts.get(ready_key, 0) + 1
                        )
                    for agent, dataset in datasets.items():
                        if args.include_ready_memory:
                            agent_index = READY_ACTION_INDEX[agent]
                            is_positive = bool(ready[agent_index] >= 0.5)
                            ready_class_counts[agent][
                                "positive" if is_positive else "negative"
                            ] += 1
                            if is_positive and memory[agent_index] < 0.5:
                                ready_class_counts[agent][
                                    "positive_while_own_memory_zero"
                                ] += 1
                            if memory[agent_index] < 0.5:
                                ready_valid_class_counts[agent][
                                    "positive" if is_positive else "negative"
                                ] += 1
                            state, action = split_communication_sample(
                                step.get("obs_policy"),
                                step.get("action"),
                                step.get("communication_memory_bank"),
                                ready,
                                agent,
                            )
                            # 00/10/01/11을 0/1/2/3으로 구분한다. 이 값은 model
                            # action이 아니라 16-step loss가 어떤 memory 전환도 넘지
                            # 않게 하는 training-only guard이며 transform에서 제거된다.
                            training_stage = np.asarray(
                                [conditioning_stage_guard(memory_key, step.get("staged_task_memory"))], dtype=np.float32
                            )
                            action = np.concatenate((action, training_stage))
                            if joint_actions:
                                action = np.concatenate((recorded_joint_target(step, agent), action[-2:]))
                        else:
                            state, action = split_agent_sample(
                                step.get("obs_policy"), step.get("action"), agent
                            )
                        action_min[agent] = np.minimum(action_min[agent], action)
                        action_max[agent] = np.maximum(action_max[agent], action)
                        language_stage = (
                            "flip"
                            if args.include_ready_memory
                            and np.all(
                                np.asarray(
                                    step["communication_memory_bank"], dtype=np.float32
                                ).reshape(-1)
                                >= 0.5
                            )
                            else "approach"
                        )
                        task_text = episode_tasks[agent][language_stage]
                        if face_assignment and face_assignment.get("schema") == "flipboxes_face_assignment_v6":
                            task_memory = step.get("staged_task_memory")
                            if task_memory is not None:
                                commands = recorded_staged_instructions(demo["metadata"], step)
                                if not isinstance(commands, dict) or set(commands) != {"north", "south"}:
                                    raise ValueError(f"{demo_path.name} frame {source_step_index}: missing staged commands")
                                task_text = commands[agent]
                                if not isinstance(task_text, str) or not task_text.strip():
                                    raise ValueError("Empty staged task instruction")
                            elif step.get("phase") not in {"wait_box", "settle", "idle", "verify", "done"}:
                                raise ValueError(f"{demo_path.name}: staged motion frame lacks its task memory")
                        frame = {
                            "observation.state": state,
                            "action": action,
                            "task": task_text,
                        }
                        for feature in DATASET_IMAGE_KEYS:
                            frame[f"observation.images.{feature}"] = raw_images[
                                _source_for(agent, feature)
                            ]
                        dataset.add_frame(frame)
            finally:
                for capture in captures.values():
                    capture.release()

            # 같은 raw episode의 frame을 모두 넣은 뒤 두 dataset을 같은 boundary에서
            # 닫는다. episode_index가 어긋날 수 있는 별도 loop를 사용하지 않는다.
            for dataset in datasets.values():
                dataset.save_episode()
            episode_lengths.append(len(retained_steps))
            source_records.append(
                {
                    "episode_index": episode_index,
                    "source": str(demo_path),
                    "source_sha256": hashlib.sha256(demo_path.read_bytes()).hexdigest(),
                    "seed": demo.get("metadata", {}).get("seed"),
                    "source_frames": len(source_steps),
                    "source_frame_start": source_start,
                    "source_frame_stop_exclusive": source_stop,
                    "frames": len(retained_steps),
                    "face_assignment": face_assignment,
                    "agent_tasks": episode_tasks,
                    "staged_instruction_source": "recorded; direct oracle motion wording compiled from expert_planning.alignment_required and recorded grasp phase",
                    "ready_candidate_supervision": ready_candidate_report,
                }
            )
            print(
                f"[dual-convert] episode={episode_index + 1}/{len(selected)} "
                f"source_frames=[{source_start},{source_stop}) "
                f"frames={len(retained_steps)} source={demo_path.name}",
                flush=True,
            )

        for dataset in datasets.values():
            dataset.finalize()

        if args.include_ready_memory:
            required_memory_states = {"00", "11"}
            missing_states = required_memory_states - set(communication_memory_counts)
            missing_first_arrival_roles = {
                key
                for key in ("10", "01")
                if communication_memory_counts.get(key, 0) <= 0
            }
            if missing_states or (missing_first_arrival_roles and not getattr(args, "allow_partial_ready_coverage", False)):
                raise RuntimeError(
                    "READY communication coverage is insufficient: "
                    f"memory_counts={communication_memory_counts}. Required 00, 10, 01, "
                    "and 11 across the physical dataset. Both north-first (10) and "
                    "south-first (01) trajectories are necessary so each policy learns "
                    "both the first-arriver and peer-wait roles."
                )

        manifest = {
            "schema": "flipboxes_dual_agent_lerobot_v3_v1",
            "video_codec": getattr(args, 'video_codec', 'h264'),
            "source_dir": str(input_dir),
            "agents": list(AGENTS),
            "repo_ids": repo_ids,
            "num_physical_episodes": len(selected),
            "max_demonstrations": MAX_DEMONSTRATIONS,
            "num_frames_per_agent": int(sum(episode_lengths)),
            "episode_lengths": episode_lengths,
            "skip_initial_steps_per_episode": int(args.skip_initial_steps),
            "additional_skip_initial_steps_for_flip_episode": int(
                args.skip_initial_steps_for_flip
            ),
            "max_steps_per_episode_after_skip": int(args.max_steps_per_episode),
            "state_dim_per_agent": state_dim,
            "action_dim_per_agent": action_dim,
            "action_representation": (
                JOINT_ACTION_REPRESENTATION if joint_actions else
                "relative_cartesian_ik_6d_plus_debounced_ready_candidate_1d_plus_training_stage_guard_1d"
                if args.include_ready_memory
                else "raw_relative_cartesian_ik_command_scale_0.5"
            ),
            "communication_enabled": bool(args.include_ready_memory),
            "communication_contract": (
                {
                    "state": "own_joint_9d_plus_shared_READY_bank_2d",
                    "memory_order": list(MEMORY_ORDER),
                    "action": (
                        "absolute_joint_position_target_rad_7d_plus_own_READY_candidate_1d" if joint_actions else
                        "relative_cartesian_ik_6d_plus_own_READY_candidate_1d; "
                        "runtime publishes only after three consecutive replans"
                    ),
                    "stored_action": (
                        "joint_target_7d_plus_READY_1d_plus_training_only_stage_guard_1d" if joint_actions else
                        "policy_label_7d_plus_training_only_stage_guard_1d"
                    ),
                    "training_stage_guard_is_model_output": False,
                    "cross_stage_action_loss_masking": True,
                    "memory_guard_codes": MEMORY_STAGE_CODE,
                    "staged_condition_guard": "4 * (4 * grasp_id + instruction_phase) + READY_code",
                    "cross_memory_transition_action_loss_masking": True,
                    "runtime_contact_gate": False,
                    "memory_state_frame_counts": communication_memory_counts,
                    "partial_ready_coverage_allowed": bool(getattr(args, "allow_partial_ready_coverage", False)),
                    "missing_first_arrival_roles": sorted(missing_first_arrival_roles),
                    "ready_action_frame_counts": communication_action_counts,
                    "ready_candidate_window_steps": READY_CANDIDATE_WINDOW_STEPS,
                    "ready_candidate_max_window_motion_m": (
                        READY_CANDIDATE_MAX_WINDOW_MOTION_M
                    ),
                    "ready_class_counts_by_agent": ready_class_counts,
                    "ready_bce_valid_class_counts_by_agent": ready_valid_class_counts,
                    "ready_bce_masks_rows_after_own_latch": True,
                    "ready_head_masks_shared_memory_bits": True,
                    # settle-prefix trimming 등으로 pre-latch 음성 수가 바뀌어도
                    # 고정 상수를 재사용하지 않는다. north/south는 latch 순서가 달라
                    # 유효 음성 row 수도 서로 다를 수 있으므로 agent별로 계산한다.
                    "ready_bce_sample_weights_by_agent": {
                        agent: {
                            "negative": READY_NEGATIVE_SAMPLE_WEIGHT,
                            "positive": balanced_ready_positive_sample_weight(
                                ready_valid_class_counts[agent]
                            ),
                        }
                        for agent in AGENTS
                    },
                }
                if args.include_ready_memory
                else None
            ),
            "reasoning_dataset_audit": communication_audit,
            "image_keys_per_agent": list(DATASET_IMAGE_KEYS),
            "source_image_shape_hwc": [source_height, source_width, 3],
            "dataset_image_shape_hwc": [height, width, 3],
            "camera_sources": {
                agent: {feature: _source_for(agent, feature) for feature in DATASET_IMAGE_KEYS}
                for agent in AGENTS
            },
            "action_ranges": {
                agent: {"min": action_min[agent].tolist(), "max": action_max[agent].tolist()}
                for agent in AGENTS
            },
            "source_episodes": source_records,
            "face_assignment_manifest": sidecar_source,
            "face_labels_required": bool(args.require_face_labels),
            "rejected_or_unused": rejected,
        }
        (temporary / "dual_agent_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        temporary.rename(output_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(json.dumps(manifest, indent=2))
    return output_root


def main() -> None:
    convert(parse_args())


if __name__ == "__main__":
    main()
