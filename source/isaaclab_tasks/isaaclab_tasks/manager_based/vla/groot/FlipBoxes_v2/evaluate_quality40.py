#!/usr/bin/env python3
"""완료된 FlipBoxes quality40 checkpoint를 held-out seed 20개로 자동 평가한다.

이 파일은 학습이나 dataset을 수정하지 않는다. backend별 north/south inference
server를 띄우고, teacher와 같은 ``flip_boxes_ik.py`` 환경을 seed별 새 process로
실행한다. 공식 성공 문구(``[flip-policy] SUCCESS``)만 성공으로 집계하며 process
오류와 timeout은 task failure와 분리한다.

모든 trial의 ``eval.log``는 보존한다. 기본적으로 카메라 MP4는 디스크 사용량을
제한하기 위해 첫 성공 trial의 네 시점만 남긴다. 실패 동작을 분석할 때는
``--keep_failure_videos``로 모든 실패 영상을 보존할 수 있다. 이 옵션이 없고 성공도
전혀 없으면 원인 분석을 위해 첫 비인프라 flip 실패 한 개만 대신 남긴다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .agent_contract import MODEL_ACTION_HORIZON
from .communication_contract import validate_ready_runtime_schedule


# 이 파일을 서버와 로컬에 그대로 복사해도 각 IsaacLab checkout을 찾도록
# source tree에서 repository root를 역산한다. 별도 model-server Python은 사용자
# 홈의 표준 위치를 기본값으로 쓰되 환경 변수로 명시적으로 교체할 수 있다.
TASK_ROOT = Path(__file__).resolve().parent
GROOT_ROOT = TASK_ROOT.parent
ISAAC_ROOT = TASK_ROOT.parents[6]
PI_ROOT = GROOT_ROOT.parent / "pi/pi05"
ISAAC_PYTHON = Path(os.environ.get("FLIPBOXES_ISAAC_PYTHON", sys.executable)).expanduser()
GROOT_PYTHON = Path(
    os.environ.get(
        "FLIPBOXES_GROOT_PYTHON",
        str(Path(_mavla_path('groot_python', ''))),
    )
).expanduser()
PI_PYTHON = Path(
    os.environ.get(
        "FLIPBOXES_PI_PYTHON",
        str(Path(_mavla_path('pi_python', ''))),
    )
).expanduser()
DEFAULT_FINAL_STEP = 39_480
CAMERA_NAMES = (
    "north_wrist_camera",
    "south_wrist_camera",
    "north_rear_camera",
    "south_rear_camera",
)
COORDINATOR_CAMERA_NAMES = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
SUCCESS_MARKER = "[flip-policy] SUCCESS"
COMMUNICATION_VIOLATION_MARKER = "[flip-policy] COMMUNICATION_VIOLATION"
BARCODE_PATTERN = re.compile(r"barcode_score=([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
MEMORY_PATTERN = re.compile(r"\[flip-policy-memory\].*?memory=\[([01]),\s*([01])\]")
FACE_PLAN_PATTERN = re.compile(r"\[flip-policy-face-plan\].*?targets=([^\r\n]+)")
EXTERNAL_FACE_AUDIT_PATTERN = re.compile(
    r"^\[flip-policy-face-audit\]\s+(.+)$", re.MULTILINE
)
POLICY_LANGUAGE_PATTERN = re.compile(
    r"^\[flip-policy-language\]\s+(.+)$", re.MULTILINE
)
EXTERNAL_FLIP_MARKER = (
    "[flip-policy-face-plan] source=external_vlm event=plan_flip memory=(1,1)"
)
NO_OP_VLA_ACTION_PATTERN = re.compile(
    r"\[flip-policy-no-op-vla\].*?action_norm=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
# Barcode-up 학습 row의 North/South 6D target은 305/305행 모두 정확히 0이다.
# Diffusion inference의 작은 수치 오차는 허용하되, flip trajectory의 agent별 평균
# norm(약 0.07)과 비슷한 명령을 "상자가 우연히 안 움직인 no-op"로 세지 않는다.
# 아래 값은 두 agent를 합친 12D command의 frame별 L2 norm 상한이다.
NO_OP_ACTION_NORM_LIMIT = 0.05
BARCODE_MODES = ("side", "down", "up")
GROOT_DATA_CONFIG_PROFILES = ("standard", "rear_crop_065")


@dataclass(frozen=True)
class BackendSpec:
    name: str
    north_checkpoint: Path
    south_checkpoint: Path
    north_port: int
    south_port: int
    default_output: Path


def backend_spec(
    name: str,
    *,
    checkpoint_step: int,
    groot_checkpoint_root: Path | None = None,
) -> BackendSpec:
    """backend별 checkpoint와 충돌하지 않는 기본 port/path를 반환한다.

    ``groot_checkpoint_root``를 지정하면 기존 quality40 checkpoint를 건드리지 않고
    trim/ablation 결과를 같은 evaluator로 검사할 수 있다. PI0.5는 checkpoint layout이
    다르므로 이 override를 받지 않는다.
    """

    if name == "groot":
        checkpoint_root = (
            groot_checkpoint_root.expanduser().resolve()
            if groot_checkpoint_root is not None
            else GROOT_ROOT / "FlipBoxes_v2/artifacts/train_quality40_15epoch"
        )
        return BackendSpec(
            name=name,
            north_checkpoint=checkpoint_root / "north" / f"checkpoint-{checkpoint_step}",
            south_checkpoint=checkpoint_root / "south" / f"checkpoint-{checkpoint_step}",
            north_port=5555,
            south_port=5556,
            default_output=(
                GROOT_ROOT
                / "FlipBoxes_v2/artifacts/eval_quality40_15epoch/gr00t/heldout20"
            ),
        )
    checkpoint_root = PI_ROOT / "FlipBoxes_v2/artifacts"
    return BackendSpec(
        name=name,
        north_checkpoint=(
            checkpoint_root
            / "north/checkpoints/pi05_flipboxes_north_lora"
            / "flipboxes_north_quality40_15epoch"
            / str(checkpoint_step)
        ),
        south_checkpoint=(
            checkpoint_root
            / "south/checkpoints/pi05_flipboxes_south_lora"
            / "flipboxes_south_quality40_15epoch"
            / str(checkpoint_step)
        ),
        north_port=8000,
        south_port=8001,
        default_output=(
            PI_ROOT
            / "FlipBoxes_v2/artifacts/eval_quality40_15epoch/pi05/heldout20"
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("groot", "pi05"), required=True)
    parser.add_argument("--gpu", required=True, help="평가에 사용할 물리 GPU 한 장")
    parser.add_argument(
        "--north_port",
        type=int,
        default=None,
        help="병렬 평가 시 North policy server port를 기본값 대신 사용",
    )
    parser.add_argument(
        "--south_port",
        type=int,
        default=None,
        help="병렬 평가 시 South policy server port를 기본값 대신 사용",
    )
    parser.add_argument("--seed_start", type=int, default=20_000)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="연속 범위 대신 평가할 seed 목록(예: --seeds 20010 20017)",
    )
    parser.add_argument("--episodes", type=int, default=20)
    # down-hidden 교사 시연 자체가 최대 5,362 step이고 learned rollout은 첫
    # quarter-turn에 약 4,900 step이 걸릴 수 있다. 두 번째 quarter-turn까지
    # 평가하는 안전한 기본값을 사용한다.
    parser.add_argument("--max_steps", type=int, default=10_000)
    parser.add_argument("--policy_seed", type=int, default=42)
    parser.add_argument(
        "--action_horizon",
        type=int,
        default=8,
        help=(
            "Environment steps between fresh GR00T replans. READY communication "
            "requires action_horizon * ready_confirmation_replans = 24."
        ),
    )
    parser.add_argument(
        "--action_execution_mode",
        choices=("open_loop", "temporal_ensemble"),
        default="temporal_ensemble",
        help="How GR00T action chunks are executed by the shared Isaac runner.",
    )
    parser.add_argument(
        "--ready_threshold",
        type=float,
        default=0.5,
        help=(
            "Learned READY-head probability threshold. This is calibration only and "
            "does not add a geometric/contact action gate."
        ),
    )
    parser.add_argument(
        "--ready_confirmation_replans",
        type=int,
        default=3,
        help="Consecutive above-threshold replans required to latch READY.",
    )
    parser.add_argument("--trial_timeout_seconds", type=int, default=7_200)
    parser.add_argument("--output_root", type=Path, default=None)
    parser.add_argument(
        "--checkpoint_step",
        type=int,
        default=DEFAULT_FINAL_STEP,
        help="평가할 north/south checkpoint step; 기본 quality40은 39480",
    )
    parser.add_argument(
        "--groot_checkpoint_root",
        type=Path,
        default=None,
        help=(
            "GR00T 전용 checkpoint bundle root. 내부의 "
            "north/checkpoint-STEP과 south/checkpoint-STEP을 사용한다."
        ),
    )
    parser.add_argument(
        "--ready_communication",
        action="store_true",
        help="Evaluate GR00T checkpoints trained with the separate READY binary head.",
    )
    parser.add_argument(
        "--groot_data_config_profile",
        choices=GROOT_DATA_CONFIG_PROFILES,
        default="standard",
        help=(
            "GR00T 학습 때 사용한 영상 transform. 기존 checkpoint는 standard, "
            "rear 두 장만 0.65 crop으로 재학습한 checkpoint는 rear_crop_065를 사용한다."
        ),
    )
    parser.add_argument(
        "--face_assignment_mode",
        choices=("fixed", "oracle", "external_vlm"),
        default="fixed",
        help="Face/instruction coordinator used by the Isaac runner.",
    )
    parser.add_argument(
        "--face_vlm_endpoint",
        default=None,
        help="Required only for --face_assignment_mode external_vlm.",
    )
    parser.add_argument(
        "--spawn_barcode_mode",
        choices=("side", "down", "up", "mixed"),
        default="side",
        help="Held-out stable support-face distribution.",
    )
    parser.add_argument(
        "--keep_failure_videos",
        action="store_true",
        help="선택한 실패 trial의 네 카메라 MP4와 2x2 montage도 보존한다.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="checkpoint가 아직 없어도 예정된 경로와 명령 계약만 검사한다.",
    )
    args = parser.parse_args()
    if (
        args.episodes <= 0
        or args.max_steps <= 0
        or args.trial_timeout_seconds <= 0
        or args.checkpoint_step <= 0
    ):
        parser.error(
            "--episodes, --max_steps, --trial_timeout_seconds and --checkpoint_step "
            "must be positive"
        )
    if args.seeds is not None and not args.seeds:
        parser.error("--seeds requires at least one seed")
    if not 0.0 < args.ready_threshold < 1.0:
        parser.error("--ready_threshold must be strictly between 0 and 1")
    if args.ready_confirmation_replans <= 0:
        parser.error("--ready_confirmation_replans must be positive")
    if not 1 <= args.action_horizon <= MODEL_ACTION_HORIZON:
        parser.error(
            f"--action_horizon must be in [1, {MODEL_ACTION_HORIZON}]"
        )
    if not args.gpu.isdigit():
        parser.error("--gpu must be one physical GPU index")
    requested_ports = [
        port for port in (args.north_port, args.south_port) if port is not None
    ]
    if any(not 1 <= port <= 65_535 for port in requested_ports):
        parser.error("--north_port and --south_port must be in [1, 65535]")
    if (
        args.north_port is not None
        and args.south_port is not None
        and args.north_port == args.south_port
    ):
        parser.error("--north_port and --south_port must differ")
    if args.backend != "groot" and args.groot_checkpoint_root is not None:
        parser.error("--groot_checkpoint_root is only valid with --backend groot")
    if args.ready_communication and args.backend != "groot":
        parser.error("--ready_communication currently supports only GR00T")
    if args.ready_communication and args.face_assignment_mode == "fixed":
        parser.error("READY evaluation requires oracle or external_vlm face assignment")
    if args.ready_communication:
        try:
            validate_ready_runtime_schedule(
                action_horizon=args.action_horizon,
                confirmation_replans=args.ready_confirmation_replans,
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.face_assignment_mode != "fixed" and not args.ready_communication:
        parser.error("non-fixed face assignment requires --ready_communication")
    if args.face_assignment_mode == "external_vlm" and not args.face_vlm_endpoint:
        parser.error("external_vlm evaluation requires --face_vlm_endpoint")
    return args


def _spawn_mode_schedule(requested: str, count: int) -> list[str]:
    """mixed 평가에서도 side/down/up 표본 수를 RNG가 아니라 순환으로 보장한다."""

    if count <= 0:
        raise ValueError("evaluation schedule count must be positive")
    if requested == "mixed":
        return [BARCODE_MODES[index % len(BARCODE_MODES)] for index in range(count)]
    if requested not in BARCODE_MODES:
        raise ValueError(f"unknown spawn mode {requested!r}")
    return [requested] * count


def checkpoint_complete(spec: BackendSpec, checkpoint: Path) -> bool:
    """server가 실제로 요구하는 최종 checkpoint 파일까지 존재하는지 확인한다."""

    if spec.name == "groot":
        return (
            (checkpoint / "config.json").is_file()
            and (checkpoint / "experiment_cfg/metadata.json").is_file()
            and any(checkpoint.glob("model*.safetensors"))
        )
    return (checkpoint / "params").is_dir() and (checkpoint / "assets").is_dir()


def ensure_port_free(port: int) -> None:
    """기존 server를 잘못 평가하지 않도록 시작 전에 localhost bind를 검사한다."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Evaluation port {port} is already in use") from exc


def server_command(
    spec: BackendSpec,
    checkpoint: Path,
    agent: str,
    port: int,
    gpu: str,
    *,
    ready_communication: bool = False,
    groot_data_config_profile: str = "standard",
):
    """학습 때 사용한 동일 task config로 한 agent server 명령을 만든다."""

    if spec.name == "groot":
        # The joint profile is used by run_belt_joint_evaluation, which also
        # supplies the staged physical runner and seven-joint action decoder.
        if groot_data_config_profile not in (*GROOT_DATA_CONFIG_PROFILES, "joint_position", "joint_delta"):
            raise ValueError(
                f"Unknown GR00T data config profile: {groot_data_config_profile}"
            )
        if groot_data_config_profile != "standard" and not ready_communication:
            raise ValueError(
                "Nonstandard GR00T profiles require READY communication checkpoints"
            )
        if ready_communication:
            if groot_data_config_profile == "joint_delta":
                data_config_class = f"FlipBoxes{agent.title()}JointDeltaCommunicationDataConfig"
            elif groot_data_config_profile == "joint_position":
                data_config_class = f"FlipBoxes{agent.title()}JointCommunicationDataConfig"
            elif groot_data_config_profile == "rear_crop_065":
                data_config_class = (
                    "FlipBoxesNorthFocusedRearCommunicationDataConfig"
                    if agent == "north"
                    else "FlipBoxesSouthFocusedRearCommunicationDataConfig"
                )
            else:
                data_config_class = (
                    "FlipBoxesNorthCommunicationDataConfig"
                    if agent == "north"
                    else "FlipBoxesSouthCommunicationDataConfig"
                )
            data_config = (
                "FlipBoxes_v2.communication_data_config:" + data_config_class
            )
        else:
            data_config = "FlipBoxes_v2.flipboxes_data_config:FlipBoxesAgentDataConfig"
        command = [
            str(GROOT_PYTHON),
            str(GROOT_ROOT / "serve_groot_official.py"),
            "--checkpoint",
            str(checkpoint),
            "--data_config",
            data_config,
            "--gpu",
            gpu,
            "--port",
            str(port),
            "--seed",
            "42",
        ]
        if ready_communication:
            command.append("--ready_head")
        return command, GROOT_ROOT
    return (
        [
            str(PI_PYTHON),
            str(PI_ROOT / "serve_pi05.py"),
            "--checkpoint",
            str(checkpoint),
            "--task_config",
            f"FlipBoxes_v2.{agent}_quality40_config",
            "--port",
            str(port),
        ],
        PI_ROOT,
    )


def wait_for_server(process: subprocess.Popen, port: int, log_path: Path) -> None:
    """model load가 끝나 port를 실제 bind할 때까지 최대 10분 기다린다."""

    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            tail = log_path.read_text(errors="replace")[-4000:]
            raise RuntimeError(
                f"Inference server on port {port} exited with {return_code}:\n{tail}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"Inference server did not open port {port} within 600 seconds")


def start_servers(
    spec: BackendSpec,
    output_root: Path,
    gpu: str,
    *,
    ready_communication: bool = False,
    groot_data_config_profile: str = "standard",
):
    """두 server를 같은 물리 GPU에 띄우고 process group과 log handle을 반환한다."""

    processes = []
    handles = []
    # 두 PI JAX server가 75%씩 선점하면 같은 GPU에서 두 번째가 OOM 난다. inference는
    common_env = os.environ.copy()
    common_env["CUDA_VISIBLE_DEVICES"] = gpu
    common_env["TOKENIZERS_PARALLELISM"] = "false"
    if spec.name == "pi05":
        common_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    try:
        for agent, checkpoint, port in (
            ("north", spec.north_checkpoint, spec.north_port),
            ("south", spec.south_checkpoint, spec.south_port),
        ):
            ensure_port_free(port)
            command, cwd = server_command(
                spec,
                checkpoint,
                agent,
                port,
                gpu,
                ready_communication=ready_communication,
                groot_data_config_profile=groot_data_config_profile,
            )
            log_path = output_root / f"server_{agent}.log"
            handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=common_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            handles.append(handle)
            wait_for_server(process, port, log_path)
    except Exception:
        # 두 번째 server가 실패해도 이미 뜬 첫 server를 남기지 않는다.
        for process in reversed(processes):
            stop_process(process)
        for handle in handles:
            handle.close()
        raise
    return processes, handles


def stop_process(process: subprocess.Popen) -> None:
    """server/evaluator 자식 process group을 TERM 후 필요할 때만 KILL한다."""

    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def runner_command(
    spec: BackendSpec,
    *,
    seed: int,
    policy_seed: int,
    action_horizon: int = 8,
    action_execution_mode: str = "temporal_ensemble",
    ready_threshold: float = 0.5,
    ready_confirmation_replans: int = 3,
    max_steps: int,
    video_dir: Path,
    ready_communication: bool = False,
    face_assignment_mode: str = "fixed",
    face_vlm_endpoint: str | None = None,
    spawn_barcode_mode: str = "side",
) -> list[str]:
    """수집 때와 같은 CPU PhysX·224px camera 계약으로 한 episode 명령을 만든다."""

    command = [
        str(ISAAC_PYTHON),
        str(ISAAC_ROOT / "scripts/environments/state_machine/flip_boxes_ik.py"),
        "--contact_tool",
        "pad",
        "--headless",
        "--enable_cameras",
        "--device",
        "cpu",
        "--dual_vla_backend",
        spec.name,
        "--north_vla_port",
        str(spec.north_port),
        "--south_vla_port",
        str(spec.south_port),
        "--camera_width",
        "224",
        "--camera_height",
        "224",
        "--vla_action_horizon",
        str(action_horizon),
        "--groot_action_execution_mode",
        action_execution_mode,
        "--vla_policy_seed",
        str(policy_seed),
        "--ready_threshold",
        str(ready_threshold),
        "--ready_confirmation_replans",
        str(ready_confirmation_replans),
        "--vla_warmup_steps",
        "61",
        "--max_steps",
        str(max_steps),
        "--seed",
        str(seed),
        "--log_action_stats",
        "--policy_video_dir",
        str(video_dir),
        "--policy_video_every",
        "1",
        "--policy_video_fps",
        "50",
        "--spawn_barcode_mode",
        spawn_barcode_mode,
    ]
    if ready_communication:
        command.extend(("--ready_communication", "--face_assignment_mode", face_assignment_mode))
    if face_assignment_mode == "external_vlm":
        command.extend(
            (
                "--face_vlm_endpoint",
                str(face_vlm_endpoint),
                "--audit_external_face_plan",
            )
        )
    return command


def run_trial(
    spec: BackendSpec,
    *,
    trial: int,
    seed: int,
    output_root: Path,
    gpu: str,
    policy_seed: int,
    action_horizon: int = 8,
    action_execution_mode: str = "temporal_ensemble",
    ready_threshold: float = 0.5,
    ready_confirmation_replans: int = 3,
    max_steps: int,
    timeout_seconds: int,
    ready_communication: bool = False,
    face_assignment_mode: str = "fixed",
    face_vlm_endpoint: str | None = None,
    spawn_barcode_mode: str = "side",
) -> dict:
    """한 seed를 별도 Isaac process에서 실행하고 성공·오류·최대 score를 분리한다."""

    trial_dir = output_root / f"trial_{trial:02d}_seed_{seed}"
    video_dir = trial_dir / "videos"
    trial_dir.mkdir(parents=True)
    log_path = trial_dir / "eval.log"
    command = runner_command(
        spec,
        seed=seed,
        policy_seed=policy_seed,
        action_horizon=action_horizon,
        action_execution_mode=action_execution_mode,
        ready_threshold=ready_threshold,
        ready_confirmation_replans=ready_confirmation_replans,
        max_steps=max_steps,
        video_dir=video_dir,
        ready_communication=ready_communication,
        face_assignment_mode=face_assignment_mode,
        face_vlm_endpoint=face_vlm_endpoint,
        spawn_barcode_mode=spawn_barcode_mode,
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["TOKENIZERS_PARALLELISM"] = "false"
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ISAAC_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            exit_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_process(process)
            exit_code = 124

    text = log_path.read_text(errors="replace")
    scores = [float(value) for value in BARCODE_PATTERN.findall(text)]
    max_score = max(scores) if scores else float("nan")
    communication_trace = _communication_trace(text)
    no_op_contract_result = _no_op_action_contract_result(communication_trace)
    language_contract_result = _policy_language_contract_result(
        communication_trace,
        ready_communication=ready_communication,
        face_assignment_mode=face_assignment_mode,
    )
    coordinator_evidence = (
        _coordinator_event_image_evidence(video_dir)
        if face_assignment_mode == "external_vlm"
        else {
            "coordinator_event_manifest": None,
            "coordinator_event_image_evidence_valid": False,
            "coordinator_event_image_counts": {},
            "coordinator_event_image_error": None,
        }
    )
    if timed_out:
        result = "infra_timeout"
    elif exit_code != 0:
        result = "infra_error"
    elif face_assignment_mode == "external_vlm" and (
        not coordinator_evidence["coordinator_event_image_evidence_valid"]
        or coordinator_evidence["coordinator_event_image_counts"].get(
            "plan_approach", 0
        )
        != 1
        or (
            communication_trace["external_flip_instruction_seen"]
            and coordinator_evidence["coordinator_event_image_counts"].get(
                "plan_flip", 0
            )
            != 1
        )
    ):
        result = "infra_missing_vlm_image_evidence"
    elif COMMUNICATION_VIOLATION_MARKER in text:
        result = "communication_violation"
    elif face_assignment_mode == "external_vlm" and not communication_trace[
        "external_barcode_evidence_valid"
    ]:
        result = "infra_missing_vlm_semantic_evidence"
    elif face_assignment_mode == "external_vlm" and (
        communication_trace["external_face_audit_count"] != 1
        or not communication_trace["external_face_assignment_match"]
    ):
        # VLM이 syntactically valid JSON을 냈더라도 oracle의 R/L label 또는
        # 최소거리 일대일 L-target과 다르면 task 성공으로 세지 않는다.
        result = "face_assignment_mismatch"
    elif language_contract_result is not None:
        result = language_contract_result
    elif no_op_contract_result is not None:
        # Barcode-up을 runner zero action으로 우회했거나, 큰 arm command를 내고도
        # box를 우연히 건드리지 않은 경우를 task 성공으로 오인하지 않는다.
        result = no_op_contract_result
    elif SUCCESS_MARKER in text:
        result = "success"
    else:
        result = "failure"
    return {
        "trial": trial,
        "seed": seed,
        "result": result,
        "exit_code": exit_code,
        "max_barcode_score": max_score,
        "video_dir": video_dir,
        "log": log_path,
        "command": command,
        "spawn_barcode_mode": spawn_barcode_mode,
        **communication_trace,
        **coordinator_evidence,
    }


def _communication_trace(text: str) -> dict:
    """runner log에서 reasoning/READY 계약의 trial별 증거를 구조화한다."""

    memory_matches = list(MEMORY_PATTERN.finditer(text))
    memory_states = []
    for match in memory_matches:
        north, south = match.groups()
        state = f"{north}{south}"
        if state not in memory_states:
            memory_states.append(state)
    face_plans = [value.strip() for value in FACE_PLAN_PATTERN.findall(text)]
    external_face_audits = []
    for raw in EXTERNAL_FACE_AUDIT_PATTERN.findall(text):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed external face-audit JSON: {raw!r}") from exc
        if not isinstance(value, dict):
            raise TypeError("External face-audit record must be a JSON object")
        external_face_audits.append(value)
    policy_language_records = []
    for raw in POLICY_LANGUAGE_PATTERN.findall(text):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed policy-language JSON: {raw!r}") from exc
        if not isinstance(value, dict):
            raise TypeError("Policy-language record must be a JSON object")
        if value.get("source") not in {"oracle", "external_vlm"}:
            raise ValueError(f"Invalid policy-language source: {value.get('source')!r}")
        if value.get("event") not in {"approach", "flip"}:
            raise ValueError(f"Invalid policy-language event: {value.get('event')!r}")
        if value.get("memory") not in ([0, 0], [1, 0], [0, 1], [1, 1]):
            raise ValueError(f"Invalid policy-language memory: {value.get('memory')!r}")
        instructions = value.get("instructions")
        if not isinstance(instructions, dict) or set(instructions) != {"north", "south"}:
            raise ValueError("Policy-language instructions must contain north and south")
        if any(not isinstance(item, str) or not item.strip() for item in instructions.values()):
            raise ValueError("Policy-language instructions must be non-empty strings")
        policy_language_records.append(value)
    requires_flip = None
    if face_plans:
        requires_flip = face_plans[-1] != "no-op"
    external_flip_position = text.find(EXTERNAL_FLIP_MARKER)
    no_op_vla_action_norms = [
        float(value) for value in NO_OP_VLA_ACTION_PATTERN.findall(text)
    ]
    both_ready_positions = [
        match.start()
        for match in memory_matches
        if match.group(1) == "1" and match.group(2) == "1"
    ]
    external_barcode_evidence = (
        external_face_audits[0].get("predicted_barcode_evidence_by_camera")
        if len(external_face_audits) == 1
        else None
    )
    external_barcode_evidence_valid = (
        isinstance(external_barcode_evidence, dict)
        and set(external_barcode_evidence) == set(COORDINATOR_CAMERA_NAMES)
        and set(external_barcode_evidence.values())
        <= {"side_barcode", "top_barcode", "absent"}
    )
    return {
        "memory_states_seen": memory_states,
        "single_ready_seen": any(state in {"10", "01"} for state in memory_states),
        "both_ready_seen": "11" in memory_states,
        "requires_flip": requires_flip,
        "no_op_vla_inference_calls": len(no_op_vla_action_norms),
        "no_op_vla_max_action_norm": (
            max(no_op_vla_action_norms) if no_op_vla_action_norms else None
        ),
        "external_flip_instruction_seen": EXTERNAL_FLIP_MARKER in text,
        "external_flip_after_both_ready": (
            external_flip_position >= 0
            and any(position < external_flip_position for position in both_ready_positions)
        ),
        "external_face_audit_count": len(external_face_audits),
        "external_face_assignment_match": (
            bool(external_face_audits[0].get("assignment_match"))
            if len(external_face_audits) == 1
            else False
        ),
        "external_face_label_match": (
            bool(external_face_audits[0].get("label_match"))
            if len(external_face_audits) == 1
            else False
        ),
        "external_face_target_match": (
            bool(external_face_audits[0].get("target_match"))
            if len(external_face_audits) == 1
            else False
        ),
        "external_face_audit": (
            external_face_audits[0] if len(external_face_audits) == 1 else None
        ),
        "external_barcode_evidence_valid": external_barcode_evidence_valid,
        "external_barcode_evidence_by_camera": external_barcode_evidence,
        "policy_language_records": policy_language_records,
        "policy_approach_language_count": sum(
            record["event"] == "approach" for record in policy_language_records
        ),
        "policy_flip_language_count": sum(
            record["event"] == "flip" for record in policy_language_records
        ),
    }


def _no_op_action_contract_result(trace: dict) -> str | None:
    """Barcode-up VLA 출력이 실제 hold인지 판정할 실패 코드만 반환한다.

    Flip episode나 face plan을 만들지 못한 trace에는 관여하지 않는다. Barcode-up이면
    runner가 실제 VLA를 호출했다는 frame log와 그 12D command norm을 모두 요구한다.
    """

    if trace.get("requires_flip") is not False:
        return None
    calls = int(trace.get("no_op_vla_inference_calls", 0))
    maximum = trace.get("no_op_vla_max_action_norm")
    if calls <= 0 or maximum is None:
        return "infra_missing_no_op_vla_evidence"
    if float(maximum) > NO_OP_ACTION_NORM_LIMIT:
        return "no_op_action_violation"
    return None


def _policy_language_contract_result(
    trace: dict, *, ready_communication: bool, face_assignment_mode: str
) -> str | None:
    """Return an infrastructure failure when runtime VLA language evidence is invalid."""

    records = trace.get("policy_language_records", [])
    if not ready_communication:
        return "infra_unexpected_policy_language_evidence" if records else None
    if face_assignment_mode not in {"oracle", "external_vlm"}:
        return "infra_invalid_policy_language_source"
    approach = [record for record in records if record.get("event") == "approach"]
    flip = [record for record in records if record.get("event") == "flip"]
    if len(approach) != 1:
        return "infra_invalid_policy_language_evidence"
    if approach[0].get("source") != face_assignment_mode or approach[0].get(
        "memory"
    ) != [0, 0]:
        return "infra_invalid_policy_language_evidence"
    if len(flip) > 1 or any(
        record.get("source") != face_assignment_mode or record.get("memory") != [1, 1]
        for record in flip
    ):
        return "infra_invalid_policy_language_evidence"
    requires_flip = trace.get("requires_flip")
    if requires_flip is False and flip:
        return "infra_invalid_policy_language_evidence"
    if requires_flip is True and trace.get("both_ready_seen") and len(flip) != 1:
        return "infra_invalid_policy_language_evidence"
    return None


def _coordinator_event_image_evidence(video_dir: Path) -> dict:
    """외부 VLM에 실제 전달된 네 RGB의 manifest와 PNG hash를 검증한다."""

    manifest_path = video_dir / "coordinator_event_images.json"
    result = {
        "coordinator_event_manifest": str(manifest_path),
        "coordinator_event_image_evidence_valid": False,
        "coordinator_event_image_counts": {},
        "coordinator_event_image_error": None,
    }
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if value.get("schema") != "flipboxes_coordinator_event_images_v1":
            raise ValueError(f"bad schema: {value.get('schema')!r}")
        if tuple(value.get("camera_order", ())) != COORDINATOR_CAMERA_NAMES:
            raise ValueError(f"bad camera order: {value.get('camera_order')!r}")
        if value.get("resolution") != [224, 224]:
            raise ValueError(f"bad resolution: {value.get('resolution')!r}")
        events = value.get("events")
        if not isinstance(events, list):
            raise TypeError("events must be a list")
        counts: dict[str, int] = {}
        for event_record in events:
            if not isinstance(event_record, dict):
                raise TypeError("event record must be an object")
            event = event_record.get("event")
            if event not in {"plan_approach", "plan_flip"}:
                raise ValueError(f"unknown event: {event!r}")
            counts[event] = counts.get(event, 0) + 1
            if counts[event] != 1:
                raise ValueError(f"duplicate event: {event!r}")
            images = event_record.get("images")
            if not isinstance(images, list) or len(images) != 4:
                raise ValueError(f"{event} must contain exactly four images")
            if tuple(image.get("camera") for image in images) != COORDINATOR_CAMERA_NAMES:
                raise ValueError(f"{event} image camera order mismatch")
            for image in images:
                if image.get("shape") != [224, 224, 3] or image.get("dtype") != "uint8":
                    raise ValueError(f"bad {event} image tensor contract: {image}")
                filename = image.get("file")
                if not isinstance(filename, str) or Path(filename).name != filename:
                    raise ValueError(f"unsafe image filename: {filename!r}")
                image_path = video_dir / filename
                if not image_path.is_file() or image_path.stat().st_size <= 0:
                    raise FileNotFoundError(image_path)
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest != image.get("sha256_png_file"):
                    raise ValueError(f"PNG hash mismatch: {image_path}")
                raw_digest = image.get("sha256_rgb_bytes")
                if not isinstance(raw_digest, str) or len(raw_digest) != 64:
                    raise ValueError(f"bad raw RGB hash: {raw_digest!r}")
        result["coordinator_event_image_counts"] = counts
        result["coordinator_event_image_evidence_valid"] = True
    except Exception as exc:
        result["coordinator_event_image_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _preserve_coordinator_event_images(video_dir: Path) -> Path:
    """대용량 MP4를 지워도 작은 VLM event RGB 증거는 trial별로 보존한다."""

    source_manifest = video_dir / "coordinator_event_images.json"
    value = json.loads(source_manifest.read_text(encoding="utf-8"))
    destination = video_dir.parent / "coordinator_events"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir()
    for event in value.get("events", ()):
        for image in event.get("images", ()):
            filename = image.get("file")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError(f"Unsafe coordinator evidence filename: {filename!r}")
            source = video_dir / filename
            if not source.is_file():
                raise FileNotFoundError(source)
            source.replace(destination / filename)
    source_manifest.replace(destination / source_manifest.name)
    return destination / source_manifest.name


def make_montage(spec: BackendSpec, video_dir: Path, output: Path) -> None:
    """한 trial의 wrist 두 장/rear 두 장을 2x2 H.264 영상으로 합친다."""

    videos = [video_dir / f"{spec.name}.{camera}.mp4" for camera in CAMERA_NAMES]
    missing = [str(path) for path in videos if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Successful trial is missing camera videos: {missing}")
    command = ["ffmpeg", "-y"]
    for video in videos:
        command.extend(("-i", str(video)))
    command.extend(
        (
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[top];"
            "[2:v][3:v]hstack=inputs=2[bottom];"
            "[top][bottom]vstack=inputs=2[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            str(output),
        )
    )
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def write_summary(output_root: Path, rows: list[dict]) -> None:
    """중간 중단에도 완료된 trial까지 남도록 TSV를 매 episode atomic 갱신한다."""

    lines = [
        "trial\tseed\tresult\texit_code\tmax_barcode_score\tvideo_kept\t"
        "spawn_mode\trequires_flip\tmemory_states\tsingle_ready\tboth_ready\t"
        "external_flip_instruction\texternal_face_audit_count\t"
        "external_face_assignment_match\texternal_face_label_match\t"
        "external_face_target_match\texternal_barcode_evidence_valid\t"
        "external_flip_after_both_ready\t"
        "policy_approach_language_count\tpolicy_flip_language_count\t"
        "coordinator_approach_images\tcoordinator_flip_images\n"
    ]
    for row in rows:
        score = row["max_barcode_score"]
        score_text = "nan" if score != score else f"{score:+.4f}"
        lines.append(
            f"{row['trial']}\t{row['seed']}\t{row['result']}\t{row['exit_code']}\t"
            f"{score_text}\t{'yes' if row['video_kept'] else 'no'}\t"
            f"{row['spawn_barcode_mode']}\t"
            f"{row['requires_flip']}\t{','.join(row['memory_states_seen'])}\t"
            f"{int(row['single_ready_seen'])}\t{int(row['both_ready_seen'])}\t"
            f"{int(row['external_flip_instruction_seen'])}\t"
            f"{row['external_face_audit_count']}\t"
            f"{int(row['external_face_assignment_match'])}\t"
            f"{int(row['external_face_label_match'])}\t"
            f"{int(row['external_face_target_match'])}\t"
            f"{int(row['external_barcode_evidence_valid'])}\t"
            f"{int(row['external_flip_after_both_ready'])}\t"
            f"{row['policy_approach_language_count']}\t"
            f"{row['policy_flip_language_count']}\t"
            f"{row['coordinator_event_image_counts'].get('plan_approach', 0)}\t"
            f"{row['coordinator_event_image_counts'].get('plan_flip', 0)}\n"
        )
    temporary = output_root / "summary.tsv.tmp"
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(output_root / "summary.tsv")


def main() -> None:
    args = parse_args()
    if args.groot_data_config_profile != "standard" and (
        args.backend != "groot" or not args.ready_communication
    ):
        raise ValueError(
            "--groot_data_config_profile rear_crop_065 requires "
            "--backend groot --ready_communication"
        )
    spec = backend_spec(
        args.backend,
        checkpoint_step=args.checkpoint_step,
        groot_checkpoint_root=args.groot_checkpoint_root,
    )
    spec = replace(
        spec,
        north_port=(args.north_port if args.north_port is not None else spec.north_port),
        south_port=(args.south_port if args.south_port is not None else spec.south_port),
    )
    output_root = (args.output_root or spec.default_output).expanduser().resolve()
    seeds = (
        list(args.seeds)
        if args.seeds is not None
        else list(range(args.seed_start, args.seed_start + args.episodes))
    )
    spawn_schedule = _spawn_mode_schedule(args.spawn_barcode_mode, len(seeds))
    readiness = {
        "north": checkpoint_complete(spec, spec.north_checkpoint),
        "south": checkpoint_complete(spec, spec.south_checkpoint),
    }
    if args.dry_run:
        print(
            json.dumps(
                {
                    "backend": spec.name,
                    "gpu": args.gpu,
                    "north_port": spec.north_port,
                    "south_port": spec.south_port,
                    "checkpoints": {
                        "north": str(spec.north_checkpoint),
                        "south": str(spec.south_checkpoint),
                    },
                    "checkpoint_ready": readiness,
                    "output_root": str(output_root),
                    "seeds": seeds,
                    "episodes": len(seeds),
                    "ready_communication": args.ready_communication,
                    "groot_data_config_profile": args.groot_data_config_profile,
                    "action_horizon": args.action_horizon,
                    "action_execution_mode": args.action_execution_mode,
                    "ready_threshold": args.ready_threshold,
                    "ready_confirmation_replans": args.ready_confirmation_replans,
                    "face_assignment_mode": args.face_assignment_mode,
                    "spawn_barcode_mode": args.spawn_barcode_mode,
                    "first_runner_command": runner_command(
                        spec,
                        seed=seeds[0],
                        policy_seed=args.policy_seed,
                        action_horizon=args.action_horizon,
                        action_execution_mode=args.action_execution_mode,
                        ready_threshold=args.ready_threshold,
                        ready_confirmation_replans=args.ready_confirmation_replans,
                        max_steps=args.max_steps,
                        video_dir=output_root / "trial_01_seed_dry_run/videos",
                        ready_communication=args.ready_communication,
                        face_assignment_mode=args.face_assignment_mode,
                        face_vlm_endpoint=args.face_vlm_endpoint,
                        spawn_barcode_mode=spawn_schedule[0],
                    ),
                    "spawn_barcode_schedule": spawn_schedule,
                },
                indent=2,
            )
        )
        return
    if not all(readiness.values()):
        raise RuntimeError(f"Final checkpoints are incomplete: {readiness}")
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output_root}")
    output_root.mkdir(parents=True)

    metadata = {
        "backend": spec.name,
        "north_checkpoint": str(spec.north_checkpoint),
        "south_checkpoint": str(spec.south_checkpoint),
        "gpu": args.gpu,
        "north_port": spec.north_port,
        "south_port": spec.south_port,
        "seed_start": args.seed_start,
        "seeds": seeds,
        "episodes": len(seeds),
        "max_steps": args.max_steps,
        "policy_seed": args.policy_seed,
        "action_horizon": args.action_horizon,
        "action_execution_mode": args.action_execution_mode,
        "checkpoint_step": args.checkpoint_step,
        "ready_communication": args.ready_communication,
        "groot_data_config_profile": args.groot_data_config_profile,
        "ready_threshold": args.ready_threshold,
        "ready_confirmation_replans": args.ready_confirmation_replans,
        "face_assignment_mode": args.face_assignment_mode,
        "face_vlm_endpoint": args.face_vlm_endpoint,
        "spawn_barcode_mode": args.spawn_barcode_mode,
        "spawn_barcode_schedule": spawn_schedule,
        "keep_failure_videos": bool(args.keep_failure_videos),
        "no_op_action_norm_limit": NO_OP_ACTION_NORM_LIMIT,
        "started_unix_time": time.time(),
    }
    (output_root / "evaluation_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    server_processes = []
    server_handles = []
    rows = []
    kept_success_trial = None
    # 성공이 하나도 없을 때도 원인 분석용 영상 한 개는 남긴다. 뒤 trial에서 실제
    # flip 성공이 나오면 이 임시 실패 영상을 지우고 성공 영상 하나로 교체한다.
    # ``--keep_failure_videos``를 명시한 경우에는 사용자가 요청한 대로 모두 남긴다.
    fallback_failure = None
    try:
        server_processes, server_handles = start_servers(
            spec,
            output_root,
            args.gpu,
            ready_communication=args.ready_communication,
            groot_data_config_profile=args.groot_data_config_profile,
        )
        for offset, seed in enumerate(seeds):
            trial = offset + 1
            trial_spawn_mode = spawn_schedule[offset]
            result = run_trial(
                spec,
                trial=trial,
                seed=seed,
                output_root=output_root,
                gpu=args.gpu,
                policy_seed=args.policy_seed,
                action_horizon=args.action_horizon,
                action_execution_mode=args.action_execution_mode,
                ready_threshold=args.ready_threshold,
                ready_confirmation_replans=args.ready_confirmation_replans,
                max_steps=args.max_steps,
                timeout_seconds=args.trial_timeout_seconds,
                ready_communication=args.ready_communication,
                face_assignment_mode=args.face_assignment_mode,
                face_vlm_endpoint=args.face_vlm_endpoint,
                spawn_barcode_mode=trial_spawn_mode,
            )
            if (
                args.face_assignment_mode == "external_vlm"
                and result["coordinator_event_image_evidence_valid"]
            ):
                result["coordinator_event_manifest"] = str(
                    _preserve_coordinator_event_images(result["video_dir"])
                )
            # mixed 평가에서는 이미 barcode-up인 no-op보다 실제 협동 flipping 성공
            # 영상이 목표를 더 강하게 증명한다. 따라서 보존하는 한 episode는 최초
            # successful flip으로 한정한다.
            first_success = (
                result["result"] == "success"
                and result["requires_flip"] is True
                and kept_success_trial is None
            )
            if first_success and fallback_failure is not None and not args.keep_failure_videos:
                shutil.rmtree(fallback_failure["video_dir"], ignore_errors=True)
                fallback_failure["montage"].unlink(missing_ok=True)
                fallback_failure["row"]["video_kept"] = False
                fallback_failure["row"]["video_retention"] = (
                    "discarded_after_later_success"
                )
                fallback_failure = None
            fallback_candidate = (
                not args.keep_failure_videos
                and kept_success_trial is None
                and fallback_failure is None
                and result["requires_flip"] is True
                and result["result"] != "success"
                and not result["result"].startswith("infra_")
            )
            keep_video = first_success or fallback_candidate or args.keep_failure_videos
            if keep_video:
                if first_success:
                    kept_success_trial = trial
                    result["video_retention"] = "first_successful_flip"
                elif fallback_candidate:
                    result["video_retention"] = "fallback_flip_failure"
                else:
                    result["video_retention"] = "requested_failure_retention"
                montage_path = (
                    output_root / f"trial_{trial:02d}_seed_{seed}_montage.mp4"
                )
                make_montage(
                    spec,
                    result["video_dir"],
                    montage_path,
                )
                if fallback_candidate:
                    fallback_failure = {
                        "trial": trial,
                        "video_dir": result["video_dir"],
                        "montage": montage_path,
                        "row": result,
                    }
            else:
                shutil.rmtree(result["video_dir"], ignore_errors=True)
                result["video_retention"] = "discarded"
            result["video_kept"] = keep_video
            rows.append(result)
            write_summary(output_root, rows)
            print(
                f"[auto-eval] backend={spec.name} trial={trial}/{len(seeds)} "
                f"seed={seed} result={result['result']} "
                f"max_score={result['max_barcode_score']:+.4f}",
                flush=True,
            )
            # trial 사이에도 inference server가 살아 있는지 확인한다.
            dead = [process.returncode for process in server_processes if process.poll() is not None]
            if dead:
                raise RuntimeError(f"Inference server exited during evaluation: {dead}")
    finally:
        for process in reversed(server_processes):
            stop_process(process)
        for handle in server_handles:
            handle.close()

    successes = sum(row["result"] == "success" for row in rows)
    infra_errors = sum(row["result"].startswith("infra_") for row in rows)
    communication_violations = sum(
        row["result"] == "communication_violation" for row in rows
    )
    flip_rows = [row for row in rows if row["requires_flip"] is True]
    no_op_rows = [row for row in rows if row["requires_flip"] is False]
    flip_success_rows = [row for row in flip_rows if row["result"] == "success"]
    mode_trial_counts = {
        mode: sum(row["spawn_barcode_mode"] == mode for row in rows)
        for mode in BARCODE_MODES
    }
    mode_success_counts = {
        mode: sum(
            row["spawn_barcode_mode"] == mode and row["result"] == "success"
            for row in rows
        )
        for mode in BARCODE_MODES
    }
    mode_contract_mismatches = sum(
        row["requires_flip"] is not (row["spawn_barcode_mode"] != "up")
        for row in rows
    )
    metadata.update(
        {
            "completed_unix_time": time.time(),
            "successes": successes,
            "success_rate": successes / len(seeds),
            "infrastructure_errors": infra_errors,
            "communication_violations": communication_violations,
            "face_assignment_mismatches": sum(
                row["result"] == "face_assignment_mismatch" for row in rows
            ),
            "spawn_mode_trial_counts": mode_trial_counts,
            "spawn_mode_success_counts": mode_success_counts,
            "spawn_mode_face_plan_mismatches": mode_contract_mismatches,
            "flip_required_trials": len(flip_rows),
            "barcode_up_no_op_trials": len(no_op_rows),
            "flip_trials_with_single_ready": sum(
                row["single_ready_seen"] for row in flip_rows
            ),
            "flip_trials_reaching_both_ready": sum(
                row["both_ready_seen"] for row in flip_rows
            ),
            "successful_flip_trials": len(flip_success_rows),
            "successful_flip_trials_reaching_both_ready": sum(
                row["both_ready_seen"] for row in flip_success_rows
            ),
            "successful_flip_trials_with_external_flip_instruction": sum(
                row["external_flip_instruction_seen"] for row in flip_success_rows
            ),
            "successful_barcode_up_no_op_trials": sum(
                row["result"] == "success" for row in no_op_rows
            ),
            "barcode_up_no_op_action_violations": sum(
                row["result"] == "no_op_action_violation" for row in no_op_rows
            ),
            "barcode_up_no_op_missing_action_evidence": sum(
                row["result"] == "infra_missing_no_op_vla_evidence"
                for row in no_op_rows
            ),
            "barcode_up_no_op_trials_with_vla_inference": sum(
                int(row["no_op_vla_inference_calls"]) > 0 for row in no_op_rows
            ),
            "barcode_up_no_op_max_action_norm": (
                max(
                    float(row["no_op_vla_max_action_norm"])
                    for row in no_op_rows
                    if row["no_op_vla_max_action_norm"] is not None
                )
                if any(
                    row["no_op_vla_max_action_norm"] is not None
                    for row in no_op_rows
                )
                else None
            ),
            "external_flip_instruction_trials": sum(
                row["external_flip_instruction_seen"] for row in flip_rows
            ),
            "external_flip_after_both_ready_trials": sum(
                row["external_flip_after_both_ready"] for row in flip_rows
            ),
            "external_approach_image_evidence_trials": sum(
                row["coordinator_event_image_counts"].get("plan_approach", 0) == 1
                and row["coordinator_event_image_evidence_valid"]
                for row in rows
            ),
            "external_flip_image_evidence_trials": sum(
                row["coordinator_event_image_counts"].get("plan_flip", 0) == 1
                and row["coordinator_event_image_evidence_valid"]
                for row in flip_rows
            ),
            "external_face_audit_trials": sum(
                row["external_face_audit_count"] == 1 for row in rows
            ),
            "external_face_assignment_match_trials": sum(
                row["external_face_assignment_match"] for row in rows
            ),
            "external_face_label_match_trials": sum(
                row["external_face_label_match"] for row in rows
            ),
            "external_face_target_match_trials": sum(
                row["external_face_target_match"] for row in rows
            ),
            "external_barcode_evidence_trials": sum(
                row["external_barcode_evidence_valid"] for row in rows
            ),
            "policy_approach_language_trials": sum(
                row["policy_approach_language_count"] == 1 for row in rows
            ),
            "policy_flip_language_trials": sum(
                row["policy_flip_language_count"] == 1 for row in flip_rows
            ),
            "first_success_trial_with_video": kept_success_trial,
            "first_successful_flip_trial_with_video": kept_success_trial,
            "fallback_failure_trial_with_video": (
                int(fallback_failure["trial"])
                if kept_success_trial is None and fallback_failure is not None
                else None
            ),
            "retained_primary_video_kind": (
                "successful_flip"
                if kept_success_trial is not None
                else ("fallback_flip_failure" if fallback_failure is not None else None)
            ),
        }
    )
    (output_root / "evaluation_complete.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
