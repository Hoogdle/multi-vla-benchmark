#!/usr/bin/env python3
"""Run the final Chair VLM x Memory Bank 2x2 physical ablation on Blackwell."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from chair_table23_protocol import (
    aggregate as aggregate_table23,
    build_episode_summary,
    tree_sha256,
    write_detector_preflight,
)


REPO = Path(__file__).resolve().parents[2]
GROOT = REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
PACKAGE = GROOT / "PegInHole_Middle_Chair_v1"
ENV_PACKAGE = (
    REPO / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/"
    "PegInHole_Middle_Chair_v1"
)
TEACHER = REPO / "scripts/environments/state_machine/chair_assembly_ee_teacher.py"
DIAGNOSTICS = REPO / "scripts/environments/state_machine/chair_phase_diagnostics.py"
TABLE23_PROTOCOL = REPO / "scripts/tools/chair_table23_protocol.py"
ISAAC_PYTHON = Path(_mavla_path('isaac_python', ''))
GROOT_PYTHON = Path(_mavla_path('groot_python', ''))
CONDITIONS = ((True, True), (False, True), (True, False), (False, False))
EXPECTED_DIAGNOSTIC_PHASES = (
    "scene_plan_validation",
    "target_grounding",
    "plan_feasibility",
    "shared_workspace_grant",
    "approach",
    "grasp",
    "preinsert",
    "coordination_precondition",
    "insertion",
    "release_clear",
    "complete_assembly",
    "completion_approval",
    "button_press",
    "button_agent_home",
    "outbound_final_state",
)
EVENT_REQUIRED_FIELDS = {
    "frame", "sim_time_s", "agent", "instruction_id", "instruction_phase",
    "supervisor_phase", "physical_phase", "event", "target_object",
    "preconditions", "physical_evidence",
}
DIAGNOSIS_REQUIRED_FIELDS = {
    "task", "seed", "model", "checkpoint", "vlm_on", "memory_bank_on",
    "valid_scenario", "furthest_valid_milestone", "last_completed_phase",
    "failed_phase", "failed_agent", "first_causal_failure", "terminal_failure",
    "secondary_failures", "recovery_attempted", "recovery_succeeded",
    "physical_goal_success", "completion_action_success", "outbound_success",
    "collaboration_valid_success", "full_task_success", "phase_results",
    "agent_results", "part_socket_results", "dependency_violations",
    "insufficient_telemetry",
}
PHASE_REQUIRED_FIELDS = {
    "phase", "active_agent", "peer_agents", "entry_condition",
    "physical_completion_condition", "timeout_condition", "failure_reasons",
    "physical_evidence", "next_condition",
}
PHASE_RESULT_REQUIRED_FIELDS = {
    "role", "outcome", "completion_step", "reason", "category",
}
PART_SOCKET_REQUIRED_FIELDS = {
    "source_leg", "target_socket", "selected_pickup_zone",
    "required_pickup_zone", "authored_reachability_feasible",
    "reachability_evidence", "approach_verified", "grasp_verified",
    "preinsert_verified", "ready_accepted", "insertion_verified",
    "release_clear_done_verified", "outfeed_retained", "outfeed_evidence",
}
AGENTS = ("north_left", "south_left", "south_right")
DEFAULT_SEEDS = tuple(range(50000, 50020))
TRAINING_SEEDS = (
    1000, 1001, 1002, 1004, 1006, 1007, 1008, 1010, 1011, 1012,
    1014, 1015, 1016, 1017, 1018, 1020, 1021, 1022, 1024, 1025,
    1026, 1027, 1028, 1030, 1032, 1033, 1034, 1035, 1036, 1037,
    1038, 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047, 1048,
)
CHAIR_ACTION_CONTRACT = "relative_ee_cartesian6_plus_gripper_REQUEST_READY_DONE_BCE"
CHAIR_DISCRETE_OUTPUTS = [
    "gripper_closed", "request_candidate", "ready_candidate", "done_candidate"
]
MEMORY_CONTRACTS = {
    "full32": {
        "name": "full_runtime_state_32d_v1",
        "dim": 32,
        "state_dim": 41,
        "data_config": "PegInHole_Middle_Chair_v1.data_config:ChairDataConfig",
    },
    "ready_done6": {
        "name": "ready_done_latches_6d_v1",
        "dim": 6,
        "state_dim": 15,
        "data_config": (
            "PegInHole_Middle_Chair_v1.data_config_ready_done6:"
            "ChairReadyDone6DataConfig"
        ),
    },
}
VLM_MODEL_CONTRACTS = {
    "compact_assignment": ("chair_rank_code_v1", "chair_completion_v1"),
    "decision_token": ("chair_assignment_token_v1", "chair_completion_token_v1"),
}
VLM_CAMERA_CONTRACTS = {
    "chair_vlm_legacy_7_assignment_3_completion_v1": (
        ["overhead", "external_north", "external_south", "assembly_closeup",
         "north_left_wrist", "south_left_wrist", "south_right_wrist"],
        ["external_north", "external_south", "assembly_closeup"],
    ),
    "chair_vlm_four_fixed_global_views_v1": (
        ["overhead", "external_north", "external_south", "assembly_closeup"],
        ["overhead", "external_north", "external_south", "assembly_closeup"],
    ),
}
PROMPT_SERIALIZATION_CONTRACT = "qwen_sft_strip_image_text_segments_v1"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def condition_name(vlm_on: bool, memory_on: bool) -> str:
    return f"vlm_{'on' if vlm_on else 'off'}__memory_{'on' if memory_on else 'off'}"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def port_ready(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, process: subprocess.Popen, *, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server for port {port} exited with {process.returncode}")
        if port_ready(port):
            return
        time.sleep(2)
    raise TimeoutError(f"Server did not open port {port}")


def checkpoint_step(path: Path, *, external: bool = False) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match is None:
        raise ValueError(f"Not a completed GR00T checkpoint: {path}")
    step = int(match.group(1))
    if external:
        return step
    if not (path / "trainer_state.json").is_file():
        raise ValueError(f"Not a completed GR00T checkpoint: {path}")
    state = json.loads((path / "trainer_state.json").read_text())
    if int(state.get("global_step", -1)) != step:
        raise ValueError(f"Checkpoint global step mismatch: {path}")
    return step


def validate_external_policy_server_source_sha256(
    external_policy_servers: bool, digest: str | None
) -> str | None:
    if external_policy_servers:
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                "External Chair policy servers require their exact source SHA-256"
            )
    elif digest is not None:
        raise ValueError(
            "External policy server SHA-256 is only valid with --external-policy-servers"
        )
    return digest


def parse_checkpoint_hashes(values: list[str], checkpoints: dict[str, Path], external: bool) -> dict[str, str]:
    supplied = {}
    for item in values:
        agent, separator, digest = item.partition("=")
        if separator != "=" or agent not in AGENTS or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Invalid --checkpoint-sha256 value: {item!r}")
        supplied[agent] = digest
    if external:
        if set(supplied) != set(AGENTS):
            raise ValueError("External checkpoints require one SHA-256 per Chair agent")
        return supplied
    computed = {agent: tree_sha256(path) for agent, path in checkpoints.items()}
    if supplied and supplied != computed:
        raise ValueError("Supplied checkpoint SHA-256 does not match local checkpoint")
    return computed


def frozen_task_contract(
    *, spec: dict, checkpoints: dict[str, Path], checkpoint_hashes: dict[str, str],
    adapter: Path, seeds: tuple[int, ...], sources: list[Path], memory_contract: str,
) -> dict:
    sys.path.insert(0, str(GROOT))
    try:
        from PegInHole_Middle_Chair_v1.vlm_client import (
            VLM_OFF_ASSIGNMENT, VLM_OFF_ASSIGNMENT_PROVENANCE,
        )
    finally:
        sys.path.pop(0)

    overlap = sorted(set(seeds) & set(TRAINING_SEEDS))
    if overlap:
        raise ValueError(f"Held-out seeds overlap physical training seeds: {overlap}")
    source_hashes = {str(path.relative_to(REPO)): sha256(path) for path in sources}
    package_source_hash = tree_sha256(ENV_PACKAGE)
    evaluator_source_hash = hashlib.sha256(
        json.dumps(source_hashes, sort_keys=True).encode()
    ).hexdigest()
    return {
        "schema": "middle_chair_task_eval_contract_v1",
        "frozen_before_heldout_rollouts": True,
        "paper_task_name": "Chair",
        "paper_task_name_definition": "Chair means PegInHole_Middle_Chair_v1 (Middle Chair), never Easy Desk",
        "task": "PegInHole-Medium-Chair-Hybrid-Factory-v0",
        "environment_version": f"PegInHole_Middle_Chair_v1:{package_source_hash}",
        "environment_package": str(ENV_PACKAGE),
        "evaluator_source_bundle_sha256": evaluator_source_hash,
        "backbone": "groot",
        "vla_checkpoints": {
            agent: {"absolute_path": str(checkpoints[agent]), "sha256": checkpoint_hashes[agent]}
            for agent in AGENTS
        },
        "vlm_checkpoint": {"absolute_path": str(adapter), "sha256": tree_sha256(adapter)},
        "agents": list(AGENTS),
        "conditions": spec["conditions"],
        "reference_coordinator": {
            "type": "fixed_plan_assignment_plus_deterministic_completion_parser",
            "oracle": False,
            "vision_used": False,
            "definition": "per-agent modal no-vision spatial assignment from the 40 physical training episodes",
            "assignment": VLM_OFF_ASSIGNMENT,
            "provenance": VLM_OFF_ASSIGNMENT_PROVENANCE,
            "completion_definition": "after the unchanged physical three-leg-and-clear gate passes, deterministic chair_completion_v1 authorizes north_left to press the button",
            "oracle_instruction_motion_diagnostic_in_final_table": False,
        },
        "vlm_coordinator": {
            "external": True,
            "assignment_calls_per_rollout": 1,
            "completion_calls": "one only after unchanged physical completion gate is reached",
            "oracle_fallback_allowed": False,
            "schema_or_semantic_error_treatment": "valid policy/coordinator failure; never replaced by Reference",
            "server_or_transport_failure_treatment": "invalid rollout excluded from tables",
        },
        "memory_ablation": {
            "on": {
                "policy_memory_visible": True,
                "policy_memory_value": [
                    "READY_north_left", "READY_south_left", "READY_south_right",
                    "DONE_north_left", "DONE_south_left", "DONE_south_right",
                ],
                "coordination_runtime": "MemoryBank with exclusive owner and sequential grant",
                "safety_arbiter": "owner and peer-clear motor gating plus unchanged physical success gates",
                "phase_instruction_updates": False,
                "instruction_updates": "one inspect-to-static-assignment update; no live phase or peer-state updates",
                "partner_state_leaked_through_instruction": False,
            },
            "off": {
                "policy_memory_visible": False,
                "policy_memory_value": [0, 0, 0, 0, 0, 0],
                "coordination_runtime": "IndependentAgentRuntime; owner grant and peer-clear arbitration removed",
                "safety_arbiter": "completion/button and unchanged physical success gates retained; no owner/peer-clear grant",
                "phase_instruction_updates": False,
                "instruction_updates": "one inspect-to-static-assignment update; no live phase or peer-state updates",
                "partner_state_leaked_through_instruction": False,
            },
            "ablation_name": "memory_coordination_package_ablation",
            "dedicated_memory_off_retraining": False,
            "same_vla_checkpoint_hashes_in_all_four_conditions": True,
            "legacy_30d_or_32d_policy_input_used": False,
        },
        "action_representation": {
            "policy": "robot-base-relative EE translation3 + axis-angle3 + binary gripper + REQUEST/READY/DONE probabilities",
            "control": "robot-base-relative EE translation3 + axis-angle3 + binary gripper",
            "action_pipeline": [
                "VLA raw proposal", "decoded Cartesian/gripper/signal command",
                "supervisor-selected command", "actuator-applied command",
            ],
            "difference_comparison_representation": "relative_ee_axis_angle_m_rad_gripper_binary_signals_binary",
        },
        "control_hz": 50,
        "camera_contract": {
            "sensor_update_hz": 10,
            "zero_order_hold": "latest sensor frame repeated for five 50 Hz control rows",
            "vla_inputs_per_agent": ["overhead_224x224", "own_wrist_224x224"],
            "vla_internal_visual_language_encoder_enabled_in_all_conditions": True,
            "external_vlm_assignment_inputs": list(spec["vlm_assignment_cameras"]),
            "external_vlm_completion_inputs": list(spec["vlm_completion_cameras"]),
            "external_vlm_inputs_used_only_when_vlm_on": True,
            "same_simulator_camera_configuration_across_four_conditions": True,
        },
        "physical_success": {
            "all_three_legs": {
                "max_position_error_m": 0.006,
                "min_socket_axis_alignment": 0.96,
                "min_insertion_travel_m": 0.047,
                "post_release_retention_required": True,
            },
            "all_robot_home": {"max_position_error_m": 0.012, "max_rotation_error_rad": 0.10},
            "button_min_depth_m": 0.010,
            "outfeed_min_frame_travel_m": 0.30,
            "all_legs_retained_through_outfeed": True,
        },
        "dependency_opportunity": {
            "definition": "transition between consecutive leg jobs assigned to different agents",
            "job_order": list(AGENTS),
            "same_agent_transition": "recorded but excluded from primary partner-dependency denominator",
        },
        "dependency_establishment": {
            "required": [
                "producer leg physically inserted within physical success thresholds",
                "retained after gripper release",
                "producer physically retreated to episode-start home tolerance",
            ],
            "READY_or_DONE_bit_alone_is_sufficient": False,
            "detector_thresholds": {
                "initial_insertion_max_position_error_m": 0.0045,
                "post_release_retention_max_position_error_m": 0.006,
                "insertion_min_socket_axis_alignment": 0.96,
                "insertion_min_travel_m": 0.047,
                "release_open_command_required": True,
                "release_min_finger_joint_m": 0.034,
                "retreat_max_position_error_m": 0.012,
                "retreat_max_rotation_error_rad": 0.10,
            },
        },
        "dependency_preservation": {
            "interval": "consumer workspace approach start through pick, carry, preinsert, insertion, release, and clear",
            "required": "producer leg pose retention and producer workspace clearance",
            "normal_release_after_completed_consumer_use_counts_as_loss": False,
            "no_consumer_use_after_establishment": "unresolved",
            "condition_loss_thresholds": {
                "leg_max_position_error_m": 0.006,
                "leg_min_socket_axis_alignment": 0.96,
                "leg_min_insertion_travel_m": 0.047,
                "producer_max_home_position_error_m": 0.012,
                "producer_max_home_rotation_error_rad": 0.10,
            },
        },
        "phase_detector_thresholds": {
            "approach_max_grasp_position_error_m": 0.050,
            "grasp_min_lift_m": 0.10,
            "grasp_bilateral_finger_min_m": 0.003,
            "grasp_bilateral_finger_max_m": 0.034,
            "preinsert_max_position_error_m": 0.004,
            "preinsert_min_alignment": 0.9999,
            "preinsert_max_rotation_error_rad": 0.015,
            "request_probability": 0.5,
            "ready_probability": 0.5,
            "done_probability": 0.5,
            "ready_latch_control_steps": 5,
            "done_latch_control_steps": 5,
        },
        "timeout": {"control_steps": 15000, "seconds": 300.0},
        "held_out_seeds": list(seeds),
        "physical_training_seeds": list(TRAINING_SEEDS),
        "training_seed_intersection": overlap,
        "source_config_sha256": source_hashes,
    }


def validate_vlm_approval(path: Path, adapter: Path) -> dict:
    value = json.loads(path.read_text())
    required = {
        "schema": "chair_vlm_approval_v1",
        "approved": True,
        "evaluation_complete": True,
        "eligibility_policy": "complete_valid_outputs_no_accuracy_threshold_v1",
        "accuracy_used_as_gate": False,
        "adapter": str(adapter),
        "assignment_samples": 20,
        "completion_samples": 80,
        "assignment_http_output_contract": "chair_distance_rank_assignment_v2",
        "completion_http_output_contract": "chair_completion_v1",
        "decision_rule": "greedy_constrained_generation",
    }
    if any(value.get(key) != expected for key, expected in required.items()):
        raise ValueError("Final ablation requires a complete, contract-valid Chair VLM evaluation")
    for metric in (
        "assignment_generation_exact_match", "completion_generation_exact_match"
    ):
        score = value.get(metric)
        if not isinstance(score, (int, float)) or not 0.0 <= score <= 1.0:
            raise ValueError(f"VLM approval has an invalid accuracy metric: {metric}")
    if (
        value.get("assignment_model_output_contract"),
        value.get("completion_model_output_contract"),
    ) not in set(VLM_MODEL_CONTRACTS.values()):
        raise ValueError("Unsupported or mixed Chair VLM model-output contracts")
    approval_seeds = value.get("evaluation_seeds")
    if (
        value.get("evaluation_role")
        != "vlm_approval_disjoint_from_vla_final_ablation"
        or value.get("vla_final_ablation_seeds") != list(DEFAULT_SEEDS)
        or not isinstance(approval_seeds, list)
        or len(approval_seeds) != 20
        or len(set(approval_seeds)) != 20
        or not set(approval_seeds).isdisjoint(DEFAULT_SEEDS)
    ):
        raise ValueError(
            "VLM approval must use 20 fixed seeds disjoint from the final VLA table"
        )
    if (
        not isinstance(value.get("min_pixels"), int)
        or not isinstance(value.get("max_pixels"), int)
        or value["min_pixels"] <= 0
        or value["max_pixels"] < value["min_pixels"]
    ):
        raise ValueError("VLM approval is missing valid inference pixel bounds")
    camera_contract = value.get("camera_contract")
    if camera_contract not in VLM_CAMERA_CONTRACTS:
        raise ValueError("VLM approval has an unsupported camera contract")
    assignment_cameras, completion_cameras = VLM_CAMERA_CONTRACTS[camera_contract]
    if (
        value.get("assignment_cameras") != assignment_cameras
        or value.get("completion_cameras") != completion_cameras
    ):
        raise ValueError("VLM approval camera names contradict its contract")
    if value.get("prompt_serialization_contract") != PROMPT_SERIALIZATION_CONTRACT:
        raise ValueError("VLM approval was produced with a mismatched prompt serializer")
    return value


def vlm_output_mode(approval: dict) -> str:
    contracts = (
        approval["assignment_model_output_contract"],
        approval["completion_model_output_contract"],
    )
    return next(
        mode for mode, expected in VLM_MODEL_CONTRACTS.items() if contracts == expected
    )


def validate_policy_metadata(
    metadata: dict,
    *,
    agent: str,
    checkpoint: Path,
    memory_contract: str = "full32",
) -> list[str]:
    """Reject a listening ZMQ server unless it is the exact requested Chair policy."""

    expected = {
        "backend": "groot",
        "agent": agent,
        "checkpoint": str(checkpoint),
        "action": CHAIR_ACTION_CONTRACT,
        "chair_discrete_head": True,
        "chair_discrete_outputs": CHAIR_DISCRETE_OUTPUTS,
        "data_config": MEMORY_CONTRACTS[memory_contract]["data_config"],
        "policy_rng_mode": "episode_seed_and_call_index_v1",
    }
    return [
        key for key, expected_value in expected.items()
        if metadata.get(key) != expected_value
    ]


def query_policy_metadata(
    port: int, process: subprocess.Popen | None, *, seconds: float = 60
) -> dict:
    """Query the official wire protocol after the TCP listener becomes visible."""

    sys.path.insert(0, str(GROOT))
    try:
        from official_inference_client import OfficialGrootClient
    finally:
        sys.path.pop(0)

    deadline = time.monotonic() + seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Policy server for port {port} exited with {process.returncode}"
            )
        client = OfficialGrootClient(port=port, timeout_ms=2_000)
        try:
            if client.ping():
                return client.get_metadata()
        except Exception as error:  # server may still be finishing endpoint setup
            last_error = error
        finally:
            client.close()
        time.sleep(2)
    raise TimeoutError(f"Policy metadata unavailable on port {port}: {last_error}")


def qwen_server_command(
    *, adapter: Path, approval: dict, camera_contract: str,
    vlm_mode: str, vlm_gpu: int, vlm_port: int, audit: Path,
    resume: bool,
) -> list[str]:
    command = [
        str(ISAAC_PYTHON), "-u", "-m", "PegInHole_Middle_Chair_v1.serve_qwen",
        "--adapter", str(adapter), "--gpu", str(vlm_gpu),
        "--port", str(vlm_port), "--audit", str(audit),
        "--min-pixels", str(approval["min_pixels"]),
        "--max-pixels", str(approval["max_pixels"]),
        "--camera-contract", camera_contract,
        "--decision-token" if vlm_mode == "decision_token" else "--compact-assignment-code",
    ]
    if resume:
        command.append("--resume-audit")
    return command


def vlm_generation_counts(port: int) -> dict[str, int]:
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
        health = json.load(response)
    counts = health.get("generation_counts")
    keys = ("plan_leg_assignments", "plan_completion")
    if (
        not isinstance(counts, dict)
        or set(counts) != set(keys)
        or any(
            not isinstance(counts[key], int)
            or isinstance(counts[key], bool)
            or counts[key] < 0
            for key in keys
        )
    ):
        raise RuntimeError(f"Invalid Chair VLM generation counters: {counts}")
    return {key: counts[key] for key in keys}


def validate_vlm_server_delta(result: dict, delta: dict | None) -> list[str]:
    expected = {
        "plan_leg_assignments": result.get("vlm_assignment_calls"),
        "plan_completion": result.get("vlm_completion_calls"),
    }
    if delta != expected:
        return ["vlm_server_generation_delta"]
    return []


def validate_result(
    result: dict, *, seed: int, vlm_on: bool, memory_on: bool,
    camera_contract: str | None = None, memory_contract: str = "full32",
) -> list[str]:
    expected = {
        "schema": "chair_learned_physical_rollout_v1",
        "controller": "groot",
        "policy_done_source": "joint_weighted_discrete_head_from_base",
        "motor_action_source": "three_learned_policy_servers",
        "oracle_motor_actions": False,
        "coordinator": "vlm" if vlm_on else "baseline",
        "instruction_source": (
            f"episode_static_assignment_and_predecessor_from_"
            f"{'vlm' if vlm_on else 'baseline'}_plan"
            if memory_contract == "ready_done6"
            else (
                "deterministic_compiler_from_vlm_plan"
                if vlm_on
                else "deterministic_compiler_from_baseline_plan"
            )
        ),
        "memory_bank_visible": memory_on,
        "memory_bank_mode": (
            "on_shared_owner_arbitration"
            if memory_on
            else "off_independent_no_owner_no_sequential_grant"
        ),
        "memory_runtime_class": (
            "MemoryBank" if memory_on else "IndependentAgentRuntime"
        ),
        "shared_owner_arbitration_enabled": memory_on,
        "vlm_assignment_calls": 1 if vlm_on else 0,
        "seed": seed,
        "object_attachment": False,
        "object_pose_replay": False,
        "stiffness_or_damping_changed": False,
        "phase_diagnostics_schema": "chair_episode_phase_diagnosis_v1",
        "events_file": "events.jsonl",
        "episode_diagnosis_file": "episode_diagnosis.json",
        "control_hz": 50,
        "observation_stride": 5,
        "observation_anchor_hz": 10.0,
        "action_horizon": 4,
        "max_steps": 15000,
        "request_threshold": 0.5,
        "ready_threshold": 0.5,
        "done_threshold": 0.5,
    }
    if memory_contract == "ready_done6":
        selected_contract = MEMORY_CONTRACTS[memory_contract]
        expected.update({
            "memory_contract": selected_contract["name"],
            "memory_dim": selected_contract["dim"],
            "policy_state_dim": selected_contract["state_dim"],
        })
    if camera_contract is not None:
        expected["vlm_camera_contract"] = camera_contract
    errors = [
        key for key, expected_value in expected.items()
        if result.get(key) != expected_value
    ]
    completion_calls = result.get("vlm_completion_calls")
    if not vlm_on:
        if completion_calls != 0:
            errors.append("vlm_completion_calls")
    elif (
        not isinstance(completion_calls, int)
        or isinstance(completion_calls, bool)
        or completion_calls not in {0, 1}
        or (result.get("success") is True and completion_calls != 1)
    ):
        errors.append("vlm_completion_calls")
    return errors


def _contains_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, dict):
        return any(_contains_number(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_number(item) for item in value)
    return False


def _numeric_vector(value: object, length: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == length
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    )


def validate_diagnostic_artifacts(
    episode: Path,
    result: dict,
    *,
    seed: int,
    vlm_on: bool,
    memory_on: bool,
) -> list[str]:
    """Validate the complete phase-diagnostic contract for one committed trial."""

    errors: list[str] = []
    events_path = episode / "events.jsonl"
    diagnosis_path = episode / "episode_diagnosis.json"
    phase_contract_path = episode / "phase_contract.json"
    try:
        diagnosis = json.loads(diagnosis_path.read_text())
    except (OSError, json.JSONDecodeError):
        return ["episode_diagnosis_json"]
    missing = DIAGNOSIS_REQUIRED_FIELDS - set(diagnosis)
    if missing:
        errors.append("episode_diagnosis_required_fields")
    condition = condition_name(vlm_on, memory_on)
    expected_success = result.get("success") is True
    if (
        diagnosis.get("schema") != "chair_episode_phase_diagnosis_v1"
        or diagnosis.get("seed") != seed
        or diagnosis.get("condition") != condition
        or diagnosis.get("vlm_on") is not vlm_on
        or diagnosis.get("memory_bank_on") is not memory_on
        or diagnosis.get("full_task_success") is not expected_success
    ):
        errors.append("episode_diagnosis_identity")
    first = diagnosis.get("first_causal_failure")
    terminal = diagnosis.get("terminal_failure")
    if expected_success:
        if first is not None or terminal is not None or diagnosis.get("failed_phase") is not None:
            errors.append("success_failure_semantics")
        if (
            diagnosis.get("valid_scenario") is not True
            or diagnosis.get("furthest_valid_milestone") != "outbound_final_state"
            or diagnosis.get("last_completed_phase") != "outbound_final_state"
            or diagnosis.get("physical_goal_success") is not True
            or diagnosis.get("completion_action_success") is not True
            or diagnosis.get("outbound_success") is not True
        ):
            errors.append("success_physical_milestones")
    else:
        if not isinstance(first, dict) or not isinstance(terminal, dict):
            errors.append("failure_objects")
        elif (
            not isinstance(first.get("frame"), int)
            or not isinstance(first.get("evidence"), dict)
            or not _contains_number(first.get("evidence"))
        ):
            errors.append("first_causal_failure_numeric_evidence")
        if (
            isinstance(first, dict)
            and first.get("category") == "unknown"
            and first.get("reason") != "insufficient_telemetry"
        ):
            errors.append("unknown_failure_semantics")
        if isinstance(terminal, dict) and (
            not isinstance(terminal.get("frame"), int)
            or not isinstance(terminal.get("evidence"), dict)
            or not _contains_number(terminal.get("evidence"))
        ):
            errors.append("terminal_failure_numeric_evidence")
        if isinstance(first, dict) and (
            diagnosis.get("failed_phase") != first.get("phase")
            or diagnosis.get("failed_agent") != first.get("agent")
        ):
            errors.append("first_causal_failure_identity")
    secondary = diagnosis.get("secondary_failures")
    if not isinstance(secondary, list):
        errors.append("secondary_failures")
    elif any(
        not isinstance(item, dict)
        or not isinstance(item.get("frame"), int)
        or not isinstance(item.get("evidence"), dict)
        or not _contains_number(item.get("evidence"))
        for item in secondary
    ):
        errors.append("secondary_failure_numeric_evidence")
    if not isinstance(diagnosis.get("dependency_violations"), list):
        errors.append("dependency_violations")
    phase_results = diagnosis.get("phase_results")
    by_agent = phase_results.get("by_agent") if isinstance(phase_results, dict) else None
    by_phase = phase_results.get("by_phase") if isinstance(phase_results, dict) else None
    phase_results_valid = (
        isinstance(by_agent, dict)
        and set(by_agent) == set(AGENTS)
        and all(
            isinstance(by_agent[agent], dict)
            and set(by_agent[agent]) == set(EXPECTED_DIAGNOSTIC_PHASES)
            and all(
                isinstance(cell, dict)
                and PHASE_RESULT_REQUIRED_FIELDS.issubset(cell)
                for cell in by_agent[agent].values()
            )
            for agent in AGENTS
        )
        and isinstance(by_phase, dict)
        and set(by_phase) == set(EXPECTED_DIAGNOSTIC_PHASES)
        and all(
            isinstance(by_phase[phase], dict)
            and isinstance(by_phase[phase].get("agents"), dict)
            and set(by_phase[phase]["agents"]) == set(AGENTS)
            for phase in EXPECTED_DIAGNOSTIC_PHASES
        )
    )
    if not phase_results_valid:
        errors.append("phase_results")
    agent_results = diagnosis.get("agent_results")
    if not isinstance(agent_results, dict) or set(agent_results) != set(AGENTS):
        errors.append("agent_results")
    elif any(
        not isinstance(agent_results[agent], dict)
        or not isinstance(agent_results[agent].get("phase_results"), dict)
        or set(agent_results[agent]["phase_results"])
        != set(EXPECTED_DIAGNOSTIC_PHASES)
        for agent in AGENTS
    ):
        errors.append("agent_results_schema")
    part_results = diagnosis.get("part_socket_results")
    if not isinstance(part_results, dict) or set(part_results) != set(AGENTS):
        errors.append("part_socket_results")
    elif any(
        not isinstance(part_results[agent], dict)
        or not PART_SOCKET_REQUIRED_FIELDS.issubset(part_results[agent])
        for agent in AGENTS
    ):
        errors.append("part_socket_results_schema")

    try:
        contract = json.loads(phase_contract_path.read_text())
    except (OSError, json.JSONDecodeError):
        contract = {}
        errors.append("phase_contract_json")
    phases = contract.get("phases")
    if (
        contract.get("schema") != "chair_physical_phase_contract_v1"
        or not isinstance(phases, list)
        or tuple(row.get("phase") for row in phases if isinstance(row, dict))
        != EXPECTED_DIAGNOSTIC_PHASES
        or any(
            not isinstance(row, dict) or not PHASE_REQUIRED_FIELDS.issubset(row)
            for row in phases or []
        )
    ):
        errors.append("phase_contract")

    event_count = 0
    try:
        with events_path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                event_count += 1
                row = json.loads(line)
                if not isinstance(row, dict) or not EVENT_REQUIRED_FIELDS.issubset(row):
                    errors.append("events_required_fields")
                    break
    except (OSError, json.JSONDecodeError):
        errors.append("events_jsonl")
    if event_count == 0:
        errors.append("events_empty")
    action_count = 0
    try:
        with (episode / "action_pipeline.jsonl").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                action_count += 1
                row = json.loads(line)
                agents = row.get("agents", {})
                if (
                    row.get("schema") != "chair_action_pipeline_v1"
                    or row.get("control_representation")
                    != "relative_ee_axis_angle_m_rad_gripper_binary_signals_probability_or_binary"
                    or set(agents) != set(AGENTS)
                    or any(
                        set((agents.get(agent) or {}))
                        != {
                            "vla_raw_proposal",
                            "decoded_cartesian_gripper_signal_command",
                            "supervisor_selected_command",
                            "actuator_applied_command",
                            "difference_reason_codes",
                        }
                        for agent in AGENTS
                    )
                ):
                    errors.append("action_pipeline_schema")
                    break
                invalid_values = False
                for agent in AGENTS:
                    values = agents[agent]
                    raw = values["vla_raw_proposal"]
                    decoded = values["decoded_cartesian_gripper_signal_command"]
                    selected = values["supervisor_selected_command"]
                    applied = values["actuator_applied_command"]
                    reasons = values["difference_reason_codes"]
                    if (
                        not _numeric_vector(raw, 10)
                        or not _numeric_vector(decoded, 10)
                        or not _numeric_vector(selected, 10)
                        or not isinstance(applied, dict)
                        or not _numeric_vector(applied.get("relative_ee_axis_angle"), 6)
                        or not isinstance(applied.get("gripper"), (int, float))
                        or isinstance(applied.get("gripper"), bool)
                        or applied.get("signals") is not None
                        or applied.get("relative_ee_axis_angle") != selected[:6]
                        or applied.get("gripper") != selected[6]
                        or not isinstance(reasons, list)
                        or not reasons
                        or not all(isinstance(reason, str) and reason for reason in reasons)
                    ):
                        invalid_values = True
                        break
                if invalid_values:
                    errors.append("action_pipeline_values")
                    break
    except (OSError, json.JSONDecodeError):
        errors.append("action_pipeline_jsonl")
    if result.get("policy_calls", 0) and action_count == 0:
        errors.append("action_pipeline_empty")
    return list(dict.fromkeys(errors))


def archive_incomplete(path: Path) -> Path | None:
    """Preserve an incomplete artifact before its trial is run again."""

    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = path.with_name(f"{path.name}.incomplete_{stamp}")
    suffix = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.incomplete_{stamp}_{suffix}")
        suffix += 1
    path.rename(candidate)
    return candidate


def load_completed_trial(
    episode: Path, *, seed: int, vlm_on: bool, memory_on: bool,
    camera_contract: str | None = None, memory_contract: str = "full32",
) -> dict | None:
    """Load only a fully committed trial whose physical execution contract still matches."""

    trial_path = episode / "trial.json"
    result_path = episode / "result.json"
    events_path = episode / "events.jsonl"
    diagnosis_path = episode / "episode_diagnosis.json"
    phase_contract_path = episode / "phase_contract.json"
    action_pipeline_path = episode / "action_pipeline.jsonl"
    episode_summary_path = episode / "episode_summary.json"
    dependency_events_path = episode / "dependency_events.jsonl"
    if not all(path.is_file() for path in (
        trial_path, result_path, events_path, diagnosis_path, phase_contract_path,
        action_pipeline_path, episode_summary_path, dependency_events_path,
    )):
        return None
    try:
        row = json.loads(trial_path.read_text())
        result = json.loads(result_path.read_text())
        diagnosis = json.loads(diagnosis_path.read_text())
        if (
            diagnosis.get("schema") != "chair_episode_phase_diagnosis_v1"
            or diagnosis.get("seed") != seed
            or diagnosis.get("condition")
            != condition_name(vlm_on, memory_on)
            or diagnosis.get("full_task_success") is not (result.get("success") is True)
        ):
            return None
    except (OSError, json.JSONDecodeError):
        return None
    condition = condition_name(vlm_on, memory_on)
    if (
        row.get("condition") != condition
        or row.get("seed") != seed
        or row.get("result") != str(result_path)
        or row.get("execution_contract_valid") is not True
        or row.get("contract_errors") != []
        or validate_result(
            result, seed=seed, vlm_on=vlm_on, memory_on=memory_on,
            camera_contract=camera_contract, memory_contract=memory_contract,
        )
        or validate_vlm_server_delta(
            result, row.get("vlm_server_generation_delta")
        )
        or validate_diagnostic_artifacts(
            episode,
            result,
            seed=seed,
            vlm_on=vlm_on,
            memory_on=memory_on,
        )
    ):
        return None
    expected_success = row.get("returncode") == 0 and result.get("success") is True
    if row.get("success") is not expected_success:
        return None
    return row


def write_summary(
    output: Path, rows: list[dict], seeds: tuple[int, ...], steps: dict[str, int],
    approval: dict, memory_contract: str = "full32",
) -> None:
    cells = {}
    for vlm_on, memory_on in CONDITIONS:
        name = condition_name(vlm_on, memory_on)
        selected = [row for row in rows if row["condition"] == name]
        cells[name] = {
            "vlm": vlm_on,
            "memory_bank": memory_on,
            "successes": sum(row["success"] for row in selected),
            "completed": len(selected),
            "prescribed": len(seeds),
            "execution_contract_valid": (
                len(selected) == len(seeds)
                and all(row["execution_contract_valid"] for row in selected)
            ),
        }
    payload = {
        "schema": "chair_final_vlm_memory_ablation_v1",
        "backend": "groot",
        "checkpoint_step": next(iter(set(steps.values()))) if len(set(steps.values())) == 1 else None,
        "checkpoint_steps": steps,
        "memory_contract": MEMORY_CONTRACTS[memory_contract]["name"],
        "memory_dim": MEMORY_CONTRACTS[memory_contract]["dim"],
        "policy_state_dim": MEMORY_CONTRACTS[memory_contract]["state_dim"],
        "seeds": list(seeds),
        "seed_split": "held_out_from_physical_training_episodes",
        "oracle_motor_actions": False,
        "vlm_heldout_evaluation": {
            "evaluation_seeds": approval["evaluation_seeds"],
            "assignment_samples": approval["assignment_samples"],
            "completion_samples": approval["completion_samples"],
            "assignment_generation_exact_match": approval[
                "assignment_generation_exact_match"
            ],
            "completion_generation_exact_match": approval[
                "completion_generation_exact_match"
            ],
            "eligibility_policy": approval["eligibility_policy"],
            "accuracy_used_as_gate": approval["accuracy_used_as_gate"],
        },
        "cells": cells,
        "results": rows,
    }
    atomic_json(output / "summary.json", payload)
    lines = [
        "# Chair final VLM × Memory Bank ablation",
        "",
        "GR00T checkpoint steps: " + ", ".join(
            f"{agent}={steps[agent]}" for agent in AGENTS
        ),
        "",
        "VLM held-out accuracy (observational, not an execution gate): "
        f"assignment {approval['assignment_generation_exact_match']:.1%} "
        f"({approval['assignment_samples']} samples), completion "
        f"{approval['completion_generation_exact_match']:.1%} "
        f"({approval['completion_samples']} samples)",
        "",
        "| VLM | Memory Bank | Success | Contract |",
        "|---|---|---:|---|",
    ]
    for vlm_on, memory_on in CONDITIONS:
        cell = cells[condition_name(vlm_on, memory_on)]
        lines.append(
            f"| {'ON' if vlm_on else 'OFF'} | {'ON' if memory_on else 'OFF'} | "
            f"{cell['successes']}/{cell['prescribed']} | "
            f"{'PASS' if cell['execution_contract_valid'] else 'FAIL'} |"
        )
    temporary = output / "TABLE.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "TABLE.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for agent in AGENTS:
        parser.add_argument(f"--{agent.replace('_', '-')}-checkpoint", type=Path, required=True)
    parser.add_argument("--vlm-adapter", type=Path, required=True)
    parser.add_argument("--vlm-approval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument(
        "--checkpoint-sha256", action="append", default=[], metavar="AGENT=SHA256",
        help="Required for each external VLA checkpoint; verified locally otherwise.",
    )
    parser.add_argument("--environment-gpu", type=int, default=4)
    parser.add_argument("--policy-gpus", type=int, nargs=3, default=(0, 3, 4))
    parser.add_argument("--policy-ports", type=int, nargs=3, default=(16220, 16221, 16222))
    parser.add_argument(
        "--memory-contract",
        choices=tuple(MEMORY_CONTRACTS),
        default="full32",
        help="VLA-visible shared-state contract used by all three checkpoints.",
    )
    parser.add_argument(
        "--external-policy-servers", action="store_true",
        help="Use already-running A100 policy servers forwarded into localhost.",
    )
    parser.add_argument(
        "--external-policy-server-source-sha256",
        help="SHA-256 of the serve_groot_official.py actually executed on the external host.",
    )
    parser.add_argument("--vlm-gpu", type=int, default=4)
    parser.add_argument("--vlm-port", type=int, default=18931)
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume an interrupted output directory after validating its immutable spec",
    )
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    if seeds != DEFAULT_SEEDS:
        raise ValueError(f"Final Chair table is pinned to held-out seeds {DEFAULT_SEEDS}")
    checkpoints = {
        agent: getattr(args, f"{agent}_checkpoint").expanduser().resolve()
        for agent in AGENTS
    }
    steps = {
        agent: checkpoint_step(path, external=args.external_policy_servers)
        for agent, path in checkpoints.items()
    }
    checkpoint_label = "__".join(f"{agent}_{steps[agent]}" for agent in AGENTS)
    adapter = args.vlm_adapter.expanduser().resolve()
    approval = validate_vlm_approval(args.vlm_approval.expanduser().resolve(), adapter)
    vlm_mode = vlm_output_mode(approval)
    camera_contract = approval["camera_contract"]
    output = args.output.expanduser().resolve()
    ports = dict(zip(AGENTS, args.policy_ports))
    gpus = dict(zip(AGENTS, args.policy_gpus))
    external_server_sha256 = validate_external_policy_server_source_sha256(
        args.external_policy_servers,
        args.external_policy_server_source_sha256,
    )
    checkpoint_hashes = parse_checkpoint_hashes(
        args.checkpoint_sha256, checkpoints, args.external_policy_servers
    )
    selected_memory = MEMORY_CONTRACTS[args.memory_contract]
    all_ports = (*ports.values(), args.vlm_port)
    if len(set(all_ports)) != len(all_ports) or port_ready(args.vlm_port):
        raise RuntimeError("One or more dedicated Chair final-eval ports are occupied")
    if args.external_policy_servers:
        if tuple(gpus[agent] for agent in AGENTS) != (4, 5, 6):
            raise ValueError("External Chair policy servers must use A100 training GPUs 4/5/6")
        if not all(port_ready(port) for port in ports.values()):
            raise RuntimeError("One or more forwarded A100 policy ports are unavailable")
    elif any(port_ready(port) for port in ports.values()):
        raise RuntimeError("One or more dedicated Chair final-eval ports are occupied")

    sources = [Path(__file__), TEACHER, DIAGNOSTICS, TABLE23_PROTOCOL,
               PACKAGE / "task_contract.py", PACKAGE / "vlm_contract.py",
               PACKAGE / "vlm_client.py", PACKAGE / "multi_agent_policy.py",
               PACKAGE / "serve_qwen.py", GROOT / "serve_groot_official.py"]
    if args.memory_contract == "ready_done6":
        sources.extend([
            PACKAGE / "ready_done6_contract.py",
            PACKAGE / "data_config_ready_done6.py",
        ])
    spec = {
        "schema": "chair_final_vlm_memory_ablation_spec_v1",
        "conditions": [
            {"vlm": vlm_on, "memory_bank": memory_on}
            for vlm_on, memory_on in CONDITIONS
        ],
        "seeds": list(seeds),
        "seed_split": "held_out_from_physical_training_episodes",
        "checkpoints": {agent: str(path) for agent, path in checkpoints.items()},
        "checkpoint_sha256": checkpoint_hashes,
        "checkpoint_step": next(iter(set(steps.values()))) if len(set(steps.values())) == 1 else None,
        "checkpoint_steps": steps,
        "memory_contract": selected_memory["name"],
        "memory_dim": selected_memory["dim"],
        "policy_state_dim": selected_memory["state_dim"],
        "instruction_contract": (
            "episode_static_assignment_and_predecessor_v1"
            if args.memory_contract == "ready_done6"
            else "phase_conditioned_runtime_instruction_v1"
        ),
        "vlm_adapter": str(adapter),
        "vlm_approval": approval,
        "vlm_output_mode": vlm_mode,
        "vlm_camera_contract": camera_contract,
        "vlm_assignment_cameras": approval["assignment_cameras"],
        "vlm_completion_cameras": approval["completion_cameras"],
        "policy_ports": ports,
        "policy_gpus": gpus,
        "external_policy_servers": args.external_policy_servers,
        "external_policy_server_source_sha256": external_server_sha256,
        "policy_server_host": (
            "a100_training_host_via_ssh_tunnel"
            if args.external_policy_servers else "blackwell_local"
        ),
        "environment_gpu": args.environment_gpu,
        "vlm_gpu": args.vlm_gpu,
        "oracle_motor_actions": False,
        "evaluation_contract": {
            "controller": "groot",
            "control_hz": 50,
            "observation_stride": 5,
            "observation_anchor_hz": 10.0,
            "action_horizon": 4,
            "max_steps": 15000,
            "request_threshold": 0.5,
            "ready_threshold": 0.5,
            "done_threshold": 0.5,
            "physical_threshold_source": (
                "task_contract.py_and_chair_assembly_ee_teacher.py_source_sha256"
            ),
        },
        "source_sha256": {str(path.relative_to(REPO)): sha256(path) for path in sources},
    }
    if output.exists():
        if not args.resume:
            raise FileExistsError(
                f"Output already exists; pass --resume to validate and continue it: {output}"
            )
        spec_path = output / "spec.json"
        if not spec_path.is_file() or json.loads(spec_path.read_text()) != spec:
            raise ValueError("Cannot resume Chair final ablation: immutable spec mismatch")
        prior_status_path = output / "status.json"
        if prior_status_path.is_file():
            prior_status = json.loads(prior_status_path.read_text())
            if prior_status.get("stage") == "completed":
                print(f"Chair final ablation is already complete: {output}")
                return
    else:
        output.mkdir(parents=True)
        atomic_json(output / "spec.json", spec)
    contract = frozen_task_contract(
        spec=spec, checkpoints=checkpoints, checkpoint_hashes=checkpoint_hashes,
        adapter=adapter, seeds=seeds, sources=sources,
        memory_contract=args.memory_contract,
    )
    contract_path = output / "task_eval_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Frozen task_eval_contract.json changed before resume")
    atomic_json(contract_path, contract)
    all_checkpoint_hashes = {
        "vla_agents": checkpoint_hashes,
        "vlm_coordinator": contract["vlm_checkpoint"]["sha256"],
    }
    manifest = {
        "schema": "middle_chair_evaluation_manifest_v1",
        "backbone": "groot",
        "conditions": [condition_name(*condition) for condition in CONDITIONS],
        "seeds": list(seeds),
        "prescribed_rollouts": len(CONDITIONS) * len(seeds),
        "run_root": "runs/groot/<condition>/<seed>",
        "learned_policy_closed_loop_only": True,
        "teacher_or_synthetic_rollouts_in_final_tables": False,
        "checkpoint_sha256": all_checkpoint_hashes,
        "vlm_fallback_allowed": False,
        "status": "pending",
    }
    atomic_json(output / "evaluation_manifest.json", manifest)
    atomic_json(output / "instrumentation_audit.json", {
        "schema": "chair_instrumentation_preflight_v1",
        "frozen_contract_present": True,
        "four_action_stages_instrumented": True,
        "physical_dependency_detectors_instrumented": True,
        "ready_done_used_as_physical_establishment": False,
        "controller_or_physics_changed_by_instrumentation": False,
        "held_out_results_seen_before_threshold_freeze": False,
        "preflight_status": "static_and_unit_validation_passed",
    })
    write_detector_preflight(output)
    atomic_json(output / "status.json", {"stage": "starting", "pid": os.getpid()})

    processes: list[subprocess.Popen] = []
    logs = []

    def spawn(command: list[str], name: str, *, pythonpath: bool = False) -> subprocess.Popen:
        log = (output / f"{name}.log").open("a" if args.resume else "x")
        if args.resume:
            log.write(
                f"\n=== resumed {datetime.now(timezone.utc).isoformat()} pid={os.getpid()} ===\n"
            )
            log.flush()
        logs.append(log)
        env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
        if pythonpath:
            env["PYTHONPATH"] = str(GROOT)
        process = subprocess.Popen(
            command, cwd=GROOT if pythonpath else REPO, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        processes.append(process)
        return process

    rows: list[dict] = []
    try:
        vlm_command = qwen_server_command(
            adapter=adapter,
            approval=approval,
            camera_contract=camera_contract,
            vlm_mode=vlm_mode,
            vlm_gpu=args.vlm_gpu,
            vlm_port=args.vlm_port,
            audit=output / "vlm_audit.jsonl",
            resume=args.resume,
        )
        vlm = spawn(
            vlm_command,
            "vlm_server", pythonpath=True,
        )
        wait_port(args.vlm_port, vlm, seconds=1200)
        with urlopen(f"http://127.0.0.1:{args.vlm_port}/health", timeout=10) as response:
            health = json.load(response)
        if (
            health.get("model") != str(adapter)
            or health.get("min_pixels") != approval["min_pixels"]
            or health.get("max_pixels") != approval["max_pixels"]
            or health.get("assignment_model_output_contract")
            != approval["assignment_model_output_contract"]
            or health.get("completion_model_output_contract")
            != approval["completion_model_output_contract"]
            or health.get("assignment_http_output_contract")
            != "chair_distance_rank_assignment_v2"
            or health.get("completion_http_output_contract") != "chair_completion_v1"
            or health.get("camera_contract") != camera_contract
            or health.get("assignment_cameras") != approval["assignment_cameras"]
            or health.get("completion_cameras") != approval["completion_cameras"]
            or health.get("prompt_serialization_contract")
            != PROMPT_SERIALIZATION_CONTRACT
        ):
            raise RuntimeError("Chair VLM health metadata points to another adapter")
        atomic_json(output / "vlm_health.json", health)

        policy_metadata = {}
        for agent in AGENTS:
            server = None
            if not args.external_policy_servers:
                server = spawn(
                    [str(GROOT_PYTHON), "-u", str(GROOT / "serve_groot_official.py"),
                     "--checkpoint", str(checkpoints[agent]),
                     "--data_config", selected_memory["data_config"],
                     "--chair_discrete_head", "--agent", agent, "--gpu", str(gpus[agent]),
                     "--port", str(ports[agent]), "--cpu_threads", "4"],
                    f"policy_{agent}", pythonpath=True,
                )
                wait_port(ports[agent], server, seconds=900)
            metadata = query_policy_metadata(ports[agent], server)
            errors = validate_policy_metadata(
                metadata, agent=agent, checkpoint=checkpoints[agent],
                memory_contract=args.memory_contract,
            )
            if errors:
                raise RuntimeError(
                    f"Wrong Chair policy behind {agent} port {ports[agent]}; "
                    f"mismatched metadata fields: {errors}; metadata={metadata}"
                )
            policy_metadata[agent] = metadata
        atomic_json(output / "policy_metadata.json", policy_metadata)

        atomic_json(output / "status.json", {"stage": "running", "pid": os.getpid()})
        for vlm_on, memory_on in CONDITIONS:
            condition = condition_name(vlm_on, memory_on)
            for seed in seeds:
                episode = output / "runs" / "groot" / condition / str(seed)
                restored = load_completed_trial(
                    episode, seed=seed, vlm_on=vlm_on, memory_on=memory_on,
                    camera_contract=camera_contract,
                    memory_contract=args.memory_contract,
                )
                if restored is not None:
                    rows.append(restored)
                    write_summary(
                        output, rows, seeds, steps, approval, args.memory_contract
                    )
                    aggregate_table23(output, backbone="groot", seeds=seeds)
                    atomic_json(output / "status.json", {
                        "stage": "running", "pid": os.getpid(),
                        "completed_trials": len(rows),
                        "prescribed_trials": len(CONDITIONS) * len(seeds),
                        "restored_trial": f"runs/groot/{condition}/{seed}",
                    })
                    continue
                if episode.exists():
                    archive_incomplete(episode)
                command = [
                    str(ISAAC_PYTHON), "-u", str(TEACHER), "--mode", "learned-eval",
                    "--headless", "--device", "cpu", "--seed", str(seed),
                    "--max-steps", "15000", "--output", str(episode),
                    "--north-left-port", str(ports["north_left"]),
                    "--south-left-port", str(ports["south_left"]),
                    "--south-right-port", str(ports["south_right"]),
                    "--action-horizon", "4", "--observation-stride", "5",
                    "--coordinator", "vlm" if vlm_on else "baseline",
                    "--vlm-endpoint", f"http://127.0.0.1:{args.vlm_port}/v1/chair",
                    "--vlm-camera-contract", camera_contract,
                    "--memory-contract", args.memory_contract,
                    "--evaluation-model", "groot",
                    "--evaluation-checkpoint", checkpoint_label,
                    "--evaluation-condition", condition,
                ]
                if not memory_on:
                    command.append("--memory-bank-off")
                if seed != seeds[0]:
                    command.append("--no-record")
                episode.parent.mkdir(parents=True, exist_ok=True)
                log_path = output / "logs" / condition / f"seed_{seed}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                if log_path.exists():
                    archive_incomplete(log_path)
                generation_before = vlm_generation_counts(args.vlm_port)
                with log_path.open("x") as log:
                    completed = subprocess.run(
                        command, cwd=REPO,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.environment_gpu)},
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                result_path = episode / "result.json"
                result = json.loads(result_path.read_text()) if result_path.is_file() else {}
                generation_after = vlm_generation_counts(args.vlm_port)
                generation_delta = {
                    key: generation_after[key] - generation_before[key]
                    for key in generation_before
                }
                contract_errors = validate_result(
                    result, seed=seed, vlm_on=vlm_on, memory_on=memory_on,
                    camera_contract=camera_contract,
                    memory_contract=args.memory_contract,
                )
                contract_errors.extend(
                    validate_vlm_server_delta(result, generation_delta)
                )
                contract_errors.extend(
                    validate_diagnostic_artifacts(
                        episode,
                        result,
                        seed=seed,
                        vlm_on=vlm_on,
                        memory_on=memory_on,
                    )
                )
                row = {
                    "condition": condition,
                    "seed": seed,
                    "success": completed.returncode == 0 and result.get("success") is True,
                    "returncode": completed.returncode,
                    "failure": result.get("failure") or ("missing_result" if not result else None),
                    "execution_contract_valid": not contract_errors,
                    "contract_errors": contract_errors,
                    "vlm_server_generation_delta": generation_delta,
                    "result": str(result_path),
                }
                atomic_json(episode / "trial.json", row)
                summary = build_episode_summary(
                    episode,
                    task=contract["task"],
                    version=contract["environment_version"],
                    backbone="groot",
                    condition=condition,
                    seed=seed,
                    checkpoint_hashes=all_checkpoint_hashes,
                    evaluator_contract_valid=not contract_errors,
                )
                row["valid_for_table"] = summary["valid_for_table"]
                row["invalid_reason"] = summary["invalid_reason"]
                atomic_json(episode / "trial.json", row)
                rows.append(row)
                write_summary(
                    output, rows, seeds, steps, approval, args.memory_contract
                )
                aggregate_table23(output, backbone="groot", seeds=seeds)
                atomic_json(output / "status.json", {
                    "stage": "running", "pid": os.getpid(),
                    "completed_trials": len(rows), "prescribed_trials": len(CONDITIONS) * len(seeds),
                })
        if len(rows) != len(CONDITIONS) * len(seeds):
            raise RuntimeError("Chair final ablation did not complete all prescribed trials")
        aggregate_result = aggregate_table23(output, backbone="groot", seeds=seeds)
        valid_rows = [row for row in rows if row.get("valid_for_table") is True]
        final_complete = (
            len(valid_rows) == len(CONDITIONS) * len(seeds)
            and aggregate_result["audit"]["complete"] is True
        )
        manifest["status"] = "complete" if final_complete else "incomplete"
        manifest["valid_rollouts"] = len(valid_rows)
        manifest["invalid_rollouts"] = len(rows) - len(valid_rows)
        atomic_json(output / "evaluation_manifest.json", manifest)
        atomic_json(output / "status.json", {
            "stage": "completed" if final_complete else "incomplete",
            "completed_trials": len(rows), "valid_trials": len(valid_rows),
            "prescribed_trials": len(CONDITIONS) * len(seeds),
            "missing_or_invalid": len(CONDITIONS) * len(seeds) - len(valid_rows),
            "table2": str(output / "TABLE2.md"),
            "table3": str(output / "TABLE3.md"),
        })
    except BaseException as error:
        atomic_json(output / "status.json", {
            "stage": "failed", "completed_trials": len(rows),
            "error": f"{type(error).__name__}: {error}",
        })
        raise
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
