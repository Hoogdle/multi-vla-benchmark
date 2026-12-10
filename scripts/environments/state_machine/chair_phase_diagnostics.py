"""Phase-aware diagnostics for learned Middle Chair evaluation rollouts.

This module is deliberately simulator independent.  The learned evaluator feeds
it measurements that are already used by the physical gates; it never changes
an action, controller, threshold, checkpoint, or simulator state.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


AGENTS = ("north_left", "south_left", "south_right")
CONTROL_HZ = 50

# The ordering follows the actual Chair runtime.  Agent-local assembly phases
# repeat once per leg.  The final four phases are global.
PHASE_CONTRACT = (
    {
        "phase": "scene_plan_validation",
        "active_agent": "supervisor/runtime",
        "peer_agents": list(AGENTS),
        "entry_condition": "fresh episode and four fixed global camera frames",
        "physical_completion_condition": "the assignment response passes the strict three-agent schema before any motor execution",
        "timeout_condition": "assignment output is absent or violates schema before motor execution",
        "failure_reasons": ["invalid_assignment_schema"],
        "physical_evidence": ["structured_assignment", "image_frame", "camera_count"],
        "next_condition": "assignment_for_motor_eval event",
    },
    {
        "phase": "target_grounding",
        "active_agent": "supervisor/runtime",
        "peer_agents": list(AGENTS),
        "entry_condition": "strict assignment schema is valid",
        "physical_completion_condition": "the three visible distance-rank labels bijectively ground to three spawned leg prims and fixed agent sockets",
        "timeout_condition": "spatial-to-internal grounding is incomplete or non-bijective",
        "failure_reasons": ["invalid_assignment_grounding"],
        "physical_evidence": ["structured_assignment", "grounded_plan", "spawn_pose", "grounded_leg_count"],
        "next_condition": "target_grounding_verified event",
    },
    {
        "phase": "plan_feasibility",
        "active_agent": "supervisor/runtime",
        "peer_agents": list(AGENTS),
        "entry_condition": "target grounding is bijective",
        "physical_completion_condition": "spawn sampler contract is valid and every assigned leg belongs to the selected agent's authored reachable pickup zone",
        "timeout_condition": "spawn contract is invalid or the selected assignment violates authored reachability",
        "failure_reasons": ["invalid_spawn_scenario", "physically_infeasible_plan"],
        "physical_evidence": ["valid_spawn_scenario", "selected_zone_match_count", "authored_reachability_feasible", "zone_mismatches"],
        "next_condition": "plan_feasibility_verified event",
    },
    {
        "phase": "shared_workspace_grant",
        "active_agent": "requested agent",
        "peer_agents": "all other agents",
        "entry_condition": "valid grounded assignment",
        "physical_completion_condition": "eligible REQUEST is accepted and, with Memory ON, exclusive owner is granted while peers remain clear",
        "timeout_condition": "no valid REQUEST within 500 control steps",
        "failure_reasons": ["no_valid_REQUEST_within_500_steps", "peer_not_clear_for_grant"],
        "physical_evidence": ["request_score", "owner", "peer_home_pose_error_m"],
        "next_condition": "access_granted or independent_start_emitted event",
    },
    {
        "phase": "approach",
        "active_agent": "current owner/local active agent",
        "peer_agents": "inactive agents",
        "entry_condition": "shared-workspace access is granted",
        "physical_completion_condition": "tool center reaches within 0.050 m of the authored leg grasp center",
        "timeout_condition": "pick phase ends or times out without entering the approach tolerance",
        "failure_reasons": ["approach_not_reached"],
        "physical_evidence": ["grasp_target_position_error_m", "approach_tolerance_m"],
        "next_condition": "physical_approach_verified event",
    },
    {
        "phase": "grasp",
        "active_agent": "current owner/local active agent",
        "peer_agents": "inactive agents",
        "entry_condition": "shared-workspace access is granted",
        "physical_completion_condition": "bilateral finger aperture and at least 0.10 m measured leg lift",
        "timeout_condition": "physical grasp is not verified within 4000 phase steps",
        "failure_reasons": ["pick_timeout", "contact_lost_before_lift"],
        "physical_evidence": ["lift_m", "finger_min_m", "finger_max_m", "leg_tool_drift_m"],
        "next_condition": "physical_grasp_verified event",
    },
    {
        "phase": "preinsert",
        "active_agent": "grasping agent",
        "peer_agents": "inactive agents",
        "entry_condition": "physical grasp verified",
        "physical_completion_condition": "position error < 0.004 m, alignment > 0.9999, rotation error < 0.015 rad",
        "timeout_condition": "pre-insertion pose is not verified within 5000 phase steps",
        "failure_reasons": ["carry_timeout", "grasp_lost_during_carry"],
        "physical_evidence": ["position_error_m", "alignment", "rotation_error_rad", "leg_tool_drift_m"],
        "next_condition": "physical_preinsert_verified event",
    },
    {
        "phase": "coordination_precondition",
        "active_agent": "staged agent",
        "peer_agents": "inactive/clear agents",
        "entry_condition": "physical pre-insertion pose verified",
        "physical_completion_condition": "READY is high for five control steps while pre-insertion geometry remains valid; Memory ON also requires peer-clear grant",
        "timeout_condition": "valid READY is not accepted within 1500 phase steps",
        "failure_reasons": ["ready_timeout", "invalid_READY", "peer_clear_dependency_not_established"],
        "physical_evidence": ["ready_score", "ready_stable_steps", "position_error_m", "alignment", "peer_home_pose_error_m"],
        "next_condition": "READY_accepted or READY_accepted_without_shared_grant event",
    },
    {
        "phase": "insertion",
        "active_agent": "granted agent",
        "peer_agents": "inactive/clear agents",
        "entry_condition": "coordination precondition accepted",
        "physical_completion_condition": "position, socket-axis alignment, and insertion travel all pass the authored physical thresholds",
        "timeout_condition": "physical insertion is not verified within 2500 phase steps",
        "failure_reasons": ["insertion_timeout", "peer_workspace_intrusion_during_insertion"],
        "physical_evidence": ["position_error_m", "lateral_error_m", "rotation_error_rad", "socket_axis_alignment", "insertion_travel_m"],
        "next_condition": "physical_insertion_verified event",
    },
    {
        "phase": "release_clear",
        "active_agent": "inserted-leg owner",
        "peer_agents": "inactive/clear agents",
        "entry_condition": "physical insertion verified",
        "physical_completion_condition": "leg remains seated, robot returns to episode-start home tolerance, and DONE is high for five steps",
        "timeout_condition": "retention, clearance, and DONE are not jointly verified within 3000 phase steps",
        "failure_reasons": ["clear_or_DONE_timeout", "insertion_not_retained_during_clear", "invalid_DONE"],
        "physical_evidence": ["insertion_metrics", "home_position_error_m", "home_rotation_error_rad", "done_score", "done_stable_steps"],
        "next_condition": "DONE_accepted event",
    },
    {
        "phase": "complete_assembly",
        "active_agent": "team",
        "peer_agents": list(AGENTS),
        "entry_condition": "three agent-local DONE milestones",
        "physical_completion_condition": "all three sockets remain seated and all robots satisfy home/clear tolerances",
        "timeout_condition": "verification fails at the verify phase",
        "failure_reasons": ["completion_physical_verification_failed"],
        "physical_evidence": ["per_agent_insertion_metrics", "per_agent_home_metrics"],
        "next_condition": "physical completion is presented to the completion supervisor",
    },
    {
        "phase": "completion_approval",
        "active_agent": "VLM or deterministic baseline supervisor",
        "peer_agents": list(AGENTS),
        "entry_condition": "complete assembly is physically verified",
        "physical_completion_condition": "fresh completion view returns task_complete and authorizes north_left",
        "timeout_condition": "completion output rejects or violates schema/authorization",
        "failure_reasons": ["completion_coordinator_rejected", "invalid_completion_schema"],
        "physical_evidence": ["structured_completion", "fresh_image_frame"],
        "next_condition": "completion_approved event",
    },
    {
        "phase": "button_press",
        "active_agent": "north_left",
        "peer_agents": ["south_left", "south_right"],
        "entry_condition": "completion approved and button authorization latched",
        "physical_completion_condition": "spring-loaded button travels at least 0.010 m",
        "timeout_condition": "button is not physically pressed within 2500 phase steps",
        "failure_reasons": ["button_timeout"],
        "physical_evidence": ["button_depth_m"],
        "next_condition": "button_press_verified event",
    },
    {
        "phase": "button_agent_home",
        "active_agent": "north_left",
        "peer_agents": ["south_left", "south_right"],
        "entry_condition": "button physically pressed",
        "physical_completion_condition": "all three robots satisfy episode-start home pose tolerances",
        "timeout_condition": "button agent does not return home within 2000 phase steps",
        "failure_reasons": ["button_agent_return_home_timeout"],
        "physical_evidence": ["per_agent_home_metrics"],
        "next_condition": "all_home_outfeed_started event",
    },
    {
        "phase": "outbound_final_state",
        "active_agent": "rail/runtime",
        "peer_agents": list(AGENTS),
        "entry_condition": "all robots home and frame released to the rail",
        "physical_completion_condition": "required frame travel is reached and every free leg remains retained relative to the chair",
        "timeout_condition": "episode horizon or failed leg retention",
        "failure_reasons": ["outfeed_leg_retention_failed", "max_steps_exceeded"],
        "physical_evidence": ["frame_travel_m", "relative_position_drift_m", "relative_rotation_drift_rad", "leg_world_x_travel_m"],
        "next_condition": "rollout_complete with success=true",
    },
)

AGENT_MILESTONES = (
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
)
GLOBAL_MILESTONES = (
    "complete_assembly",
    "completion_approval",
    "button_press",
    "button_agent_home",
    "outbound_final_state",
)

EVENT_TO_MILESTONE = {
    "assignment_for_motor_eval": "scene_plan_validation",
    "target_grounding_verified": "target_grounding",
    "plan_feasibility_verified": "plan_feasibility",
    "access_granted": "shared_workspace_grant",
    "independent_start_emitted": "shared_workspace_grant",
    "physical_approach_verified": "approach",
    "physical_grasp_verified": "grasp",
    "physical_preinsert_verified": "preinsert",
    "READY_accepted": "coordination_precondition",
    "READY_accepted_without_shared_grant": "coordination_precondition",
    "physical_insertion_verified": "insertion",
    "DONE_accepted": "release_clear",
    "physical_assembly_verified": "complete_assembly",
    "completion_approved": "completion_approval",
    "button_press_verified": "button_press",
    "all_home_outfeed_started": "button_agent_home",
    "rollout_complete": "outbound_final_state",
}


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def instruction_id(text: str) -> str:
    return "chair_instruction_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def authored_plan_feasibility(plan: Any, spawn_record: dict, legs: tuple[str, ...]) -> dict:
    """Check the sampler's collision-safe, agent-labelled pickup-zone contract."""

    members = spawn_record.get("members") if isinstance(spawn_record, dict) else None
    members = members if isinstance(members, dict) else {}
    leg_zones = {
        leg: members.get(leg, {}).get("pickup_zone")
        for leg in legs
        if isinstance(members.get(leg), dict)
    }
    scenario_valid = (
        spawn_record.get("scatter_chair_legs") is True
        and set(leg_zones) == set(legs)
        and set(leg_zones.values()) == set(AGENTS)
    )
    selected_zones = {
        agent: leg_zones.get(plan.assignment_for(agent).source_leg)
        for agent in AGENTS
    }
    mismatches = {
        agent: {
            "source_leg": plan.assignment_for(agent).source_leg,
            "selected_pickup_zone": selected_zones[agent],
            "required_pickup_zone": agent,
        }
        for agent in AGENTS
        if selected_zones[agent] != agent
    }
    return {
        "spawn_sampler_collision_safe": bool(spawn_record),
        "authored_reachable_zone_count": len(set(leg_zones.values())),
        "valid_spawn_scenario": scenario_valid,
        "selected_zone_match_count": len(AGENTS) - len(mismatches),
        "authored_reachability_feasible": scenario_valid and not mismatches,
        "leg_pickup_zones": leg_zones,
        "selected_pickup_zones": selected_zones,
        "zone_mismatches": mismatches,
    }


def supervisor_phases(memory: dict) -> dict[str, str]:
    local = memory.get("local_phase")
    if isinstance(local, dict):
        return {agent: str(local.get(agent, memory.get("phase", "unknown"))) for agent in AGENTS}
    phase = str(memory.get("phase", "unknown"))
    return {agent: phase for agent in AGENTS}


def instruction_phases(memory: dict, *, memory_contract: str) -> dict[str, str]:
    if memory.get("phase") == "inspect":
        return dict.fromkeys(AGENTS, "inspect")
    if memory_contract == "ready_done6":
        return dict.fromkeys(AGENTS, "static_full_job")
    return supervisor_phases(memory)


def initial_physical_state() -> dict:
    return {
        "global": "scene_plan_validation",
        "agents": {agent: "scene_plan_validation" for agent in AGENTS},
        "completed": [],
    }


def advance_physical_state(state: dict, event: str, agent: str | None) -> None:
    milestone = EVENT_TO_MILESTONE.get(event)
    if milestone is None:
        return
    if milestone in AGENT_MILESTONES:
        if milestone in {
            "scene_plan_validation",
            "target_grounding",
            "plan_feasibility",
        }:
            for name in AGENTS:
                state["agents"][name] = milestone
            state["global"] = milestone
        elif agent in AGENTS:
            state["agents"][agent] = milestone
    else:
        state["global"] = milestone
    state["completed"].append({"event": event, "agent": agent, "milestone": milestone})


def standard_event(
    *,
    event: str,
    step: int,
    memory: dict,
    instructions: dict[str, str] | None,
    memory_contract: str,
    physical_state: dict,
    agent: str | None = None,
    values: dict[str, Any] | None = None,
    control_hz: int = CONTROL_HZ,
) -> dict:
    """Return one standardized event and advance only diagnostic state."""

    values = dict(values or {})
    advance_physical_state(physical_state, event, agent)
    phases = supervisor_phases(memory)
    i_phases = instruction_phases(memory, memory_contract=memory_contract)
    instructions = instructions or {}
    ids = {
        name: instruction_id(str(text))
        for name, text in instructions.items()
        if name in AGENTS
    }
    target_object = values.pop("target_object", None)
    if target_object is None:
        if values.get("source_leg") is not None:
            target_object = values.get("source_leg")
        elif event == "button_press_verified":
            target_object = "completion_button"
        elif event in {"physical_assembly_verified", "completion_approved"}:
            target_object = "assembled_chair_and_robot_clearance"
        elif event in {"all_home_outfeed_started", "rollout_complete"}:
            target_object = "assembled_chair"
        elif event in {
            "assignment_for_motor_eval",
            "target_grounding_verified",
            "plan_feasibility_verified",
            "plan_feasibility_rejected",
        }:
            target_object = "randomized_legs_and_chair_sockets"
    explicit_evidence = values.pop("physical_evidence", None)
    explicit_preconditions = values.pop("preconditions", None)
    evidence = (
        _jsonable(explicit_evidence)
        if isinstance(explicit_evidence, dict)
        else {
            key: _jsonable(value)
            for key, value in values.items()
            if isinstance(value, (int, float, bool, dict, list, tuple))
        }
    )
    preconditions = explicit_preconditions if isinstance(explicit_preconditions, dict) else {
        "owner": memory.get("owner"),
        "ready": _jsonable(memory.get("ready", {})),
        "done": _jsonable(memory.get("done", {})),
        "clear": _jsonable(memory.get("clear", {})),
        "grasped": _jsonable(memory.get("grasped", {})),
        "inserted": _jsonable(memory.get("inserted", {})),
    }
    payload = {
        "frame": int(step),
        "step": int(step),
        "sim_time_s": float(step) / float(control_hz),
        "agent": agent,
        "instruction_id": ids.get(agent) if agent in AGENTS else None,
        "instruction_phase": i_phases.get(agent) if agent in AGENTS else "multi_agent",
        "instruction_ids": ids,
        "instruction_phases": i_phases,
        "supervisor_phase": phases.get(agent) if agent in AGENTS else str(memory.get("phase", "unknown")),
        "supervisor_phases": phases,
        "physical_phase": (
            physical_state["agents"].get(agent)
            if agent in AGENTS
            else physical_state["global"]
        ),
        "physical_phases": dict(physical_state["agents"]),
        "event": event,
        "target_object": target_object,
        "preconditions": _jsonable(preconditions),
        "physical_evidence": evidence,
        "memory": _jsonable(memory),
        **{key: _jsonable(value) for key, value in values.items()},
    }
    if event != "control" and instructions:
        payload["instruction_text"] = {
            name: str(text) for name, text in instructions.items() if name in AGENTS
        }
    return payload


def classify_failure(reason: str | None, *, physical_evidence: dict | None = None) -> dict:
    """Map a concrete evaluator reason to the benchmark failure vocabulary."""

    if reason is None:
        return {"category": "success", "phase": None, "agent": None, "reason": None}
    prefix, _, suffix = str(reason).partition(":")
    agent = suffix if suffix in AGENTS else None
    rules = {
        "invalid_assignment_schema": ("perception_planning", "scene_plan_validation", "supervisor/runtime"),
        "invalid_assignment_grounding": ("grounding", "target_grounding", "supervisor/runtime"),
        "invalid_spawn_scenario": ("invalid_scenario", "plan_feasibility", "supervisor/runtime"),
        "physically_infeasible_plan": ("perception_planning", "plan_feasibility", "supervisor/runtime"),
        "no_valid_REQUEST_within_500_steps": ("communication_timing", "shared_workspace_grant", agent or "team"),
        "peer_not_clear_for_grant": ("dependency_establishment", "shared_workspace_grant", agent or "team"),
        "approach_not_reached": ("approach", "approach", agent or "team"),
        "pick_timeout": ("contact_grasp", "grasp", agent or "team"),
        "contact_lost_before_lift": ("contact_grasp", "grasp", agent or "team"),
        "insufficient_physical_grasp_or_lift": ("contact_grasp", "grasp", agent or "team"),
        "carry_timeout": ("individual_manipulation", "preinsert", agent or "team"),
        "grasp_lost_during_carry": ("individual_manipulation", "preinsert", agent or "team"),
        "preinsert_pose_not_reached": ("individual_manipulation", "preinsert", agent or "team"),
        "ready_timeout": ("dependency_establishment", "coordination_precondition", agent or "team"),
        "invalid_READY": ("communication_timing", "coordination_precondition", agent or "team"),
        "peer_clear_dependency_not_established": ("dependency_establishment", "coordination_precondition", agent or "team"),
        "READY_not_emitted_at_valid_preinsert": ("communication_timing", "coordination_precondition", agent or "team"),
        "preinsert_condition_not_maintained_for_READY": ("dependency_establishment", "coordination_precondition", agent or "team"),
        "insertion_timeout": ("individual_manipulation", "insertion", agent or "team"),
        "insertion_tolerances_not_reached": ("individual_manipulation", "insertion", agent or "team"),
        "peer_workspace_intrusion_during_insertion": ("dependency_maintenance", "insertion", agent or "team"),
        "clear_or_DONE_timeout": ("dependency_maintenance", "release_clear", agent or "team"),
        "insertion_not_retained_during_clear": ("dependency_maintenance", "release_clear", agent or "team"),
        "robot_failed_to_clear_after_insertion": ("individual_manipulation", "release_clear", agent or "team"),
        "DONE_not_emitted_after_physical_clear": ("communication_timing", "release_clear", agent or "team"),
        "invalid_DONE": ("communication_timing", "release_clear", agent or "team"),
        "completion_physical_verification_failed": ("dependency_maintenance", "complete_assembly", "team"),
        "assembled_state_not_maintained_until_completion": ("dependency_maintenance", "complete_assembly", "team"),
        "completion_coordinator_rejected": ("perception_planning", "completion_approval", "supervisor/runtime"),
        "invalid_completion_schema": ("perception_planning", "completion_approval", "supervisor/runtime"),
        "button_timeout": ("completion", "button_press", "north_left"),
        "button_agent_return_home_timeout": ("completion", "button_agent_home", "north_left"),
        "outfeed_leg_retention_failed": ("outbound", "outbound_final_state", "team"),
        "deadlock": ("deadlock", "unknown", "team"),
        "insufficient_telemetry": ("unknown", "unknown", None),
        "environment_terminated_before_success": ("unknown", "unknown", None),
        "max_steps_exceeded": ("timeout", "unknown", "team"),
    }
    if prefix.startswith("runtime_error"):
        category, phase, responsible = "unknown", "unknown", None
    else:
        category, phase, responsible = rules.get(prefix, ("unknown", "unknown", None))
    observed_reason = prefix
    output = {
        "category": category,
        "phase": phase,
        "agent": responsible,
        "reason": "insufficient_telemetry" if category == "unknown" else prefix,
    }
    if category == "unknown":
        output["observed_reason"] = observed_reason
        output["telemetry_gap"] = (
            "No task-specific physical predicate identified the root cause; inspect events.jsonl and video."
        )
    if physical_evidence is not None:
        output["evidence"] = _jsonable(physical_evidence)
    return output


def refine_first_causal_failure(reason: str | None, physical_evidence: dict | None) -> dict:
    """Resolve a phase timeout into the earliest supported physical/signal cause.

    The timeout remains the terminal failure.  This refinement only names a
    preceding cause when the failure event contains evidence for it; otherwise
    the conservative timeout classification is retained.
    """

    evidence = physical_evidence if isinstance(physical_evidence, dict) else {}
    base = classify_failure(reason, physical_evidence=evidence)
    prefix, _, suffix = str(reason or "unknown").partition(":")
    agent = suffix if suffix in AGENTS else base.get("agent")

    def causal(causal_reason: str, category: str, phase: str, responsible: str | None = agent) -> dict:
        return {
            "category": category,
            "phase": phase,
            "agent": responsible,
            "reason": causal_reason,
            "evidence": _jsonable(evidence),
            "terminal_reason": prefix,
        }

    if prefix == "pick_timeout" and evidence.get("approach_verified") is False:
        return causal("approach_not_reached", "approach", "approach", agent)
    if prefix == "pick_timeout" and any(
        key in evidence for key in ("lift_m", "finger_min_m", "finger_max_m")
    ):
        return causal("insufficient_physical_grasp_or_lift", "contact_grasp", "grasp")
    if prefix == "carry_timeout" and any(
        key in evidence for key in ("position_error_m", "alignment", "rotation_error_rad", "leg_tool_drift_m")
    ):
        return causal("preinsert_pose_not_reached", "individual_manipulation", "preinsert")
    if prefix == "ready_timeout":
        ready_score = evidence.get("ready_score")
        position_error = evidence.get("position_error_m")
        alignment = evidence.get("alignment")
        physically_staged = (
            isinstance(position_error, (int, float))
            and position_error < 0.004
            and isinstance(alignment, (int, float))
            and alignment > 0.9999
        )
        if physically_staged and isinstance(ready_score, (int, float)) and ready_score < 0.5:
            return causal(
                "READY_not_emitted_at_valid_preinsert",
                "communication_timing",
                "coordination_precondition",
            )
        if evidence:
            return causal(
                "preinsert_condition_not_maintained_for_READY",
                "dependency_establishment",
                "coordination_precondition",
            )
    if prefix == "insertion_timeout" and evidence:
        return causal("insertion_tolerances_not_reached", "individual_manipulation", "insertion")
    if prefix == "clear_or_DONE_timeout":
        retained = evidence.get("retained")
        if retained is False:
            return causal(
                "insertion_not_retained_during_clear",
                "dependency_maintenance",
                "release_clear",
            )
        position_error = evidence.get("home_position_error_m")
        rotation_error = evidence.get("home_rotation_error_rad")
        if (
            isinstance(position_error, (int, float)) and position_error >= 0.012
        ) or (
            isinstance(rotation_error, (int, float)) and rotation_error >= 0.10
        ):
            return causal(
                "robot_failed_to_clear_after_insertion",
                "individual_manipulation",
                "release_clear",
            )
        done_score = evidence.get("done_score")
        if isinstance(done_score, (int, float)) and done_score < 0.5:
            return causal(
                "DONE_not_emitted_after_physical_clear",
                "communication_timing",
                "release_clear",
            )
    if prefix == "completion_physical_verification_failed" and evidence:
        return causal(
            "assembled_state_not_maintained_until_completion",
            "dependency_maintenance",
            "complete_assembly",
            "team",
        )
    return base


def _first_event(events: list[dict], names: set[str], agent: str | None = None) -> dict | None:
    for row in events:
        if row.get("event") in names and (agent is None or row.get("agent") == agent):
            return row
    return None


def _event_step(events: list[dict], names: set[str], agent: str | None = None) -> int | None:
    row = _first_event(events, names, agent)
    value = None if row is None else row.get("step")
    return int(value) if isinstance(value, int) else None


def build_episode_diagnosis(result: dict, events: list[dict], *, metadata: dict | None = None) -> dict:
    metadata = dict(metadata or {})
    success = result.get("success") is True
    failure_rows = [row for row in events if row.get("event") == "failure"]
    reason = None if success else str(result.get("failure") or "unknown")
    terminal = classify_failure(reason)
    if failure_rows:
        failure_row = failure_rows[0]
        first = refine_first_causal_failure(
            str(failure_row.get("reason") or reason),
            failure_row.get("physical_evidence", {}),
        )
        first["frame"] = failure_row.get("frame", failure_row.get("step"))
        first["supervisor_phase"] = failure_row.get("supervisor_phase")
        first["physical_phase"] = failure_row.get("physical_phase")
    else:
        first = terminal
        if not success:
            first["frame"] = int(result.get("steps", 0))
            first["telemetry_gap"] = "No standardized failure event was recorded."
    if success:
        first_failure = terminal_failure = None
    else:
        first_failure = first
        terminal_failure = {
            **terminal,
            "frame": int(result.get("steps", 0)) - 1 if result.get("steps") else None,
            "evidence": _jsonable(result.get("outfeed_metrics", {}))
            if terminal.get("phase") == "outbound_final_state"
            else _jsonable(first.get("evidence", {})),
        }

    assignment_row = _first_event(events, {"assignment_for_motor_eval"}) or {}
    plan = assignment_row.get("plan")
    grounded_assignments = plan.get("assignments") if isinstance(plan, dict) else {}
    if not isinstance(grounded_assignments, dict):
        grounded_assignments = {}
    structured = assignment_row.get("structured_assignment")
    spatial_assignments = structured.get("assignments") if isinstance(structured, dict) else {}
    if not isinstance(spatial_assignments, dict):
        spatial_assignments = {}
    feasibility_row = _first_event(
        events, {"plan_feasibility_verified", "plan_feasibility_rejected"}
    ) or {}
    plan_feasibility = feasibility_row.get("plan_feasibility")
    if not isinstance(plan_feasibility, dict):
        plan_feasibility = (feasibility_row.get("physical_evidence") or {}).get(
            "plan_feasibility"
        )
    if not isinstance(plan_feasibility, dict):
        plan_feasibility = {}
    selected_pickup_zones = plan_feasibility.get("selected_pickup_zones")
    selected_pickup_zones = (
        selected_pickup_zones if isinstance(selected_pickup_zones, dict) else {}
    )
    zone_mismatches = plan_feasibility.get("zone_mismatches")
    zone_mismatches = zone_mismatches if isinstance(zone_mismatches, dict) else {}
    outfeed = result.get("outfeed_metrics")
    outfeed_legs = outfeed.get("legs") if isinstance(outfeed, dict) else {}
    if not isinstance(outfeed_legs, dict):
        outfeed_legs = {}

    per_agent = {}
    milestone_events = {
        "scene_plan_validation": {"assignment_for_motor_eval"},
        "target_grounding": {"target_grounding_verified"},
        "plan_feasibility": {"plan_feasibility_verified"},
        "shared_workspace_grant": {"access_granted", "independent_start_emitted"},
        "approach": {"physical_approach_verified"},
        "grasp": {"physical_grasp_verified"},
        "preinsert": {"physical_preinsert_verified"},
        "coordination_precondition": {"READY_accepted", "READY_accepted_without_shared_grant"},
        "insertion": {"physical_insertion_verified"},
        "release_clear": {"DONE_accepted"},
    }
    dependency_violations = []
    for agent in AGENTS:
        steps = {
            name: _event_step(
                events,
                names,
                None
                if name in {"scene_plan_validation", "target_grounding", "plan_feasibility"}
                else agent,
            )
            for name, names in milestone_events.items()
        }
        if steps["coordination_precondition"] is not None and steps["preinsert"] is None:
            dependency_violations.append({"agent": agent, "reason": "ready_without_physical_preinsert"})
        if steps["insertion"] is not None and steps["coordination_precondition"] is None:
            dependency_violations.append({"agent": agent, "reason": "insertion_without_ready"})
        if steps["release_clear"] is not None and steps["insertion"] is None:
            dependency_violations.append({"agent": agent, "reason": "done_without_insertion"})
        if steps["grasp"] is not None and steps["approach"] is None:
            dependency_violations.append({"agent": agent, "reason": "grasp_without_logged_approach"})
        completed = [name for name in milestone_events if steps[name] is not None]
        local_phase_results = {}
        for phase, completed_step in steps.items():
            directly_failed = bool(
                first_failure
                and first_failure.get("phase") == phase
                and first_failure.get("agent") in {agent, "team"}
            )
            rejected_assignment = bool(
                phase == "plan_feasibility"
                and first_failure
                and first_failure.get("phase") == "plan_feasibility"
                and agent in zone_mismatches
            )
            local_phase_results[phase] = {
                "role": "assigned_part" if phase == "plan_feasibility" else "active",
                "peer_agents": [name for name in AGENTS if name != agent],
                "outcome": (
                    "completed" if completed_step is not None
                    else "rejected_assignment" if rejected_assignment
                    else "failed" if directly_failed
                    else "not_reached"
                ),
                "completion_step": completed_step,
                "reason": (
                    first_failure.get("reason")
                    if directly_failed or rejected_assignment else None
                ),
                "category": (
                    first_failure.get("category")
                    if directly_failed or rejected_assignment else None
                ),
            }
        inactive_violations = sum(
            row.get("event") == "inactive_agent_hold_violation"
            and row.get("agent") == agent
            for row in events
        )
        per_agent[agent] = {
            "role": "button_agent" if agent == "north_left" else "assembly_agent",
            "assignment": {
                "spatial": _jsonable(spatial_assignments.get(agent)),
                "grounded": _jsonable(grounded_assignments.get(agent)),
            },
            "part_socket_result": {
                "source_leg": (
                    grounded_assignments.get(agent, {}).get("source_leg")
                    if isinstance(grounded_assignments.get(agent), dict) else None
                ),
                "target_socket": (
                    grounded_assignments.get(agent, {}).get("target_socket")
                    if isinstance(grounded_assignments.get(agent), dict) else None
                ),
                "selected_pickup_zone": selected_pickup_zones.get(agent),
                "required_pickup_zone": agent,
                "authored_reachability_feasible": (
                    agent not in zone_mismatches
                    if selected_pickup_zones.get(agent) is not None
                    else None
                ),
                "reachability_evidence": _jsonable(zone_mismatches.get(agent)),
                "approach_verified": steps["approach"] is not None,
                "grasp_verified": steps["grasp"] is not None,
                "preinsert_verified": steps["preinsert"] is not None,
                "ready_accepted": steps["coordination_precondition"] is not None,
                "insertion_verified": steps["insertion"] is not None,
                "release_clear_done_verified": steps["release_clear"] is not None,
                "outfeed_retained": (
                    outfeed_legs.get(agent, {}).get("retained")
                    if isinstance(outfeed_legs.get(agent), dict) else None
                ),
                "outfeed_evidence": _jsonable(outfeed_legs.get(agent)),
            },
            "milestone_steps": steps,
            "phase_results": local_phase_results,
            "inactive_hold_violation_events": inactive_violations,
            "inactive_hold_outcome": (
                "violation_recorded" if inactive_violations else "no_logged_violation"
            ),
            "furthest_valid_milestone": completed[-1] if completed else "not_started",
            "outcome": "completed" if steps["release_clear"] is not None else "incomplete",
            "reason": (
                first_failure.get("reason")
                if first_failure and first_failure.get("agent") in {agent, "team"}
                else None
            ),
        }

    for row in events:
        event_name = row.get("event")
        event_agent = row.get("agent")
        if event_name == "inactive_agent_hold_violation" and event_agent in AGENTS:
            dependency_violations.append({
                "agent": event_agent,
                "reason": "inactive_agent_hold_violation",
                "frame": row.get("frame", row.get("step")),
                "evidence": _jsonable(row.get("physical_evidence", {})),
            })
        if event_name != "control":
            continue
        discrete = row.get("discrete")
        phases = row.get("supervisor_phases")
        if not isinstance(discrete, dict) or not isinstance(phases, dict):
            continue
        for agent in AGENTS:
            values = discrete.get(agent)
            if not isinstance(values, list) or len(values) < 3:
                continue
            if float(values[1]) >= 0.5 and phases.get(agent) != "stage":
                dependency_violations.append({
                    "agent": agent,
                    "reason": "premature_or_stale_READY",
                    "frame": row.get("frame", row.get("step")),
                })
            if float(values[2]) >= 0.5 and phases.get(agent) != "clear":
                dependency_violations.append({
                    "agent": agent,
                    "reason": "premature_or_stale_DONE",
                    "frame": row.get("frame", row.get("step")),
                })
    # Preserve one representative occurrence in the episode-level diagnosis.
    # Aggregate rates still use every control row in events.jsonl.
    unique_violations = {}
    for violation in dependency_violations:
        unique_violations.setdefault(
            (violation.get("agent"), violation.get("reason")), violation
        )
    dependency_violations = list(unique_violations.values())

    all_inserted = len(set(result.get("inserted_sockets") or [])) == 3
    all_done = all(per_agent[agent]["milestone_steps"]["release_clear"] is not None for agent in AGENTS)
    global_steps = {
        "complete_assembly": _event_step(events, {"physical_assembly_verified", "completion_approved"}),
        "completion_approval": _event_step(events, {"completion_approved"}),
        "button_press": _event_step(events, {"button_press_verified"}),
        "button_agent_home": _event_step(events, {"all_home_outfeed_started"}),
        "outbound_final_state": _event_step(events, {"rollout_complete"}),
    }
    for agent in AGENTS:
        for phase, completed_step in global_steps.items():
            responsible = None if first_failure is None else first_failure.get("agent")
            directly_failed = bool(
                first_failure
                and first_failure.get("phase") == phase
                and responsible in {agent, "team"}
            )
            blocked_by_other = bool(
                first_failure
                and first_failure.get("phase") == phase
                and not directly_failed
            )
            if phase == "button_press":
                role = "active" if agent == "north_left" else "inactive_peer"
            elif phase == "button_agent_home":
                role = "active_return_home" if agent == "north_left" else "inactive_peer"
            elif phase == "completion_approval":
                role = "waiting_for_supervisor"
            elif phase == "outbound_final_state":
                role = "clear_of_outfeed"
            else:
                role = "team"
            per_agent[agent]["phase_results"][phase] = {
                "role": role,
                "outcome": (
                    "completed" if completed_step is not None
                    else "failed" if directly_failed
                    else "blocked_by_other" if blocked_by_other
                    else "not_reached"
                ),
                "completion_step": completed_step,
                "reason": first_failure.get("reason") if directly_failed else None,
                "category": first_failure.get("category") if directly_failed else None,
            }
    completed_global = [name for name in GLOBAL_MILESTONES if global_steps[name] is not None]
    if completed_global:
        furthest = completed_global[-1]
    else:
        agent_candidates = [
            (agent, per_agent[agent]["furthest_valid_milestone"]) for agent in AGENTS
        ]
        furthest = max(
            agent_candidates,
            key=lambda item: AGENT_MILESTONES.index(item[1]) if item[1] in AGENT_MILESTONES else -1,
        )
        furthest = f"{furthest[0]}:{furthest[1]}"

    phase_results = {
        "by_agent": {agent: per_agent[agent]["phase_results"] for agent in AGENTS},
        "by_phase": {
            phase: {
                "agents": {
                    agent: per_agent[agent]["phase_results"][phase]
                    for agent in AGENTS
                }
            }
            for phase in (*milestone_events, *global_steps)
        },
        "agent_local_milestone_steps": {
            agent: per_agent[agent]["milestone_steps"] for agent in AGENTS
        },
        "global": global_steps,
    }
    invalid = first_failure is not None and first_failure.get("category") == "invalid_scenario"
    return {
        "schema": "chair_episode_phase_diagnosis_v1",
        "task": "PegInHole-Medium-Chair-Hybrid-Factory-v0",
        "seed": result.get("seed"),
        "model": metadata.get("model", result.get("controller")),
        "checkpoint": metadata.get("checkpoint"),
        "condition": metadata.get("condition"),
        "vlm_on": result.get("coordinator") == "vlm",
        "memory_bank_on": result.get("memory_bank_visible") is True,
        "valid_scenario": not invalid,
        "furthest_valid_milestone": furthest,
        "last_completed_phase": furthest,
        "failed_phase": None if success else first_failure.get("phase"),
        "failed_agent": None if success else first_failure.get("agent"),
        "first_causal_failure": first_failure,
        "terminal_failure": terminal_failure,
        "secondary_failures": [
            {
                "frame": row.get("frame", row.get("step")),
                **classify_failure(str(row.get("reason") or "unknown"), physical_evidence=row.get("physical_evidence", {})),
            }
            for row in failure_rows[1:]
        ],
        "recovery_attempted": any(row.get("event") == "recovery_attempt" for row in events),
        "recovery_succeeded": any(row.get("event") == "recovery_succeeded" for row in events),
        "physical_goal_success": bool(all_inserted and all_done),
        "completion_action_success": result.get("button_pressed") is True,
        "outbound_success": result.get("outfeed_verified") is True,
        "collaboration_valid_success": bool(success and not dependency_violations),
        "full_task_success": success,
        "phase_results": phase_results,
        "agent_results": per_agent,
        "part_socket_results": {
            agent: per_agent[agent]["part_socket_result"] for agent in AGENTS
        },
        "dependency_violations": dependency_violations,
        "global_milestone_steps": global_steps,
        "interventions": _jsonable(result.get("interventions", {})),
        "instruction_catalog": {
            identifier: text
            for row in events
            for agent, identifier in (row.get("instruction_ids") or {}).items()
            if (text := (row.get("instruction_text") or {}).get(agent)) is not None
        },
        "insufficient_telemetry": [
            "Exact finger-pad contact forces are unavailable; grasp uses bilateral aperture plus measured lift.",
            "Exact peer-workspace collision geometry is unavailable; blocked motion and home-pose compliance are logged separately.",
        ],
    }


def load_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_episode_diagnosis(
    output: Path,
    result: dict,
    *,
    metadata: dict | None = None,
) -> dict:
    events_path = output / "events.jsonl"
    if not events_path.is_file():
        events_path = output / "trace.jsonl"
    diagnosis = build_episode_diagnosis(result, load_events(events_path), metadata=metadata)
    atomic_json(output / "episode_diagnosis.json", diagnosis)
    atomic_json(output / "phase_contract.json", {"schema": "chair_physical_phase_contract_v1", "phases": PHASE_CONTRACT})
    return diagnosis
