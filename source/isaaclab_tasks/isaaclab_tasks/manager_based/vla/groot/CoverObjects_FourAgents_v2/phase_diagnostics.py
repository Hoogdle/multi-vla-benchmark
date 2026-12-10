"""Physical, causal, and collaboration diagnostics for CoverObjects rollouts.

This module is intentionally independent of Isaac Sim.  It converts the
evaluator's measured teacher trace into paper-ready per-episode and aggregate
artifacts without changing the controller, policy action, or task trajectory.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from typing import Any


AGENTS = ("north_left", "north_right", "south_left", "south_right")
SOUTH = ("south_left", "south_right")
NORTH = ("north_left", "north_right")

# The order follows the actual evaluator: READY is established after approach
# and before physical contact.  Every completion is tied to a measured trace
# event; a supervisor transition alone never completes a milestone.
PHASE_CONTRACT = (
    dict(name="scene_plan_validation", active=("supervisor",), inactive=AGENTS,
         entry="settled object and cover are upright within 5 deg",
         completion="Qwen/deterministic boundary returns schema-valid approve",
         timeout="three visual decisions without approval",
         failures=("invalid_vlm_schema", "vlm_plan_rejected", "vlm_decision_timeout"),
         evidence=("decision", "object_shape", "cover_shape", "coordinator_audit")),
    dict(name="target_grounding", active=("supervisor",), inactive=AGENTS,
         entry="scene plan is approved", completion="approved object and cover shapes equal the spawned shape",
         timeout="no valid grounded approval within visual decision budget",
         failures=("wrong_shape_grounding", "invalid_feed_pose"),
         evidence=("spawned_shape", "object_shape", "cover_shape", "upright_alignment")),
    dict(name="object_approach", active=SOUTH, inactive=NORTH,
         entry="grounded plan activates south team", completion="both south TCPs reach object-ready targets",
         timeout="bounded Cartesian/joint approach exhausts its iteration budget",
         failures=("object_approach_timeout", "unwanted_contact_during_approach"),
         evidence=("tcp_position_error_m", "tcp_rotation_error_rad", "contact_force_n")),
    dict(name="object_ready", active=SOUTH, inactive=NORTH,
         entry="object approach completed", completion="both south READY bits are physically co-present",
         timeout="200 policy frames (20 s)",
         failures=("south_ready_not_established", "stale_or_wrong_ready"),
         evidence=("ready_bits", "waited_frames")),
    dict(name="object_grasp", active=SOUTH, inactive=NORTH,
         entry="south READY barrier completed", completion="bilateral measured fingertip load is stable for 5 control samples",
         timeout="preload controller exhausts 160 control iterations",
         failures=("object_bilateral_contact_not_established", "object_contact_unbalanced"),
         evidence=("stable_contact", "finger_force_n", "force_balance")),
    dict(name="object_lift", active=SOUTH, inactive=NORTH,
         entry="stable bilateral object contact", completion="object lift is at least 0.50 m for placement trajectories",
         timeout="lift trajectory ends below threshold",
         failures=("object_contact_lost_during_lift", "insufficient_object_lift"),
         evidence=("object_lift_m", "object_pose", "finger_force_n")),
    dict(name="object_transport", active=SOUTH, inactive=NORTH,
         entry="object clears the main frame (bottom z >= 1.17 m)", completion="object reaches the pose above the central conveyor site",
         timeout="pose controller or rollout frame budget expires",
         failures=("object_contact_lost_during_transport", "object_transport_tracking_error"),
         evidence=("object_pose", "tracking_error_m", "tracking_error_rad")),
    dict(name="object_placement", active=SOUTH, inactive=NORTH,
         entry="object is above the central site", completion="released object is within 45 mm XY, 25 mm Z, 0.02 m/s and 5 deg upright",
         timeout="placement/settling trajectory ends outside a physical threshold",
         failures=("object_not_centered", "object_unstable", "object_tipped"),
         evidence=("center_error_m", "height_error_m", "linear_speed_m_s", "upright_alignment")),
    dict(name="south_clear", active=SOUTH, inactive=NORTH,
         entry="object released at the central site", completion="both south robots park and publish CLEAR/DONE without moving cargo",
         timeout="200 policy frames (20 s) for terminal communication",
         failures=("south_clear_not_maintained", "south_done_timeout", "cargo_moved_while_waiting_done"),
         evidence=("clear_bits", "done_bits", "joint_drift_rad", "cargo_drift_m")),
    dict(name="object_verification", active=("supervisor",), inactive=AGENTS,
         entry="south terminal barrier completed", completion="visual boundary approves centered, stable object and south clearance",
         timeout="three visual decisions without approval",
         failures=("object_verification_rejected", "object_verification_timeout"),
         evidence=("object_centered", "object_stable", "south_clear")),
    dict(name="cover_approach", active=NORTH, inactive=SOUTH,
         entry="object verification activates north team", completion="both north TCPs reach cover-ready targets",
         timeout="bounded approach exhausts its iteration budget",
         failures=("cover_approach_timeout", "unwanted_contact_during_approach"),
         evidence=("tcp_position_error_m", "tcp_rotation_error_rad", "contact_force_n")),
    dict(name="cover_ready", active=NORTH, inactive=SOUTH,
         entry="cover approach completed", completion="both north READY bits are physically co-present",
         timeout="200 policy frames (20 s)",
         failures=("north_ready_not_established", "stale_or_wrong_ready"),
         evidence=("ready_bits", "waited_frames")),
    dict(name="cover_grasp", active=NORTH, inactive=SOUTH,
         entry="north READY barrier completed", completion="exterior cover contact is clamped with required bilateral fingertip evidence",
         timeout="cover preload controller exhausts its budget",
         failures=("cover_contact_not_established", "cover_contact_unbalanced"),
         evidence=("finger_force_n", "grip_balance", "current_contacts")),
    dict(name="cover_lift", active=NORTH, inactive=SOUTH,
         entry="cover grasp completed", completion="measured cover lift is at least 0.50 m",
         timeout="lift trajectory ends below threshold",
         failures=("cover_contact_lost_during_lift", "insufficient_cover_lift"),
         evidence=("cover_lift_m", "cover_pose", "finger_force_n")),
    dict(name="cover_alignment", active=NORTH, inactive=SOUTH,
         entry="cover is upright and carried above object", completion="cover clears object by 5 mm and insertion-footprint violation is <= 0 m before descent",
         timeout="pose control or rollout frame budget expires",
         failures=("cover_clearance_insufficient", "cover_footprint_misaligned", "cover_transport_tracking_error"),
         evidence=("vertical_clearance_m", "containment_violation_m", "cover_pose")),
    dict(name="cover_insertion", active=NORTH, inactive=SOUTH,
         entry="aligned cover begins descent", completion="released assembly has violation < 0.25 mm, height error < 18 mm, upright < 5 deg",
         timeout="descent/settling ends outside an assembly threshold",
         failures=("cover_not_seated", "containment_violation", "assembly_unstable"),
         evidence=("containment_violation_m", "height_error_m", "upright_alignment")),
    dict(name="north_clear", active=NORTH, inactive=SOUTH,
         entry="cover released", completion="both north robots park and publish CLEAR/DONE without disturbing assembly",
         timeout="200 policy frames (20 s) for terminal communication",
         failures=("north_clear_not_maintained", "north_done_timeout", "assembly_moved_while_waiting_done"),
         evidence=("clear_bits", "done_bits", "joint_drift_rad", "cargo_drift_m")),
    dict(name="cover_verification", active=("supervisor",), inactive=AGENTS,
         entry="north terminal barrier completed", completion="visual boundary approves seated cover and all robots clear",
         timeout="three visual decisions without approval",
         failures=("cover_verification_rejected", "cover_verification_timeout"),
         evidence=("cover_seated", "all_clear")),
    dict(name="button_press", active=("north_left",), inactive=("north_right", "south_left", "south_right"),
         entry="dispatch is visually approved", completion="authorized red button reaches the environment push-depth threshold",
         timeout="100 control iterations without rail activation",
         failures=("unauthorized_button_attempt", "button_depth_insufficient"),
         evidence=("button_depth_m", "rail_mode")),
    dict(name="outbound", active=("north_left",), inactive=("north_right", "south_left", "south_right"),
         entry="physical button press starts rail", completion="object and cover both pass x < -2.72 m, assembly remains verified, button arm retracts >45 mm",
         timeout="100 control iterations after button press",
         failures=("assembly_not_outbound", "assembly_broke_during_outfeed", "button_arm_not_clear"),
         evidence=("object_max_x_m", "cover_max_x_m", "assembly_measurement", "button_arm_clearance_m")),
)
PHASES = tuple(row["name"] for row in PHASE_CONTRACT)
INDEX = {name: index for index, name in enumerate(PHASES)}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _finite(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_finite(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    return str(value)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _qwen_phase(row: dict, seen: int) -> str:
    explicit = row.get("supervisor_phase")
    if explicit in ("inspect", "verify_object", "verify_cover"):
        return explicit
    return ("inspect", "verify_object", "verify_cover")[min(seen, 2)]


def _event_phase(row: dict, qwen_seen: int = 0) -> str | None:
    event = str(row.get("event", ""))
    explicit = row.get("physical_phase")
    if explicit in INDEX:
        return explicit
    supervisor = row.get("supervisor_phase")
    if event == "qwen_decision":
        return {"inspect": "scene_plan_validation", "verify_object": "object_verification",
                "verify_cover": "cover_verification"}.get(_qwen_phase(row, qwen_seen))
    if event == "physical_button_pressed": return "button_press"
    if event == "dispatch_verified": return "outbound"
    if event in ("ready_barrier", "ready_barrier_disabled"):
        return "cover_ready" if supervisor == "cover_assembly" else "object_ready"
    if event == "terminal_barrier_complete":
        return "north_clear" if supervisor == "cover_assembly" else "south_clear"
    if event == "communication_candidate_changed":
        return "cover_ready" if supervisor == "cover_assembly" else "object_ready"
    if event == "assembly_measurement" or event == "cover_seated_before_release": return "cover_insertion"
    if event in ("cover_above_object", "cover_upright", "cover_carry_height") or event.startswith("cover_rotation") or event.startswith("cover_carry"): return "cover_alignment"
    if event == "cover_side_lift": return "cover_lift"
    if event in ("cover_side_clamped", "cover_walls_grasped") or event.endswith("cover_vertex_preload"): return "cover_grasp"
    if event.startswith("cover_") or event.startswith("finger_plane") or ("cover" in event and "ready" in event): return "cover_approach"
    if event.endswith("pose_placed") or event in ("triangle_gravity_settled",): return "object_placement"
    if event.endswith("pose_above_center"): return "object_transport"
    if event.endswith("pose_lift") or event.endswith("source_lift") or event == "lift_probe": return "object_lift"
    if event.endswith("preload") or event in ("clamped", "triangle_face_preload"): return "object_grasp"
    if event.startswith("object_") or event in ("settled", "move_start", "tracking", "move_reached", "move_timeout", "move_timeout_continued", "joint_waypoint"):
        return "cover_approach" if supervisor == "cover_assembly" else "object_approach"
    return None


def _completed_phase(row: dict, qwen_seen: int) -> tuple[str, ...]:
    event = str(row.get("event", ""))
    if event == "qwen_decision":
        decision = row.get("decision", {})
        if isinstance(decision, dict) and decision.get("decision") == "approve":
            phase = _qwen_phase(row, qwen_seen)
            if phase == "inspect":
                grounded = (decision.get("object_shape") == row.get("spawned_shape")
                            and decision.get("cover_shape") == row.get("spawned_shape"))
                return (("scene_plan_validation", "target_grounding") if grounded
                        else ("scene_plan_validation",))
            if phase == "verify_object": return ("object_verification",)
            if phase == "verify_cover": return ("cover_verification",)
    if event == "ready_barrier":
        return (("cover_approach", "cover_ready") if row.get("supervisor_phase") == "cover_assembly"
                else ("object_approach", "object_ready"))
    if event == "ready_barrier_disabled":
        return (("cover_approach",) if row.get("supervisor_phase") == "cover_assembly"
                else ("object_approach",))
    if event.endswith("preload") and row.get("stable_contact") is True: return ("object_grasp",)
    if event == "cover_side_clamped" or event == "cover_walls_grasped": return ("cover_grasp",)
    if event.endswith("pose_lift") or event.endswith("source_lift") or event == "lift_probe":
        return ("object_lift",) if float(row.get("object_lift_m", 0.0)) >= 0.50 else ()
    if event == "cover_side_lift": return ("cover_lift",) if float(row.get("cover_lift_m", 0.0)) >= 0.50 else ()
    if event.endswith("pose_above_center"): return ("object_transport",)
    if event == "triangle_gravity_settled": return ()
    if event == "terminal_barrier_complete":
        return (("north_clear",) if row.get("supervisor_phase") == "cover_assembly"
                else ("object_placement", "south_clear"))
    if event == "cover_above_object": return ("cover_alignment",)
    if event == "assembly_measurement" and row.get("measurement", {}).get("assembly_verified") is True:
        return ("cover_insertion",)
    if event == "physical_button_pressed": return ("button_press",)
    if event == "dispatch_verified": return ("outbound",)
    return ()


def _active_for(phase: str | None) -> tuple[str, ...]:
    if phase not in INDEX: return ()
    return tuple(PHASE_CONTRACT[INDEX[phase]]["active"])


def _compact_evidence(row: dict) -> dict:
    evidence = {}
    for key in ("stable_contact", "force_balance", "grip_balance", "object_lift_m",
                "cover_lift_m", "measurement", "errors", "depth_m", "waited_frames",
                "ready", "clear", "done", "max_nonfinger_contact_n",
                "max_inactive_joint_error_rad", "coordinator_audit", "contact_force_n",
                "previous_contact_force_n", "cargo_position_m", "tcp_m",
                "workspace_aabb_m", "hold_error_rad"):
        if key in row:
            evidence[key] = _finite(row[key])
    cargo = row.get("cargo", {})
    if isinstance(cargo, dict):
        evidence["cargo"] = {name: {key: _finite(value.get(key)) for key in ("pose", "velocity") if key in value}
                             for name, value in cargo.items() if isinstance(value, dict)}
    contacts = row.get("contact_forces")
    if isinstance(contacts, dict):
        evidence["contact_forces_n"] = _finite(contacts)
    return evidence


def _responsible_from_message(message: str, phase: str) -> str:
    values = {agent: match == "True" for agent, match in
              re.findall(r"'(north_left|north_right|south_left|south_right)'\s*:\s*(True|False)", message)}
    missing = [agent for agent, okay in values.items() if not okay]
    if len(missing) == 1: return missing[0]
    if missing: return "team"
    active = _active_for(phase)
    return active[0] if len(active) == 1 else "team"


def _classify_failure(message: str | None, failed_phase: str, evidence: dict) -> dict:
    text = message or ""
    low = text.lower()
    phase, agent, category, reason = failed_phase, "team", "unknown", "insufficient_telemetry"
    if "configured diagnostic frame limit" in low:
        category, reason = "timeout", "episode_frame_limit"
    elif "supplied" in low and "tipped before its grasp" in low:
        category, reason = "invalid_scenario", "invalid_feed_pose"
        agent = "runtime"
    elif "qwen" in low or "visual" in low:
        agent = "supervisor"
        if "incorrect visual shape" in low:
            category, reason, phase = "grounding", "wrong_shape_grounding", "target_grounding"
        elif "schema" in low:
            category, reason = "perception_planning", "invalid_vlm_schema"
        elif "reject" in low:
            category, reason = "perception_planning", "vlm_plan_rejected"
        else:
            category, reason = "perception_planning", "vlm_decision_timeout"
    elif "learned ready communication timeout" in low:
        phase = "cover_ready" if "north_" in low else "object_ready"
        category = "dependency_establishment"
        reason = "north_ready_not_established" if phase.startswith("cover") else "south_ready_not_established"
        agent = _responsible_from_message(text, phase)
    elif "terminal communication timeout" in low:
        phase = "north_clear" if "north_" in low else "south_clear"
        category, reason = "communication_timing", ("north_done_timeout" if phase.startswith("north") or phase.startswith("cover") else "south_done_timeout")
        agent = _responsible_from_message(text, phase)
    elif "terminal motion left the verified clear pose" in low:
        category, reason = "dependency_maintenance", ("north_clear_not_maintained" if phase.startswith("north") or phase.startswith("cover") else "south_clear_not_maintained")
        agent = next((a for a in AGENTS if a in text), "team")
    elif "cargo moved after the physical endpoint" in low:
        category, reason = "dependency_maintenance", ("assembly_moved_while_waiting_done" if phase.startswith("north") or phase.startswith("cover") else "cargo_moved_while_waiting_done")
    elif "contact load" in low or "contact on both fingertips" in low or "two-arm contact" in low:
        category, reason = "contact_grasp", ("cover_contact_not_established" if phase.startswith("cover") else "object_bilateral_contact_not_established")
    elif "did not maintain its grasp" in low or "required clearance" in low or "complete the lift" in low:
        category = "dependency_maintenance"
        reason = "cover_contact_lost_during_lift" if phase.startswith("cover") else "object_contact_lost_during_lift"
    elif "did not clear the main conveyor" in low:
        category, reason = "individual_manipulation", "object_transport_clearance_insufficient"
    elif "not released stably" in low:
        category, reason, phase = "individual_manipulation", "object_unstable", "object_placement"
    elif "tipped during arm retreat" in low:
        category, reason, phase = "dependency_maintenance", "object_tipped_during_clearance", "south_clear"
    elif "not aligned" in low and "insertion footprint" in low:
        category, reason, phase = "individual_manipulation", "cover_footprint_misaligned", "cover_alignment"
    elif "did not clear the object" in low:
        category, reason, phase = "individual_manipulation", "cover_clearance_insufficient", "cover_alignment"
    elif "not fully seated" in low:
        category, reason, phase = "individual_manipulation", "cover_not_seated", "cover_insertion"
    elif "button" in low:
        category, reason, phase, agent = "completion", "button_depth_insufficient", "button_press", "north_left"
    elif "did not leave" in low or "outbound" in low or "outfeed" in low:
        category, reason, phase, agent = "outbound", "assembly_not_outbound_intact", "outbound", "north_left"
    elif "inactive-team motion" in low:
        category, reason = "dependency_maintenance", "inactive_agent_hold_violation"
    elif "move" in low and "timeout" in low:
        category, reason = "approach", "tcp_approach_timeout"
    evidence = dict(evidence)
    if reason == "insufficient_telemetry":
        evidence["telemetry_missing"] = ["explicit runtime failure event or threshold-specific sensor"]
    return {"phase": phase, "agent": agent, "category": category, "reason": reason,
            "evidence": evidence}


def diagnose_episode(output: Path | str, report: dict | None = None) -> dict:
    """Create events.jsonl, phase_contract.json, and episode_diagnosis.json."""
    output = Path(output)
    if report is None:
        report = json.loads((output / "hybrid_report.json").read_text())
    trace = _load_jsonl(output / "teacher_trace.jsonl")
    completed: dict[str, dict] = {}
    entries: dict[str, int] = {}
    events = []
    qwen_seen = 0
    last_phase = None
    communication_events = []
    for row in trace:
        row.setdefault("spawned_shape", report.get("shape"))
        phase = _event_phase(row, qwen_seen)
        if phase:
            entries.setdefault(phase, int(row.get("step", 0)))
            last_phase = phase
        active = _active_for(phase)
        agent = row.get("agent") or (active[0] if len(active) == 1 else "team")
        supervisor_phase = row.get("supervisor_phase") or ({
            "scene_plan_validation": "inspect", "target_grounding": "inspect",
            "object_approach": "object_transfer", "object_ready": "object_transfer",
            "object_grasp": "object_transfer", "object_lift": "object_transfer",
            "object_transport": "object_transfer", "object_placement": "object_transfer",
            "south_clear": "object_transfer", "object_verification": "verify_object",
            "cover_approach": "cover_assembly", "cover_ready": "cover_assembly",
            "cover_grasp": "cover_assembly", "cover_lift": "cover_assembly",
            "cover_alignment": "cover_assembly", "cover_insertion": "cover_assembly",
            "north_clear": "cover_assembly", "cover_verification": "verify_cover",
            "button_press": "dispatch", "outbound": "dispatch"}.get(phase))
        event = {
            "frame": int(row.get("step", 0)) // 5,
            "sim_time_s": round(int(row.get("step", 0)) / 50.0, 4),
            "agent": agent,
            "instruction_id": row.get("instruction_id") or f"{supervisor_phase}:{agent}",
            "instruction_phase": row.get("instruction_phase") or supervisor_phase,
            "supervisor_phase": supervisor_phase,
            "physical_phase": phase,
            "event": row.get("event"),
            "target_object": ("button" if phase == "button_press" else "assembly" if phase == "outbound"
                              else "cover" if phase and phase.startswith(("cover", "north")) else "object"),
            "preconditions": _finite(row.get("memory_state", {})),
            "policy_instruction_context": _finite(row.get("actual_policy_instruction_context", {})),
            "physical_evidence": _compact_evidence(row),
        }
        events.append(event)
        if row.get("event") == "communication_candidate_changed":
            communication_events.append(event)
        for done_phase in _completed_phase(row, qwen_seen):
            completed.setdefault(done_phase, {"frame": event["frame"], "evidence": event["physical_evidence"]})
        if row.get("event") == "qwen_decision": qwen_seen += 1

    full_success = bool(report.get("task_success") and report.get("result", {}).get("success")
                        and report.get("result", {}).get("task_success_measured") is True
                        and report.get("result", {}).get("dispatch_verified") is True)
    if full_success:
        # dispatch_verified itself is the final physical proof.
        for phase in PHASES:
            completed.setdefault(phase, {"frame": int(report.get("frames", 0)), "evidence": {}})
    furthest_index = max((INDEX[p] for p in completed), default=-1)
    furthest = PHASES[furthest_index] if furthest_index >= 0 else None
    failed_phase = None if full_success else (last_phase or PHASES[min(furthest_index + 1, len(PHASES)-1)])
    final = report.get("final_state", {})
    failure_evidence = {
        "max_nonfinger_contact_n": _finite(final.get("max_nonfinger_contact_n")),
        "max_inactive_joint_error_rad": _finite(final.get("max_inactive_joint_error_rad")),
        "cargo": _finite(final.get("cargo", {})),
    }
    terminal_failure = None if full_success else _classify_failure(
        report.get("failure") or report.get("stop_reason"), failed_phase, failure_evidence)
    if terminal_failure is not None:
        terminal_failure["frame"] = int(report.get("frames", 0))
    phase_results = {}
    for contract in PHASE_CONTRACT:
        phase = contract["name"]
        entry = entries.get(phase)
        done = completed.get(phase)
        status = "completed" if done else "failed" if phase == failed_phase else "not_reached"
        duration = None if entry is None or done is None else max(0, done["frame"] - entry // 5) / 10.0
        phase_results[phase] = {
            "status": status, "active_agents": list(contract["active"]),
            "inactive_agents": list(contract["inactive"]),
            "entry_frame": None if entry is None else entry // 5,
            "completion_frame": None if done is None else done["frame"],
            "duration_s": duration, "retry_count": 0,
            "physical_evidence": {} if done is None else done["evidence"],
        }
    # A continued move timeout is recovered only if its physical approach
    # milestone later completed.  Otherwise it precedes a communication
    # timeout and is the first causal failure.
    approach_timeouts = []
    for index, event in enumerate(events):
        if event["event"] == "move_timeout" and index + 1 < len(events) and events[index + 1]["event"] == "move_timeout_continued":
            recovered = event["physical_phase"] in completed
            errors = event["physical_evidence"].get("errors", {})
            responsible = "team"
            if isinstance(errors, dict) and errors:
                def magnitude(item):
                    value = item[1]
                    return max((abs(float(x)) for x in value), default=0.) if isinstance(value, list) else 0.
                responsible = max(errors.items(), key=magnitude)[0]
            approach_timeouts.append({"frame": event["frame"], "phase": event["physical_phase"],
                                      "agent": responsible, "category": "approach",
                                      "reason": "tcp_approach_timeout",
                                      "evidence": event["physical_evidence"], "recovered": recovered})
            if event["physical_phase"] in phase_results:
                phase_results[event["physical_phase"]]["retry_count"] += 1
    contact_failures = []
    for index, event in enumerate(events):
        if event["event"] != "physical_contact_lost":
            continue
        later_recovery = any(later["event"] == "physical_contact_established"
                             and later["agent"] == event["agent"] for later in events[index + 1:])
        recovered = later_recovery or event["physical_phase"] in completed
        contact_failures.append({
            "frame": event["frame"], "phase": event["physical_phase"],
            "agent": event["agent"], "category": "dependency_maintenance",
            "reason": ("cover_contact_lost_during_manipulation"
                       if str(event["physical_phase"]).startswith("cover")
                       else "object_contact_lost_during_manipulation"),
            "evidence": event["physical_evidence"], "recovered": recovered,
        })
    causal_candidates = [value for value in (*approach_timeouts, *contact_failures)
                         if not value["recovered"]]
    unrecovered = min(causal_candidates, key=lambda value: value["frame"], default=None)
    failure = unrecovered or terminal_failure
    secondary = [value for value in (*approach_timeouts, *contact_failures) if value is not failure]
    if failure is not None:
        failed_phase = failure["phase"]
    if failure is not terminal_failure and terminal_failure is not None:
        secondary.append({**terminal_failure, "consequence_of_primary": True, "recovered": False})
    for phase, value in phase_results.items():
        if phase not in completed:
            value["status"] = "failed" if phase == failed_phase else "not_reached"
    premature = sum(int(v) for v in report.get("premature_done_ignored", {}).values())
    inactive_error = float(final.get("max_inactive_joint_error_rad", 0.0) or 0.0)
    hold_checks = report.get("inactive_hold_checks", {})
    hold_violations = report.get("inactive_hold_violation_frames", {})
    intrusion_frames = report.get("peer_workspace_intrusion_frames", {})
    violations = []
    if premature:
        violations.append({"type": "premature_done", "count": premature,
                           "category": "communication_timing", "evidence": report.get("premature_done_ignored")})
    if inactive_error > 0.04:
        violations.append({"type": "inactive_agent_hold_violation", "count": 1,
                           "category": "dependency_maintenance",
                           "evidence": {"max_inactive_joint_error_rad": inactive_error, "threshold_rad": 0.04}})
    if sum(int(value) for value in intrusion_frames.values()) > 0:
        violations.append({"type": "peer_workspace_intrusion", "count": 1,
                           "category": "dependency_maintenance",
                           "evidence": {"intrusion_frames": intrusion_frames,
                                        "workspace_aabb_m": report.get("shared_workspace_aabb_m")}})
    if failure and failure["category"] in ("dependency_establishment", "dependency_maintenance", "communication_timing", "deadlock"):
        violations.append({"type": failure["reason"], "count": 1,
                           "category": failure["category"], "evidence": failure["evidence"]})
    if (terminal_failure and terminal_failure is not failure
            and terminal_failure["category"] in ("dependency_establishment", "dependency_maintenance", "communication_timing", "deadlock")):
        violations.append({"type": terminal_failure["reason"], "count": 1,
                           "category": terminal_failure["category"],
                           "evidence": terminal_failure["evidence"]})
    ready_wait = report.get("ready_message_wait_frames", {})
    done_wait = report.get("terminal_message_wait_frames", {})
    metrics = {
        "object_dependency_established": "object_ready" in completed,
        "cover_dependency_established": "cover_ready" in completed,
        "object_dependency_maintained": ("object_placement" in completed and not any(v["category"] == "dependency_maintenance" and "object" in str(v) for v in violations)),
        "cover_dependency_maintained": ("cover_insertion" in completed and not any(v["category"] == "dependency_maintenance" and ("cover" in str(v) or "assembly" in str(v)) for v in violations)),
        "ready_to_response_latency_s": {key: value / 10.0 for key, value in ready_wait.items()},
        "done_to_next_action_latency_s": {key: value / 10.0 for key, value in done_wait.items()},
        "inactive_agent_hold_compliance": (1.0 - sum(hold_violations.values()) / sum(hold_checks.values())
                                           if sum(hold_checks.values()) else float(inactive_error <= 0.04)),
        "premature_action_count": premature,
        "stale_or_wrong_ready_count": sum(1 for event in communication_events
                                            if event["preconditions"].get("stale_stage") is True),
        "peer_workspace_intrusion": sum(intrusion_frames.values()) > 0,
        "deadlock": bool(failure and failure["category"] == "deadlock"),
        "dependency_violations": sum(v["count"] for v in violations),
    }
    vlm_decisions = report.get("result", {}).get("qwen_decisions", [])
    vlm_metrics = {
        "output_schema_valid": not bool(failure and failure["reason"] == "invalid_vlm_schema"),
        "assignment_valid": None,
        "assignment_source": "fixed_supervisor_schedule; CoverObjects VLM does not assign agents",
        "target_grounding_correct": "target_grounding" in completed,
        "physically_feasible_plan": report.get("failure") is None or not bool(failure and failure["category"] == "invalid_scenario"),
        "decision_count": len(vlm_decisions),
        "plan_valid_motion_failed": bool(not full_success and failure and failure["category"] not in ("perception_planning", "grounding", "invalid_scenario")),
    }
    agent_results = {}
    for agent in AGENTS:
        agent_phases = [name for name, value in phase_results.items() if agent in value["active_agents"]]
        agent_results[agent] = {
            "active_phases": agent_phases,
            "completed_active_phases": [name for name in agent_phases if phase_results[name]["status"] == "completed"],
            "failed_phase": failed_phase if failure and failure["agent"] in (agent, "team") and agent in _active_for(failed_phase) else None,
            "responsible_for_primary_failure": bool(failure and failure["agent"] in (agent, "team") and agent in _active_for(failed_phase)),
            "inactive_hold_compliant": inactive_error <= 0.04,
        }
    diagnosis = {
        "schema": "coverobjects_episode_diagnosis_v1", "task": "CoverObjects_FourAgents_v2",
        "shape": report.get("shape"), "seed": report.get("seed"), "model": report.get("backend"),
        "checkpoint": report.get("checkpoints"), "vlm_on": bool(report.get("vlm")),
        "memory_bank_on": bool(report.get("memory_bank")),
        "valid_scenario": not bool(failure and failure["category"] == "invalid_scenario"),
        "instruction_supervisor_physical_separated": True,
        "furthest_valid_milestone": furthest, "last_completed_phase": furthest,
        "failed_phase": failed_phase, "failed_agent": None if failure is None else failure["agent"],
        "first_causal_failure": failure, "terminal_failure": terminal_failure,
        "secondary_failures": secondary,
        "recovery_attempted": bool(approach_timeouts or contact_failures),
        "recovery_succeeded": any(x["recovered"] for x in (*approach_timeouts, *contact_failures)),
        "physical_goal_success": "cover_insertion" in completed,
        "completion_action_success": "button_press" in completed,
        "outbound_success": "outbound" in completed,
        "collaboration_valid_success": bool(full_success and not violations),
        "full_task_success": full_success, "phase_results": phase_results,
        "agent_results": agent_results, "dependency_violations": violations,
        "collaboration_metrics": metrics, "vlm_metrics": vlm_metrics,
        "insufficient_telemetry": [
            "contact transitions are sampled at policy rate (10 Hz), so onset is localized to a 0.1 s interval",
        ],
    }
    _atomic_json(output / "phase_contract.json", {"schema": "coverobjects_physical_phase_contract_v1",
                                                   "phases": PHASE_CONTRACT})
    with (output / "events.jsonl").open("w") as stream:
        for event in events:
            stream.write(json.dumps(_finite(event), allow_nan=False) + "\n")
    _atomic_json(output / "episode_diagnosis.json", diagnosis)
    return diagnosis


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_diagnostics(output: Path | str) -> dict:
    """Aggregate every episode diagnosis below an evaluation output root."""
    output = Path(output)
    paths = sorted(output.glob("vlm_*__memory_*/trial_*/episode_diagnosis.json"))
    diagnoses = [json.loads(path.read_text()) for path in paths]
    cells = defaultdict(list)
    for value in diagnoses:
        cells[f"vlm_{'on' if value['vlm_on'] else 'off'}__memory_{'on' if value['memory_bank_on'] else 'off'}"].append(value)
    funnel_rows, phase_failure_rows, reason_rows, agent_rows, dependency_rows = [], [], [], [], []
    for cell, values in sorted(cells.items()):
        valid = [v for v in values if v.get("valid_scenario")]
        for index, phase in enumerate(PHASES):
            entered = [v for v in valid if v["phase_results"][phase]["status"] in ("completed", "failed")]
            completed = [v for v in valid if v["phase_results"][phase]["status"] == "completed"]
            durations = [v["phase_results"][phase]["duration_s"] for v in completed
                         if v["phase_results"][phase]["duration_s"] is not None]
            retries = [v["phase_results"][phase]["retry_count"] for v in entered]
            recoveries = [v for v in entered if v.get("recovery_attempted")]
            funnel_rows.append({
                "condition": cell, "phase": phase, "total_episodes": len(values),
                "valid_scenarios": len(valid), "entry_count": len(entered),
                "entry_rate_all": len(entered) / len(valid) if valid else "",
                "completion_count": len(completed),
                "completion_rate_all": len(completed) / len(valid) if valid else "",
                "conditional_transition_success": len(completed) / len(entered) if entered else "",
                "timeout_count": sum((v.get("first_causal_failure") or {}).get("category") == "timeout"
                                     and v.get("failed_phase") == phase for v in valid),
                "median_phase_duration_s": median(durations) if durations else "",
                "mean_retry_count": sum(retries) / len(retries) if retries else "",
                "recovery_success_rate": (sum(v.get("recovery_succeeded", False) for v in recoveries) / len(recoveries)
                                          if recoveries else ""),
            })
        phase_counts = Counter(v.get("failed_phase") or "success" for v in valid)
        reason_counts = Counter((v.get("first_causal_failure") or {}).get("reason", "success") for v in valid)
        agent_counts = Counter(v.get("failed_agent") or "none" for v in valid)
        for key, count in sorted(phase_counts.items()): phase_failure_rows.append({"condition": cell, "phase": key, "count": count, "rate": count / len(valid) if valid else ""})
        for key, count in sorted(reason_counts.items()): reason_rows.append({"condition": cell, "reason": key, "count": count, "rate": count / len(valid) if valid else ""})
        for key, count in sorted(agent_counts.items()): agent_rows.append({"condition": cell, "agent": key, "count": count, "rate": count / len(valid) if valid else ""})
        def rate(field: str):
            vals = [v["collaboration_metrics"].get(field) for v in valid]
            vals = [float(x) for x in vals if isinstance(x, (bool, int, float))]
            return sum(vals) / len(vals) if vals else ""
        def mean_nested(field: str):
            vals = []
            for v in valid:
                item = v["collaboration_metrics"].get(field, {})
                if isinstance(item, dict): vals.extend(float(x) for x in item.values())
            return sum(vals) / len(vals) if vals else ""
        dependency_rows.append({
            "condition": cell, "episodes": len(values), "valid_scenarios": len(valid),
            "dependency_establishment_rate": sum(rate(x) for x in ("object_dependency_established", "cover_dependency_established")) / 2 if valid else "",
            "dependency_maintenance_rate": sum(rate(x) for x in ("object_dependency_maintained", "cover_dependency_maintained")) / 2 if valid else "",
            "ready_to_response_latency_s": mean_nested("ready_to_response_latency_s"),
            "done_to_next_action_latency_s": mean_nested("done_to_next_action_latency_s"),
            "inactive_agent_hold_compliance": rate("inactive_agent_hold_compliance"),
            "premature_action_rate": sum(v["collaboration_metrics"].get("premature_action_count", 0) > 0 for v in valid) / len(valid) if valid else "",
            "stale_wrong_ready_rate": sum(v["collaboration_metrics"].get("stale_or_wrong_ready_count", 0) > 0 for v in valid) / len(valid) if valid else "",
            "peer_workspace_intrusion_rate": rate("peer_workspace_intrusion"),
            "deadlock_rate": rate("deadlock"),
            "dependency_violations_per_episode": sum(v["collaboration_metrics"].get("dependency_violations", 0) for v in valid) / len(valid) if valid else "",
            "collaboration_valid_task_success": sum(v.get("collaboration_valid_success", False) for v in valid) / len(valid) if valid else "",
        })
    _write_csv(output / "phase_funnel.csv", list(funnel_rows[0]) if funnel_rows else ["condition"], funnel_rows)
    _write_csv(output / "failure_by_phase.csv", ["condition", "phase", "count", "rate"], phase_failure_rows)
    _write_csv(output / "failure_by_reason.csv", ["condition", "reason", "count", "rate"], reason_rows)
    _write_csv(output / "failure_by_agent.csv", ["condition", "agent", "count", "rate"], agent_rows)
    _write_csv(output / "dependency_metrics.csv", list(dependency_rows[0]) if dependency_rows else ["condition"], dependency_rows)
    condition_summaries = {}
    for cell, values in sorted(cells.items()):
        valid = [value for value in values if value.get("valid_scenario")]
        valid_plans = [value for value in valid
                       if value["vlm_metrics"].get("output_schema_valid") is True
                       and value["vlm_metrics"].get("target_grounding_correct") is True
                       and value["vlm_metrics"].get("physically_feasible_plan") is True]
        condition_summaries[cell] = {
            "episodes": len(values), "valid_scenarios": len(valid),
            "full_task_successes": sum(v.get("full_task_success", False) for v in values),
            "collaboration_valid_successes": sum(v.get("collaboration_valid_success", False) for v in values),
            "vlm_output_schema_valid_rate": (sum(v["vlm_metrics"].get("output_schema_valid") is True for v in valid) / len(valid) if valid else None),
            "vlm_assignment_validity": None,
            "vlm_assignment_source": "fixed_supervisor_schedule",
            "target_grounding_accuracy": (sum(v["vlm_metrics"].get("target_grounding_correct") is True for v in valid) / len(valid) if valid else None),
            "physically_feasible_plan_rate": (sum(v["vlm_metrics"].get("physically_feasible_plan") is True for v in valid) / len(valid) if valid else None),
            "task_success_given_valid_plan": (sum(v.get("full_task_success", False) for v in valid_plans) / len(valid_plans) if valid_plans else None),
            "vlm_caused_failures": sum((v.get("first_causal_failure") or {}).get("category") in ("perception_planning", "grounding") for v in valid),
            "valid_vlm_plan_but_vla_motion_failed": sum(v["vlm_metrics"].get("plan_valid_motion_failed") is True for v in valid),
        }
    aggregate = {
        "schema": "coverobjects_aggregate_diagnostics_v1", "episodes": len(diagnoses),
        "valid_scenarios": sum(v.get("valid_scenario", False) for v in diagnoses),
        "conditions": condition_summaries,
        "insufficient_telemetry": sorted({item for value in diagnoses
                                           for item in value.get("insufficient_telemetry", [])}),
        "artifacts": {name: str(output / name) for name in (
            "phase_funnel.csv", "failure_by_phase.csv", "failure_by_reason.csv",
            "failure_by_agent.csv", "dependency_metrics.csv")},
    }
    _atomic_json(output / "aggregate_diagnostics.json", aggregate)
    return aggregate
