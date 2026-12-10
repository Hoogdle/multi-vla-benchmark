#!/usr/bin/env python3
"""Frozen Table 2/3 protocol for learned-policy Middle Chair rollouts.

This module is evaluator-only.  It reads physical events and action provenance;
it never imports Isaac Sim, produces actions, or changes a detector threshold.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Iterable


AGENTS = ("north_left", "south_left", "south_right")
CONDITIONS = (
    "vlm_off__memory_off",
    "vlm_on__memory_off",
    "vlm_off__memory_on",
    "vlm_on__memory_on",
)
DISPLAY = {
    "vlm_off__memory_off": "Reference / Memory OFF",
    "vlm_on__memory_off": "VLM / Memory OFF",
    "vlm_off__memory_on": "Reference / Memory ON",
    "vlm_on__memory_on": "VLM / Memory ON",
}
FAILURE_CATEGORIES = (
    "perception/planning",
    "basic manipulation",
    "dependency establishment",
    "dependency maintenance",
    "communication/timing",
    "dependent execution",
    "completion/button",
    "post-completion/outfeed",
    "infrastructure/invalid",
)
INFRA_PREFIXES = (
    "runtime_error", "missing_result", "checkpoint_mismatch", "server_",
    "connection_", "environment_terminated_before_success",
)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    except (OSError, json.JSONDecodeError):
        return []
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    temporary.replace(path)


def tree_sha256(path: Path) -> str:
    """Stable digest of a file or directory, including relative names."""

    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.read_bytes())
        return digest.hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(
        item for item in path.rglob("*")
        if item.is_file()
        and "__pycache__" not in item.parts
        and item.suffix not in {".pyc", ".pyo"}
    )
    for item in files:
        relative = item.relative_to(path).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with item.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _first(events: list[dict], names: set[str], agent: str | None = None) -> dict | None:
    return next((row for row in events if row.get("event") in names and (
        agent is None or row.get("agent") == agent
    )), None)


def _time(row: dict | None) -> float | None:
    if not row:
        return None
    value = row.get("sim_time_s")
    if isinstance(value, (int, float)):
        return float(value)
    frame = row.get("frame", row.get("step"))
    return float(frame) / 50.0 if isinstance(frame, int) else None


def _assignment(events: list[dict]) -> dict[str, dict]:
    row = _first(events, {"assignment_for_motor_eval"}) or {}
    plan = row.get("plan")
    assignments = plan.get("assignments") if isinstance(plan, dict) else None
    return assignments if isinstance(assignments, dict) else {}


def _intervention_in_interval(action_rows: list[dict], start: float, end: float | None) -> bool:
    for row in action_rows:
        timestamp = row.get("sim_time_s")
        if not isinstance(timestamp, (int, float)) or timestamp < start:
            continue
        if end is not None and timestamp > end:
            continue
        for values in (row.get("agents") or {}).values():
            reasons = values.get("difference_reason_codes") if isinstance(values, dict) else []
            if any(
                str(reason).startswith(("blocked_", "premature_", "stale_"))
                for reason in reasons or []
            ):
                return True
    return False


def build_dependency_events(
    episode_id: str,
    events: list[dict],
    action_rows: list[dict],
) -> list[dict]:
    """Build physical producer→consumer opportunities for consecutive jobs."""

    assignments = _assignment(events)
    feasibility = _first(events, {"plan_feasibility_verified"})
    eligible_time = _time(feasibility)
    output = []
    for index, (producer, consumer) in enumerate(zip(AGENTS, AGENTS[1:]), start=1):
        producer_job = assignments.get(producer) if isinstance(assignments.get(producer), dict) else {}
        consumer_job = assignments.get(consumer) if isinstance(assignments.get(consumer), dict) else {}
        same_agent = producer == consumer
        eligible = bool(feasibility and producer_job and consumer_job and not same_agent)
        insertion = _first(events, {"physical_insertion_verified"}, producer)
        release = _first(
            events,
            {"physical_release_verified", "physical_release_retention_verified"},
            producer,
        )
        retention = _first(
            events,
            {"physical_post_release_retention_verified", "physical_release_retention_verified"},
            producer,
        )
        retreat = _first(events, {"home_retreat_verified"}, producer)
        # The preservation interval is defined by physical-workspace events,
        # not by an access grant or READY/DONE communication bit.  The runtime
        # emits workspace_approach_started when the consumer begins its job and
        # home_retreat_verified only after release, retention, and physical
        # clearance have all passed their frozen gates.
        use_start = _first(events, {"workspace_approach_started"}, consumer)
        use_done = _first(events, {"home_retreat_verified"}, consumer)
        establishment_rows = [insertion, release, retention, retreat]
        establishment_time = (
            max(_time(row) for row in establishment_rows)
            if all(row is not None and _time(row) is not None for row in establishment_rows)
            else None
        )
        use_start_time = _time(use_start)
        established_at_use_start = (
            None if use_start is None
            else use_start.get("dependency_established_at_use_start")
        )
        established = bool(
            eligible
            and establishment_time is not None
            and (use_start_time is None or establishment_time <= use_start_time)
            and established_at_use_start is not False
        )
        losses = [
            row for row in events
            if row.get("event") == "dependency_condition_lost"
            and row.get("producer_agent") == producer
            and row.get("consumer_agent") == consumer
            and (use_start_time is None or (_time(row) or -1) >= use_start_time)
        ]
        first_loss = losses[0] if losses else None
        if not eligible:
            outcome = "not_eligible"
        elif not established:
            outcome = "not_established"
        elif use_start_time is None or _time(use_done) is None:
            outcome = "lost" if first_loss is not None else "unresolved"
        elif first_loss is not None and (_time(first_loss) or math.inf) <= (_time(use_done) or -1):
            outcome = "lost"
        else:
            outcome = "preserved"
        interval_start = use_start_time if use_start_time is not None else establishment_time
        interval_end = _time(use_done)
        output.append({
            "schema": "chair_dependency_event_v1",
            "dependency_id": f"{episode_id}:transition_{index}:{producer}_to_{consumer}",
            "episode_id": episode_id,
            "job_id": {
                "producer": f"{producer}:{producer_job.get('source_leg')}:{producer_job.get('target_socket')}",
                "consumer": f"{consumer}:{consumer_job.get('source_leg')}:{consumer_job.get('target_socket')}",
            },
            "grasp_id": {
                "producer": f"grasp:{producer}:{producer_job.get('source_leg')}",
                "consumer": f"grasp:{consumer}:{consumer_job.get('source_leg')}",
            },
            "transfer_id": f"transition:{producer}_to_{consumer}",
            "producer_agent(s)": [producer],
            "consumer_agent(s)": [consumer],
            "transition_type": "same_agent_transition" if same_agent else "partner_dependency",
            "included_in_primary_partner_denominator": eligible and not same_agent,
            "eligible": eligible,
            "eligible_time": eligible_time,
            "established": established,
            "established_time": establishment_time if established else None,
            "use_started_time": use_start_time,
            "use_completed_time": _time(use_done),
            "first_condition_loss_time": _time(first_loss),
            "outcome": outcome,
            "failure_detail": (
                (first_loss or {}).get("physical_evidence")
                if outcome == "lost"
                else "consumer_started_before_physical_establishment"
                if eligible and use_start_time is not None and not established
                else "producer_physical_establishment_missing"
                if eligible and not established
                else None
            ),
            "recovery_observed": any(
                row.get("event") == "dependency_condition_restored"
                and row.get("producer_agent") == producer
                and row.get("consumer_agent") == consumer
                for row in events
            ),
            "supervisor_intervention_during_interval": (
                _intervention_in_interval(action_rows, interval_start, interval_end)
                if interval_start is not None else False
            ),
            "physical_establishment_evidence": {
                "insertion_event": insertion,
                "release_event": release,
                "post_release_retention_event": retention,
                "producer_retreat_event": retreat,
                "ready_or_done_bits_used_as_establishment": False,
            },
        })
    return output


def write_detector_preflight(root: Path) -> dict:
    """Exercise dependency outcomes on synthetic events outside ``runs/``.

    These records validate aggregation semantics only.  They are deliberately
    ineligible for either paper table and can never be discovered by
    :func:`aggregate`.
    """

    plan = {"assignments": {
        "north_left": {"source_leg": "LEG_A", "target_socket": "SOCKET_NORTH"},
        "south_left": {"source_leg": "LEG_B", "target_socket": "SOCKET_SOUTH_LEFT"},
        "south_right": {"source_leg": "LEG_C", "target_socket": "SOCKET_SOUTH_RIGHT"},
    }}

    def row(event: str, step: int, agent: str | None = None, **values) -> dict:
        return {
            "event": event, "step": step, "frame": step,
            "sim_time_s": step / 50.0, "agent": agent, **values,
        }

    common = [
        row("assignment_for_motor_eval", 1, plan=plan),
        row("plan_feasibility_verified", 2),
        row("physical_insertion_verified", 10, "north_left"),
        row("physical_release_verified", 11, "north_left"),
        row("physical_post_release_retention_verified", 12, "north_left"),
        row("home_retreat_verified", 13, "north_left"),
        row(
            "workspace_approach_started", 14, "south_left",
            dependency_established_at_use_start=True,
        ),
        row("home_retreat_verified", 20, "south_left"),
    ]
    cases = {
        "preserved": list(common),
        "lost": [
            *common[:-1],
            row(
                "dependency_condition_lost", 18, "north_left",
                producer_agent="north_left", consumer_agent="south_left",
                physical_evidence={"retained": False},
            ),
            common[-1],
        ],
        "unresolved": list(common[:-1]),
        "not_established": [
            *common[:6],
            row(
                "workspace_approach_started", 14, "south_left",
                dependency_established_at_use_start=False,
            ),
            common[-1],
        ],
        "not_eligible": [value for value in common if value["event"] != "plan_feasibility_verified"],
    }
    reports = {}
    directory = root / "preflight" / "synthetic_dependency_detector"
    directory.mkdir(parents=True, exist_ok=True)
    for expected, events in cases.items():
        dependency = build_dependency_events(f"preflight:{expected}", events, [])[0]
        passed = dependency["outcome"] == expected
        reports[expected] = {
            "expected": expected,
            "observed": dependency["outcome"],
            "passed": passed,
        }
        write_jsonl(directory / f"{expected}_events.jsonl", events)
        write_jsonl(directory / f"{expected}_dependency_events.jsonl", [dependency])
    report = {
        "schema": "chair_dependency_detector_preflight_v1",
        "role": "synthetic_detector_validation_only",
        "eligible_for_table2_or_table3": False,
        "stored_outside_runs_tree": True,
        "cases": reports,
        "passed": all(value["passed"] for value in reports.values()),
    }
    if not report["passed"]:
        raise AssertionError(f"Chair dependency detector preflight failed: {reports}")
    atomic_json(root / "preflight" / "detector_preflight.json", report)
    return report


def _failure_category(reason: str | None, diagnosis: dict) -> str | None:
    if reason is None:
        return None
    prefix = reason.split(":", 1)[0]
    if prefix.startswith(INFRA_PREFIXES):
        return "infrastructure/invalid"
    original = ((diagnosis.get("first_causal_failure") or {}).get("category"))
    mapping = {
        "perception_planning": "perception/planning",
        "grounding": "perception/planning",
        "approach": "basic manipulation",
        "contact_grasp": "basic manipulation",
        "individual_manipulation": "basic manipulation",
        "dependency_establishment": "dependency establishment",
        "dependency_maintenance": "dependency maintenance",
        "communication_timing": "communication/timing",
        "completion": "completion/button",
        "outbound": "post-completion/outfeed",
        "timeout": "dependent execution",
        "deadlock": "communication/timing",
        "invalid_scenario": "infrastructure/invalid",
    }
    return mapping.get(original, "dependent execution")


def build_episode_summary(
    episode: Path,
    *,
    task: str,
    version: str,
    backbone: str,
    condition: str,
    seed: int,
    checkpoint_hashes: dict,
    evaluator_contract_valid: bool,
    invalid_reason: str | None = None,
) -> dict:
    result = read_json(episode / "result.json", {}) or {}
    diagnosis = read_json(episode / "episode_diagnosis.json", {}) or {}
    trial = read_json(episode / "trial.json", {}) or {}
    events = read_jsonl(episode / "events.jsonl")
    actions = read_jsonl(episode / "action_pipeline.jsonl")
    reason = result.get("failure") or trial.get("failure")
    if not result:
        invalid_reason = invalid_reason or "missing_result"
    if isinstance(reason, str) and reason.startswith(INFRA_PREFIXES):
        invalid_reason = invalid_reason or reason
    # A spawn that is physically invalid before the policy acts is not a
    # policy failure.  In contrast, a valid spawn paired with a VLM-produced
    # infeasible assignment remains a valid perception/planning failure.
    if diagnosis.get("valid_scenario") is False:
        invalid_reason = invalid_reason or f"invalid_scenario:{reason or 'unspecified'}"
    if not evaluator_contract_valid:
        invalid_reason = invalid_reason or "execution_contract_mismatch"
    valid = invalid_reason is None
    dependency_rows = build_dependency_events(
        f"{backbone}:{condition}:{seed}", events, actions
    ) if events else []
    write_jsonl(episode / "dependency_events.jsonl", dependency_rows)

    intervention_count = 0
    early = wrong = stale = 0
    for row in actions:
        for values in (row.get("agents") or {}).values():
            reasons = values.get("difference_reason_codes", []) if isinstance(values, dict) else []
            intervention_count += any(
                str(item).startswith((
                    "blocked_", "translation_norm_clamped", "rotation_norm_clamped"
                ))
                for item in reasons
            )
            early += sum(
                str(item).startswith("premature_")
                and str(item).endswith(("READY", "DONE"))
                for item in reasons
            )
            stale += sum(
                str(item).startswith("stale_")
                and str(item).endswith(("READY", "DONE"))
                for item in reasons
            )
            wrong += sum("wrong_" in str(item) for item in reasons)
    interventions = result.get("interventions") or {}
    signal_rejections = int(interventions.get("invalid_ready", 0)) + int(
        interventions.get("invalid_done", 0)
    )
    first_failure = diagnosis.get("first_causal_failure") or {}
    failure_reason = first_failure.get("reason") or reason
    summary = {
        "schema": "chair_episode_summary_v1",
        "task": task,
        "version": version,
        "backbone": backbone,
        "condition": condition,
        "seed": seed,
        "checkpoint_hashes": checkpoint_hashes,
        "full_task_success": bool(valid and result.get("success") is True),
        "last_completed_milestone": diagnosis.get("last_completed_phase") or diagnosis.get(
            "furthest_valid_milestone"
        ),
        "terminal_phase": (
            (diagnosis.get("terminal_failure") or {}).get("phase")
            or ("outbound_final_state" if result.get("success") is True else None)
        ),
        "failure_category": (
            "infrastructure/invalid" if not valid else _failure_category(failure_reason, diagnosis)
        ),
        "failure_reason": invalid_reason if not valid else failure_reason,
        "responsible_agent": (
            "supervisor/runtime" if not valid else first_failure.get("agent")
        ),
        "simulated_steps": int(result.get("steps", 0) or 0),
        "control_steps": int(result.get("steps", 0) or 0),
        "simulated_time_s": float(result.get("steps", 0) or 0) / 50.0,
        "control_time_s": float(result.get("steps", 0) or 0) / 50.0,
        "motor_override_count": int(intervention_count),
        "signal_rejection_count": signal_rejections,
        "early_signal_count": int(early),
        "wrong_signal_count": int(wrong),
        "stale_signal_count": int(stale),
        "dependency_violation_counts": {
            "premature_READY_or_DONE": int(early),
            "wrong_owner_signal": int(wrong),
            "stale_READY_or_DONE": int(stale),
            "non_owner_entry_attempt_blocked": int(
                interventions.get("non_owner_motion_blocks", 0)
            ),
            "peer_button_motion_attempt_blocked": int(
                interventions.get("peer_button_motion_blocks", 0)
            ),
            "physically_invalid_READY": int(interventions.get("invalid_ready", 0)),
            "physically_invalid_DONE": int(interventions.get("invalid_done", 0)),
        },
        "valid_for_table": valid,
        "invalid_reason": invalid_reason,
        "learned_policy_closed_loop": True,
        "teacher_or_synthetic": False,
        "dependency_event_count": len(dependency_rows),
    }
    atomic_json(episode / "episode_summary.json", summary)
    return summary


def _bootstrap_ratio(episode_counts: list[tuple[int, int]], samples: int = 10_000) -> list[float] | None:
    if not episode_counts or sum(denominator for _, denominator in episode_counts) == 0:
        return None
    rng = random.Random(230519)
    values = []
    for _ in range(samples):
        draw = [episode_counts[rng.randrange(len(episode_counts))] for _ in episode_counts]
        numerator = sum(row[0] for row in draw)
        denominator = sum(row[1] for row in draw)
        if denominator:
            values.append(numerator / denominator)
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def _bootstrap_paired_ratio_difference(
    left: list[tuple[int, int]], right: list[tuple[int, int]], samples: int = 10_000
) -> list[float] | None:
    if len(left) != len(right) or not left:
        return None
    rng = random.Random(230520)
    values = []
    for _ in range(samples):
        indices = [rng.randrange(len(left)) for _ in left]
        left_n = sum(left[index][0] for index in indices)
        left_d = sum(left[index][1] for index in indices)
        right_n = sum(right[index][0] for index in indices)
        right_d = sum(right[index][1] for index in indices)
        if left_d and right_d:
            values.append(right_n / right_d - left_n / left_d)
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def _episode_dir(root: Path, backbone: str, condition: str, seed: int) -> Path:
    return root / "runs" / backbone / condition / str(seed)


def aggregate(root: Path, *, backbone: str, seeds: tuple[int, ...]) -> dict:
    """Write Table 2/3 and a completion audit from the exact same valid rollouts."""

    summaries: dict[str, dict[int, dict]] = defaultdict(dict)
    dependencies: dict[str, dict[int, list[dict]]] = defaultdict(dict)
    duplicates = []
    valid_artifact_paths: dict[tuple[str, int], list[str]] = defaultdict(list)
    run_root = root / "runs" / backbone
    if run_root.is_dir():
        for path in run_root.rglob("episode_summary.json"):
            value = read_json(path)
            if not isinstance(value, dict) or value.get("valid_for_table") is not True:
                continue
            condition = value.get("condition")
            seed = value.get("seed")
            if condition in CONDITIONS and isinstance(seed, int):
                valid_artifact_paths[(condition, seed)].append(str(path.resolve()))
    duplicates = [
        {"condition": condition, "seed": seed, "paths": sorted(paths)}
        for (condition, seed), paths in sorted(valid_artifact_paths.items())
        if len(paths) > 1
    ]
    for condition in CONDITIONS:
        for seed in seeds:
            episode = _episode_dir(root, backbone, condition, seed)
            summary = read_json(episode / "episode_summary.json")
            if isinstance(summary, dict):
                summaries[condition][seed] = summary
                dependencies[condition][seed] = read_jsonl(episode / "dependency_events.jsonl")

    table2_cells = {}
    table3_cells = {}
    for condition in CONDITIONS:
        valid = {
            seed: row for seed, row in summaries[condition].items()
            if row.get("valid_for_table") is True
            and row.get("learned_policy_closed_loop") is True
            and row.get("teacher_or_synthetic") is False
        }
        successes = sum(row.get("full_task_success") is True for row in valid.values())
        complete = len(valid) == len(seeds)
        table2_cells[condition] = {
            "label": DISPLAY[condition],
            "status": "complete" if complete else "incomplete",
            "success_count": successes if complete else None,
            "N": len(valid),
            "prescribed_N": len(seeds),
            "success_rate": successes / len(valid) if complete and valid else None,
            "wilson_95": wilson(successes, len(valid)) if complete else None,
            "invalid_count": sum(
                row.get("valid_for_table") is False for row in summaries[condition].values()
            ),
            "missing_count": len(seeds) - len(summaries[condition]),
        }
        raw_counts = Counter()
        per_episode_e = []
        per_episode_p = []
        for seed in valid:
            rows = [
                row for row in dependencies[condition].get(seed, [])
                if row.get("included_in_primary_partner_denominator") is True
            ]
            counts = Counter(row.get("outcome") for row in rows)
            eligible = sum(row.get("eligible") is True for row in rows)
            established = sum(row.get("established") is True for row in rows)
            preserved = counts["preserved"]
            raw_counts.update({
                "eligible": eligible, "established": established,
                "preserved": preserved, "lost": counts["lost"],
                "unresolved": counts["unresolved"],
                "not_established": counts["not_established"],
                "not_eligible": counts["not_eligible"],
            })
            per_episode_e.append((established, eligible))
            per_episode_p.append((preserved, established))
        table3_cells[condition] = {
            "label": DISPLAY[condition],
            "status": "complete" if complete else "incomplete",
            **{key: int(raw_counts[key]) for key in (
                "eligible", "established", "preserved", "lost", "unresolved",
                "not_established", "not_eligible",
            )},
            "E": (
                raw_counts["established"] / raw_counts["eligible"]
                if complete and raw_counts["eligible"] else None
            ),
            "P": (
                raw_counts["preserved"] / raw_counts["established"]
                if complete and raw_counts["established"] else None
            ),
            "E_cluster_bootstrap_95": _bootstrap_ratio(per_episode_e) if complete else None,
            "P_cluster_bootstrap_95": _bootstrap_ratio(per_episode_p) if complete else None,
            "P_display": "N/A" if complete and raw_counts["established"] == 0 else None,
        }

    paired = {}
    for left_index, left in enumerate(CONDITIONS):
        for right in CONDITIONS[left_index + 1:]:
            common = [
                seed for seed in seeds
                if summaries[left].get(seed, {}).get("valid_for_table") is True
                and summaries[right].get(seed, {}).get("valid_for_table") is True
            ]
            left_only = sum(
                summaries[left][seed].get("full_task_success") is True
                and summaries[right][seed].get("full_task_success") is not True
                for seed in common
            )
            right_only = sum(
                summaries[right][seed].get("full_task_success") is True
                and summaries[left][seed].get("full_task_success") is not True
                for seed in common
            )
            dependency_counts = {}
            for side in (left, right):
                e_counts, p_counts = [], []
                for seed in common:
                    dep_rows = [
                        row for row in dependencies[side].get(seed, [])
                        if row.get("included_in_primary_partner_denominator") is True
                    ]
                    established = sum(row.get("established") is True for row in dep_rows)
                    eligible = sum(row.get("eligible") is True for row in dep_rows)
                    preserved = sum(row.get("outcome") == "preserved" for row in dep_rows)
                    e_counts.append((established, eligible))
                    p_counts.append((preserved, established))
                dependency_counts[side] = {"E": e_counts, "P": p_counts}
            left_e = dependency_counts[left]["E"]
            right_e = dependency_counts[right]["E"]
            left_p = dependency_counts[left]["P"]
            right_p = dependency_counts[right]["P"]
            e_left_d = sum(row[1] for row in left_e)
            e_right_d = sum(row[1] for row in right_e)
            p_left_d = sum(row[1] for row in left_p)
            p_right_d = sum(row[1] for row in right_p)
            paired[f"{left}__vs__{right}"] = {
                "paired_seed_count": len(common),
                "paired_seeds": common,
                "left_success_right_failure": left_only,
                "left_failure_right_success": right_only,
                "success_rate_difference_right_minus_left": (
                    (right_only - left_only) / len(common) if common else None
                ),
                "E_difference_right_minus_left": (
                    sum(row[0] for row in right_e) / e_right_d
                    - sum(row[0] for row in left_e) / e_left_d
                    if e_left_d and e_right_d else None
                ),
                "E_difference_paired_cluster_bootstrap_95": (
                    _bootstrap_paired_ratio_difference(left_e, right_e)
                ),
                "P_difference_right_minus_left": (
                    sum(row[0] for row in right_p) / p_right_d
                    - sum(row[0] for row in left_p) / p_left_d
                    if p_left_d and p_right_d else None
                ),
                "P_difference_paired_cluster_bootstrap_95": (
                    _bootstrap_paired_ratio_difference(left_p, right_p)
                ),
                "complete": len(common) == len(seeds),
            }

    table2 = {
        "schema": "chair_table2_raw_v1", "backbone": backbone,
        "seed_protocol": "same_held_out_seed_paired_across_four_conditions",
        "seeds": list(seeds), "cells": table2_cells, "paired_comparisons": paired,
    }
    table3 = {
        "schema": "chair_table3_raw_v1", "backbone": backbone,
        "definitions": {
            "E": "established / eligible",
            "P": "preserved / established",
            "uncertainty": "10000-replicate episode-cluster bootstrap",
            "same_agent_transition": "excluded from primary partner-dependency denominator",
        },
        "seeds": list(seeds), "cells": table3_cells,
        "paired_comparisons": paired,
    }
    atomic_json(root / "TABLE2_RAW.json", table2)
    atomic_json(root / "TABLE3_RAW.json", table3)

    table2_lines = [
        "# Table 2 — Middle Chair full-task success", "",
        "| Condition | Success | Rate | 95% Wilson interval | Status |",
        "|---|---:|---:|---:|---|",
    ]
    table3_lines = [
        "# Table 3 — Middle Chair physical dependencies", "",
        "| Condition | eligible | established | preserved | lost | unresolved | E | P | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for condition in CONDITIONS:
        c2, c3 = table2_cells[condition], table3_cells[condition]
        if c2["status"] == "complete":
            interval = c2["wilson_95"]
            table2_lines.append(
                f"| {c2['label']} | {c2['success_count']}/{c2['N']} | "
                f"{c2['success_rate']:.1%} | [{interval[0]:.1%}, {interval[1]:.1%}] | complete |"
            )
        else:
            table2_lines.append(
                f"| {c2['label']} | —/{c2['prescribed_N']} | incomplete | incomplete | "
                f"incomplete ({c2['N']} valid) |"
            )
        e_text = f"{c3['E']:.1%}" if c3["E"] is not None else (
            "incomplete" if c3["status"] != "complete" else "N/A"
        )
        p_text = f"{c3['P']:.1%}" if c3["P"] is not None else (
            "incomplete" if c3["status"] != "complete" else "N/A"
        )
        table3_lines.append(
            f"| {c3['label']} | {c3['eligible']} | {c3['established']} | "
            f"{c3['preserved']} | {c3['lost']} | {c3['unresolved']} | "
            f"{e_text} | {p_text} | {c3['status']} |"
        )
    (root / "TABLE2.md").write_text("\n".join(table2_lines) + "\n")
    (root / "TABLE3.md").write_text("\n".join(table3_lines) + "\n")

    checkpoint_sets = {
        condition: sorted({
            json.dumps(row.get("checkpoint_hashes"), sort_keys=True)
            for row in summaries[condition].values()
            if row.get("valid_for_table") is True
        }) for condition in CONDITIONS
    }
    all_checkpoint_sets = {item for values in checkpoint_sets.values() for item in values}
    result_rows = {
        (condition, seed): (
            read_json(_episode_dir(root, backbone, condition, seed) / "result.json", {}) or {}
        )
        for condition in CONDITIONS for seed in summaries[condition]
    }
    camera_contracts = {
        row.get("vlm_camera_contract") for row in result_rows.values() if row
    }
    timeouts = {row.get("max_steps") for row in result_rows.values() if row}
    seed_mismatch = any(
        row.get("seed") != seed
        or row.get("condition") != condition
        or row.get("backbone") != backbone
        for condition in CONDITIONS for seed, row in summaries[condition].items()
    )
    cell_missing = {
        condition: sorted(set(seeds) - set(summaries[condition])) for condition in CONDITIONS
    }
    checkpoint_mixing = len(all_checkpoint_sets) > 1
    vlm_fallback_detected = any(
        (read_json(_episode_dir(root, backbone, condition, seed) / "result.json", {}) or {}).get(
            "coordinator"
        ) != ("vlm" if condition.startswith("vlm_on") else "baseline")
        for condition in CONDITIONS for seed in summaries[condition]
    )
    controller_change_detected = any(
        row.get("controller") != backbone for row in result_rows.values()
    )
    control_hz_change_detected = any(
        row.get("control_hz") != 50 for row in result_rows.values()
    )
    stiffness_or_damping_change_detected = any(
        row.get("stiffness_or_damping_changed") is not False
        for row in result_rows.values()
    )
    oracle_or_replay_motor_action_detected = any(
        row.get("oracle_motor_actions") is not False
        or row.get("object_pose_replay") is not False
        for row in result_rows.values()
    )
    camera_contract_mixing = len(camera_contracts) > 1
    timeout_mixing = len(timeouts) > 1
    invalid_rollout_included = any(
        table2_cells[condition]["N"] != sum(
            row.get("valid_for_table") is True for row in summaries[condition].values()
        ) for condition in CONDITIONS
    )
    blocking_findings = {
        "cell_missing": any(cell_missing.values()),
        "cell_duplicates": bool(duplicates),
        "seed_mismatch": seed_mismatch,
        "checkpoint_mixing": checkpoint_mixing,
        "vlm_fallback_detected": vlm_fallback_detected,
        "controller_change_detected": controller_change_detected,
        "control_hz_change_detected": control_hz_change_detected,
        "stiffness_or_damping_change_detected": stiffness_or_damping_change_detected,
        "oracle_or_replay_motor_action_detected": oracle_or_replay_motor_action_detected,
        "camera_contract_mixing": camera_contract_mixing,
        "timeout_mixing": timeout_mixing,
        "invalid_rollout_included": invalid_rollout_included,
    }
    audit = {
        "schema": "chair_final_evaluation_audit_v1",
        "cell_missing": cell_missing,
        "cell_duplicates": duplicates,
        "seed_mismatch": seed_mismatch,
        "checkpoint_mixing": checkpoint_mixing,
        "vlm_fallback_detected": vlm_fallback_detected,
        "controller_change_detected": controller_change_detected,
        "control_hz_change_detected": control_hz_change_detected,
        "stiffness_or_damping_change_detected": stiffness_or_damping_change_detected,
        "oracle_or_replay_motor_action_detected": oracle_or_replay_motor_action_detected,
        "camera_contract_mixing": camera_contract_mixing,
        "camera_contracts": sorted(str(value) for value in camera_contracts),
        "timeout_mixing": timeout_mixing,
        "timeouts_control_steps": sorted(value for value in timeouts if isinstance(value, int)),
        "invalid_rollout_included": invalid_rollout_included,
        "same_valid_rollouts_used_for_table2_and_table3": True,
        "checkpoint_hash_sets": checkpoint_sets,
        "blocking_findings": blocking_findings,
        "complete": (
            all(cell["status"] == "complete" for cell in table2_cells.values())
            and not any(blocking_findings.values())
        ),
    }
    prior_audit = read_json(root / "instrumentation_audit.json", {}) or {}
    audit["preflight"] = prior_audit.get("preflight", prior_audit)
    atomic_json(root / "instrumentation_audit.json", audit)
    analysis = [
        "# Middle Chair collaboration analysis", "",
        "All statistics below are derived from the same valid learned-policy closed-loop "
        "rollouts used by Table 2 and Table 3. Teacher, synthetic, open-loop, and invalid "
        "runs are excluded. In the paper, **Chair means Middle Chair** and never Easy Desk.",
        "", "## Outcome and physical dependency funnel", "",
        "| Condition | Valid | Success | E | P | Lost | Unresolved |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        c2, c3 = table2_cells[condition], table3_cells[condition]
        success_text = (
            f"{c2['success_count']}/{c2['N']} ({c2['success_rate']:.1%})"
            if c2["status"] == "complete" else "incomplete"
        )
        e_text = f"{c3['E']:.1%}" if c3["E"] is not None else (
            "N/A" if c3["status"] == "complete" else "incomplete"
        )
        p_text = f"{c3['P']:.1%}" if c3["P"] is not None else (
            "N/A" if c3["status"] == "complete" else "incomplete"
        )
        analysis.append(
            f"| {DISPLAY[condition]} | {c2['N']}/{c2['prescribed_N']} | "
            f"{success_text} | {e_text} | {p_text} | {c3['lost']} | {c3['unresolved']} |"
        )
    analysis.extend(["", "## First-causal failure attribution", ""])
    any_failures = False
    for condition in CONDITIONS:
        counts = Counter(
            row.get("failure_category")
            for row in summaries[condition].values()
            if row.get("valid_for_table") is True
            and row.get("full_task_success") is not True
        )
        if counts:
            any_failures = True
            analysis.append(f"- {DISPLAY[condition]}: " + ", ".join(
                f"{key}={value}" for key, value in sorted(counts.items())
            ))
    if not any_failures:
        analysis.append("No complete valid result set is available yet; no failure rate is inferred.")
    analysis.extend(["", "## Coordination signals and supervisor intervention", ""])
    for condition in CONDITIONS:
        valid_rows = [
            row for row in summaries[condition].values()
            if row.get("valid_for_table") is True
        ]
        totals = Counter()
        for row in valid_rows:
            totals["motor_override"] += int(row.get("motor_override_count", 0))
            totals["signal_rejection"] += int(row.get("signal_rejection_count", 0))
            totals["early"] += int(row.get("early_signal_count", 0))
            totals["wrong"] += int(row.get("wrong_signal_count", 0))
            totals["stale"] += int(row.get("stale_signal_count", 0))
        analysis.append(
            f"- {DISPLAY[condition]} ({len(valid_rows)} valid): motor override={totals['motor_override']}, "
            f"physical signal rejection={totals['signal_rejection']}, early={totals['early']}, "
            f"wrong-owner={totals['wrong']}, stale={totals['stale']}."
        )
    analysis.extend(["", "## Paired-seed comparisons", ""])
    for name, comparison in paired.items():
        analysis.append(
            f"- `{name}`: paired seeds={comparison['paired_seed_count']}/{len(seeds)}, "
            f"success Δ(right−left)={comparison['success_rate_difference_right_minus_left']}, "
            f"E Δ={comparison['E_difference_right_minus_left']}, "
            f"P Δ={comparison['P_difference_right_minus_left']}."
        )
    analysis.extend([
        "", "## Collaboration interpretation", "",
        "E isolates whether a producer physically inserted and retained its leg and actually "
        "retreated before the consumer began. P isolates whether that established state survived "
        "the consumer's approach, pick, carry, preinsert, insertion, release, and clear interval. "
        "READY/DONE bits are logged as communication but never substitute for these physical tests.",
        "", "Paired comparisons use the same seed in all four conditions. A Memory effect is thus "
        "interpreted through establishment/maintenance and intervention changes, while a VLM effect "
        "is interpreted primarily through assignment/grounding and completion decisions. Differences "
        "are reported as paired associations under the frozen supervisory rules; they are not replaced "
        "with oracle instructions when the external VLM fails.",
        "", "A low E with otherwise successful grasps localizes the bottleneck to physical producer "
        "completion/retreat or consumer timing. A high E but low P localizes it to loss of the already "
        "established inserted-leg/clear-workspace condition during dependent execution. High E and P "
        "with low end-to-end success shifts attention to the button or outfeed phases. These statements "
        "are diagnostic rules; a condition-specific empirical claim is made only when its cell is complete.",
    ])
    (root / "ANALYSIS.md").write_text("\n".join(analysis) + "\n")
    return {"table2": table2, "table3": table3, "audit": audit}
