"""Read-only execution instrumentation for the TakingBalls paper tables.

The recorder observes the existing learned-policy runtime.  It does not change
actions, arbitration, thresholds, controller gains, or simulator state.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np


AGENTS = ("north", "south")
CONTROL_HZ = 50.0
SHARED_Y_BOUNDARY_M = 0.30
GRASP_CONTACT_FORCE_N = 0.05
LIFT_DELTA_Z_M = 0.03
NEAR_TCP_M = 0.12
SETTLED_SPEED_MPS = 0.08
COMMAND_DIFF_TOL = 1e-6


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _tensor_value(term, names):
    for name in names:
        value = getattr(term, name, None)
        if value is not None:
            try:
                return value[0].detach().cpu().tolist()
            except Exception:
                return _plain(value)
    return None


class TakingBallsPaperRecorder:
    """Record action provenance and task-specific physical dependencies."""

    def __init__(self, expert, output: Path, *, episode_id: str, backbone: str,
                 condition: str):
        self.expert = expert
        self.output = Path(output)
        self.episode_id = episode_id
        self.backbone = backbone
        self.condition = condition
        self.action_stream = (self.output / "action_stages.jsonl").open("w")
        self.events = []
        self.active = []
        self.next_dependency = 0
        self.previous = self._world()
        self.cycles = {
            agent: {"inside": not self.previous["clear"][agent],
                    "source_ids": set(self.previous["inventory"]["source"][self.expert.plan.color(agent)]),
                    "removed_ids": set(), "used": False}
            for agent in AGENTS
        }
        self.milestones = {agent: {
            "entered_shared": False, "bilateral_contact": False,
            "source_exit": False, "lift": False, "destination_placement": False,
            "done": False, "button": False,
        } for agent in AGENTS}
        self.intervention_totals = Counter()
        self.motor_override_count = 0
        self.signal_rejection_count = 0
        self.early_signal_count = 0
        self.wrong_signal_count = 0
        self.stale_signal_count = 0
        self._before = None

    def _world(self):
        balls = self.expert.balls()
        inventory, unknown = self.expert.inventory(balls)
        contacts = {}
        body_clearance = {}
        for agent in AGENTS:
            contacts[agent] = {
                finger: float(self.expert.env.scene[
                    f"{agent}_{finger}_ball_contact"
                ].data.force_matrix_w.norm(dim=-1).max())
                for finger in ("left", "right")
            }
            sign = 1 if agent == "north" else -1
            body_y = self.expert.env.scene[f"robot_{agent}"].data.body_pos_w[0, :, 1]
            body_clearance[agent] = float((sign * body_y).min())
        return {
            "step": int(self.expert.step),
            "memory": list(self.expert.memory.observation()),
            "owner": self.expert.memory.owner,
            "clear": {a: bool(self.expert.clear(a)) for a in AGENTS},
            "minimum_signed_body_y_m": body_clearance,
            "balls": {name: {"color": ball["color"], "position": ball["pos"].tolist(),
                              "speed_mps": float(ball["speed"])} for name, ball in balls.items()},
            "inventory": _plain(inventory),
            "unclassified_balls": list(unknown),
            "tcp": {a: self.expert.tcp(a)[0][0].detach().cpu().tolist() for a in AGENTS},
            "finger_ball_force_n": contacts,
            "interarm_force_n": float(self.expert.max_interarm_force),
            "shared_workspace_available": bool(
                getattr(self.expert.env, "_basket_center_stop_completed", False)
                and getattr(self.expert.env, "_rail_mode", None) == "rail_off"
            ),
        }

    def before_step(self, action):
        raw = getattr(self.expert, "last_vla_raw_proposals", None)
        if raw is None:
            policy = getattr(self.expert, "policy", None)
            raw = getattr(policy, "last_vla_raw_proposal", {})
        decoded = getattr(self.expert, "last_decoded_commands", None)
        if not decoded:
            decoded = {a: action[0, i * 7:(i + 1) * 7].detach().cpu().numpy()
                       for i, a in enumerate(AGENTS)}
        selected = getattr(self.expert, "last_supervisor_commands", {
            a: action[0, i * 7:(i + 1) * 7].detach().cpu().numpy()
            for i, a in enumerate(AGENTS)
        })
        reasons = getattr(self.expert, "last_reason_codes", {a: [] for a in AGENTS})
        self._before = {
            "step": int(self.expert.step),
            "control_time_s": self.expert.step / CONTROL_HZ,
            "vla_raw_proposal": _plain(raw),
            "decoded_cartesian_gripper_signal_command": _plain(decoded),
            "supervisor_selected_cartesian_gripper_command": _plain(selected),
            "reason_codes": _plain(reasons),
            "policy_memory": list(getattr(self.expert, "last_policy_memory", [])),
            "physical_memory": list(self.expert.memory.observation()),
            "instruction_sha256": getattr(self.expert, "last_instruction_sha256", {}),
        }
        self._reason_counts_before = {
            agent: len(reasons.get(agent, [])) for agent in AGENTS
        }
        for agent in AGENTS:
            selected_value = np.asarray(selected[agent], dtype=float)[:7]
            decoded_value = np.asarray(decoded[agent], dtype=float)[:7]
            if np.max(np.abs(selected_value - decoded_value)) > COMMAND_DIFF_TOL:
                self.motor_override_count += 1
            self.intervention_totals.update(code for code in reasons.get(agent, [])
                                            if code.startswith("supervisor:"))

    def _actuator_record(self):
        result = {}
        for agent in AGENTS:
            arm = self.expert.env.action_manager.get_term(f"{agent}_arm")
            gripper = self.expert.env.action_manager.get_term(f"{agent}_gripper")
            result[agent] = {
                "representation": "relative_EE_translation3_axis_angle3_plus_gripper",
                "raw_cartesian_command": _tensor_value(arm, ("raw_actions", "_raw_actions")),
                "processed_cartesian_command": _tensor_value(
                    arm, ("processed_actions", "_processed_actions")),
                "raw_gripper_command": _tensor_value(gripper, ("raw_actions", "_raw_actions")),
                "processed_gripper_command": _tensor_value(
                    gripper, ("processed_actions", "_processed_actions")),
                "joint_position_target": self.expert.env.scene[
                    f"robot_{agent}"
                ].data.joint_pos_target[0].detach().cpu().tolist(),
            }
        return result

    def after_step(self):
        now = self._world()
        for agent in AGENTS:
            all_codes = getattr(self.expert, "last_reason_codes", {}).get(agent, [])
            new_codes = all_codes[self._reason_counts_before.get(agent, 0):]
            self.intervention_totals.update(code for code in new_codes
                                            if code.startswith("supervisor:"))
            if new_codes:
                self._before["reason_codes"][agent].extend(new_codes)
        memory_before = self._before["physical_memory"]
        memory_after = now["memory"]
        signal_outcomes = {}
        for index, agent in enumerate(AGENTS):
            learned = getattr(self.expert, "predictions", None) is not None
            prediction = np.asarray(self.expert.predictions[agent], dtype=float) if learned else np.zeros(2)
            access = bool(prediction[self.expert.access_index] >= 0.5) if learned else False
            done = bool(prediction[self.expert.done_index] >= 0.5) if learned else False
            stale = done and bool(memory_before[2 + index])
            if stale:
                self.stale_signal_count += 1
            done_accepted = not memory_before[2 + index] and bool(memory_after[2 + index])
            access_accepted = (memory_before[index] == 0 and memory_after[index] == 1)
            codes = list(getattr(self.expert, "last_reason_codes", {}).get(agent, []))
            rejected = [code for code in codes if "rejected" in code or "blocked" in code]
            self.signal_rejection_count += len([c for c in rejected if "signal" in c])
            self.early_signal_count += sum(c == "supervisor:premature_done_signal_rejected" for c in codes)
            self.wrong_signal_count += sum(c == "supervisor:invalid_release_signal_rejected" for c in codes)
            signal_outcomes[agent] = {
                "access_proposed": access, "access_granted_this_step": access_accepted,
                "done_proposed": done, "done_accepted_this_step": done_accepted,
                "stale_done": stale,
            }
        self._before.update({
            "supervisor_signal_outcomes": signal_outcomes,
            "actuator_applied_command": self._actuator_record(),
            "physical_state_after": now,
        })
        self.action_stream.write(json.dumps(self._before, separators=(",", ":")) + "\n")
        self.action_stream.flush()
        self._update_milestones(now)
        self._update_dependencies(self.previous, now)
        self.previous = now

    def _update_milestones(self, now):
        for agent in AGENTS:
            color = self.expert.plan.color(agent)
            if not now["clear"][agent]:
                self.milestones[agent]["entered_shared"] = True
            forces = now["finger_ball_force_n"][agent]
            if min(forces.values()) >= GRASP_CONTACT_FORCE_N:
                self.milestones[agent]["bilateral_contact"] = True
            if len(now["inventory"]["source"][color]) < 5:
                self.milestones[agent]["source_exit"] = True
            tcp_z = now["tcp"][agent][2]
            for name, ball in now["balls"].items():
                if ball["color"] != color:
                    continue
                if name not in now["inventory"]["source"][color] and ball["position"][2] >= tcp_z - 0.18:
                    self.milestones[agent]["lift"] = True
            if now["inventory"][agent][color]:
                self.milestones[agent]["destination_placement"] = True
            if now["memory"][2 + AGENTS.index(agent)]:
                self.milestones[agent]["done"] = True
        if getattr(self.expert.env, "_takingballs_button_pressed", False):
            self.milestones["north"]["button"] = True

    def _event_base(self, producer, consumer, removed_ids, now):
        self.next_dependency += 1
        return {
            "dependency_id": f"{self.episode_id}:dep-{self.next_dependency:03d}",
            "episode_id": self.episode_id,
            "job_grasp_transfer_id": sorted(removed_ids),
            "producer_agents": [producer], "consumer_agents": [consumer],
            "eligible": True, "eligible_time": now["step"] / CONTROL_HZ,
            "established": False, "established_time": None,
            "use_started_time": None, "use_completed_time": None,
            "first_condition_loss_time": None, "outcome": None,
            "failure_detail": None, "recovery_observed": False,
            "supervisor_intervention_during_interval": {},
            "_removed_ids": set(removed_ids), "_consumer_source_ids": None,
            "_consumer_removed": False, "_baseline_interventions": dict(self.intervention_totals),
        }

    def _established(self, event, now):
        producer = event["producer_agents"][0]
        sign = 1 if producer == "north" else -1
        transported_clear = all(
            sign * now["balls"][name]["position"][1] > SHARED_Y_BOUNDARY_M
            for name in event["_removed_ids"] if name in now["balls"]
        )
        stray_in_shared = any(
            name in now["unclassified_balls"] and abs(ball["position"][1]) <= SHARED_Y_BOUNDARY_M
            for name, ball in now["balls"].items()
        )
        return (now["clear"][producer] and transported_clear and not stray_in_shared
                and now["shared_workspace_available"])

    def _close_event(self, event, outcome, now, detail=None):
        event["outcome"] = outcome
        if outcome == "lost":
            event["first_condition_loss_time"] = now["step"] / CONTROL_HZ
        event["failure_detail"] = detail
        delta = {}
        for key, value in self.intervention_totals.items():
            change = value - event["_baseline_interventions"].get(key, 0)
            if change:
                delta[key] = change
        event["supervisor_intervention_during_interval"] = delta
        self.active.remove(event)

    def _update_dependencies(self, previous, now):
        # First update already-open handoff obligations.
        for event in list(self.active):
            producer = event["producer_agents"][0]
            consumer = event["consumer_agents"][0]
            if not event["established"]:
                if self._established(event, now):
                    event["established"] = True
                    event["established_time"] = now["step"] / CONTROL_HZ
                continue
            if not now["clear"][producer]:
                self._close_event(event, "lost", now, "producer_reentered_shared_region")
                continue
            if event["use_started_time"] is None and not now["clear"][consumer]:
                event["use_started_time"] = now["step"] / CONTROL_HZ
                color = self.expert.plan.color(consumer)
                event["_consumer_source_ids"] = set(now["inventory"]["source"][color])
            if event["use_started_time"] is not None:
                color = self.expert.plan.color(consumer)
                current = set(now["inventory"]["source"][color])
                if event["_consumer_source_ids"] - current:
                    event["_consumer_removed"] = True
                if event["_consumer_removed"] and now["clear"][consumer]:
                    event["use_completed_time"] = now["step"] / CONTROL_HZ
                    self._close_event(event, "preserved", now)

        # Detect completed physical uses of the center and create new obligations.
        for agent in AGENTS:
            color = self.expert.plan.color(agent)
            cycle = self.cycles[agent]
            if previous["clear"][agent] and not now["clear"][agent]:
                cycle.update(inside=True,
                             source_ids=set(now["inventory"]["source"][color]),
                             removed_ids=set(), used=False)
            if cycle["inside"]:
                current = set(now["inventory"]["source"][color])
                removed = cycle["source_ids"] - current
                if removed:
                    cycle["removed_ids"].update(removed)
                    cycle["used"] = True
            if cycle["inside"] and now["clear"][agent]:
                consumer = AGENTS[1 - AGENTS.index(agent)]
                consumer_color = self.expert.plan.color(consumer)
                final_source = set(now["inventory"]["source"][color])
                removed_final = set(cycle["removed_ids"]) - final_source
                consumer_remaining = max(
                    0, self.expert.plan.remove(consumer_color)
                    - len(now["inventory"][consumer][consumer_color])
                )
                if removed_final and consumer_remaining > 0:
                    event = self._event_base(agent, consumer, removed_final, now)
                    self.events.append(event)
                    self.active.append(event)
                    if self._established(event, now):
                        event["established"] = True
                        event["established_time"] = now["step"] / CONTROL_HZ
                cycle.update(inside=False, removed_ids=set(), used=False)

    def _last_milestone(self):
        order = ("button", "done", "destination_placement", "lift", "source_exit",
                 "bilateral_contact", "entered_shared")
        for milestone in order:
            agents = [a for a in AGENTS if self.milestones[a][milestone]]
            if agents:
                return {"milestone": milestone, "agents": agents}
        return {"milestone": "episode_started", "agents": []}

    def _failure(self, result):
        if result.get("success"):
            return None, None, None
        raw = result.get("failure") or "timeout"
        if raw.startswith("runtime_error") or raw.startswith("operator_stopped"):
            return "infrastructure/invalid", raw, None
        lost = [e for e in self.events if e["outcome"] == "lost"]
        if lost:
            return "dependency maintenance", lost[0]["failure_detail"], lost[0]["producer_agents"][0]
        not_established = [e for e in self.events if e["outcome"] == "not_established"]
        if not_established:
            return "dependency establishment", not_established[0]["failure_detail"], not_established[0]["producer_agents"][0]
        unresolved = [e for e in self.events if e["outcome"] == "unresolved"]
        if unresolved:
            event = unresolved[0]
            if event["use_started_time"] is None:
                return "communication/timing", "consumer_never_entered_after_establishment", event["consumer_agents"][0]
            return "dependent execution", "consumer_did_not_complete_physical_use", event["consumer_agents"][0]
        if any(self.milestones[a]["button"] for a in AGENTS):
            return "post-completion/outfeed", raw, None
        if all(self.milestones[a]["done"] for a in AGENTS):
            return "completion/button", raw, "north"
        placed = [a for a in AGENTS if self.milestones[a]["destination_placement"]]
        if placed:
            remaining = [a for a in AGENTS if not self.milestones[a]["done"]]
            return "communication/timing", raw, remaining[0] if len(remaining) == 1 else None
        contacted = [a for a in AGENTS if self.milestones[a]["bilateral_contact"]]
        if contacted:
            return "basic manipulation", raw, None
        return "perception/planning", raw, None

    def finalize(self, result):
        now = self._world()
        for event in list(self.active):
            if event["established"]:
                self._close_event(event, "unresolved", now,
                                  "consumer_use_not_completed_before_episode_end")
            else:
                self._close_event(event, "not_established", now,
                                  "producer_never_created_clear_physical_handoff")
        self.action_stream.close()
        clean_events = []
        for event in self.events:
            clean_events.append({k: _plain(v) for k, v in event.items() if not k.startswith("_")})
        with (self.output / "dependency_events.jsonl").open("w") as stream:
            for event in clean_events:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        category, reason, responsible = self._failure(result)
        terminal_phase = {a: self.expert.states[a]["phase"] for a in AGENTS}
        infrastructure = category == "infrastructure/invalid"
        summary = {
            "schema": "takingballs_episode_summary_v1",
            "task": "TakingBalls_CenterStop", "version": "final",
            "backbone": self.backbone, "condition": self.condition,
            "seed": int(result["resolved_seed"]), "episode_id": self.episode_id,
            "checkpoint_hashes": {},
            "full_task_success": bool(result.get("success")),
            "last_completed_milestone": self._last_milestone(),
            "terminal_phase": terminal_phase,
            "failure_category": category,
            "failure_reason": reason,
            "responsible_agent": responsible,
            "simulated_steps": 2 * int(result.get("steps", 0)),
            "physics_steps": 2 * int(result.get("steps", 0)),
            "control_steps": int(result.get("steps", 0)),
            "simulated_time_s": int(result.get("steps", 0)) / CONTROL_HZ,
            "control_time_s": int(result.get("steps", 0)) / CONTROL_HZ,
            "motor_override_count": self.motor_override_count,
            "signal_rejection_count": self.signal_rejection_count,
            "early_signal_count": self.early_signal_count,
            "wrong_signal_count": self.wrong_signal_count,
            "stale_signal_count": self.stale_signal_count,
            "supervisor_interventions": dict(self.intervention_totals),
            "valid_for_table": not infrastructure and self.backbone != "preflight_teacher",
            "invalid_reason": ("detector_preflight_only" if self.backbone == "preflight_teacher"
                               else reason if infrastructure else None),
            "milestones_by_agent": self.milestones,
            "dependency_event_count": len(clean_events),
        }
        (self.output / "episode_summary.json").write_text(json.dumps(summary, indent=2))
        return summary


THRESHOLDS = {
    "control_hz": CONTROL_HZ,
    "shared_y_boundary_m": SHARED_Y_BOUNDARY_M,
    "grasp_contact_force_n": GRASP_CONTACT_FORCE_N,
    "lift_delta_z_m": LIFT_DELTA_Z_M,
    "near_tcp_m": NEAR_TCP_M,
    "settled_speed_mps": SETTLED_SPEED_MPS,
    "command_diff_tolerance": COMMAND_DIFF_TOL,
}
