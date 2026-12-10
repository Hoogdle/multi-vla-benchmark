import json
from pathlib import Path
import tempfile
import unittest

from .phase_diagnostics import PHASES, aggregate_diagnostics, diagnose_episode


def row(step, event, phase, **values):
    return {"step": step, "event": event, "supervisor_phase": phase,
            "instruction_phase": phase, "spawned_shape": "rectangle",
            "memory_state": {}, "cargo": {}, "contact_forces": {}, **values}


class PhaseDiagnosticsTest(unittest.TestCase):
    def test_success_has_no_failure_and_writes_required_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            rows = [
                row(300, "qwen_decision", "inspect", decision={"decision": "approve", "object_shape": "rectangle", "cover_shape": "rectangle"}),
                row(500, "ready_barrier", "object_transfer", waited_frames=2),
                row(600, "rectangle_preload", "object_transfer", stable_contact=True),
                row(900, "rectangle_pose_lift", "object_transfer", object_lift_m=.53),
                row(1100, "rectangle_pose_above_center", "object_transfer"),
                row(1400, "terminal_barrier_complete", "object_transfer", waited_frames=1),
                row(1500, "qwen_decision", "verify_object", decision={"decision": "approve"}),
                row(1800, "ready_barrier", "cover_assembly", waited_frames=3),
                row(1900, "cover_side_clamped", "cover_assembly"),
                row(2200, "cover_side_lift", "cover_assembly", cover_lift_m=.52),
                row(2500, "cover_above_object", "cover_assembly"),
                row(2800, "assembly_measurement", "cover_assembly", measurement={"assembly_verified": True}),
                row(2900, "terminal_barrier_complete", "cover_assembly", waited_frames=1),
                row(3000, "qwen_decision", "verify_cover", decision={"decision": "approve"}),
                row(3100, "physical_button_pressed", "dispatch", depth_m=.04),
                row(3300, "dispatch_verified", "dispatch", measurement={"assembly_verified": True}),
            ]
            (output / "teacher_trace.jsonl").write_text("".join(json.dumps(value) + "\n" for value in rows))
            report = {"shape": "rectangle", "seed": 1, "backend": "pi05", "vlm": True,
                      "memory_bank": True, "checkpoints": {}, "frames": 600,
                      "task_success": True, "result": {"success": True,
                      "task_success_measured": True, "dispatch_verified": True},
                      "final_state": {"max_nonfinger_contact_n": 0.,
                                      "max_inactive_joint_error_rad": 0., "cargo": {}}}
            diagnosis = diagnose_episode(output, report)
            self.assertTrue(diagnosis["full_task_success"])
            self.assertIsNone(diagnosis["first_causal_failure"])
            self.assertIsNone(diagnosis["failed_phase"])
            for name in ("events.jsonl", "episode_diagnosis.json", "phase_contract.json"):
                self.assertTrue((output / name).is_file())

    def test_aggregate_writes_all_paper_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            trial = output / "vlm_on__memory_on" / "trial_01_rectangle"
            trial.mkdir(parents=True)
            (trial / "episode_diagnosis.json").write_text(json.dumps({
                "vlm_on": True, "memory_bank_on": True, "valid_scenario": True,
                "full_task_success": False, "collaboration_valid_success": False,
                "failed_phase": "object_ready", "failed_agent": "south_left",
                "first_causal_failure": {"category": "dependency_establishment", "reason": "south_ready_not_established"},
                "phase_results": {phase: {"status": "failed" if phase == "object_ready" else "not_reached",
                                          "duration_s": None, "retry_count": 0}
                                  for phase in PHASES},
                "collaboration_metrics": {"object_dependency_established": False,
                    "cover_dependency_established": False, "object_dependency_maintained": False,
                    "cover_dependency_maintained": False, "ready_to_response_latency_s": {},
                    "done_to_next_action_latency_s": {}, "inactive_agent_hold_compliance": True,
                    "premature_action_count": 0, "stale_or_wrong_ready_count": 0,
                    "deadlock": False, "dependency_violations": 1},
                "vlm_metrics": {"output_schema_valid": True, "target_grounding_correct": True,
                    "physically_feasible_plan": True, "plan_valid_motion_failed": True},
                "insufficient_telemetry": [],
            }))
            aggregate_diagnostics(output)
            for name in ("aggregate_diagnostics.json", "phase_funnel.csv", "failure_by_phase.csv",
                         "failure_by_reason.csv", "failure_by_agent.csv", "dependency_metrics.csv"):
                self.assertTrue((output / name).is_file())

    def test_ready_timeout_is_attributed_to_missing_producer(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            rows = [
                row(300, "qwen_decision", "inspect", decision={"decision": "approve", "object_shape": "rectangle", "cover_shape": "rectangle"}),
            ]
            (output / "teacher_trace.jsonl").write_text("".join(json.dumps(value) + "\n" for value in rows))
            report = {"shape": "rectangle", "seed": 2, "backend": "pi05", "vlm": True,
                      "memory_bank": True, "checkpoints": {}, "frames": 80,
                      "failure": "learned READY communication timeout: {'south_left': False, 'south_right': True}",
                      "result": {}, "final_state": {"max_nonfinger_contact_n": 0.,
                      "max_inactive_joint_error_rad": 0., "cargo": {}}}
            diagnosis = diagnose_episode(output, report)
            failure = diagnosis["first_causal_failure"]
            self.assertEqual(failure["category"], "dependency_establishment")
            self.assertEqual(failure["agent"], "south_left")
            self.assertEqual(failure["reason"], "south_ready_not_established")
            self.assertFalse(diagnosis["secondary_failures"])

    def test_unrecovered_approach_timeout_precedes_terminal_ready_timeout(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            rows = [
                row(300, "qwen_decision", "inspect", decision={"decision": "approve", "object_shape": "rectangle", "cover_shape": "rectangle"}),
                row(500, "move_timeout", "object_transfer", errors={"south_left": [.02, .1], "south_right": [.20, .1]}),
                row(500, "move_timeout_continued", "object_transfer", errors={"south_left": [.02, .1], "south_right": [.20, .1]}),
            ]
            (output / "teacher_trace.jsonl").write_text("".join(json.dumps(value) + "\n" for value in rows))
            report = {"shape": "rectangle", "seed": 3, "backend": "pi05", "vlm": True,
                      "memory_bank": True, "checkpoints": {}, "frames": 80,
                      "failure": "learned READY communication timeout: {'south_left': False, 'south_right': True}",
                      "result": {}, "final_state": {"max_nonfinger_contact_n": 0.,
                      "max_inactive_joint_error_rad": 0., "cargo": {}}}
            diagnosis = diagnose_episode(output, report)
            self.assertEqual(diagnosis["first_causal_failure"]["reason"], "tcp_approach_timeout")
            self.assertEqual(diagnosis["first_causal_failure"]["agent"], "south_right")
            self.assertEqual(diagnosis["terminal_failure"]["reason"], "south_ready_not_established")


if __name__ == "__main__":
    unittest.main()
