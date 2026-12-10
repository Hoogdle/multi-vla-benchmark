"""Exercise learned-policy handoffs across reveal, regrasp and completion."""
import copy
from collections import deque
import importlib
from pathlib import Path
import sys
import types
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = "staged_policy_test_package"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/FlipBoxes_v2")]
sys.modules[PACKAGE] = package
Coordinator = importlib.import_module(PACKAGE + ".staged_policy_coordinator").StagedPolicyCoordinator
CAMERAS = importlib.import_module(PACKAGE + ".staged_vlm_contract").CAMERAS


def plan(hidden):
    return {"schema": "flipboxes_vlm_approach_v3", "barcode_status": "down_hidden" if hidden else "side_visible",
            "barcode_evidence_by_camera": {camera: "absent" if hidden or i else "side_barcode"
                                           for i, camera in enumerate(CAMERAS)},
            "requires_flip": True, "manipulation_stage": "reveal" if hidden else "final_flip",
            "visible_face_labels": dict(NORTH="SIDE" if hidden else "L", SOUTH="SIDE" if hidden else "L",
                                        EAST="SIDE" if hidden else "R", WEST="SIDE" if hidden else "R", TOP="TOP"),
            "targets": {"north": {"target_key": "NORTH"}, "south": {"target_key": "SOUTH"}}}


class Policy:
    def __init__(self):
        self.resets = 0
        self.pending = True
        self.queue = ["old grasp action"]
        self.instructions = {}

    def reset(self):
        self.resets += 1
        self.pending = False
        self.queue.clear()

    def set_approach_task_instructions(self, instructions):
        self.instructions = dict(instructions)

    def clear_action_queue(self):
        self.queue.clear()


class Planner:
    def __init__(self):
        self.plans = [plan(True), plan(False)]
        self.approvals = [False, True]
        self.calls = []

    def plan_staged_approach(self, images):
        self.calls.append(("approach", images))
        return self.plans.pop(0)

    def plan_completion(self, images):
        self.calls.append(("completion", images))
        complete = self.approvals.pop(0)
        return {"schema": "flipboxes_completion_v1", "barcode_up": True,
                "box_on_belt": True, "pads_clear": complete, "task_complete": complete,
                "button_agent": "south" if complete else None, "hold_agent": "north" if complete else None}


class CoordinatorTest(unittest.TestCase):
    def test_memory_off_has_no_ready_instruction_or_synthetic_publication(self):
        policy, planner = Policy(), Planner()
        coordinator = Coordinator(policy, planner, shared_memory_enabled=False)
        coordinator.request_approach('fresh RGB', frame=61)
        for text in policy.instructions.values():
            self.assertNotIn('READY', text)
            self.assertNotIn('both agents are ready', text)
        self.assertFalse(coordinator.observe_contact(ready_values=dict(north=1, south=1),
                         grasp_id=0, bilateral_contact=False))
        self.assertEqual(coordinator.memory.ready, dict(north=False, south=False))
        self.assertTrue(coordinator.observe_contact(ready_values=dict(north=0, south=0),
                        grasp_id=0, bilateral_contact=True))
        self.assertEqual(coordinator.memory.ready, dict(north=False, south=False))
        self.assertEqual(coordinator.memory.phase, 'reveal_turn')

    def test_full_reveal_regrasp_and_vlm_button_handoffs(self):
        policy, planner = Policy(), Planner()
        coordinator = Coordinator(policy, planner)
        coordinator.request_approach("initial RGB", frame=61)
        self.assertIn("neutral side", policy.instructions["north"])
        self.assertFalse(coordinator.observe_contact(ready_values={"north": 1, "south": 0},
                                                    grasp_id=0, bilateral_contact=True))
        self.assertTrue(coordinator.observe_contact(ready_values={"north": 1, "south": 1},
                                                   grasp_id=0, bilateral_contact=True))
        self.assertIn("90 degrees", policy.instructions["north"])
        with self.assertRaises(ValueError):
            coordinator.request_approach("too early", frame=90)
        coordinator.observe_release(frame=1000, measured_landing_and_separation=True)
        with self.assertRaises(ValueError):
            coordinator.request_approach("stale RGB", frame=1000)
        policy.pending = True
        policy.queue = ["reveal action"]
        coordinator.request_approach("fresh side RGB", frame=1001)
        self.assertEqual(policy.resets, 2)
        self.assertFalse(policy.pending)
        self.assertEqual(policy.queue, [])
        self.assertEqual(coordinator.memory.ready, {"north": False, "south": False})
        self.assertIn("L face", policy.instructions["south"])
        self.assertFalse(coordinator.observe_contact(ready_values={"north": 1, "south": 1},
                                                    grasp_id=0, bilateral_contact=True))
        coordinator.observe_contact(ready_values={"north": 1, "south": 1}, grasp_id=1, bilateral_contact=True)
        with self.assertRaises(ValueError):
            coordinator.request_completion("airborne RGB", frame=1500)
        coordinator.observe_release(frame=2000, measured_landing_and_separation=True)
        self.assertFalse(coordinator.request_completion("pads not clear RGB", frame=2001))
        self.assertEqual(coordinator.memory.phase, "await_completion")
        self.assertTrue(coordinator.request_completion("released RGB", frame=2002))
        self.assertIn("Press", policy.instructions["south"])
        self.assertIn("without moving", policy.instructions["north"])
        with self.assertRaises(ValueError):
            coordinator.observe_button(depth_m=.011, north_hold_error_m=.004,
                                       north_rotation_error_deg=0, north_joint_error_deg=0)
        self.assertTrue(coordinator.observe_button(depth_m=.0107, north_hold_error_m=.0001,
                                                   north_rotation_error_deg=.1, north_joint_error_deg=.03))
        self.assertEqual(coordinator.memory.phase, "done")
        self.assertEqual(planner.calls, [("approach", "initial RGB"), ("approach", "fresh side RGB"),
                                         ("completion", "pads not clear RGB"), ("completion", "released RGB")])

    def test_invalid_side_assignment_does_not_change_policy_state(self):
        policy, planner = Policy(), Planner()
        planner.plans = [plan(False)]
        planner.plans[0]["targets"]["north"]["target_key"] = "EAST"
        coordinator = Coordinator(policy, planner)
        before = copy.deepcopy(coordinator.memory.snapshot())
        with self.assertRaises(ValueError):
            coordinator.request_approach("RGB", frame=1)
        self.assertEqual(coordinator.memory.snapshot(), before)
        self.assertEqual(policy.resets, 0)

    def test_real_groot_adapter_discards_old_ready_and_action_state(self):
        face_path = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/FlipBoxes_v2/face_reasoning.py"
        face_name = "isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.face_reasoning"
        spec = importlib.util.spec_from_file_location(face_name, face_path)
        faces = importlib.util.module_from_spec(spec)
        sys.modules[face_name] = faces
        spec.loader.exec_module(faces)
        sys.path.insert(0, str(Path(package.__path__[0]).parent))
        cls = importlib.import_module(PACKAGE + ".dual_groot_communication_policy").DualGrootCommunicationPolicy
        policy = cls.__new__(cls)
        policy.shared_memory_enabled = True
        agents = ("north", "south")
        policy.chunks = {a: deque(["old arm command"]) for a in agents}
        policy.state_histories = {a: deque([np.ones(11)]) for a in agents}
        policy.clients = {a: types.SimpleNamespace(set_policy_seed=lambda seed: None) for a in agents}
        policy.policy_seed = 17
        policy.step_index = 99
        policy.communication_memory = faces.DualAgentMemoryBank()
        for agent in agents:
            policy.communication_memory.publish_ready(agent, True)
        policy.last_ready_outputs = np.ones(2)
        policy.ready_streaks = dict.fromkeys(agents, 3)
        policy._ready_outputs_pending = True
        policy.flip_task_instructions = dict.fromkeys(agents, "old flip")
        coordinator = Coordinator(policy, Planner())
        coordinator.request_approach("fresh RGB", frame=1)
        np.testing.assert_array_equal(policy.communication_memory.observation(), [0, 0])
        np.testing.assert_array_equal(policy.last_ready_outputs, [0, 0])
        self.assertEqual(policy.ready_streaks, dict.fromkeys(agents, 0))
        self.assertFalse(policy._ready_outputs_pending)
        self.assertFalse(policy.commit_ready_outputs())
        self.assertIsNone(policy.flip_task_instructions)
        self.assertTrue(all(not v for v in policy.chunks.values()))
        self.assertTrue(all(not v for v in policy.state_histories.values()))
        # Off blocks both observations and publication even if old state or
        # positive model outputs are present. It does not clear arm commands.
        policy.shared_memory_enabled = False
        for agent in agents:
            policy.communication_memory.publish_ready(agent, True)
        policy._current_state = lambda raw, agent: np.arange(9, dtype=np.float32)
        policy._append_state_history({})
        for agent in agents:
            np.testing.assert_array_equal(policy.state_histories[agent][-1][-2:], [0, 0])
            policy.chunks[agent].append('keep predicted arm command')
        policy.last_ready_outputs = np.ones(2)
        policy._ready_outputs_pending = True
        self.assertFalse(policy.commit_ready_outputs())
        np.testing.assert_array_equal(policy.communication_memory.observation(), [0, 0])
        self.assertTrue(all(list(v) == ['keep predicted arm command'] for v in policy.chunks.values()))


if __name__ == "__main__":
    unittest.main()
