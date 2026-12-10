"""Physical event ordering must not turn a fall or stale action into success."""
import importlib
import math
import unittest

import numpy as np

from test_flipboxes_staged_policy_coordinator import Coordinator, Policy, Planner, plan, PACKAGE

Execution = importlib.import_module(PACKAGE + ".staged_policy_execution").StagedPolicyExecution


def sample(angle=0, *, y=0, gap=0, force=8., pad_gap=-.001, depth=0., south_margin=.1):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    rotation = np.array([[0., -c, s], [1., 0., 0.], [0., s, c]])
    return dict(box_center=np.array([-1.7, y, .795 + gap]), box_rotation=rotation, station_x=-1.7,
                half_extents=np.full(3, .105), pad_points_box={"north": np.array([.105, 0, 0]),
                                                           "south": np.array([-.105, 0, 0])},
                pad_gaps=dict(north=pad_gap, south=pad_gap), pad_forces=dict(north=force, south=force),
                bottom_gap_m=gap, barcode_score=s, linear_speed=0., angular_speed=0.,
                north_position=np.zeros(3), north_rotation=np.eye(3), north_joints=np.zeros(7),
                button_depth_m=depth, south_joint_limit_margin_rad=south_margin)


class ExecutionTest(unittest.TestCase):
    def test_memory_off_still_checks_real_opposing_face_contact(self):
        planner = Planner()
        planner.plans = [plan(False)]
        execution = Execution(Coordinator(Policy(), planner, alignment_required=False,
                              shared_memory_enabled=False), belt_supported_motion=True)
        execution.before_action(61, sample(), lambda event: 'fresh RGB')
        for frame in range(62, 72):
            execution.after_action(frame, sample(), dict(north=0, south=0), action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'final_flip')
        self.assertIsNotNone(execution.contact_references)
        self.assertEqual(execution.memory.ready, dict(north=False, south=False))

    def test_fresh_visual_contradiction_reopens_initial_plan_once(self):
        policy, planner = Policy(), Planner()
        planner.plans = [plan(False)]
        def reject(images):
            planner.calls.append(("completion", images))
            return dict(schema="flipboxes_completion_v1", barcode_up=False,
                        box_on_belt=True, pads_clear=True, task_complete=False,
                        button_agent=None, hold_agent=None)
        planner.plan_completion = reject
        execution = Execution(Coordinator(policy, planner))
        execution.memory.accept_initial_up(image_frame=61)
        # The transition uses the VLM response, not measured barcode orientation.
        event = execution.before_action(62, sample(90), lambda kind: "rejecting fresh RGB")
        self.assertTrue(event["replan_initial_approach"])
        self.assertEqual(execution.memory.phase, "initial")
        self.assertEqual(execution.memory.grasp_id, -1)
        self.assertFalse(execution.memory.completion_evidence["barcode_up"])
        self.assertIsNone(execution.before_action(62, sample(), lambda kind: self.fail("stale frame")))
        self.assertNotIn("Approach", policy.instructions["north"])
        self.assertEqual(policy.queue, [])
        execution.before_action(63, sample(), lambda kind: "new approach RGB")
        self.assertEqual(execution.memory.phase, "l_approach")
        self.assertEqual(execution.memory.grasp_id, 0)
        self.assertEqual(execution.memory.ready, dict(north=False, south=False))
        self.assertEqual(planner.calls, [("completion", "rejecting fresh RGB"), ("approach", "new approach RGB")])
        execution.memory.phase = "await_completion"
        self.assertFalse(execution.coordinator.reconsider_initial_up())

    def test_repeated_initial_up_disagreement_keeps_completion_budget(self):
        policy, planner = Policy(), Planner()
        up = plan(True)
        up.update(barcode_status="up", manipulation_stage="noop", requires_flip=False, targets={})
        up["barcode_evidence_by_camera"] = dict.fromkeys(up["barcode_evidence_by_camera"], "top_barcode")
        planner.plans = [up]
        planner.plan_completion = lambda images: dict(
            schema="flipboxes_completion_v1", barcode_up=False, box_on_belt=True,
            pads_clear=True, task_complete=False, button_agent=None, hold_agent=None)
        execution = Execution(Coordinator(policy, planner))
        execution.memory.accept_initial_up(image_frame=61)
        execution.before_action(62, sample(), lambda kind: "fresh RGB")
        execution.before_action(63, sample(), lambda kind: "fresh replan RGB")
        self.assertEqual(execution.vlm_attempts, 1)
        execution.before_action(64, sample(), lambda kind: "second denial RGB")
        self.assertEqual(execution.memory.phase, "await_completion")
        with self.assertRaisesRegex(RuntimeError, "three fresh readings"):
            execution.before_action(114, sample(), lambda kind: "third denial RGB")
        self.assertEqual(execution.initial_up_replans, 1)
        self.assertNotIn("Press", policy.instructions["south"])

    def start(self, *, belt=False, direct=False):
        planner = Planner()
        planner.plans, planner.approvals = [plan(False)], [True]
        execution = Execution(Coordinator(Policy(), planner, alignment_required=not direct), belt_supported_motion=belt)
        execution.before_action(61, sample(), lambda event: "current RGB")
        return execution

    def contact(self, execution):
        for frame in range(62, 72):
            execution.after_action(frame, sample(y=.03), dict(north=1, south=1), action_grasp_id=0)
        self.assertEqual(execution.memory.phase, "final_flip")

    def test_complete_measured_sequence_and_three_step_button(self):
        execution = self.start()
        self.contact(execution)
        execution.after_action(72, sample(gap=.05), {}, action_grasp_id=0)
        execution.after_action(73, sample(90, gap=.05), {}, action_grasp_id=0)
        for frame in range(74, 84):
            execution.after_action(frame, sample(90), {}, action_grasp_id=0)
        for frame in range(84, 94):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, "await_completion")
        execution.before_action(94, sample(90, force=0, pad_gap=.035), lambda event: "fresh released RGB")
        self.assertFalse(execution.after_action(94, sample(90, depth=.011), {}, action_grasp_id=0))
        self.assertFalse(execution.after_action(95, sample(90, depth=.011), {}, action_grasp_id=0))
        self.assertTrue(execution.after_action(96, sample(90, depth=.011), {}, action_grasp_id=0))
        self.assertEqual([m["event"] for m in execution.milestones],
                         ["bilateral_contact", "lift", "align", "final_flip", "land", "land_and_separate", "button"])

    def test_button_joint_limit_guard_requires_both_limit_and_no_progress(self):
        execution = self.start()
        execution.memory.phase = "await_completion"
        released = sample(90, force=0, pad_gap=.035)
        execution.before_action(100, released, lambda event: "fresh released RGB")
        for frame in range(101, 350):
            execution.after_action(
                frame, sample(90, force=0, pad_gap=.035, south_margin=0.), {},
                action_grasp_id=0,
            )
        with self.assertRaisesRegex(RuntimeError, "no measured button progress"):
            execution.after_action(
                350, sample(90, force=0, pad_gap=.035, south_margin=0.), {},
                action_grasp_id=0,
            )

        execution = self.start()
        execution.memory.phase = "await_completion"
        execution.before_action(100, released, lambda event: "fresh released RGB")
        for frame in range(101, 500):
            depth = .0003 * ((frame - 101) // 200)
            execution.after_action(
                frame, sample(90, force=0, pad_gap=.035, depth=depth, south_margin=0.), {},
                action_grasp_id=0,
            )

    def test_direct_pad_center_motion_is_reported_with_real_loaded_landing(self):
        execution = self.start(belt=True, direct=True)
        self.contact(execution)
        execution.after_action(72, sample(gap=.05), {}, action_grasp_id=0)
        moved = sample(90, gap=.05)
        moved['pad_points_box']['north'][1] = .025
        moved['pad_points_box']['south'][1] = -.03
        for frame in range(73, 174):
            execution.after_action(frame, moved, {}, action_grasp_id=0)
        self.assertAlmostEqual(execution.contact_center_motion_m[0], .03)
        moved['bottom_gap_m'] = 0.
        for frame in range(174, 184):
            execution.after_action(frame, moved, {}, action_grasp_id=0)
        self.assertTrue(execution.landed_while_loaded)
        moved['pad_forces'] = dict(north=0., south=0.)
        moved['pad_gaps'] = dict(north=.035, south=.035)
        for frame in range(184, 194):
            execution.after_action(frame, moved, {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')

    def test_direct_supported_box_can_settle_flat_while_pads_unload(self):
        execution = self.start(belt=True, direct=True)
        self.contact(execution)
        execution.after_action(72, sample(gap=.05), {}, action_grasp_id=0)
        for frame in range(73, 83):
            execution.after_action(frame, sample(75, force=.8), {}, action_grasp_id=0)
        self.assertTrue(execution.landed_while_loaded)
        self.assertFalse(execution.turned)
        for frame in range(83, 93):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')

    def test_direct_flip_finishes_off_center_at_diagonal_yaw_without_fake_alignment(self):
        execution = self.start(belt=True, direct=True)
        self.contact(execution)
        self.assertNotIn('yaw-align', execution.coordinator.policy.instructions['north'])
        def measured(angle=0, **kwargs):
            value = sample(angle, y=.025, **kwargs)
            c = math.sqrt(.5)
            yaw = np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
            value['box_rotation'] = yaw @ value['box_rotation']
            value['box_center'][0] += .02
            return value
        execution.after_action(72, measured(gap=.05), {}, action_grasp_id=0)
        execution.after_action(73, measured(90, gap=.05), {}, action_grasp_id=0)
        for frame in range(74, 84):
            execution.after_action(frame, measured(90), {}, action_grasp_id=0)
        for frame in range(84, 94):
            execution.after_action(frame, measured(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')
        execution.before_action(94, measured(90, force=0, pad_gap=.035), lambda event: 'fresh RGB')
        for frame in range(95, 98):
            done = execution.after_action(frame, measured(90, depth=.011), {}, action_grasp_id=0)
        self.assertTrue(done)
        self.assertFalse(execution.aligned)
        self.assertEqual([m['event'] for m in execution.milestones],
                         ['bilateral_contact', 'lift', 'final_flip', 'land', 'land_and_separate', 'button'])

    def test_direct_flip_allows_rotation_to_begin_before_lift_but_still_requires_lift(self):
        execution = self.start(belt=True, direct=True)
        self.contact(execution)
        execution.after_action(72, sample(20), {}, action_grasp_id=0)
        self.assertFalse(execution.lifted)
        self.assertFalse(execution.turned)
        execution.after_action(73, sample(20, gap=.05), {}, action_grasp_id=0)
        execution.after_action(74, sample(90, gap=.05), {}, action_grasp_id=0)
        self.assertTrue(execution.lifted)
        self.assertTrue(execution.turned)
        for frame in range(75, 85):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')

    def test_direct_hidden_reveal_requires_new_face_reading_and_fresh_ready(self):
        execution = Execution(Coordinator(Policy(), Planner(), alignment_required=False), belt_supported_motion=True)
        execution.before_action(61, sample(-90), lambda event: 'initial down RGB')
        for frame in range(62, 72):
            execution.after_action(frame, sample(-90, y=.025), dict(north=1, south=1), action_grasp_id=0)
        execution.after_action(72, sample(-90, y=.025, gap=.05), {}, action_grasp_id=0)
        for frame in range(73, 83):
            execution.after_action(frame, sample(0, y=.025), {}, action_grasp_id=0)
        for frame in range(83, 93):
            execution.after_action(frame, sample(0, y=.025, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_barcode')
        execution.before_action(93, sample(), lambda event: 'fresh side RGB')
        self.assertEqual(execution.memory.phase, 'l_approach')
        self.assertEqual(execution.memory.grasp_id, 1)
        self.assertEqual(execution.memory.ready, dict(north=False, south=False))
        self.assertFalse(execution.lifted)
        self.assertNotIn('align', [m['event'] for m in execution.milestones])

    def test_belt_sequence_requires_both_xy_then_turn_landing_and_fresh_vote(self):
        execution = self.start(belt=True)
        self.contact(execution)
        off_x = sample()
        off_x['box_center'][0] += .025
        execution.after_action(72, off_x, {}, action_grasp_id=0)
        self.assertFalse(execution.aligned)
        execution.after_action(73, sample(y=.025), {}, action_grasp_id=0)
        self.assertFalse(execution.aligned)
        execution.after_action(74, sample(), {}, action_grasp_id=0)
        for frame in range(75, 85):
            execution.after_action(frame, sample(90), {}, action_grasp_id=0)
        for frame in range(85, 95):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')
        execution.before_action(95, sample(90, force=0, pad_gap=.035), lambda event: 'fresh released RGB')
        for frame in range(96, 99):
            done = execution.after_action(frame, sample(90, depth=.011), {}, action_grasp_id=0)
        self.assertTrue(done)
        self.assertFalse(execution.lifted)
        self.assertEqual([m['event'] for m in execution.milestones],
                         ['bilateral_contact', 'align', 'final_flip', 'land', 'land_and_separate', 'button'])

    def test_belt_lift_penetration_and_early_flip_are_rejected(self):
        for gap in (.021, -.01, float('nan')):
            execution = self.start(belt=True)
            self.contact(execution)
            with self.subTest(gap=gap), self.assertRaisesRegex(RuntimeError, 'belt support'):
                execution.after_action(72, sample(gap=gap), {}, action_grasp_id=0)
        execution = self.start(belt=True)
        self.contact(execution)
        with self.assertRaisesRegex(RuntimeError, 'before measured rail'):
            execution.after_action(72, sample(90), {}, action_grasp_id=0)

    def test_supported_alignment_accepts_both_rail_axes_and_allows_lift_afterward(self):
        for yaw in (0, 90, 180, 270):
            with self.subTest(yaw=yaw):
                execution = self.start(belt=True)
                self.contact(execution)
                measured = sample()
                c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
                measured['box_rotation'] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                execution.after_action(72, measured, {}, action_grasp_id=0)
                self.assertTrue(execution.aligned)
                measured['bottom_gap_m'] = .12
                execution.after_action(73, measured, {}, action_grasp_id=0)
                self.assertTrue(execution.lifted)
                self.assertEqual([m['event'] for m in execution.milestones],
                                 ['bilateral_contact', 'align', 'lift'])

    def test_diagonal_yaw_is_not_alignment_even_when_centered(self):
        execution = self.start(belt=True)
        self.contact(execution)
        measured = sample()
        c = math.sqrt(.5)
        measured['box_rotation'] = np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])
        execution.after_action(72, measured, {}, action_grasp_id=0)
        self.assertFalse(execution.aligned)

    def test_belt_release_after_completed_flip_can_advance_without_loaded_landing(self):
        execution = self.start(belt=True)
        self.contact(execution)
        execution.after_action(72, sample(), {}, action_grasp_id=0)
        for frame in range(73, 83):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_completion')

    def test_belt_down_reveal_releases_before_new_grasp_and_clears_alignment(self):
        execution = Execution(Coordinator(Policy(), Planner()), belt_supported_motion=True)
        execution.before_action(61, sample(-90), lambda event: 'initial down RGB')
        for frame in range(62, 72):
            execution.after_action(frame, sample(-90), dict(north=1, south=1), action_grasp_id=0)
        execution.after_action(72, sample(-90), {}, action_grasp_id=0)
        for frame in range(73, 83):
            execution.after_action(frame, sample(0), {}, action_grasp_id=0)
        for frame in range(83, 93):
            execution.after_action(frame, sample(0, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, 'await_barcode')
        execution.before_action(93, sample(), lambda event: 'fresh side RGB')
        self.assertEqual(execution.memory.phase, 'l_approach')
        self.assertEqual(execution.memory.grasp_id, 1)
        self.assertEqual(execution.memory.ready, dict(north=False, south=False))
        self.assertFalse(execution.aligned)
        self.assertFalse(execution.landed_while_loaded)
        self.assertNotIn('lift', [m['event'] for m in execution.milestones])

    def test_false_completion_never_hands_button_instruction_to_policy(self):
        side = sample(0, force=0, pad_gap=.035)
        airborne = sample(90, gap=.05, force=0, pad_gap=.035)
        still_contacting = sample(90)
        moving = sample(90, force=0, pad_gap=.035)
        moving["linear_speed"] = .1
        invalid = sample(90, force=0, pad_gap=.035)
        invalid["barcode_score"] = float("nan")
        for measured in (side, airborne, still_contacting, moving, invalid):
            with self.subTest(sample=measured):
                policy, planner = Policy(), Planner()
                planner.approvals = [True]
                hold_calls = []
                execution = Execution(Coordinator(policy, planner, button_hold_callback=lambda: hold_calls.append(True)))
                execution.memory.accept_initial_up(image_frame=61)
                with self.assertRaisesRegex(RuntimeError, "Measured completion"):
                    execution.before_action(62, measured, lambda event: "fresh RGB only")
                self.assertTrue(execution.memory.completion_approved)  # raw mistaken VLM vote retained
                self.assertEqual(execution.memory.phase, "await_completion")
                self.assertNotIn("Press", policy.instructions["south"])
                self.assertEqual(policy.queue, [])
                self.assertIsNone(execution.north_anchor)
                self.assertEqual(hold_calls, [])
                self.assertEqual(planner.calls, [("completion", "fresh RGB only")])

    def test_actual_initial_up_still_requires_and_accepts_fresh_vlm_approval(self):
        policy, planner = Policy(), Planner()
        planner.approvals = [True]
        execution = Execution(Coordinator(policy, planner))
        execution.memory.accept_initial_up(image_frame=61)
        execution.before_action(62, sample(90, force=0, pad_gap=.035), lambda event: "fresh RGB")
        self.assertEqual(execution.memory.phase, "button")
        self.assertIn("Press", policy.instructions["south"])

    def test_north_hold_starts_once_after_approval_before_button_instructions(self):
        policy, planner = Policy(), Planner()
        planner.approvals = [False, True]
        hold_calls = []
        def hold_north():
            self.assertNotIn("Press", policy.instructions.get("south", ""))
            hold_calls.append(True)
        execution = Execution(Coordinator(policy, planner, button_hold_callback=hold_north))
        execution.memory.accept_initial_up(image_frame=61)
        measured = sample(90, force=0, pad_gap=.035)
        execution.before_action(62, measured, lambda event: "first RGB")
        self.assertEqual(hold_calls, [])
        execution.before_action(112, measured, lambda event: "fresh approved RGB")
        self.assertEqual(hold_calls, [True])
        self.assertIn("Press", policy.instructions["south"])
        for frame in range(113, 118):
            execution.before_action(frame, measured, lambda event: self.fail("No repeat VLM during button"))
        self.assertEqual(hold_calls, [True])

    def test_flip_and_alignment_first_seen_together_are_not_ordered_evidence(self):
        execution = self.start()
        self.contact(execution)
        with self.assertRaisesRegex(RuntimeError, "before measured rail"):
            execution.after_action(72, sample(90, gap=.05), {}, action_grasp_id=0)

    def test_release_after_measured_flip_advances_to_completion_review(self):
        execution = self.start()
        self.contact(execution)
        execution.after_action(72, sample(gap=.05), {}, action_grasp_id=0)
        execution.after_action(73, sample(90, gap=.05), {}, action_grasp_id=0)
        for frame in range(74, 84):
            execution.after_action(frame, sample(90, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, "await_completion")

    def test_wrong_measured_face_and_stale_grasp_are_rejected(self):
        execution = self.start()
        wrong = sample()
        wrong["pad_points_box"] = {"north": np.array([0, .105, 0]), "south": np.array([0, -.105, 0])}
        for frame in range(62, 75):
            self.assertFalse(execution.after_action(frame, wrong, dict(north=1, south=1), action_grasp_id=-1))
        self.assertIsNone(execution.contact_references)
        with self.assertRaisesRegex(RuntimeError, "two L faces"):
            for frame in range(75, 85):
                execution.after_action(frame, wrong, dict(north=1, south=1), action_grasp_id=0)

    def test_down_requires_measured_reveal_release_before_fresh_l_plan(self):
        execution = Execution(Coordinator(Policy(), Planner()))
        execution.before_action(61, sample(-90), lambda event: "initial down RGB")
        for frame in range(62, 72):
            execution.after_action(frame, sample(-90), dict(north=1, south=1), action_grasp_id=0)
        execution.after_action(72, sample(-90, gap=.05), {}, action_grasp_id=0)
        execution.after_action(73, sample(0, gap=.05), {}, action_grasp_id=0)
        for frame in range(74, 84):
            execution.after_action(frame, sample(0), {}, action_grasp_id=0)
        for frame in range(84, 94):
            execution.after_action(frame, sample(0, force=0, pad_gap=.035), {}, action_grasp_id=0)
        self.assertEqual(execution.memory.phase, "await_barcode")
        execution.before_action(94, sample(), lambda event: "fresh visible side RGB")
        self.assertEqual(execution.memory.phase, "l_approach")
        self.assertEqual(execution.memory.grasp_id, 1)
        self.assertEqual(execution.memory.ready, dict(north=False, south=False))
        self.assertFalse(execution.turned)
        self.assertFalse(execution.landed_while_loaded)


if __name__ == "__main__":
    unittest.main()
