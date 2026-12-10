"""Measured stage guards for learned dual-arm execution, without arm commands.

Box geometry is used to audit physical progress, never to construct VLM inputs
or generate robot targets. The policy remains responsible for every arm action.
"""
import math

import numpy as np

from .staged_coordination import AGENTS


class StagedPolicyExecution:
    def __init__(self, coordinator, *, contact_timeout_steps=0, belt_supported_motion=False):
        self.coordinator = coordinator
        self.belt_supported_motion = bool(belt_supported_motion)
        self.direct_flip = not coordinator.alignment_required
        self.contact_timeout_steps = int(contact_timeout_steps)
        self.approach_start_frame = None
        self.next_vlm_frame = 0
        self.vlm_attempts = 0
        self.initial_up_replans = 0
        self.contact_streak = 0
        self.carry_contact_loss_streak = 0
        self.release_streak = 0
        self.landing_streak = 0
        self.drift_streak = 0
        self.contact_center_motion_m = {}
        self.button_streak = 0
        self.button_start_frame = None
        self.button_last_progress_frame = None
        self.button_best_depth_m = 0.
        self.button_joint_limit_streak = 0
        self.contact_references = None
        self.contact_axis = None
        self.lifted = False
        self.aligned = False
        self.turned = False
        self.landed_while_loaded = False
        self.north_anchor = None
        self.north_max_errors = dict(position_m=0., rotation_deg=0., joint_deg=0.)
        self.milestones = []

    @property
    def memory(self):
        return self.coordinator.memory

    def before_action(self, frame, sample, get_images):
        """Request perception only at an allowed phase, before selecting actions."""
        phase = self.memory.phase
        if frame < self.next_vlm_frame:
            return None
        if phase in {"initial", "await_barcode"}:
            plan = self.coordinator.request_approach(get_images("plan_staged_approach"), frame=frame)
            if phase == "await_barcode" and self.memory.phase == "await_barcode":
                self.vlm_attempts += 1
                self.next_vlm_frame = frame + 50
                if self.vlm_attempts >= 3:
                    raise RuntimeError(
                        "Staged policy still saw a hidden barcode in three fresh post-reveal readings"
                    )
                return {"event": "plan_staged_approach", "response": plan,
                        "retry_post_reveal": True}
            self.approach_start_frame = frame
            self.contact_streak = self.release_streak = self.drift_streak = self.landing_streak = 0
            self.carry_contact_loss_streak = 0
            self.contact_references = None
            self.lifted = self.aligned = self.turned = False
            self.landed_while_loaded = False
            if self.memory.grasp_id >= 0:
                self.vlm_attempts = 0
            return {"event": "plan_staged_approach", "response": plan}
        if phase == "await_completion":
            self.vlm_attempts += 1
            approved = self.coordinator.request_completion(
                get_images("plan_completion"), frame=frame,
                validate_button_start=lambda: self._validate_button_start(sample))
            self.next_vlm_frame = frame + 50
            if approved:
                self.north_anchor = {key: np.asarray(sample[key]).copy() for key in (
                    "north_position", "north_rotation", "north_joints")}
                self.button_start_frame = frame
                self.button_last_progress_frame = frame
                self.button_best_depth_m = float(sample["button_depth_m"])
                self.button_joint_limit_streak = 0
            elif self.vlm_attempts >= 3:
                raise RuntimeError("Staged policy received no VLM completion approval in three fresh readings")
            event = {"event": "plan_completion", "response": self.memory.completion_evidence}
            if (not approved and self.initial_up_replans < 1
                    and self.coordinator.reconsider_initial_up()):
                self.initial_up_replans += 1
                self.next_vlm_frame = frame + 1
                event["replan_initial_approach"] = True
            return event
        return None

    @staticmethod
    def _validate_button_start(sample):
        """Audit the current physical state after, not as input to, the VLM vote."""
        measured = [sample[key] for key in ("barcode_score", "bottom_gap_m", "linear_speed", "angular_speed")]
        measured += [sample[key][agent] for key in ("pad_gaps", "pad_forces") for agent in AGENTS]
        valid = (all(math.isfinite(float(value)) for value in measured)
                 and sample["barcode_score"] >= math.cos(math.radians(5))
                 and -.006 <= sample["bottom_gap_m"] <= .006
                 and 0 <= sample["linear_speed"] < .020
                 and 0 <= sample["angular_speed"] < .15
                 and all(sample["pad_gaps"][a] >= .008 and 0 <= sample["pad_forces"][a] < .5 for a in AGENTS))
        if not valid:
            raise RuntimeError("Measured completion contradicts VLM approval before button motion")

    def _mark(self, event, frame):
        self.milestones.append({"grasp_id": self.memory.grasp_id, "event": event, "frame": frame})

    def _capture_contact(self, sample):
        if self.belt_supported_motion:
            self._require_belt_support(sample)
        points = sample["pad_points_box"]
        halves = np.asarray(sample["half_extents"])
        axes = {a: int(np.argmin(np.abs(np.abs(points[a]) - halves))) for a in AGENTS}
        axis = axes["north"]
        if axes["south"] != axis or points["north"][axis] * points["south"][axis] >= 0:
            raise RuntimeError("Measured grasp is not on two opposing box faces")
        for agent in AGENTS:
            point = np.asarray(points[agent])
            tangent_axes = [i for i in range(3) if i != axis]
            if (abs(abs(point[axis]) - halves[axis]) > .020
                    or np.any(np.abs(point[tangent_axes]) > halves[tangent_axes] + .008)):
                raise RuntimeError("Measured pad-face center is not at the contacted box face")
        vertical_axis = int(np.argmax(np.abs(sample["box_rotation"][2])))
        if axis == vertical_axis:
            raise RuntimeError("Measured grasp is on top/bottom instead of opposing sides")
        # The standalone barcode is fixed to box-local +Y. For a side barcode,
        # this axis and its opposite are R; neither pad may grasp them.
        if self.memory.phase == "l_approach" and (axis == 1 or vertical_axis == 1):
            raise RuntimeError("Measured final grasp does not take the two L faces of a side barcode")
        if self.memory.phase == "reveal_approach" and sample["barcode_score"] > -math.cos(math.radians(10)):
            raise RuntimeError("Reveal plan contradicts the measured downward barcode pose")
        self.contact_axis = axis
        self.contact_references = {a: np.asarray(points[a]).copy() for a in AGENTS}

    def after_action(self, frame, sample, ready_values, *, action_grasp_id):
        """Call after env.step and the policy's causal READY commit."""
        if action_grasp_id != self.memory.grasp_id:
            return False
        phase = self.memory.phase
        if phase in {"reveal_approach", "l_approach"}:
            contact = all(sample["pad_forces"][a] >= .35 for a in AGENTS)
            self.contact_streak = self.contact_streak + 1 if contact else 0
            if self.contact_streak >= 10 and (not self.coordinator.shared_memory_enabled
                                            or all(ready_values[a] >= .5 for a in AGENTS)):
                self._capture_contact(sample)
            if self.coordinator.observe_contact(ready_values=ready_values, grasp_id=action_grasp_id,
                                                bilateral_contact=self.contact_streak >= 10):
                self._mark("bilateral_contact", frame)
            if (self.memory.phase in {"reveal_approach", "l_approach"}
                    and self.contact_timeout_steps > 0 and self.approach_start_frame is not None
                    and frame - self.approach_start_frame >= self.contact_timeout_steps):
                raise RuntimeError(f"Staged approach timed out before bilateral contact after {self.contact_timeout_steps} steps")
        elif phase in {"reveal_turn", "final_flip"}:
            self._observe_carry(frame, sample)
        elif phase == "button":
            self._observe_button(frame, sample)
        return self.memory.phase == "done"

    @staticmethod
    def _require_belt_support(sample):
        gap = float(sample["bottom_gap_m"])
        if not math.isfinite(gap) or not -.006 <= gap <= .006:
            raise RuntimeError("Belt-supported policy lost measured belt support during manipulation")

    def _observe_carry(self, frame, sample):
        # Supported XY/yaw alignment comes first. Once measured, the approved
        # original lift/flip is allowed; this observer never commands an arm.
        if self.belt_supported_motion and not self.direct_flip and not self.aligned:
            self._require_belt_support(sample)
        elif sample["bottom_gap_m"] > .020 and not self.lifted:
            self.lifted = True
            self._mark("lift", frame)
        rotation = np.asarray(sample["box_rotation"])
        yaw_aligned = np.max(np.abs(rotation[:2, self.contact_axis])) >= math.cos(math.radians(5))
        centered = np.linalg.norm(np.asarray(sample["box_center"])[:2] - [sample["station_x"], 0.]) <= .005
        score = float(sample["barcode_score"])
        reveal = self.memory.phase == "reveal_turn"
        early_turn = score > -math.cos(math.radians(10)) if reveal else abs(score) > math.sin(math.radians(10))
        # A learned policy may begin a small rotation while it is establishing
        # the lift.  Do not terminate that trajectory based on ordering alone:
        # completion below still requires a measured lift, the full target
        # rotation, stable landing, separation, and the button press.
        if early_turn and not self.direct_flip and not self.aligned:
            raise RuntimeError("Box began flipping before measured rail centering/yaw alignment")
        if (not self.direct_flip and (self.belt_supported_motion or self.lifted)
                and centered and yaw_aligned and not self.aligned):
            self.aligned = True
            self._mark("align", frame)
        target_reached = abs(score) <= math.sin(math.radians(5)) if reveal else score >= math.cos(math.radians(5))
        motion_ready = self.lifted if self.direct_flip else self.aligned
        if motion_ready and target_reached and not self.turned:
            self.turned = True
            self._mark("reveal_turn" if reveal else "final_flip", frame)
        # A carry phase has no regrasp transition.  Once bilateral contact has
        # started, losing either pad continuously for five seconds makes the
        # requested lift/turn physically unrecoverable.  End that trial as a
        # measured contact failure instead of waiting for the evaluator's
        # one-hour process timeout.  Short force dips during rolling contact
        # are tolerated and reset as soon as both pads load again.
        bilateral_loaded = all(sample["pad_forces"][a] >= .10 for a in AGENTS)
        self.carry_contact_loss_streak = (
            0 if bilateral_loaded else self.carry_contact_loss_streak + 1
        )
        if self.carry_contact_loss_streak >= 250 and not self.turned:
            raise RuntimeError(
                "Learned carry lost bilateral pad contact continuously for 5 seconds"
            )
        drift = []
        for agent in AGENTS:
            delta = np.asarray(sample["pad_points_box"][agent]) - self.contact_references[agent]
            delta[self.contact_axis] = 0.
            drift.append(float(np.linalg.norm(delta)))
        self.drift_streak = self.drift_streak + 1 if max(drift) > .008 else 0
        if all(sample['pad_forces'][a] >= .35 for a in AGENTS):
            self.contact_center_motion_m[self.memory.grasp_id] = max(
                self.contact_center_motion_m.get(self.memory.grasp_id, 0.), max(drift))
        # Direct reference flips roll/slide the finite cuboid pads across the
        # faces. Their face centers are not fixed material contact points.
        # Report this motion without imposing an untrained sticking constraint.
        if not self.direct_flip and self.drift_streak >= 100:
            raise RuntimeError("Learned grasp contact drift exceeded 8 mm for 2 seconds")
        supported = (-.006 <= sample["bottom_gap_m"] <= .006
                     and sample["linear_speed"] < .020 and sample["angular_speed"] < .15)
        separated = all(sample["pad_gaps"][a] >= .008 and sample["pad_forces"][a] < .5 for a in AGENTS)
        placement_valid = self.direct_flip or (yaw_aligned and centered)
        # The reference lands on the belt while still turning, then unloads
        # the pads and lets the supported box settle flat. Check final angle
        # at release; do not demand full angle and a 2 N pinch simultaneously.
        landing_motion_ready = (motion_ready and early_turn if self.direct_flip
                                else self.turned and target_reached)
        minimum_landing_force = .35 if self.direct_flip else 2.
        if self.direct_flip and sample['bottom_gap_m'] > .006:
            self.landed_while_loaded = False
        loaded_landing = (landing_motion_ready and supported and placement_valid
                          and (self.direct_flip or max(drift) <= .008)
                          and all(sample['pad_gaps'][a] <= .008 for a in AGENTS)
                          and all(sample["pad_forces"][a] >= minimum_landing_force for a in AGENTS))
        self.landing_streak = self.landing_streak + 1 if loaded_landing else 0
        if self.landing_streak >= 10 and not self.landed_while_loaded:
            self.landed_while_loaded = True
            self._mark("land", frame)
        release_ready = self.aligned if self.belt_supported_motion and not self.direct_flip else self.lifted
        valid = release_ready and supported and separated
        self.release_streak = self.release_streak + 1 if valid else 0
        if self.release_streak >= 10:
            # Task success requires an upward barcode and the button press. Once
            # the completed flip is measured, pad unloading is allowed; the box
            # only needs to settle stably on the belt before completion review.
            # A loaded landing remains a diagnostic milestone, not a gate.
            if not self.turned or not target_reached:
                raise RuntimeError("Box was released before completing the flip")
            if not self.landed_while_loaded:
                self._mark("land", frame)
            self.coordinator.observe_release(frame=frame, measured_landing_and_separation=True)
            self._mark("land_and_separate", frame)
            self.next_vlm_frame = frame + 1
            self.vlm_attempts = 0

    def _observe_button(self, frame, sample):
        anchor = self.north_anchor
        position = float(np.linalg.norm(sample["north_position"] - anchor["north_position"]))
        relative = sample["north_rotation"] @ anchor["north_rotation"].T
        rotation = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
        joints = math.degrees(float(np.max(np.abs(sample["north_joints"] - anchor["north_joints"]))))
        for key, value in zip(self.north_max_errors, (position, rotation, joints)):
            self.north_max_errors[key] = max(self.north_max_errors[key], value)
        if position > .003 or rotation > 3 or joints > .5:
            raise RuntimeError("North violated the hold tolerance while south pressed the button")
        depth = float(sample["button_depth_m"])
        if depth >= self.button_best_depth_m + .00025:
            self.button_best_depth_m = depth
            self.button_last_progress_frame = frame
        margin = float(sample.get("south_joint_limit_margin_rad", float("nan")))
        self.button_joint_limit_streak = (
            self.button_joint_limit_streak + 1
            if math.isfinite(margin) and margin <= 1e-4 else 0
        )
        # Unlimited evaluation still needs to terminate a physically impossible
        # button pose.  This is a measured failure guard, not an episode/frame
        # limit: any 0.25 mm button travel resets it, and it only fires while a
        # South arm joint is continuously at its soft limit for five seconds.
        if (self.button_joint_limit_streak >= 250
                and self.button_last_progress_frame is not None
                and frame - self.button_last_progress_frame >= 250):
            raise RuntimeError(
                "South button motion made no measured button progress while continuously at a joint limit for 5 seconds"
            )
        self.button_streak = self.button_streak + 1 if depth >= .010 else 0
        if self.button_streak >= 3:
            self.coordinator.observe_button(depth_m=depth, north_hold_error_m=position,
                                            north_rotation_error_deg=rotation, north_joint_error_deg=joints)
            self._mark("button", frame)
