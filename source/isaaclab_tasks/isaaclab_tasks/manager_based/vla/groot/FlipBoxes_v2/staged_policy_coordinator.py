"""Route staged VLM decisions to learned agents without generating arm actions.

The runner supplies measured contact/release/button events after physics steps.
This adapter updates instructions and resets stale policy state at grasp changes.
"""
import math

from .staged_coordination import AGENTS, StagedTaskMemory
from .staged_vlm_contract import validate_staged_approach


class StagedPolicyCoordinator:
    def __init__(self, policy, planner, completion_planner=None, *, button_hold_callback=None,
                 alignment_required=True, shared_memory_enabled=True,
                 coordinator_source="external_vlm"):
        if coordinator_source not in {"external_vlm", "simulator_oracle"}:
            raise ValueError("Unsupported staged coordinator source")
        self.policy = policy
        self.planner = planner
        self.completion_planner = completion_planner or planner
        self.button_hold_callback = button_hold_callback
        self.alignment_required = bool(alignment_required)
        self.shared_memory_enabled = bool(shared_memory_enabled)
        self.coordinator_source = coordinator_source
        self.memory = StagedTaskMemory()

    def reset(self):
        self.memory = StagedTaskMemory()
        self.policy.reset()
        self._apply_instructions()

    def _apply_instructions(self):
        # Disable the legacy READY=11 language switch: current staged memory
        # now determines the instruction, including post-release hold/button.
        self.policy.set_approach_task_instructions(self.memory.motion_instructions(
            alignment_required=self.alignment_required, ready_communication=self.shared_memory_enabled))
        self.policy.clear_action_queue()

    def request_approach(self, images, *, frame):
        if self.memory.phase not in {"initial", "await_barcode"}:
            raise ValueError("A new approach requires initial observation or measured reveal release")
        prior_phase = self.memory.phase
        if frame <= max(self.memory.last_vlm_frame, self.memory.last_manipulation_frame):
            raise ValueError("Approach requires a fresh image after the previous manipulation")
        plan = validate_staged_approach(self.planner.plan_staged_approach(images))
        targets = {agent: value["target_key"] for agent, value in plan["targets"].items()}
        if plan["barcode_status"] == "down_hidden":
            if prior_phase == "initial":
                self.memory.accept_hidden_plan(targets, image_frame=frame)
            else:
                # A single post-reveal image can still miss the side barcode.
                # Keep both arms stationary and request another fresh reading;
                # never command the already completed reveal a second time.
                self.memory.defer_still_hidden_after_reveal(image_frame=frame)
        elif plan["barcode_status"] == "side_visible":
            self.memory.accept_visible_plan(plan["visible_face_labels"], targets, image_frame=frame)
        else:
            if prior_phase == "initial":
                self.memory.accept_initial_up(image_frame=frame)
            else:
                self.memory.accept_revealed_up(image_frame=frame)
        # Reset both agents together. No robot is moved or delayed; queued arm
        # commands, pending READY, debounce and observation histories are reset.
        if self.memory.phase != "await_barcode":
            self.policy.reset()
            self._apply_instructions()
        return plan

    def observe_contact(self, *, ready_values, grasp_id, bilateral_contact):
        """Call only after action execution and READY commitment for that action."""
        if grasp_id != self.memory.grasp_id:
            return False
        if self.memory.phase not in {"reveal_approach", "l_approach"}:
            return False
        if set(ready_values) != set(AGENTS):
            raise ValueError("Both agents' committed READY values are required")
        if self.shared_memory_enabled:
            for agent in AGENTS:
                self.memory.publish_ready(agent, ready_values[agent], grasp_id=grasp_id)
        if bilateral_contact and (not self.shared_memory_enabled or all(self.memory.ready.values())):
            self.memory.mark_contact(bilateral_contact=True, require_ready=self.shared_memory_enabled)
            self._apply_instructions()
            return True
        return False

    def observe_release(self, *, frame, measured_landing_and_separation):
        if not measured_landing_and_separation:
            return False
        self.memory.mark_released(frame=frame)
        self._apply_instructions()
        return True

    def request_completion(self, images, *, frame, validate_button_start=None):
        if self.memory.phase != "await_completion":
            raise ValueError("Completion VLM requires measured final landing and separation")
        if frame <= max(self.memory.last_vlm_frame, self.memory.last_manipulation_frame):
            raise ValueError("Completion VLM requires a fresh post-release image")
        verdict = self.completion_planner.plan_completion(images)
        approved = self.memory.accept_completion(verdict, image_frame=frame)
        if approved and validate_button_start is not None:
            try:
                validate_button_start()
            except Exception:
                # Preserve the raw VLM approval for reporting, but never hand
                # a physically rejected button instruction to either policy.
                self.memory.phase = "await_completion"
                self._apply_instructions()
                raise
        if approved and self.button_hold_callback is not None:
            self.button_hold_callback()
            print("[flip-policy] VLM button assignment: north joint servo hold activated", flush=True)
        self._apply_instructions()
        return approved

    def observe_button(self, *, depth_m, north_hold_error_m,
                       north_rotation_error_deg, north_joint_error_deg):
        if self.memory.phase != "button":
            raise ValueError("Button execution requires a fresh VLM completion approval")
        values = (depth_m, north_hold_error_m, north_rotation_error_deg, north_joint_error_deg)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Button and hold measurements must be finite and nonnegative")
        if north_hold_error_m > .003 or north_rotation_error_deg > 3 or north_joint_error_deg > .5:
            raise ValueError("North moved beyond the allowed button hold tolerance")
        if depth_m < .010:
            return False
        self.memory.mark_button_pressed(depth_m=depth_m, north_hold_error_m=north_hold_error_m)
        self._apply_instructions()
        return True

    def reconsider_initial_up(self):
        changed = self.memory.reconsider_initial_up()
        if changed:
            self._apply_instructions()
        return changed
