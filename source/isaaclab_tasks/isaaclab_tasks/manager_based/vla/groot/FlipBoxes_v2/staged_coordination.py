"""State and validation for reveal-first manipulation and VLM-approved completion.

This module has no simulator/oracle dependency and does not generate robot
motion. Callers must supply perception results and measured execution events.
"""

from dataclasses import dataclass, field
from contextlib import contextmanager
from copy import copy, deepcopy
from itertools import product
import math

AGENTS = ("north", "south")
OPPOSITE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}


def turn_angle_for_stage(alignment_angle_rad: float, *, reveal: bool, reveal_direction: int = -1) -> float:
    """Reveal uses a quarter turn; the final turn keeps its measured correction.

    In particular, a slightly tilted side barcode can need 91--95 degrees.
    That is not a reason to command a 180-degree turn after regrasping.
    """
    if not math.isfinite(alignment_angle_rad) or abs(alignment_angle_rad) > math.pi + 1e-8:
        raise ValueError("Expected a finite shortest alignment angle")
    if reveal:
        if type(reveal_direction) is not int or reveal_direction not in (-1, 1):
            raise ValueError("Reveal direction must be -1 or +1")
        if abs(alignment_angle_rad) < math.radians(135):
            raise ValueError("Reveal must begin with a downward-facing barcode")
        return reveal_direction * math.pi / 2
    return alignment_angle_rad


def completion_request(encoded_images: dict[str, str], *, image_encoding="jpeg") -> dict:
    """Build the same image-only request for live execution and replay audits."""
    if image_encoding not in {"jpeg", "png"}:
        raise ValueError("Image encoding must be jpeg or png")
    return {
        "event": "plan_completion",
        "prompt": (
            "Inspect the four current RGB views. Decide whether the barcode is on the "
            "upward horizontal face, the box is resting on the conveyor belt, and both "
            "yellow pads are separated from the box. The small printed shipping label "
            "contains the barcode. Use full views to check belt support and pad clearance; "
            "use detail views to inspect which box face carries the printed label. "
            "Do not infer completion from prior instructions. Only if all three conditions "
            "are visibly true, declare task_complete=true and instruct the south robot to "
            "press the completion button while the north robot holds its current pose "
            "without moving. Otherwise return task_complete=false and null for both agents."
        ),
        **({"images_jpeg_base64": encoded_images} if image_encoding == "jpeg" else
           {"images_base64": encoded_images, "image_encoding": "png"}),
        "response_schema": {
            "schema": "flipboxes_completion_v1", "barcode_up": "boolean",
            "box_on_belt": "boolean", "pads_clear": "boolean", "task_complete": "boolean",
            "button_agent": "south|null", "hold_agent": "north|null",
        },
    }


def completion_candidates() -> list[dict]:
    """All eight possible visual verdicts with internally consistent commands.

    Used as the completion decoder's output grammar, not as perception labels.
    The VLM's image-conditioned logits choose the visual flags; no simulator
    measurement is available to this function or the decoder.
    """
    values = []
    for barcode_up, box_on_belt, pads_clear in product((False, True), repeat=3):
        complete = barcode_up and box_on_belt and pads_clear
        values.append({"schema": "flipboxes_completion_v1", "barcode_up": barcode_up,
                       "box_on_belt": box_on_belt, "pads_clear": pads_clear,
                       "task_complete": complete, "button_agent": "south" if complete else None,
                       "hold_agent": "north" if complete else None})
    return values


def minimum_motion_pair(costs: dict[str, dict[str, float]]) -> dict[str, str]:
    """Select an opposing reachable pair without inventing hidden-barcode R/L.

    Costs represent approach motion estimates from the current robot poses;
    an unreachable candidate has cost +inf. Both one-to-one assignments are
    considered, rather than sending both robots to their individual nearest face.
    """
    if set(costs) != set(AGENTS) or any(set(costs[a]) != set(OPPOSITE) for a in AGENTS):
        raise ValueError("Motion costs require four sides for each robot")
    if any(math.isnan(float(v)) or v < 0 for values in costs.values() for v in values.values()):
        raise ValueError("Motion costs must be nonnegative or +inf")
    candidates = [(costs["north"][face] + costs["south"][OPPOSITE[face]], face)
                  for face in OPPOSITE]
    cost, face = min(candidates)
    if not math.isfinite(cost):
        raise ValueError("No reachable opposing side pair")
    return {"north": face, "south": OPPOSITE[face]}


def validate_visible_l_pair(labels: dict, targets: dict) -> None:
    if set(labels) != {*OPPOSITE, "TOP"} or labels["TOP"] != "TOP":
        raise ValueError("Visible-side plan needs the four sides and TOP")
    l_faces = {face for face in OPPOSITE if labels[face] == "L"}
    r_faces = {face for face in OPPOSITE if labels[face] == "R"}
    if len(l_faces) != 2 or len(r_faces) != 2 or OPPOSITE[next(iter(l_faces))] not in l_faces:
        raise ValueError("Visible barcode plan must partition opposite L and R pairs")
    if set(targets) != set(AGENTS) or set(targets.values()) != l_faces:
        raise ValueError("Both pads must take the two distinct L faces")


def validate_completion(payload: dict) -> bool:
    required = {"schema", "barcode_up", "box_on_belt", "pads_clear", "task_complete",
                "button_agent", "hold_agent"}
    if set(payload) != required or payload["schema"] != "flipboxes_completion_v1":
        raise ValueError("Malformed completion response")
    flags = ("barcode_up", "box_on_belt", "pads_clear", "task_complete")
    if any(type(payload[key]) is not bool for key in flags):
        raise ValueError("Completion evidence must contain JSON booleans")
    complete = payload["task_complete"]
    if complete and not all(payload[key] for key in flags[:-1]):
        raise ValueError("Completion contradicts the visual evidence")
    expected = ("south", "north") if complete else (None, None)
    if (payload["button_agent"], payload["hold_agent"]) != expected:
        raise ValueError("Only a completed task can instruct south-button/north-hold")
    return complete


@contextmanager
def staged_regrasp_plan(state, options):
    """Commit a new grasp only after its synchronous motion planner succeeds.

    Planning replaces target tensors and controller references. Shared READY
    containers and task memory are copied, so clearing them cannot alter the
    released grasp when a candidate fails. This never copies simulation state.
    """
    candidate = copy(state)
    candidate.staged_memory = deepcopy(state.staged_memory)
    for name in ("communication_ready_arrival_steps", "communication_approach_steps_by_agent",
                 "communication_ready_hold_poses"):
        setattr(candidate, name, dict(getattr(state, name)))
    original_options = vars(options).copy()
    try:
        yield candidate
    except BaseException:
        vars(options).clear()
        vars(options).update(original_options)
        raise
    else:
        vars(state).update(vars(candidate))


@dataclass
class StagedTaskMemory:
    phase: str = "initial"
    grasp_id: int = -1
    ready: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    targets: dict[str, str] = field(default_factory=dict)
    last_manipulation_frame: int = -1
    last_vlm_frame: int = -1
    completion_approved: bool = False
    completion_evidence: dict | None = None

    def _begin_grasp(self, phase, targets):
        self.grasp_id += 1
        self.ready = dict.fromkeys(AGENTS, False)
        self.targets = dict(targets)
        self.phase = phase

    def begin_reveal(self, motion_costs, *, image_frame: int):
        self.accept_hidden_plan(minimum_motion_pair(motion_costs), image_frame=image_frame)

    def accept_hidden_plan(self, targets, *, image_frame: int):
        """Accept a validated image planner's neutral opposing-side assignment."""
        if self.phase != "initial":
            raise ValueError("Reveal can only begin for an initial hidden barcode")
        if (set(targets) != set(AGENTS) or targets["north"] not in OPPOSITE
                or OPPOSITE[targets["north"]] != targets["south"]):
            raise ValueError("Hidden barcode requires two opposing neutral sides")
        if image_frame <= self.last_vlm_frame:
            raise ValueError("Hidden plan requires a fresh image")
        self._begin_grasp("reveal_approach", targets)
        self.last_vlm_frame = image_frame

    def accept_initial_up(self, *, image_frame: int):
        if self.phase != "initial" or image_frame <= self.last_vlm_frame:
            raise ValueError("Initial up verdict requires a fresh initial image")
        self.phase = "await_completion"
        self.last_vlm_frame = image_frame
        self.last_manipulation_frame = image_frame

    def defer_still_hidden_after_reveal(self, *, image_frame: int):
        """Record a fresh inconclusive reveal image without repeating motion."""
        if self.phase != "await_barcode":
            raise ValueError("A still-hidden retry requires a completed reveal")
        if image_frame <= max(self.last_manipulation_frame, self.last_vlm_frame):
            raise ValueError("A still-hidden retry requires a fresh image")
        self.last_vlm_frame = image_frame

    def accept_revealed_up(self, *, image_frame: int):
        """Skip the second grasp when the reveal already put the barcode up."""
        if self.phase != "await_barcode":
            raise ValueError("Revealed-up verdict requires a completed reveal")
        if image_frame <= max(self.last_manipulation_frame, self.last_vlm_frame):
            raise ValueError("Revealed-up verdict requires a fresh image")
        self.phase = "await_completion"
        self.last_vlm_frame = image_frame

    def accept_visible_plan(self, labels, targets, *, image_frame: int):
        if self.phase not in {"initial", "await_barcode"}:
            raise ValueError("A new L-face plan requires initial observation or completed reveal")
        if image_frame <= max(self.last_manipulation_frame, self.last_vlm_frame):
            raise ValueError("VLM must inspect a fresh image after reveal")
        validate_visible_l_pair(labels, targets)
        self._begin_grasp("l_approach", targets)
        self.last_vlm_frame = image_frame

    def publish_ready(self, agent: str, value: float, *, grasp_id: int) -> bool:
        if agent not in AGENTS or not math.isfinite(float(value)) or not 0 <= value <= 1:
            raise ValueError("Invalid READY message")
        if grasp_id != self.grasp_id:
            return False  # A delayed policy response cannot open a new grasp.
        if self.phase not in {"reveal_approach", "l_approach"}:
            return False
        self.ready[agent] = bool(self.ready[agent] or value >= 0.5)
        return self.ready[agent]

    def mark_contact(self, *, bilateral_contact: bool, require_ready: bool = True):
        if (self.phase not in {"reveal_approach", "l_approach"}
                or (require_ready and not all(self.ready.values())) or not bilateral_contact):
            raise ValueError("Contact requires this grasp's READY pair and bilateral contact")
        self.phase = "reveal_turn" if self.phase == "reveal_approach" else "final_flip"

    def mark_released(self, *, frame: int):
        if self.phase not in {"reveal_turn", "final_flip"} or frame <= self.last_vlm_frame:
            raise ValueError("Release must follow the current manipulation")
        self.last_manipulation_frame = frame
        self.phase = "await_barcode" if self.phase == "reveal_turn" else "await_completion"

    def accept_completion(self, payload: dict, *, image_frame: int) -> bool:
        if self.phase != "await_completion" or image_frame <= max(self.last_manipulation_frame, self.last_vlm_frame):
            raise ValueError("Completion needs a fresh post-release VLM observation")
        complete = validate_completion(payload)
        self.last_vlm_frame = image_frame
        self.completion_evidence = dict(payload)
        self.completion_approved = complete
        if complete:
            self.phase = "button"
        return complete

    def button_instructions(self) -> dict[str, str]:
        if self.phase != "button" or not self.completion_approved:
            raise ValueError("Button motion requires VLM completion approval")
        return {"south": "The VLM confirms completion. Press the red completion button once.",
                "north": "Hold your current pose without moving while the south robot presses the button."}

    def reconsider_initial_up(self) -> bool:
        """Reopen perception only when a fresh VLM contradicts the initial no-op."""
        if (self.phase != "await_completion" or self.grasp_id != -1
                or self.completion_approved or self.completion_evidence is None
                or self.completion_evidence.get("barcode_up") is not False):
            return False
        # Keep the rejecting evidence and frame so the next plan must be fresh.
        self.phase = "initial"
        return True

    def motion_instructions(self, *, alignment_required=True, ready_communication=True) -> dict[str, str]:
        if self.phase == "button":
            return self.button_instructions()
        if self.phase in {"reveal_approach", "l_approach"}:
            label = "neutral side" if self.phase == "reveal_approach" else "L face"
            arrival = ("Publish READY when reached. Hold there until both agents are ready."
                       if ready_communication else "Establish contact with the assigned face.")
            return {a: f"Approach your assigned {self.targets[a]} {label}. {arrival}"
                    for a in AGENTS}
        if self.phase in {"reveal_turn", "final_flip"}:
            finish = ("Turn 90 degrees to reveal the barcode, land the box, and separate for a fresh VLM face reading."
                      if self.phase == "reveal_turn" else
                      "Flip the barcode face upward, land the box, and separate. Wait for VLM completion approval before any button motion.")
            start = ("Maintain bilateral contact, center the box, and yaw-align it with the rail. "
                     if alignment_required else "Maintain bilateral contact and lift the box. ")
            return dict.fromkeys(AGENTS, start + finish)
        return dict.fromkeys(AGENTS, "Hold your current pose without moving.")

    def mark_button_pressed(self, *, depth_m: float, north_hold_error_m: float):
        if self.phase != "button" or not self.completion_approved:
            raise ValueError("Missing VLM button approval")
        if not math.isfinite(depth_m) or depth_m < .010:
            raise ValueError("Button must physically travel at least 10 mm")
        if not math.isfinite(north_hold_error_m) or not 0 <= north_hold_error_m <= .003:
            raise ValueError("North moved during button execution")
        self.phase = "done"

    def snapshot(self):
        return {"phase": self.phase, "grasp_id": self.grasp_id, "ready": dict(self.ready),
                "targets": dict(self.targets), "last_vlm_frame": self.last_vlm_frame,
                "completion_approved": self.completion_approved,
                "completion_evidence": self.completion_evidence}


def recorded_staged_instructions(metadata, step):
    """Derive direct expert motion labels from recorded task truth, preserving raw data.

    Early oracle recordings retained the legacy alignment wording despite the
    explicit direct-flip task metadata. Only these motion-stage labels need
    rebuilding; face assignments, READY, button labels and trajectories remain
    their recorded values.
    """
    recorded = step.get("staged_instruction_by_agent")
    planning = metadata.get("expert_planning", {})
    memory = step.get("staged_task_memory")
    if (planning.get("coordinator_source") == "simulator_expert_instruction"
            and planning.get("alignment_required") is False and memory
            and memory.get("phase") in {"reveal_turn", "final_flip"}):
        state = StagedTaskMemory(phase=memory["phase"])
        return state.motion_instructions(alignment_required=False)
    return recorded
