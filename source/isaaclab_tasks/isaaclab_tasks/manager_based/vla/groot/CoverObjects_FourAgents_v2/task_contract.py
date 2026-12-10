"""Shared GR00T/PI0.5 task, motor and communication schema (no Isaac imports)."""
from dataclasses import dataclass, field

TASK_ID = "CoverObjectsFour-Hybrid-Factory-v0"
SCHEMA = "coverobjects_four_v1"
AGENTS = ("north_left", "north_right", "south_left", "south_right")
NORTH, SOUTH = AGENTS[:2], AGENTS[2:]
BUTTON_AGENT = "north_left"
SHAPES = ("rectangle", "cylinder", "triangle")
# Keep all environment/legacy recording shapes distinct from the training quota.
TRAINING_SHAPES = ("rectangle", "cylinder")
DEMONSTRATIONS_PER_SHAPE = 20
VALIDATION_COUNTS = {"rectangle": 2, "cylinder": 6}
TRAINING_EPOCHS = 15
PHYSICAL_EVAL_MAX_TRIALS = 20
PHYSICAL_EARLY_STOP_SUCCESSES = 3


def physical_early_stop_met(successes, trials_attempted):
    if (type(successes) is not int or type(trials_attempted) is not int
            or not 0 <= successes <= trials_attempted <= PHYSICAL_EVAL_MAX_TRIALS):
        raise ValueError("Invalid physical evaluation counts")
    return successes >= PHYSICAL_EARLY_STOP_SUCCESSES
PHASES = ("inspect", "object_transfer", "verify_object", "cover_assembly", "verify_cover", "dispatch", "done")
FPS = 10
CONTROL_FPS = 50
ACTION_HORIZON = 16
DONE_RUNTIME_REPLAN_INTERVAL_STEPS = 4
DONE_CONFIRMATION_REPLANS = 3
DONE_CANDIDATE_WINDOW_STEPS = (
    DONE_RUNTIME_REPLAN_INTERVAL_STEPS * DONE_CONFIRMATION_REPLANS
)
CAMERAS = ("own_wrist", "external_north", "external_south")
MEMORY_DIM = len(PHASES) + 4 + 4 + 2  # phase one-hot, READY, CLEAR, two approvals
STATE_DIM = 9 + MEMORY_DIM
RAW_ACTION_DIM = 11  # legacy immutable recording: absolute q7, gripper, READY/CLEAR/DONE
NATIVE_EE_RAW_ACTION_DIM = 10  # EE6, gripper, READY/CLEAR/DONE
EE_ACTION_DIM = 6
ACTION_DIM = 10  # relative EE position3 + axis-angle rotvec3, gripper, READY/CLEAR/DONE
# Converted demonstrations carry one extra training-only scalar.  It is removed
# before either policy sees its regression target and only identifies phase
# boundaries inside a future-action chunk.
TRAINING_ACTION_DIM = ACTION_DIM + 1
TRAINING_PHASE_GUARD_INDEX = ACTION_DIM
COVER_ASSEMBLY_WARMUP_FRAMES = 20
COVER_ASSEMBLY_WARMUP_CONTROL_STEPS = COVER_ASSEMBLY_WARMUP_FRAMES * (CONTROL_FPS // FPS)


@dataclass
class MemoryBank:
    enabled: bool = True
    episode_id: int = 0
    stage_id: int = 0
    phase: str = "inspect"
    ready: dict = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    clear: dict = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    done: dict = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    object_approved: bool = False
    dispatch_approved: bool = False

    @property
    def active_agents(self):
        return {"object_transfer": SOUTH, "cover_assembly": NORTH,
                "dispatch": (BUTTON_AGENT,)}.get(self.phase, ())

    def observation(self):
        if not self.enabled:
            return [0.0] * MEMORY_DIM
        return ([float(self.phase == p) for p in PHASES]
                + [float(self.ready[a]) for a in AGENTS]
                + [float(self.clear[a]) for a in AGENTS]
                + [float(self.object_approved), float(self.dispatch_approved)])

    def publish(self, agent, *, stage_id, ready, clear, done):
        if agent not in AGENTS or stage_id != self.stage_id:
            raise ValueError("Unknown agent or stale stage message")
        if any(type(x) is not bool for x in (ready, clear, done)):
            raise ValueError("Message candidates must be decoded to booleans")
        if not self.enabled:
            return
        # CLEAR is current occupancy, not a permanently latched completion flag.
        self.clear[agent] = clear
        if agent in self.active_agents:
            self.ready[agent] |= ready
            self.done[agent] |= done

    def _transition(self, phase):
        self.phase = phase
        self.stage_id += 1
        self.ready = dict.fromkeys(AGENTS, False)
        self.done = dict.fromkeys(AGENTS, False)

    def request_verification(self):
        team = self.active_agents
        if self.phase not in ("object_transfer", "cover_assembly"):
            return False
        if not self.enabled:
            self._transition("verify_object" if self.phase == "object_transfer" else "verify_cover")
            return True
        if not all(self.ready[a] and self.done[a] and self.clear[a] for a in team):
            return False
        self._transition("verify_object" if self.phase == "object_transfer" else "verify_cover")
        return True

    def accept_visual_decision(self, *, stage_id, decision):
        if stage_id != self.stage_id:
            raise ValueError("Stale Qwen decision")
        if decision == "wait":
            return
        if decision == "reject":
            raise RuntimeError(f"Qwen rejected phase {self.phase} at stage {self.stage_id}; no scripted recovery")
        if decision != "approve":
            raise ValueError("Unknown decision")
        if self.phase == "inspect":
            self._transition("object_transfer")
        elif self.phase == "verify_object":
            self.object_approved = True
            self._transition("cover_assembly")
        elif self.phase == "verify_cover":
            self.dispatch_approved = True
            self._transition("dispatch")
        else:
            raise ValueError("Visual approval outside a verification phase")

    def complete_dispatch(self, *, button_pressed, assembly_exited_intact):
        if (self.phase != "dispatch" or not self.dispatch_approved
                or not button_pressed or not assembly_exited_intact):
            raise ValueError("Completion requires authorized button and intact dispatch")
        self._transition("done")

    def instructions(self):
        result = {}
        for agent in AGENTS:
            prefix = (f"You are robot {agent}. Read shared READY/CLEAR memory. " if self.enabled
                      else f"You are robot {agent}. Shared communication memory is disabled. ")
            if agent not in self.active_agents:
                text = "Hold your current safe joint pose and gripper state. Do not enter the shared work area."
            elif self.phase == "object_transfer":
                text = ("With your south teammate, approach opposite grasp sites on the object. "
                        + ("Publish READY and wait for both south READY bits before cooperative grasp and transport. "
                           if self.enabled else "Use the current task phase without READY/CLEAR messages. ") + "Place the "
                        "object at the central stopped conveyor assembly site. Release and retreat; publish "
                        + ("CLEAR only after leaving the assembly area, then report DONE." if self.enabled
                           else "assembly area, then hold."))
            elif self.phase == "cover_assembly":
                text = ("With your north teammate, approach opposite grasp sites on the cover. "
                        + ("Publish READY and wait for both north READY bits. " if self.enabled
                           else "Use the current task phase without READY/CLEAR messages. ") + "Grasp, align the cover with the placed object's "
                        "shape and orientation, and seat it over the object. Release and retreat."
                        + (" Publish CLEAR/DONE." if self.enabled else ""))
            else:
                text = "Qwen approved dispatch. Press the nearby red rail button downward once, then retreat."
            result[agent] = prefix + text
        return result
