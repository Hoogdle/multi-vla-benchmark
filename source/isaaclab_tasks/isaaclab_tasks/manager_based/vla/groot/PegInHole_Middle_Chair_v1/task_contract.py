"""Simulator-independent assignment, instruction, and memory contract.

The contract deliberately separates three concerns:

* a VLM assigns unmarked loose legs by chair-relative distance rank;
* the memory bank serializes access to the shared pick/assembly workspace; and
* a VLA emits native relative-EE motor commands plus communication tokens.

No simulator pose, VLM prediction, or robot motion is generated in this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
import math


PLAN_SCHEMA = "chair_assembly_plan_v1"
TASK_ID = "PegInHole-Medium-Chair-Hybrid-Factory-v0"
AGENTS = ("north_left", "south_left", "south_right")
LEGS = ("LEG_A", "LEG_B", "LEG_C")
# These names are exposed to VLM/VLA training.  ``LEGS`` above are immutable
# simulator tracking IDs only and must not appear in language instructions.
SPATIAL_LEGS = (
    "LEG_CLOSEST_TO_CHAIR",
    "LEG_MIDDLE_DISTANCE_FROM_CHAIR",
    "LEG_FARTHEST_FROM_CHAIR",
)
SOCKET_FOR_AGENT = {
    "north_left": "SOCKET_NORTH",
    "south_left": "SOCKET_SOUTH_LEFT",
    "south_right": "SOCKET_SOUTH_RIGHT",
}
SOCKETS = tuple(SOCKET_FOR_AGENT[agent] for agent in AGENTS)
BUTTON_AGENT = "north_left"
PREDECESSOR = {
    "north_left": None,
    "south_left": "north_left",
    "south_right": "south_left",
}

PHASES = (
    "inspect",
    "await_access",
    "pick",
    "carry",
    "stage",
    "insert",
    "clear",
    "verify",
    "button",
    "done",
)
FPS = 10
CONTROL_FPS = 50
MOTOR_ACTION_DIM_PER_AGENT = 7  # relative EE pose6 + binary gripper1
COMMUNICATION_DIM_PER_AGENT = 3  # REQUEST_ACCESS + READY_INSERT + DONE
MAX_INSERTION_POSITION_ERROR_M = 0.006
# A released, passive side-open dovetail can settle by roughly 15 degrees while its
# tip remains fully seated. Position and insertion travel are checked
# independently, so this threshold rejects a wrong/partial insertion without
# classifying normal post-release settling as a failure.
MIN_SOCKET_AXIS_ALIGNMENT = 0.96
MIN_INSERTION_TRAVEL_M = 0.047
ACTION_DIM_PER_AGENT = MOTOR_ACTION_DIM_PER_AGENT + COMMUNICATION_DIM_PER_AGENT

# phase + owner + request + ready + inserted + clear + done + approval + button agent
MEMORY_DIM = len(PHASES) + 7 * len(AGENTS) + 1
READY_DONE_MEMORY_DIM = 2 * len(AGENTS)


def _static_dependency_instructions(
    plan: "TaskPlan | None",
    spatial_to_internal: dict[str, str] | None,
) -> dict[str, str]:
    """Return assignment-only instructions whose coordination state lives in 6D memory."""

    if plan is None:
        return {
            agent: (
                f"You are robot {agent}. Hold your safe home pose while the "
                "unmarked loose legs are inspected."
            )
            for agent in AGENTS
        }
    if spatial_to_internal is None:
        raise ValueError("Chair instruction requested before spatial grounding")
    result = {}
    for agent in AGENTS:
        assignment = plan.assignment_for(agent)
        spatial_leg = next(
            label
            for label, internal in spatial_to_internal.items()
            if internal == assignment.source_leg
        )
        predecessor = PREDECESSOR[agent]
        gate = (
            "You may begin immediately."
            if predecessor is None
            else f"Do not enter the shared workspace until DONE_{predecessor} is 1."
        )
        button = (
            " After all three DONE bits are 1, press the red completion button "
            "and return home."
            if agent == BUTTON_AGENT
            else ""
        )
        result[agent] = (
            f"You are robot {agent}. Assemble {spatial_leg} into "
            f"{assignment.target_socket}. {gate} Request access when eligible, "
            "grasp the leg by its shaft, carry it to the no-contact pre-insertion "
            "pose, publish READY_INSERT, insert along the socket axis, release it, "
            "retreat to your episode-start home pose, and publish DONE."
            f"{button}"
        )
    return result


def distance_rank_grounding(
    frame_position: list[float] | tuple[float, ...],
    leg_positions: dict[str, list[float] | tuple[float, ...]],
) -> dict[str, str]:
    """Map public chair-distance ranks to private simulator leg IDs.

    Only planar distance is used because all loose legs start on the same plate.
    Private IDs are the deterministic tie-break and never enter a language target.
    """

    if len(frame_position) < 2 or set(leg_positions) != set(LEGS):
        raise ValueError("Distance-rank grounding requires the chair and all three legs")
    center = (float(frame_position[0]), float(frame_position[1]))
    ranked = sorted(
        LEGS,
        key=lambda leg: (
            math.hypot(
                float(leg_positions[leg][0]) - center[0],
                float(leg_positions[leg][1]) - center[1],
            ),
            leg,
        ),
    )
    return dict(zip(SPATIAL_LEGS, ranked))


@dataclass(frozen=True)
class AssemblyAssignment:
    agent: str
    source_leg: str
    target_socket: str

    def __post_init__(self) -> None:
        if self.agent not in AGENTS:
            raise ValueError(f"Unknown chair agent: {self.agent}")
        if self.source_leg not in LEGS:
            raise ValueError(f"Unknown labelled leg: {self.source_leg}")
        expected_socket = SOCKET_FOR_AGENT[self.agent]
        if self.target_socket != expected_socket:
            raise ValueError(
                f"{self.agent} must service {expected_socket}, not {self.target_socket}"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "source_leg": self.source_leg,
            "target_socket": self.target_socket,
        }


@dataclass(frozen=True)
class TaskPlan:
    """One visually grounded leg assignment for each of the three agents.

    Execution order is intentionally absent. It is runtime state owned by the
    memory bank, not information that may leak through VLM language.
    """

    assignments: tuple[AssemblyAssignment, ...]

    def __post_init__(self) -> None:
        if len(self.assignments) != len(AGENTS):
            raise ValueError("A chair plan requires exactly three assignments")
        if {row.agent for row in self.assignments} != set(AGENTS):
            raise ValueError("Each chair agent must be assigned exactly once")
        if {row.source_leg for row in self.assignments} != set(LEGS):
            raise ValueError("Each labelled chair leg must be assigned exactly once")
        if {row.target_socket for row in self.assignments} != set(SOCKETS):
            raise ValueError("Each chair socket must be targeted exactly once")

    def assignment_for(self, agent: str) -> AssemblyAssignment:
        if agent not in AGENTS:
            raise ValueError(f"Unknown chair agent: {agent}")
        return next(row for row in self.assignments if row.agent == agent)

    def to_dict(self) -> dict:
        return {
            "schema": PLAN_SCHEMA,
            "assignments": {
                agent: self.assignment_for(agent).to_dict() for agent in AGENTS
            },
        }

    @classmethod
    def from_dict(cls, value: dict) -> "TaskPlan":
        if (
            not isinstance(value, dict)
            or set(value) != {"schema", "assignments"}
            or value["schema"] != PLAN_SCHEMA
            or not isinstance(value["assignments"], dict)
            or set(value["assignments"]) != set(AGENTS)
        ):
            raise ValueError("Malformed chair assembly plan")
        rows = []
        for agent in AGENTS:
            payload = value["assignments"][agent]
            if not isinstance(payload, dict) or set(payload) != {"source_leg", "target_socket"}:
                raise ValueError(f"Malformed assignment for {agent}")
            rows.append(AssemblyAssignment(agent=agent, **payload))
        plan = cls(tuple(rows))
        if value != plan.to_dict():
            raise ValueError("Chair assignment payload is not canonical")
        return plan


def minimum_cost_plan(costs: dict[str, dict[str, float]]) -> TaskPlan:
    """Choose a deterministic, finite one-to-one agent/leg assignment.

    Motion planning supplies ``costs[agent][leg]``. It may include pickup
    reachability, the path to that agent's fixed socket, and collision margin.
    Positive infinity represents an infeasible assignment.
    """

    if set(costs) != set(AGENTS):
        raise ValueError("Motion costs must contain exactly the three chair agents")
    for agent in AGENTS:
        if set(costs[agent]) != set(LEGS):
            raise ValueError(f"Motion costs for {agent} must contain all labelled legs")
        for value in costs[agent].values():
            number = float(value)
            if math.isnan(number) or number < 0:
                raise ValueError("Motion costs must be nonnegative or +inf")

    best: tuple[float, tuple[str, ...], TaskPlan] | None = None
    for leg_order in permutations(LEGS):
        total = sum(float(costs[agent][leg]) for agent, leg in zip(AGENTS, leg_order))
        if not math.isfinite(total):
            continue
        plan = TaskPlan(
            tuple(
                AssemblyAssignment(agent, leg, SOCKET_FOR_AGENT[agent])
                for agent, leg in zip(AGENTS, leg_order)
            )
        )
        candidate = (total, leg_order, plan)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise ValueError("No finite one-to-one chair assignment exists")
    return best[2]


@dataclass
class MemoryBank:
    """Stage-scoped exclusive workcell ownership for three learned agents.

    Communication signals are candidates until the caller verifies the stated
    physical predicate. Delayed messages cannot affect a newer stage because
    every publication carries the observed ``stage_id``.
    """

    episode_id: int = 0
    phase: str = "inspect"
    stage_id: int = 0
    owner: str | None = None
    requested: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    ready: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    grasped: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    inserted: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(SOCKETS, False))
    clear: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, True))
    done: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    completion_approved: bool = False
    button_agent: str | None = None
    plan: TaskPlan | None = None
    spatial_to_internal: dict[str, str] | None = None
    last_visual_frame: int = -1
    last_manipulation_frame: int = -1
    _last_owner_index: int = -1

    def _transition(self, phase: str, *, clear_requests: bool = False) -> None:
        if phase not in PHASES:
            raise ValueError(f"Unknown chair phase: {phase}")
        self.phase = phase
        self.stage_id += 1
        if clear_requests:
            self.requested = dict.fromkeys(AGENTS, False)

    def start(
        self,
        plan: TaskPlan,
        *,
        image_frame: int,
        spatial_to_internal: dict[str, str],
    ) -> None:
        if self.phase != "inspect" or self.plan is not None:
            raise ValueError("A chair plan can only start from a fresh inspect phase")
        if type(image_frame) is not int or image_frame <= self.last_visual_frame:
            raise ValueError("Chair assignment requires a fresh visual frame")
        if (
            set(spatial_to_internal) != set(SPATIAL_LEGS)
            or set(spatial_to_internal.values()) != set(LEGS)
        ):
            raise ValueError("Chair public spatial grounding must be a bijection")
        self.plan = plan
        self.spatial_to_internal = dict(spatial_to_internal)
        self.last_visual_frame = image_frame
        self._transition("await_access", clear_requests=True)

    def access_eligible(self, agent: str) -> bool:
        """Return whether the declared predecessor dependency is satisfied."""

        if agent not in AGENTS:
            raise ValueError(f"Unknown Chair agent: {agent}")
        predecessor = PREDECESSOR[agent]
        return predecessor is None or self.done[predecessor]

    def request_access(self, agent: str, *, stage_id: int, value: bool) -> bool:
        if agent not in AGENTS or stage_id != self.stage_id:
            raise ValueError("Unknown agent or stale REQUEST_ACCESS message")
        if type(value) is not bool:
            raise ValueError("REQUEST_ACCESS must be decoded to a boolean")
        if (
            self.phase != "await_access"
            or self.done[agent]
            or not self.access_eligible(agent)
        ):
            return False
        self.requested[agent] |= value
        return self.requested[agent]

    def arbitrate(self) -> str | None:
        """Grant one eligible requester in the declared dependency order."""

        if self.owner is not None:
            return self.owner
        if self.phase != "await_access":
            return None
        for offset in range(1, len(AGENTS) + 1):
            index = (self._last_owner_index + offset) % len(AGENTS)
            candidate = AGENTS[index]
            if (
                self.requested[candidate]
                and not self.done[candidate]
                and self.access_eligible(candidate)
            ):
                self.owner = candidate
                self._last_owner_index = index
                self.clear[candidate] = False
                self.ready[candidate] = False
                self._transition("pick", clear_requests=True)
                return candidate
        return None

    def mark_grasped(self, agent: str, *, bilateral_finger_contact: bool, lifted: bool) -> None:
        if agent != self.owner or self.phase != "pick":
            raise ValueError("Only the current owner may complete a pick")
        if type(bilateral_finger_contact) is not bool or type(lifted) is not bool:
            raise ValueError("Grasp evidence must be decoded to booleans")
        if not bilateral_finger_contact or not lifted:
            raise ValueError("Pick requires bilateral contact and measured lift")
        self.grasped[agent] = True
        self._transition("carry")

    def begin_stage(self, agent: str, *, at_preinsert: bool) -> None:
        if agent != self.owner or self.phase != "carry" or not self.grasped[agent]:
            raise ValueError("Only the grasping owner may enter pre-insertion staging")
        if type(at_preinsert) is not bool or not at_preinsert:
            raise ValueError("Staging requires the measured no-contact pre-insertion pose")
        self._transition("stage")

    def publish_ready(self, agent: str, *, stage_id: int, value: bool, physically_ready: bool) -> bool:
        if agent not in AGENTS or stage_id != self.stage_id:
            raise ValueError("Unknown agent or stale READY_INSERT message")
        if type(value) is not bool or type(physically_ready) is not bool:
            raise ValueError("READY values must be decoded to booleans")
        if agent != self.owner or self.phase != "stage":
            return False
        if value and not physically_ready:
            raise ValueError("READY_INSERT cannot be accepted without physical staging evidence")
        self.ready[agent] |= value and physically_ready
        return self.ready[agent]

    def grant_insert(self) -> None:
        if self.owner is None or self.phase != "stage" or not self.ready[self.owner]:
            raise ValueError("Insertion requires the current owner's verified READY token")
        if not all(self.clear[agent] for agent in AGENTS if agent != self.owner):
            raise ValueError("Insertion requires every peer to remain physically clear")
        self._transition("insert")

    def mark_inserted(
        self,
        agent: str,
        *,
        position_error_m: float,
        socket_axis_alignment: float,
        insertion_travel_m: float,
        frame: int,
    ) -> None:
        if agent != self.owner or self.phase != "insert" or self.plan is None:
            raise ValueError("Insertion result does not match the current owner")
        values = (position_error_m, socket_axis_alignment, insertion_travel_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Insertion metrics must be finite")
        if (
            position_error_m >= MAX_INSERTION_POSITION_ERROR_M
            or socket_axis_alignment < MIN_SOCKET_AXIS_ALIGNMENT
            or insertion_travel_m <= MIN_INSERTION_TRAVEL_M
        ):
            raise ValueError(f"Chair insertion failed physical tolerances: {values}")
        if type(frame) is not int or frame <= self.last_manipulation_frame:
            raise ValueError("Insertion needs a fresh manipulation frame")
        socket = self.plan.assignment_for(agent).target_socket
        self.inserted[socket] = True
        self.last_manipulation_frame = frame
        self._transition("clear")

    def finish_clear(
        self,
        agent: str,
        *,
        stage_id: int,
        done_signal: bool,
        physically_clear: bool,
    ) -> None:
        if agent not in AGENTS or stage_id != self.stage_id:
            raise ValueError("Unknown agent or stale DONE message")
        if agent != self.owner or self.phase != "clear":
            raise ValueError("Only the current owner may finish its job")
        if type(done_signal) is not bool or type(physically_clear) is not bool:
            raise ValueError("DONE evidence must be decoded to booleans")
        socket = self.plan.assignment_for(agent).target_socket
        if not done_signal or not physically_clear or not self.inserted[socket]:
            raise ValueError("DONE requires inserted geometry and a physically clear robot")
        self.clear[agent] = True
        self.done[agent] = True
        self.owner = None
        self._transition("verify" if all(self.done.values()) else "await_access", clear_requests=True)

    def approve_completion(
        self,
        *,
        task_complete: bool,
        button_agent: str | None,
        image_frame: int,
    ) -> None:
        if self.phase != "verify" or self.owner is not None:
            raise ValueError("Visual completion is only valid after serialized assembly")
        if not all(self.inserted.values()) or not all(self.clear.values()) or not all(self.done.values()):
            raise ValueError("Completion requires all physical insertions and clear robots")
        if type(task_complete) is not bool:
            raise ValueError("task_complete must be a JSON boolean")
        if image_frame <= max(self.last_visual_frame, self.last_manipulation_frame):
            raise ValueError("Completion approval requires a fresh post-manipulation image")
        self.last_visual_frame = image_frame
        if not task_complete:
            return
        if button_agent != BUTTON_AGENT:
            raise ValueError(f"Only {BUTTON_AGENT} may receive the button instruction")
        self.completion_approved = True
        self.button_agent = button_agent
        self._transition("button")

    def mark_button_pressed(self, *, agent: str, depth_m: float) -> None:
        if (
            self.phase != "button"
            or not self.completion_approved
            or agent != self.button_agent
            or agent != BUTTON_AGENT
        ):
            raise ValueError("Chair button press is not authorized")
        if not math.isfinite(float(depth_m)) or depth_m < 0.010:
            raise ValueError("Chair button must physically travel at least 10 mm")
        self._transition("done")

    def observation(self, *, masked: bool = False) -> list[float]:
        if type(masked) is not bool:
            raise ValueError("Memory visibility mask must be boolean")
        values = (
            [float(self.phase == phase) for phase in PHASES]
            + [float(self.owner == agent) for agent in AGENTS]
            + [float(self.requested[agent]) for agent in AGENTS]
            + [float(self.ready[agent]) for agent in AGENTS]
            + [float(self.inserted[SOCKET_FOR_AGENT[agent]]) for agent in AGENTS]
            + [float(self.clear[agent]) for agent in AGENTS]
            + [float(self.done[agent]) for agent in AGENTS]
            + [float(self.completion_approved)]
            + [float(self.button_agent == agent) for agent in AGENTS]
        )
        if len(values) != MEMORY_DIM:
            raise AssertionError("Chair memory dimension changed without updating the contract")
        return [0.0] * MEMORY_DIM if masked else values

    def ready_done_observation(self, *, masked: bool = False) -> list[float]:
        """Expose only READY[3] and DONE[3] to the compact VLA contract."""

        if type(masked) is not bool:
            raise ValueError("Memory visibility mask must be boolean")
        values = [float(self.ready[agent]) for agent in AGENTS] + [
            float(self.done[agent]) for agent in AGENTS
        ]
        if len(values) != READY_DONE_MEMORY_DIM:
            raise AssertionError("Chair READY/DONE memory dimension changed")
        return [0.0] * READY_DONE_MEMORY_DIM if masked else values

    def static_dependency_instructions(self) -> dict[str, str]:
        return _static_dependency_instructions(self.plan, self.spatial_to_internal)

    def instructions(self) -> dict[str, str]:
        result = {}
        for agent in AGENTS:
            prefix = f"You are robot {agent}. "
            if self.plan is None:
                text = "Hold your safe home pose while the unmarked loose legs are inspected."
            elif self.phase == "button":
                text = (
                    "The completed chair is visually approved. Press the red completion button downward once."
                    if agent == BUTTON_AGENT
                    else f"Hold your clear pose while {BUTTON_AGENT} presses the completion button."
                )
            elif self.phase == "done" and agent == self.button_agent:
                text = (
                    "Return from the completion button to your episode-start home pose, "
                    "then hold there."
                )
            elif self.phase in {"verify", "done"}:
                text = "Hold your current clear pose outside the shared workspace."
            else:
                assignment = self.plan.assignment_for(agent)
                if self.spatial_to_internal is None:
                    raise ValueError("Chair instruction requested before spatial grounding")
                spatial_leg = next(
                    label
                    for label, internal in self.spatial_to_internal.items()
                    if internal == assignment.source_leg
                )
                task = f"{spatial_leg} into {assignment.target_socket}"
                if self.done[agent]:
                    text = f"Your assignment {task} is complete. Remain clear and hold."
                elif self.owner is None:
                    text = (
                        f"Your assignment is {task}. Request shared-workspace access and hold until granted."
                    )
                elif self.owner != agent:
                    text = (
                        f"Your assignment is {task}. {self.owner} owns the shared workspace; remain clear and hold."
                    )
                elif self.phase == "pick":
                    text = f"Access is granted. Locate and physically grasp {spatial_leg} by its shaft."
                elif self.phase == "carry":
                    text = (
                        f"Carry {spatial_leg} toward the no-contact pre-insertion pose for "
                        f"{assignment.target_socket}."
                    )
                elif self.phase == "stage":
                    text = (
                        f"Hold {spatial_leg} at the no-contact pre-insertion pose for "
                        f"{assignment.target_socket}; publish READY_INSERT and wait for the grant."
                    )
                elif self.phase == "insert":
                    text = (
                        f"Insertion is granted. Insert {spatial_leg} straight into "
                        f"{assignment.target_socket} along the socket axis."
                    )
                else:
                    text = (
                        f"Release the inserted {spatial_leg}, retreat completely, and publish DONE."
                    )
            result[agent] = prefix + text
        return result

    def snapshot(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "phase": self.phase,
            "stage_id": self.stage_id,
            "owner": self.owner,
            "requested": dict(self.requested),
            "ready": dict(self.ready),
            "grasped": dict(self.grasped),
            "inserted": dict(self.inserted),
            "clear": dict(self.clear),
            "done": dict(self.done),
            "completion_approved": self.completion_approved,
            "button_agent": self.button_agent,
        }


INDEPENDENT_PHASES = (
    "await_access",
    "pick",
    "carry",
    "stage",
    "insert",
    "clear",
    "done",
)


@dataclass
class IndependentAgentRuntime:
    """Memory-OFF ablation with no shared owner or sequential grant.

    Each policy advances only from its own communication output and measured
    physical evidence.  There is deliberately no owner, request arbitration,
    peer-clear insertion grant, or shared memory observation.  The final visual
    completion event remains part of the orthogonal VLM ON/OFF factor.
    """

    episode_id: int = 0
    global_phase: str = "inspect"
    local_phase: dict[str, str] = field(
        default_factory=lambda: dict.fromkeys(AGENTS, "await_access")
    )
    stage_id: dict[str, int] = field(default_factory=lambda: dict.fromkeys(AGENTS, 0))
    requested: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    ready: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    grasped: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    inserted: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(SOCKETS, False))
    clear: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, True))
    done: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    completion_approved: bool = False
    button_agent: str | None = None
    plan: TaskPlan | None = None
    spatial_to_internal: dict[str, str] | None = None
    last_visual_frame: int = -1
    last_manipulation_frame: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(AGENTS, -1)
    )

    @property
    def phase(self) -> str:
        return self.global_phase

    @property
    def owner(self) -> None:
        return None

    def _transition(self, agent: str, phase: str) -> None:
        if agent not in AGENTS or phase not in INDEPENDENT_PHASES:
            raise ValueError("Unknown independent Chair phase transition")
        self.local_phase[agent] = phase
        self.stage_id[agent] += 1

    def start(
        self,
        plan: TaskPlan,
        *,
        image_frame: int,
        spatial_to_internal: dict[str, str],
    ) -> None:
        if self.global_phase != "inspect" or self.plan is not None:
            raise ValueError("An independent Chair plan requires a fresh runtime")
        if type(image_frame) is not int or image_frame <= self.last_visual_frame:
            raise ValueError("Chair assignment requires a fresh visual frame")
        if (
            set(spatial_to_internal) != set(SPATIAL_LEGS)
            or set(spatial_to_internal.values()) != set(LEGS)
        ):
            raise ValueError("Chair public spatial grounding must be a bijection")
        self.plan = plan
        self.spatial_to_internal = dict(spatial_to_internal)
        self.last_visual_frame = image_frame
        self.global_phase = "parallel"
        for agent in AGENTS:
            self.stage_id[agent] += 1

    def request_access(self, agent: str, *, stage_id: int, value: bool) -> bool:
        if agent not in AGENTS or stage_id != self.stage_id[agent]:
            raise ValueError("Unknown agent or stale independent REQUEST_ACCESS message")
        if type(value) is not bool:
            raise ValueError("REQUEST_ACCESS must be decoded to a boolean")
        if self.global_phase != "parallel" or self.local_phase[agent] != "await_access":
            return False
        self.requested[agent] |= value
        if self.requested[agent]:
            self.clear[agent] = False
            self._transition(agent, "pick")
        return self.requested[agent]

    def mark_grasped(self, agent: str, *, bilateral_finger_contact: bool, lifted: bool) -> None:
        if self.global_phase != "parallel" or self.local_phase.get(agent) != "pick":
            raise ValueError("Only an independently picking agent may complete a pick")
        if type(bilateral_finger_contact) is not bool or type(lifted) is not bool:
            raise ValueError("Grasp evidence must be decoded to booleans")
        if not bilateral_finger_contact or not lifted:
            raise ValueError("Pick requires bilateral contact and measured lift")
        self.grasped[agent] = True
        self._transition(agent, "carry")

    def begin_stage(self, agent: str, *, at_preinsert: bool) -> None:
        if (
            self.global_phase != "parallel"
            or self.local_phase.get(agent) != "carry"
            or not self.grasped.get(agent, False)
        ):
            raise ValueError("Only an independently carrying agent may enter staging")
        if type(at_preinsert) is not bool or not at_preinsert:
            raise ValueError("Staging requires the measured no-contact pre-insertion pose")
        self._transition(agent, "stage")

    def publish_ready(
        self,
        agent: str,
        *,
        stage_id: int,
        value: bool,
        physically_ready: bool,
    ) -> bool:
        if agent not in AGENTS or stage_id != self.stage_id[agent]:
            raise ValueError("Unknown agent or stale independent READY_INSERT message")
        if type(value) is not bool or type(physically_ready) is not bool:
            raise ValueError("READY values must be decoded to booleans")
        if self.global_phase != "parallel" or self.local_phase[agent] != "stage":
            return False
        if value and not physically_ready:
            raise ValueError("READY_INSERT cannot be accepted without physical staging evidence")
        self.ready[agent] |= value and physically_ready
        if self.ready[agent]:
            # No peer-clear check and no central insertion grant in Memory OFF.
            self._transition(agent, "insert")
        return self.ready[agent]

    def mark_inserted(
        self,
        agent: str,
        *,
        position_error_m: float,
        socket_axis_alignment: float,
        insertion_travel_m: float,
        frame: int,
    ) -> None:
        if (
            self.global_phase != "parallel"
            or self.local_phase.get(agent) != "insert"
            or self.plan is None
        ):
            raise ValueError("Independent insertion result has no matching local agent")
        values = (position_error_m, socket_axis_alignment, insertion_travel_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Insertion metrics must be finite")
        if (
            position_error_m >= MAX_INSERTION_POSITION_ERROR_M
            or socket_axis_alignment < MIN_SOCKET_AXIS_ALIGNMENT
            or insertion_travel_m <= MIN_INSERTION_TRAVEL_M
        ):
            raise ValueError(f"Chair insertion failed physical tolerances: {values}")
        if type(frame) is not int or frame <= self.last_manipulation_frame[agent]:
            raise ValueError("Insertion needs a fresh per-agent manipulation frame")
        socket = self.plan.assignment_for(agent).target_socket
        self.inserted[socket] = True
        self.last_manipulation_frame[agent] = frame
        self._transition(agent, "clear")

    def finish_clear(
        self,
        agent: str,
        *,
        stage_id: int,
        done_signal: bool,
        physically_clear: bool,
    ) -> None:
        if agent not in AGENTS or stage_id != self.stage_id[agent]:
            raise ValueError("Unknown agent or stale independent DONE message")
        if self.global_phase != "parallel" or self.local_phase[agent] != "clear":
            raise ValueError("Only an independently clearing agent may finish its job")
        if type(done_signal) is not bool or type(physically_clear) is not bool:
            raise ValueError("DONE evidence must be decoded to booleans")
        socket = self.plan.assignment_for(agent).target_socket
        if not done_signal or not physically_clear or not self.inserted[socket]:
            raise ValueError("DONE requires inserted geometry and a physically clear robot")
        self.clear[agent] = True
        self.done[agent] = True
        self._transition(agent, "done")
        if all(self.done.values()):
            self.global_phase = "verify"

    def approve_completion(
        self,
        *,
        task_complete: bool,
        button_agent: str | None,
        image_frame: int,
    ) -> None:
        if self.global_phase != "verify":
            raise ValueError("Independent visual completion requires all three local jobs")
        if not all(self.inserted.values()) or not all(self.clear.values()) or not all(self.done.values()):
            raise ValueError("Completion requires all physical insertions and clear robots")
        if type(task_complete) is not bool:
            raise ValueError("task_complete must be a JSON boolean")
        if image_frame <= max(self.last_visual_frame, *self.last_manipulation_frame.values()):
            raise ValueError("Completion approval requires a fresh post-manipulation image")
        self.last_visual_frame = image_frame
        if not task_complete:
            return
        if button_agent != BUTTON_AGENT:
            raise ValueError(f"Only {BUTTON_AGENT} may receive the button instruction")
        self.completion_approved = True
        self.button_agent = button_agent
        self.global_phase = "button"

    def mark_button_pressed(self, *, agent: str, depth_m: float) -> None:
        if (
            self.global_phase != "button"
            or not self.completion_approved
            or agent != self.button_agent
            or agent != BUTTON_AGENT
        ):
            raise ValueError("Chair button press is not authorized")
        if not math.isfinite(float(depth_m)) or depth_m < 0.010:
            raise ValueError("Chair button must physically travel at least 10 mm")
        self.global_phase = "done"

    def observation(self, *, masked: bool = True) -> list[float]:
        if masked is not True:
            raise ValueError("Independent Memory-OFF runtime cannot expose shared state")
        return [0.0] * MEMORY_DIM

    def ready_done_observation(self, *, masked: bool = True) -> list[float]:
        if masked is not True:
            raise ValueError("Independent Memory-OFF runtime cannot expose shared state")
        return [0.0] * READY_DONE_MEMORY_DIM

    def static_dependency_instructions(self) -> dict[str, str]:
        return _static_dependency_instructions(self.plan, self.spatial_to_internal)

    def instructions(self) -> dict[str, str]:
        result = {}
        for agent in AGENTS:
            prefix = f"You are robot {agent}. "
            if self.plan is None:
                text = "Hold your safe home pose while the unmarked loose legs are inspected."
            elif self.global_phase == "button":
                text = (
                    "The completed chair is visually approved. Press the red completion button downward once."
                    if agent == BUTTON_AGENT
                    else f"Hold your clear pose while {BUTTON_AGENT} presses the completion button."
                )
            elif self.global_phase == "done" and agent == self.button_agent:
                text = (
                    "Return from the completion button to your episode-start home pose, "
                    "then hold there."
                )
            elif self.global_phase in {"verify", "done"} or self.done[agent]:
                text = "Hold your current clear pose outside the shared workspace."
            else:
                assignment = self.plan.assignment_for(agent)
                if self.spatial_to_internal is None:
                    raise ValueError("Chair instruction requested before spatial grounding")
                spatial_leg = next(
                    label
                    for label, internal in self.spatial_to_internal.items()
                    if internal == assignment.source_leg
                )
                task = f"{spatial_leg} into {assignment.target_socket}"
                phase = self.local_phase[agent]
                if phase == "await_access":
                    text = f"Your assignment is {task}. Request shared-workspace access and hold until granted."
                elif phase == "pick":
                    text = f"Access is granted. Locate and physically grasp {spatial_leg} by its shaft."
                elif phase == "carry":
                    text = (
                        f"Carry {spatial_leg} toward the no-contact pre-insertion pose for "
                        f"{assignment.target_socket}."
                    )
                elif phase == "stage":
                    text = (
                        f"Hold {spatial_leg} at the no-contact pre-insertion pose for "
                        f"{assignment.target_socket}; publish READY_INSERT and wait for the grant."
                    )
                elif phase == "insert":
                    text = (
                        f"Insertion is granted. Insert {spatial_leg} straight into "
                        f"{assignment.target_socket} along the socket axis."
                    )
                else:
                    text = f"Release the inserted {spatial_leg}, retreat completely, and publish DONE."
            result[agent] = prefix + text
        return result

    def snapshot(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "mode": "memory_off_independent_agents",
            "phase": self.global_phase,
            "local_phase": dict(self.local_phase),
            "stage_id": dict(self.stage_id),
            "owner": None,
            "requested": dict(self.requested),
            "ready": dict(self.ready),
            "grasped": dict(self.grasped),
            "inserted": dict(self.inserted),
            "clear": dict(self.clear),
            "done": dict(self.done),
            "completion_approved": self.completion_approved,
            "button_agent": self.button_agent,
        }
