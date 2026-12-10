"""Simulator-independent desk assignment, instruction, and memory contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
import math


SCHEMA = "desk_assembly_plan_v1"
TASK_ID = "PegInHole-Easy-Desk-Hybrid-Factory-v0"
AGENTS = ("north_left", "south_left", "south_right")
BUTTON_AGENT = "north_left"
LEGS = tuple(f"leg_{index:02d}" for index in range(4))
HOLES = ("hole_north_west", "hole_north_east", "hole_south_west", "hole_south_east")
PHASES = ("inspect", "pick", "stage", "insert", "clear", "verify", "button", "done")
FPS = 10
CONTROL_FPS = 10
ACTION_DIM_PER_AGENT = 8  # relative EE pose6, gripper1, READY1
ACTION_DIM = ACTION_DIM_PER_AGENT
TRAINING_ACTION_DIM = ACTION_DIM + 1  # runtime action plus training-only phase guard
CAMERAS = ("own_wrist", "external_north", "external_south")

# Policy-visible coordination is deliberately minimal: per-agent READY and DONE.
# Plan progress, phase, active object, insertion verification, and button approval
# remain private supervisor state rather than oracle features exposed to the VLA.
MEMORY_DIM = 2 * len(AGENTS)
STATE_DIM = 9 + MEMORY_DIM  # own arm/finger joints plus causal shared memory


@dataclass(frozen=True)
class AssemblyJob:
    agent: str
    source_leg: str
    target_hole: str

    def __post_init__(self):
        if self.agent not in AGENTS:
            raise ValueError(f"Unknown desk agent: {self.agent}")
        if self.source_leg not in LEGS:
            raise ValueError(f"Unknown source leg: {self.source_leg}")
        if self.target_hole not in HOLES:
            raise ValueError(f"Unknown target hole: {self.target_hole}")

    def to_dict(self) -> dict[str, str]:
        return {"agent": self.agent, "source_leg": self.source_leg, "target_hole": self.target_hole}


@dataclass(frozen=True)
class TaskPlan:
    jobs: tuple[AssemblyJob, ...]
    button_agent: str = BUTTON_AGENT

    def __post_init__(self):
        if len(self.jobs) != 4:
            raise ValueError("A desk plan must contain exactly four insertion jobs")
        if self.button_agent != BUTTON_AGENT:
            raise ValueError(f"Only {BUTTON_AGENT} may press the desk completion button")
        if {job.source_leg for job in self.jobs} != set(LEGS):
            raise ValueError("Each of the four source legs must be assigned exactly once")
        if {job.target_hole for job in self.jobs} != set(HOLES):
            raise ValueError("Each of the four holes must be assigned exactly once")
        counts = tuple(sum(job.agent == agent for job in self.jobs) for agent in AGENTS)
        if sorted(counts) != [1, 1, 2]:
            raise ValueError(f"Desk workload must be a permutation of (1,1,2), got {counts}")

    @property
    def workload(self) -> tuple[int, int, int]:
        return tuple(sum(job.agent == agent for job in self.jobs) for agent in AGENTS)

    def jobs_for(self, agent: str) -> tuple[AssemblyJob, ...]:
        if agent not in AGENTS:
            raise ValueError(f"Unknown desk agent: {agent}")
        return tuple(job for job in self.jobs if job.agent == agent)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "assignments": {
                agent: [
                    {"source_leg": job.source_leg, "target_hole": job.target_hole}
                    for job in self.jobs_for(agent)
                ]
                for agent in AGENTS
            },
            "insertion_order": [job.to_dict() for job in self.jobs],
            "workload": list(self.workload),
            "button_agent": self.button_agent,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "TaskPlan":
        required = {"schema", "assignments", "insertion_order", "workload", "button_agent"}
        if not isinstance(value, dict) or set(value) != required or value["schema"] != SCHEMA:
            raise ValueError("Malformed desk assembly plan")
        if not isinstance(value["assignments"], dict) or set(value["assignments"]) != set(AGENTS):
            raise ValueError("Desk assignments must contain exactly the three agents")
        jobs = tuple(AssemblyJob(**row) for row in value["insertion_order"])
        plan = cls(jobs=jobs, button_agent=value["button_agent"])
        if value != plan.to_dict():
            raise ValueError("Desk assignment lists, order, workload, or button agent disagree")
        return plan


def minimum_cost_plan(costs: dict[str, dict[str, dict[str, float]]]) -> TaskPlan:
    """Return the minimum-cost one-to-one leg/hole assignment with workload (1,1,2).

    ``costs[agent][leg][hole]`` must already include reachability and collision
    planning. An infeasible triplet is represented by positive infinity.
    """

    if set(costs) != set(AGENTS):
        raise ValueError("Motion costs must contain exactly the three desk agents")
    for agent in AGENTS:
        if set(costs[agent]) != set(LEGS):
            raise ValueError(f"Missing leg costs for {agent}")
        for leg in LEGS:
            if set(costs[agent][leg]) != set(HOLES):
                raise ValueError(f"Missing hole costs for {agent}/{leg}")
            for value in costs[agent][leg].values():
                if math.isnan(float(value)) or float(value) < 0:
                    raise ValueError("Motion costs must be nonnegative or +inf")

    best: tuple[float, tuple, TaskPlan] | None = None
    # Agent strings are assigned in hole order; exactly one receives two jobs.
    agent_sequences = {
        sequence
        for sequence in product(AGENTS, repeat=4)
        if sorted(sequence.count(agent) for agent in AGENTS) == [1, 1, 2]
    }
    for source_order in permutations(LEGS):
        for agent_order in agent_sequences:
            jobs = tuple(
                AssemblyJob(agent, leg, hole)
                for agent, leg, hole in zip(agent_order, source_order, HOLES)
            )
            total = sum(float(costs[job.agent][job.source_leg][job.target_hole]) for job in jobs)
            if not math.isfinite(total):
                continue
            # Execute farther targets first within otherwise equal plans.
            ordered = tuple(sorted(jobs, key=lambda job: (-costs[job.agent][job.source_leg][job.target_hole], job.to_dict()["target_hole"])))
            plan = TaskPlan(ordered)
            tie = tuple((job.agent, job.source_leg, job.target_hole) for job in ordered)
            candidate = (total, tie, plan)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
    if best is None:
        raise ValueError("No finite desk assignment satisfies the (1,1,2) workload contract")
    return best[2]


def compile_instructions(
    plan: TaskPlan | None, *, phase: str, active_job: int
) -> dict[str, str]:
    """Compile language without exposing the supervisor's full state vector.

    Pick/stage/insert/clear share one local-job instruction. The policy must use
    vision, proprioception, and READY/DONE memory to track execution instead of
    receiving a separate oracle phase sentence on every transition.
    """

    job = None if plan is None or not 0 <= active_job < len(plan.jobs) else plan.jobs[active_job]
    result: dict[str, str] = {}
    for agent in AGENTS:
        assigned = () if plan is None else plan.jobs_for(agent)
        assignment_text = ", ".join(
            f"{item.source_leg} to {item.target_hole}" for item in assigned
        ) or "no insertion jobs"
        prefix = (
            f"You are robot {agent}. Your ordered episode assignment has "
            f"{len(assigned)} job(s): {assignment_text}. "
        )
        if phase == "button":
            text = (
                "All four jobs are verified complete. Press the red completion button downward once; "
                "the three DONE bits provide the coordination-state confirmation."
                if agent == BUTTON_AGENT
                else "Hold your clear pose while north_left presses the button."
            )
        elif phase in {"verify", "done"} or job is None:
            text = "Hold your clear pose and use the shared READY/DONE bits to monitor the team."
        elif agent != job.agent:
            text = (
                f"The current ordered job belongs to {job.agent}. Remain clear, keep your "
                "READY bit low, and wait for its DONE event."
            )
        else:
            text = (
                f"Execute the current job: pick {job.source_leg}, carry it to the no-contact "
                f"pre-insertion pose for {job.target_hole}, publish READY only when stable, "
                "insert after the READY grant, release, and retreat fully clear; the supervisor "
                "will then set your DONE bit."
            )
        result[agent] = prefix + text
    return result


@dataclass
class MemoryBank:
    """Stage-scoped safety state with independently maskable policy visibility.

    ``enabled=False`` is the Memory-Bank ablation: learned policies observe
    zeros, while the real READY/CLEAR arbiter remains active.  This keeps the
    2x2 ablation from silently removing the physical collision-safety gate.
    """

    enabled: bool = True
    phase: str = "inspect"
    stage_id: int = 0
    active_job: int = -1
    ready: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    done: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, False))
    clear: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(AGENTS, True))
    inserted: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(HOLES, False))
    completion_approved: bool = False
    plan: TaskPlan | None = None

    def _transition(self, phase: str, *, reset_ready: bool = False) -> None:
        if phase not in PHASES:
            raise ValueError(f"Unknown desk phase: {phase}")
        self.phase = phase
        self.stage_id += 1
        if reset_ready:
            self.ready = dict.fromkeys(AGENTS, False)

    @property
    def job(self) -> AssemblyJob | None:
        if self.plan is None or not 0 <= self.active_job < len(self.plan.jobs):
            return None
        return self.plan.jobs[self.active_job]

    @property
    def active_agent(self) -> str | None:
        return None if self.job is None else self.job.agent

    def prime(self, plan: TaskPlan) -> None:
        """Expose the oracle assignment while remaining in the inspect phase."""
        if self.phase != "inspect" or self.plan is not None or self.active_job != -1:
            raise ValueError("A desk plan can only be primed into a fresh memory bank")
        self.plan = plan

    def start(self, plan: TaskPlan) -> None:
        if self.phase != "inspect" or (self.plan is not None and self.plan != plan):
            raise ValueError("A desk plan can only start from a fresh inspect phase")
        self.plan = plan
        self.active_job = 0
        self.done[self.active_agent] = False
        self._transition("pick", reset_ready=True)

    def begin_stage(self) -> None:
        if self.phase != "pick" or self.job is None:
            raise ValueError("Staging must follow the active pick")
        self.clear[self.job.agent] = False
        self._transition("stage", reset_ready=True)

    def publish_ready(self, agent: str, *, stage_id: int, value: bool) -> None:
        if agent not in AGENTS or stage_id != self.stage_id:
            raise ValueError("Unknown agent or stale READY message")
        if type(value) is not bool:
            raise ValueError("READY must be decoded to a boolean")
        if self.phase != "stage" or agent != self.active_agent:
            raise ValueError("Only the active staged agent may publish READY")
        self.ready[agent] |= value

    def set_clear(self, agent: str, value: bool) -> None:
        if agent not in AGENTS or type(value) is not bool:
            raise ValueError("Invalid CLEAR state")
        self.clear[agent] = value

    def grant_insert(self) -> None:
        if self.phase != "stage" or self.job is None:
            raise ValueError("Insertion grant requires an active staged job")
        peers = [agent for agent in AGENTS if agent != self.active_agent]
        if not self.ready[self.active_agent] or not all(self.clear[agent] for agent in peers):
            raise ValueError("Insertion requires active READY and peer CLEAR")
        self._transition("insert")

    def mark_inserted(self, hole: str, *, position_error_m: float, rotation_error_rad: float, depth_m: float) -> None:
        if self.phase != "insert" or self.job is None or hole != self.job.target_hole:
            raise ValueError("Insertion result does not match the active job")
        values = (position_error_m, rotation_error_rad, depth_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Insertion metrics must be finite")
        if position_error_m > 0.006 or rotation_error_rad > math.radians(8.0) or depth_m < 0.080:
            raise ValueError(f"Desk insertion failed physical tolerances: {values}")
        self.inserted[hole] = True
        self._transition("clear")

    def finish_clear(self, agent: str) -> None:
        if self.phase != "clear" or self.job is None or agent != self.active_agent or not self.clear[agent]:
            raise ValueError("Active agent must physically clear before advancing")
        self.done[agent] = True
        if self.active_job + 1 < len(self.plan.jobs):
            self.active_job += 1
            # An agent with two jobs gets a fresh DONE latch when its next job
            # becomes active. Other agents' completed latches remain visible.
            self.done[self.active_agent] = False
            self._transition("pick", reset_ready=True)
        else:
            if not all(self.inserted.values()):
                raise ValueError("All four holes must be inserted before verification")
            self.active_job = -1
            self._transition("verify", reset_ready=True)

    def approve_completion(self, *, all_inserted: bool, all_clear: bool) -> None:
        if self.phase != "verify" or not all_inserted or not all_clear:
            raise ValueError("Completion approval requires four insertions and all robots clear")
        self.completion_approved = True
        self._transition("button")

    def mark_button_pressed(self, *, agent: str, depth_m: float) -> None:
        if self.phase != "button" or not self.completion_approved or agent != BUTTON_AGENT:
            raise ValueError("Desk button press is not authorized")
        if not math.isfinite(float(depth_m)) or depth_m < 0.010:
            raise ValueError("Desk button must physically travel at least 10 mm")
        self._transition("done")

    def observation(self) -> list[float]:
        if not self.enabled:
            return [0.0] * MEMORY_DIM
        return (
            [float(self.ready[agent]) for agent in AGENTS]
            + [float(self.done[agent]) for agent in AGENTS]
        )

    def instructions(self) -> dict[str, str]:
        return compile_instructions(
            self.plan, phase=self.phase, active_job=self.active_job
        )

    def snapshot(self) -> dict:
        return {
            "phase": self.phase,
            "stage_id": self.stage_id,
            "active_job": self.active_job,
            "active_agent": self.active_agent,
            "ready": dict(self.ready),
            "done": dict(self.done),
            "clear": dict(self.clear),
            "inserted": dict(self.inserted),
            "completion_approved": self.completion_approved,
        }
