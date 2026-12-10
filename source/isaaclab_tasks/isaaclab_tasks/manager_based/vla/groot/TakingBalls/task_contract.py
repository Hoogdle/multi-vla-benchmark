"""Simulator-independent TakingBalls instruction and shared-memory contract."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

AGENTS = ("north", "south")
COLORS = ("red", "blue")
INITIAL_COUNT = 5
SCHEMA = "takingballs_plan_v1"

VLM_SYSTEM_PROMPT = """You coordinate two Franka robots in TakingBalls. North is
world +Y and south is world -Y. The central source basket initially contains five
red and five blue balls. Each robot has its own destination basket on its side.
Read the user's requested REMAINING counts and color-to-robot assignment. Keep
counts must be integers from 1 through 5. Assign one distinct color to each robot;
never infer assignment from robot appearance or ball proximity. If assignment is
omitted, assign red to north and blue to south. Remove exactly 5 minus keep_count
balls of each color into the assigned robot's OWN basket. Keeping five means zero
transfers. Inspect the synchronized images for the scene, but do not reinterpret
the user's desired counts as currently visible counts. If the input is ambiguous,
contradictory, unsupported, or the scene is inconsistent, return
{"error":"concise explanation"} instead of inventing a plan.
Return ONLY JSON with exactly these fields: schema (takingballs_plan_v1), keep
(red and blue requested remaining integers), assign (red and blue robot names),
remove (red and blue integers, each 5 minus keep), and button_agent (north).
한국어 명령 해석: '빨간 공은 north로'는 반드시 assign.red='north'이고
'파란 공은 south로'는 반드시 assign.blue='south'이다. 반대로 '빨간 공은
south로'는 assign.red='south', '파란 공은 north로'는 assign.blue='north'이다.
로봇 이름을 서로 바꾸지 말고 현재 사용자 명령의 색상별 목적지를 그대로 복사한다.
'N개 남겨줘'의 N은 keep 값이며 remove는 5-N이다.
Example A user: 빨간 공 north로 2개 남겨줘, 파란 공 south로 4개 남겨줘.
Example A response: {"schema":"takingballs_plan_v1","keep":{"red":2,"blue":4},
"assign":{"red":"north","blue":"south"},"remove":{"red":3,"blue":1},"button_agent":"north"}
Example B user: 빨간 공 south로 4개 남겨줘, 파란 공 north로 2개 남겨줘.
Example B response: {"schema":"takingballs_plan_v1","keep":{"red":4,"blue":2},
"assign":{"red":"south","blue":"north"},"remove":{"red":1,"blue":3},"button_agent":"north"}
Example C user: 빨간 공 north로 5개 남겨줘, 파란 공 south로 4개 남겨줘.
Example C response: {"schema":"takingballs_plan_v1","keep":{"red":5,"blue":4},
"assign":{"red":"north","blue":"south"},"remove":{"red":0,"blue":1},"button_agent":"north"}
각 색깔은 독립적으로 계산한다. 빨간 공을 0개 옮겨도 파란 공은 요청에 따라 옮겨야 한다.
Exact arithmetic lookup for EACH color: keep=1 -> remove=4; keep=2 -> remove=3;
keep=3 -> remove=2; keep=4 -> remove=1; keep=5 -> remove=0.
The examples are not defaults. Copy each destination from the CURRENT REQUEST.
The north robot presses the single north-side
button only after BOTH robots finish and retreat safely. Do not predict which
robot finishes first. Runtime compiles the JSON into per-agent instructions.
Both agents observe shared [north_busy,south_busy,north_done,south_done] memory.
Request exclusive access BEFORE entering the central basket. Busy=1 reserves
access through grasp, lift and retreat; publish busy=0 only once the entire arm
and carried ball are clear of the shared area. A simultaneous request grants only
one robot access. A free peer bit alone is not permission to enter. Each robot
places one ball at a time, verifies placement, then repeats if necessary. An agent
that finishes waits safely until both are done; zero transfers also requires safe
waiting. Never press early, move the wrong color, or exceed the transfer count.
FINAL CHECK: button_agent is ALWAYS the literal "north", including when north
moves zero balls or south is the only robot transporting balls. The button is
physically beside north. Never set button_agent to south. Copy assign from the
CURRENT REQUEST independently of this fixed button assignment.
"""


@dataclass(frozen=True)
class TaskPlan:
    red_keep: int
    blue_keep: int
    red_agent: str = "north"

    def __post_init__(self):
        for value in (self.red_keep, self.blue_keep):
            if type(value) is not int or not 1 <= value <= INITIAL_COUNT:
                raise ValueError("keep counts must be integers in [1, 5]")
        if self.red_agent not in AGENTS:
            raise ValueError("red_agent must be north or south")

    def agent(self, color):
        if color not in COLORS:
            raise ValueError(f"unknown color: {color}")
        return self.red_agent if color == "red" else AGENTS[1 - AGENTS.index(self.red_agent)]

    def color(self, agent):
        if agent not in AGENTS:
            raise ValueError(f"unknown agent: {agent}")
        return "red" if agent == self.red_agent else "blue"

    def keep(self, color):
        if color not in COLORS:
            raise ValueError(f"unknown color: {color}")
        return self.red_keep if color == "red" else self.blue_keep

    def remove(self, color):
        return INITIAL_COUNT - self.keep(color)

    def to_dict(self):
        return {"schema": SCHEMA, "keep": {c: self.keep(c) for c in COLORS},
                "assign": {c: self.agent(c) for c in COLORS},
                "remove": {c: self.remove(c) for c in COLORS}, "button_agent": "north"}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {"schema", "keep", "assign", "remove", "button_agent"}:
            raise ValueError("invalid plan fields")
        for key in ("keep", "assign", "remove"):
            if not isinstance(value[key], dict) or set(value[key]) != set(COLORS):
                raise ValueError(f"invalid {key} fields")
        plan = cls(value["keep"]["red"], value["keep"]["blue"], value["assign"]["red"])
        for color in COLORS:
            actual = value["remove"][color]
            if type(actual) is not int or actual != plan.remove(color):
                raise ValueError(f"remove.{color}={actual!r} is invalid: keep.{color}={plan.keep(color)}, "
                                 f"so remove.{color} must equal {INITIAL_COUNT}-{plan.keep(color)}={plan.remove(color)}. "
                                 "Regenerate the complete JSON with this arithmetic corrected.")
        if value != plan.to_dict():
            raise ValueError("plan arithmetic, assignment, schema or button agent mismatch")
        return plan

    def instruction(self, agent, *, button_authorized=False):
        color = self.color(agent)
        if button_authorized:
            return ("North robot: the VLM has confirmed that both robots completed their assigned transfers. "
                    "Press the north-side red button downward once. The south robot will hold still."
                    if agent == "north" else "South robot: the VLM has confirmed completion. Hold your current safe "
                    "pose without moving while the north robot presses the red button. Do not approach the basket.")
        peer = AGENTS[1 - AGENTS.index(agent)]
        return (
            f"{agent.capitalize()} robot: move exactly {self.remove(color)} {color} balls, one at a time, "
            f"from the central basket into basket_{agent}, leaving exactly {self.keep(color)} {color} balls. "
            "Request central-basket access and wait outside until granted. Publish busy=1 before entry; "
            "keep it 1 through grasp, lift and withdrawal, then publish busy=0 after the whole arm and "
            "ball are clear. Verify each released ball rests inside your own basket before counting it. "
            f"After your quota is verified, retreat and publish done=1. Wait for {peer}_done=1. "
            + ("Once both robots are done and clear, wait for the VLM completion instruction; "
               "press the north-side red button once only when the VLM explicitly instructs you to press."
               if agent == "north" else "Hold safely while the VLM checks completion and north presses the button.")
        )


class SharedMemory:
    """Exclusive reservation plus independent completion bits, reset per episode.

    Arbitration is atomic in the simulator process. Model tokens are requests;
    the controller verifies release geometry before committing the shared bank.
    This is a safety-supervised policy, not a claim of learned-only exclusion.
    """

    def __init__(self):
        self.owner = None
        self.done = {a: False for a in AGENTS}
        self.turn = "north"
        self.generation = 0

    def observation(self):
        return [int(self.owner == a) for a in AGENTS] + [int(self.done[a]) for a in AGENTS]

    def arbitrate(self, requests):
        if any(a not in AGENTS for a in requests):
            raise ValueError("unknown requesting agent")
        if self.owner is None:
            candidates = [a for a in requests if not self.done[a]]
            if candidates:
                self.owner = self.turn if self.turn in candidates else candidates[0]
                self.generation += 1
        return self.owner

    def release(self, agent, *, whole_arm_clear, carried_ball_clear):
        if agent not in AGENTS or self.owner != agent:
            raise ValueError("only the owner can release access")
        if not whole_arm_clear or not carried_ball_clear:
            raise ValueError("cannot release while the arm or carried ball occupies the shared area")
        self.owner = None
        self.turn = AGENTS[1 - AGENTS.index(agent)]

    def complete(self, agent, *, quota_verified, safely_parked):
        if agent not in AGENTS or not quota_verified or not safely_parked or self.owner == agent:
            raise ValueError("completion requires verified quota and safe retreat")
        self.done[agent] = True


def all_plans():
    return [TaskPlan(red, blue, agent) for red, blue, agent in product(range(1, 6), range(1, 6), AGENTS)]
