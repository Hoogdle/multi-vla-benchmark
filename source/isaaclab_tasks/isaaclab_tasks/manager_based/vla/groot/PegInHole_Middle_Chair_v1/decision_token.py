"""Single-token VLM targets expanded to the existing public Chair schemas."""

from __future__ import annotations

from .assignment_code import (
    assignment_code_candidates,
    expand_assignment_code,
    validate_assignment_code,
)
from .task_contract import AGENTS, BUTTON_AGENT, SOCKETS
from .vlm_contract import COMPLETION_SCHEMA, validate_completion


ASSIGNMENT_TOKEN_CONTRACT = "chair_assignment_token_v1"
COMPLETION_TOKEN_CONTRACT = "chair_completion_token_v1"
ASSIGNMENT_TOKENS = tuple("ABCDEF")
COMPLETION_TOKENS = tuple("0123")

ASSIGNMENT_TOKEN_PROMPT = """Inspect the seven named current RGB views of the chair workcell.
The three identical loose chair legs have no color rings or visual ID tags. Rank them by
visible planar distance from the triangular chair-frame center. Choose the globally shortest
one-to-one reachable pickup matching for agents in this order: north_left, south_left,
south_right. Output exactly one token using this codebook and no other text:
A=C,M,F; B=C,F,M; C=M,C,F; D=M,F,C; E=F,C,M; F=F,M,C.
C means closest, M means middle-distance, and F means farthest."""

COMPLETION_TOKEN_PROMPT = """Inspect the three fresh post-assembly RGB views. Output exactly
one token and no other text. 0 means no socket is seated; 1 means only SOCKET_NORTH is seated;
2 means SOCKET_NORTH and SOCKET_SOUTH_LEFT are seated; 3 means all three sockets are seated
and all robot arms are clear, so north_left may press the red completion button. The assembly
protocol is monotonic and checks a fresh image only after the active robot has returned clear."""


def validate_token(value: str, candidates: tuple[str, ...], contract: str) -> str:
    if not isinstance(value, str) or value not in candidates:
        raise ValueError(f"Malformed {contract} value")
    return value


def assignment_token_candidates() -> list[str]:
    return list(ASSIGNMENT_TOKENS)


def assignment_code_to_token(value: dict) -> str:
    validate_assignment_code(value)
    codes = assignment_code_candidates()
    return ASSIGNMENT_TOKENS[codes.index(value)]


def expand_assignment_token(value: str) -> dict:
    validate_token(value, ASSIGNMENT_TOKENS, ASSIGNMENT_TOKEN_CONTRACT)
    return expand_assignment_code(
        assignment_code_candidates()[ASSIGNMENT_TOKENS.index(value)]
    )


def _completion_stages() -> tuple[dict, ...]:
    peers = [agent for agent in AGENTS if agent != BUTTON_AGENT]
    stages = []
    for count in range(len(SOCKETS) + 1):
        seated = {
            socket: index < count for index, socket in enumerate(SOCKETS)
        }
        complete = count == len(SOCKETS)
        stages.append(
            {
                "schema": COMPLETION_SCHEMA,
                "socket_seated": seated,
                "all_agents_clear": True,
                "task_complete": complete,
                "button_agent": BUTTON_AGENT if complete else None,
                "hold_agents": peers if complete else [],
            }
        )
    return tuple(stages)


COMPLETION_STAGES = _completion_stages()


def completion_token_candidates() -> list[str]:
    return list(COMPLETION_TOKENS)


def completion_to_token(value: dict) -> str:
    validate_completion(value)
    if value not in COMPLETION_STAGES:
        raise ValueError("Chair completion token only supports monotonic clear checkpoints")
    return COMPLETION_TOKENS[COMPLETION_STAGES.index(value)]


def expand_completion_token(value: str) -> dict:
    validate_token(value, COMPLETION_TOKENS, COMPLETION_TOKEN_CONTRACT)
    result = COMPLETION_STAGES[COMPLETION_TOKENS.index(value)]
    validate_completion(result)
    return result
