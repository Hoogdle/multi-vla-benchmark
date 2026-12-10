"""Compact VLM-only assignment target with strict expansion to the task schema."""

from __future__ import annotations

from itertools import permutations

from .task_contract import AGENTS, SOCKET_FOR_AGENT
from .vlm_contract import SPATIAL_ASSIGNMENT_SCHEMA, validate_assignment


ASSIGNMENT_CODE_SCHEMA = "chair_rank_code_v1"
RANK_CODES = ("C", "M", "F")
CODE_TO_SPATIAL = {
    "C": "LEG_CLOSEST_TO_CHAIR",
    "M": "LEG_MIDDLE_DISTANCE_FROM_CHAIR",
    "F": "LEG_FARTHEST_FROM_CHAIR",
}
SPATIAL_TO_CODE = {value: key for key, value in CODE_TO_SPATIAL.items()}
ASSIGNMENT_CODE_PROMPT = """Inspect the seven named current RGB views of the chair workcell.
The three identical loose chair legs have no color rings or visual ID tags. Rank them by
visible planar distance from the triangular chair-frame center. Determine the globally
shortest one-to-one reachable pickup matching. Return one rank code per agent in exactly
this order: north_left, south_left, south_right. C means closest, M means middle-distance,
and F means farthest; use C, M, and F exactly once. Return only compact structured JSON and
do not output coordinates, hidden IDs, execution order, or prose."""


def validate_assignment_code(value: dict) -> dict:
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "rank_by_agent"}
        or value.get("schema") != ASSIGNMENT_CODE_SCHEMA
        or not isinstance(value.get("rank_by_agent"), list)
        or len(value["rank_by_agent"]) != len(AGENTS)
        or set(value["rank_by_agent"]) != set(RANK_CODES)
    ):
        raise ValueError("Malformed compact Chair rank assignment")
    return value


def assignment_code_candidates() -> list[dict]:
    return [
        {"schema": ASSIGNMENT_CODE_SCHEMA, "rank_by_agent": list(ordering)}
        for ordering in permutations(RANK_CODES)
    ]


def assignment_to_code(value: dict) -> dict:
    validate_assignment(value)
    result = {
        "schema": ASSIGNMENT_CODE_SCHEMA,
        "rank_by_agent": [
            SPATIAL_TO_CODE[value["assignments"][agent]["source_leg"]]
            for agent in AGENTS
        ],
    }
    return validate_assignment_code(result)


def expand_assignment_code(value: dict) -> dict:
    validate_assignment_code(value)
    result = {
        "schema": SPATIAL_ASSIGNMENT_SCHEMA,
        "assignments": {
            agent: {
                "source_leg": CODE_TO_SPATIAL[code],
                "target_socket": SOCKET_FOR_AGENT[agent],
            }
            for agent, code in zip(AGENTS, value["rank_by_agent"])
        },
    }
    return validate_assignment(result)
