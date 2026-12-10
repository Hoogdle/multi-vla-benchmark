"""Strict image-only VLM schemas for randomized chair assembly."""

from __future__ import annotations

import json
from itertools import permutations, product

from .task_contract import (
    AGENTS,
    BUTTON_AGENT,
    LEGS,
    SOCKET_FOR_AGENT,
    SOCKETS,
    SPATIAL_LEGS,
    AssemblyAssignment,
    TaskPlan,
)


LEGACY_ASSIGNMENT_CAMERAS = (
    "overhead",
    "external_north",
    "external_south",
    "assembly_closeup",
    "north_left_wrist",
    "south_left_wrist",
    "south_right_wrist",
)
LEGACY_COMPLETION_CAMERAS = ("external_north", "external_south", "assembly_closeup")
FOUR_GLOBAL_CAMERAS = (
    "overhead",
    "external_north",
    "external_south",
    "assembly_closeup",
)
LEGACY_CAMERA_CONTRACT = "chair_vlm_legacy_7_assignment_3_completion_v1"
FOUR_GLOBAL_CAMERA_CONTRACT = "chair_vlm_four_fixed_global_views_v1"
PROMPT_SERIALIZATION_CONTRACT = "qwen_sft_strip_image_text_segments_v1"
DEFAULT_CAMERA_CONTRACT = LEGACY_CAMERA_CONTRACT
CAMERA_CONTRACTS = {
    LEGACY_CAMERA_CONTRACT: {
        "assignment": LEGACY_ASSIGNMENT_CAMERAS,
        "completion": LEGACY_COMPLETION_CAMERAS,
    },
    FOUR_GLOBAL_CAMERA_CONTRACT: {
        "assignment": FOUR_GLOBAL_CAMERAS,
        "completion": FOUR_GLOBAL_CAMERAS,
    },
}
# Backward-compatible collection aliases. The immutable 40-episode raw dataset
# keeps its original 7-view assignment / 3-view completion contract.
ASSIGNMENT_CAMERAS = LEGACY_ASSIGNMENT_CAMERAS
COMPLETION_CAMERAS = LEGACY_COMPLETION_CAMERAS
COMPLETION_SCHEMA = "chair_completion_v1"
SPATIAL_ASSIGNMENT_SCHEMA = "chair_distance_rank_assignment_v2"

ASSIGNMENT_PROMPT = """Inspect the seven named current RGB views of the chair workcell.
The three loose chair legs are physically identical and have no color rings or visual ID tags.
Rank the three loose legs by their visible planar distance from the center of the triangular
chair frame: closest, middle-distance, and farthest. Assign every rank exactly once using the
globally shortest one-to-one reachable pickup matching, so two robots never claim the same
leg. Each robot services its named fixed socket. Return only the requested structured JSON;
do not invent hidden object IDs, EE coordinates, joint targets, execution order, or prose
instructions."""

COMPLETION_PROMPT = """Inspect the three fresh post-assembly RGB views. Decide separately
whether a leg connector is visibly seated in each named socket and whether all robot arms
are clear of the chair and button path. Only when every socket is seated and all arms are
clear may task_complete be true. Then instruct north_left to press the red completion
button and instruct both other agents to hold. Return only the requested structured JSON."""


def _encoded_images(payload: dict[str, str], cameras: tuple[str, ...]) -> dict[str, str]:
    if not isinstance(payload, dict) or set(payload) != set(cameras):
        raise ValueError(f"Expected exactly these VLM cameras: {cameras}")
    if any(not isinstance(payload[name], str) or not payload[name] for name in cameras):
        raise ValueError("Every VLM image must be a non-empty encoded string")
    return dict(payload)


def cameras_for_contract(camera_contract: str, event: str) -> tuple[str, ...]:
    if camera_contract not in CAMERA_CONTRACTS:
        raise ValueError(f"Unknown Chair VLM camera contract: {camera_contract!r}")
    if event not in {"assignment", "completion"}:
        raise ValueError(f"Unknown Chair VLM camera event: {event!r}")
    return CAMERA_CONTRACTS[camera_contract][event]


def adapt_prompt_to_camera_contract(
    prompt: str, event: str, camera_contract: str
) -> str:
    """Return the exact prompt wording used to train a camera-contract variant."""

    cameras_for_contract(camera_contract, event)
    if camera_contract == FOUR_GLOBAL_CAMERA_CONTRACT:
        if event == "assignment":
            return prompt.replace(
                "seven named current RGB views", "four fixed global current RGB views"
            )
        return prompt.replace(
            "three fresh post-assembly RGB views",
            "four fresh fixed-global post-assembly RGB views",
        )
    return prompt


def assignment_request(
    encoded_images: dict[str, str], *, image_encoding: str = "jpeg",
    camera_contract: str = DEFAULT_CAMERA_CONTRACT,
) -> dict:
    if image_encoding not in {"jpeg", "png"}:
        raise ValueError("Image encoding must be jpeg or png")
    cameras = cameras_for_contract(camera_contract, "assignment")
    images = _encoded_images(encoded_images, cameras)
    return {
        "event": "plan_leg_assignments",
        "prompt": adapt_prompt_to_camera_contract(
            ASSIGNMENT_PROMPT, "assignment", camera_contract
        ),
        "camera_contract": camera_contract,
        "response_schema": {
            "schema": SPATIAL_ASSIGNMENT_SCHEMA,
            "assignments": {
                agent: {"source_leg": "|".join(SPATIAL_LEGS), "target_socket": socket}
                for agent, socket in zip(AGENTS, SOCKETS)
            },
        },
        "images_base64": images,
        "image_encoding": image_encoding,
    }


def validate_assignment(value: dict) -> dict:
    """Validate an image-grounded assignment without exposing simulator IDs."""

    required = {"schema", "assignments"}
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value["schema"] != SPATIAL_ASSIGNMENT_SCHEMA
    ):
        raise ValueError("Malformed chair VLM assignment")
    assignments = value["assignments"]
    if not isinstance(assignments, dict) or set(assignments) != set(AGENTS):
        raise ValueError("Spatial assignment must contain exactly the three agents")
    selected = []
    for agent in AGENTS:
        payload = assignments[agent]
        if not isinstance(payload, dict) or set(payload) != {"source_leg", "target_socket"}:
            raise ValueError(f"Malformed spatial assignment for {agent}")
        if payload["source_leg"] not in SPATIAL_LEGS:
            raise ValueError("Spatial assignment contains an unknown leg relation")
        if payload["target_socket"] != SOCKET_FOR_AGENT[agent]:
            raise ValueError(f"{agent} must service {SOCKET_FOR_AGENT[agent]}")
        selected.append(payload["source_leg"])
    if set(selected) != set(SPATIAL_LEGS):
        raise ValueError("Every spatial leg relation must be assigned exactly once")
    return value


def assignment_candidates() -> list[dict]:
    """Enumerate the six valid distance-rank assignment permutations."""

    return [
        {
            "schema": SPATIAL_ASSIGNMENT_SCHEMA,
            "assignments": {
                agent: {
                    "source_leg": source_leg,
                    "target_socket": SOCKET_FOR_AGENT[agent],
                }
                for agent, source_leg in zip(AGENTS, ordering)
            },
        }
        for ordering in permutations(SPATIAL_LEGS)
    ]


def ground_assignment(value: dict, spatial_to_internal: dict[str, str]) -> TaskPlan:
    """Ground a validated VLM relation into the current episode's private IDs."""

    validate_assignment(value)
    if set(spatial_to_internal) != set(SPATIAL_LEGS) or set(spatial_to_internal.values()) != set(LEGS):
        raise ValueError("Spatial grounding must bijectively cover the three internal leg IDs")
    return TaskPlan(
        tuple(
            AssemblyAssignment(
                agent=agent,
                source_leg=spatial_to_internal[value["assignments"][agent]["source_leg"]],
                target_socket=SOCKET_FOR_AGENT[agent],
            )
            for agent in AGENTS
        )
    )


def serialize_answer(answer: dict) -> str:
    """Use one deterministic token sequence for oracle SFT and model output."""

    return json.dumps(answer, sort_keys=True, separators=(",", ":"))


def completion_request(
    encoded_images: dict[str, str], *, image_encoding: str = "jpeg",
    camera_contract: str = DEFAULT_CAMERA_CONTRACT,
) -> dict:
    if image_encoding not in {"jpeg", "png"}:
        raise ValueError("Image encoding must be jpeg or png")
    cameras = cameras_for_contract(camera_contract, "completion")
    images = _encoded_images(encoded_images, cameras)
    return {
        "event": "plan_completion",
        "prompt": adapt_prompt_to_camera_contract(
            COMPLETION_PROMPT, "completion", camera_contract
        ),
        "camera_contract": camera_contract,
        "response_schema": {
            "schema": COMPLETION_SCHEMA,
            "socket_seated": {socket: "boolean" for socket in SOCKETS},
            "all_agents_clear": "boolean",
            "task_complete": "boolean",
            "button_agent": f"{BUTTON_AGENT}|null",
            "hold_agents": f"{list(agent for agent in AGENTS if agent != BUTTON_AGENT)}|[]",
        },
        "images_base64": images,
        "image_encoding": image_encoding,
    }


def completion_candidates() -> list[dict]:
    values = []
    peers = [agent for agent in AGENTS if agent != BUTTON_AGENT]
    for bits in product((False, True), repeat=len(SOCKETS) + 1):
        seated = dict(zip(SOCKETS, bits[: len(SOCKETS)]))
        all_clear = bits[-1]
        complete = all(seated.values()) and all_clear
        values.append(
            {
                "schema": COMPLETION_SCHEMA,
                "socket_seated": seated,
                "all_agents_clear": all_clear,
                "task_complete": complete,
                "button_agent": BUTTON_AGENT if complete else None,
                "hold_agents": peers if complete else [],
            }
        )
    return values


def validate_completion(value: dict) -> bool:
    required = {
        "schema",
        "socket_seated",
        "all_agents_clear",
        "task_complete",
        "button_agent",
        "hold_agents",
    }
    if not isinstance(value, dict) or set(value) != required or value["schema"] != COMPLETION_SCHEMA:
        raise ValueError("Malformed chair completion response")
    seated = value["socket_seated"]
    if not isinstance(seated, dict) or set(seated) != set(SOCKETS):
        raise ValueError("Completion requires one verdict for every chair socket")
    boolean_values = [*seated.values(), value["all_agents_clear"], value["task_complete"]]
    if any(type(item) is not bool for item in boolean_values):
        raise ValueError("Completion evidence must contain JSON booleans")
    complete = value["task_complete"]
    expected_complete = all(seated.values()) and value["all_agents_clear"]
    if complete != expected_complete:
        raise ValueError("Chair completion contradicts its visual evidence")
    expected_button = BUTTON_AGENT if complete else None
    expected_holds = [agent for agent in AGENTS if agent != BUTTON_AGENT] if complete else []
    if value["button_agent"] != expected_button or value["hold_agents"] != expected_holds:
        raise ValueError("Button and hold instructions contradict chair completion")
    return complete
