"""Image-grounded public planning schema for Desk assembly."""

from __future__ import annotations

try:
    from .task_contract import AGENTS, BUTTON_AGENT, HOLES, LEGS, AssemblyJob, TaskPlan
except ImportError:  # Direct script/test invocation outside the package loader.
    from task_contract import AGENTS, BUTTON_AGENT, HOLES, LEGS, AssemblyJob, TaskPlan  # type: ignore


SPATIAL_SCHEMA = "desk_spatial_plan_v2"
SPATIAL_LEGS = (
    "west_south_leg",
    "west_north_leg",
    "east_south_leg",
    "east_north_leg",
)
SPATIAL_TO_HOLE = {
    "west_south_leg": "hole_south_west",
    "west_north_leg": "hole_north_west",
    "east_south_leg": "hole_south_east",
    "east_north_leg": "hole_north_east",
}
SUPPORTED_AGENT_BY_LEG = {
    "west_south_leg": {"south_left"},
    "west_north_leg": {"north_left", "south_left"},
    "east_south_leg": {"south_right"},
    "east_north_leg": {"north_left", "south_right"},
}
SAFE_INSERTION_ORDER = (
    "east_north_leg",
    "east_south_leg",
    "west_south_leg",
    "west_north_leg",
)


def spatial_grounding(objects: dict[str, list[float]]) -> dict[str, str]:
    """Map visible frame-relative quadrants to private simulator leg IDs."""

    if "frame" not in objects or any(leg not in objects for leg in LEGS):
        raise ValueError("Desk spatial grounding requires frame and four leg poses")
    frame_x, frame_y = (float(value) for value in objects["frame"][:2])
    result: dict[str, str] = {}
    for leg in LEGS:
        values = objects[leg]
        if len(values) < 2:
            raise ValueError(f"Malformed pose for {leg}")
        x, y = float(values[0]), float(values[1])
        east_west = "east" if x > frame_x else "west"
        north_south = "north" if y > frame_y else "south"
        alias = f"{east_west}_{north_south}_leg"
        if alias in result:
            raise ValueError(f"Two legs occupy the same public spatial quadrant: {alias}")
        result[alias] = leg
    if set(result) != set(SPATIAL_LEGS) or set(result.values()) != set(LEGS):
        raise ValueError(f"Incomplete desk spatial grounding: {result}")
    return result


def validate_spatial_plan(value: dict) -> dict:
    required = {"schema", "assignments", "insertion_order", "workload", "button_agent"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Malformed Desk spatial plan")
    if value["schema"] != SPATIAL_SCHEMA or value["button_agent"] != BUTTON_AGENT:
        raise ValueError("Desk spatial schema or button agent is invalid")
    assignments = value["assignments"]
    order = value["insertion_order"]
    if not isinstance(assignments, dict) or set(assignments) != set(AGENTS):
        raise ValueError("Desk spatial assignments require exactly three agents")
    if not isinstance(order, list) or len(order) != 4:
        raise ValueError("Desk spatial insertion order requires four jobs")
    normalized = []
    for row in order:
        if not isinstance(row, dict) or set(row) != {"agent", "source_leg", "target_hole"}:
            raise ValueError("Malformed Desk spatial insertion job")
        agent, leg, hole = row["agent"], row["source_leg"], row["target_hole"]
        if agent not in AGENTS or leg not in SPATIAL_LEGS or hole not in HOLES:
            raise ValueError("Unknown Desk spatial job identifier")
        if hole != SPATIAL_TO_HOLE[leg] or agent not in SUPPORTED_AGENT_BY_LEG[leg]:
            raise ValueError("Desk spatial job is not supported by the validated policy geometry")
        normalized.append(dict(row))
    if tuple(row["source_leg"] for row in normalized) != SAFE_INSERTION_ORDER:
        raise ValueError("Desk spatial plan changed the validated collision-safe insertion order")
    if {row["source_leg"] for row in normalized} != set(SPATIAL_LEGS):
        raise ValueError("Each visible Desk leg must be assigned exactly once")
    workload = [sum(row["agent"] == agent for row in normalized) for agent in AGENTS]
    if value["workload"] != workload or sorted(workload) != [1, 1, 2]:
        raise ValueError("Desk spatial workload must be a permutation of [1,1,2]")
    expected_assignments = {
        agent: [
            {"source_leg": row["source_leg"], "target_hole": row["target_hole"]}
            for row in normalized
            if row["agent"] == agent
        ]
        for agent in AGENTS
    }
    if assignments != expected_assignments:
        raise ValueError("Desk spatial assignment lists disagree with insertion order")
    return value


def to_spatial_plan(plan: TaskPlan, spatial_to_internal: dict[str, str]) -> dict:
    if set(spatial_to_internal) != set(SPATIAL_LEGS) or set(spatial_to_internal.values()) != set(LEGS):
        raise ValueError("Desk public/private leg grounding must be bijective")
    internal_to_spatial = {internal: spatial for spatial, internal in spatial_to_internal.items()}
    rows = [
        {
            "agent": job.agent,
            "source_leg": internal_to_spatial[job.source_leg],
            "target_hole": job.target_hole,
        }
        for job in plan.jobs
    ]
    value = {
        "schema": SPATIAL_SCHEMA,
        "assignments": {
            agent: [
                {"source_leg": row["source_leg"], "target_hole": row["target_hole"]}
                for row in rows
                if row["agent"] == agent
            ]
            for agent in AGENTS
        },
        "insertion_order": rows,
        "workload": [sum(row["agent"] == agent for row in rows) for agent in AGENTS],
        "button_agent": BUTTON_AGENT,
    }
    return validate_spatial_plan(value)


def ground_spatial_plan(value: dict, spatial_to_internal: dict[str, str]) -> TaskPlan:
    validate_spatial_plan(value)
    if set(spatial_to_internal) != set(SPATIAL_LEGS) or set(spatial_to_internal.values()) != set(LEGS):
        raise ValueError("Desk public/private leg grounding must be bijective")
    return TaskPlan(
        tuple(
            AssemblyJob(
                agent=row["agent"],
                source_leg=spatial_to_internal[row["source_leg"]],
                target_hole=row["target_hole"],
            )
            for row in value["insertion_order"]
        )
    )
