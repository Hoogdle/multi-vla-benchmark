#!/usr/bin/env python3
"""Native relative-EE oracle teacher for randomized three-leg chair assembly.

The learned VLM is never called in this collection script. Simulator truth
creates the structured assignment and completion labels, while the three
robots physically grasp, carry, insert, release, retreat, and press the button.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum, auto
import faulthandler
import json
from pathlib import Path
import signal
import traceback

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="PegInHole-Medium-Chair-Hybrid-Factory-v0")
parser.add_argument(
    "--mode",
    choices=(
        "inspect",
        "render-audit",
        "geometry-audit",
        "outfeed-audit",
        "outfeed-dynamic-audit",
        "pilot-one",
        "full",
        "learned-eval",
        "replay",
    ),
    default="inspect",
)
parser.add_argument(
    "--pilot-agent",
    choices=("north_left", "south_left", "south_right"),
    default=None,
    help="In pilot-one mode, request this agent's independently assigned leg.",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", default="outputs/chair_assembly_ee")
parser.add_argument("--episode-id", default="pilot")
parser.add_argument("--max-steps", type=int, default=15000)
parser.add_argument(
    "--replay-episode",
    type=Path,
    default=None,
    help="Recorded chair episode directory used by --mode replay.",
)
parser.add_argument(
    "--replay-hold-steps",
    type=int,
    default=1,
    help="Control ticks per stored 50 Hz EE action; the v3 dataset requires 1.",
)
parser.add_argument(
    "--vlm-diagonal-camera-audit",
    action="store_true",
    help=(
        "Full-or-replay diagnostic: render the four fixed 448 px sensors at "
        "candidate NE/NW/SE/SW VLM views without changing the dataset contract."
    ),
)
parser.add_argument("--no-record", action="store_true")
parser.add_argument("--north-left-port", type=int, default=6210)
parser.add_argument("--south-left-port", type=int, default=6211)
parser.add_argument("--south-right-port", type=int, default=6212)
parser.add_argument("--action-horizon", type=int, default=4)
parser.add_argument(
    "--observation-stride",
    type=int,
    choices=(1, 4, 5),
    default=4,
    help="50 Hz state-row separation used by the policy history pair.",
)
parser.add_argument("--request-threshold", type=float, default=0.5)
parser.add_argument("--ready-threshold", type=float, default=0.5)
parser.add_argument("--done-threshold", type=float, default=0.5)
parser.add_argument(
    "--coordinator",
    choices=("oracle", "vlm", "baseline"),
    default="oracle",
    help="Learned-eval assignment/completion source; never changes motor actions.",
)
parser.add_argument("--vlm-endpoint", default="http://127.0.0.1:18931/v1/chair")
parser.add_argument(
    "--vlm-camera-contract",
    choices=(
        "chair_vlm_legacy_7_assignment_3_completion_v1",
        "chair_vlm_four_fixed_global_views_v1",
    ),
    default="chair_vlm_legacy_7_assignment_3_completion_v1",
    help="Exact named-camera contract expected by the selected VLM adapter.",
)
parser.add_argument(
    "--memory-bank-off",
    action="store_true",
    help="Ablation: zero memory input and run three local policies without owner arbitration.",
)
parser.add_argument(
    "--memory-contract",
    choices=("full32", "ready_done6"),
    default="full32",
    help=(
        "VLA-visible coordination input. ready_done6 exposes only READY[3]+DONE[3] "
        "and uses static assignment instructions."
    ),
)
parser.add_argument(
    "--evaluation-model",
    default="groot",
    help="Diagnostic label only; does not select or modify the policy.",
)
parser.add_argument(
    "--policy-backend",
    choices=("groot", "pi05"),
    default="groot",
    help="Learned policy transport/decoder. Both backends emit the same 10D Chair runtime action.",
)
parser.add_argument(
    "--evaluation-checkpoint",
    default="unknown",
    help="Diagnostic checkpoint label supplied by the outer evaluator.",
)
parser.add_argument(
    "--evaluation-condition",
    default="unknown",
    help="Diagnostic 2x2 condition label supplied by the outer evaluator.",
)
parser.add_argument(
    "--preview-only",
    action="store_true",
    help="Record only the two external views and assembly close-up; dataset mode records all cameras.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
faulthandler.register(signal.SIGUSR1, all_threads=True)
args.num_envs = 1
args.enable_cameras = (
    not args.no_record
    or args.mode in {"inspect", "render-audit", "learned-eval"}
)
if args.mode != "learned-eval" and args.memory_bank_off:
    parser.error("--memory-bank-off is only defined for learned evaluation")
if args.mode != "learned-eval" and args.coordinator != "oracle":
    parser.error("--coordinator is only defined for learned evaluation")
if args.vlm_diagonal_camera_audit and args.mode not in {"full", "replay"}:
    parser.error("--vlm-diagonal-camera-audit requires full or replay mode")
if args.vlm_diagonal_camera_audit and args.no_record:
    parser.error("--vlm-diagonal-camera-audit requires camera recording")
if not 1 <= args.action_horizon <= 16:
    parser.error("--action-horizon must be in [1, 16]")
for name in ("request_threshold", "ready_threshold", "done_threshold"):
    if not 0.0 < getattr(args, name) < 1.0:
        parser.error(f"--{name.replace('_', '-')} must be strictly between zero and one")
launcher = AppLauncher(vars(args))
simulation_app = launcher.app


import carb

# Keep the USD bridge enabled as a diagnostic fallback.  The collection cfg
# additionally enables Fabric, which is the authoritative articulation render
# path on CUDA and is verified by --mode render-audit before collection.
if args.enable_cameras:
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    print("[chair-ee] camera rendering: PhysX-to-USD transform sync enabled", flush=True)


import gymnasium as gym
import numpy as np
import torch
from pxr import PhysxSchema, Usd, UsdPhysics

import isaaclab_tasks  # noqa: F401
import isaaclab.utils.math as math_utils
from chair_phase_diagnostics import (
    authored_plan_feasibility,
    initial_physical_state as initial_diagnostic_physical_state,
    standard_event as standard_diagnostic_event,
    write_episode_diagnosis,
)
from isaaclab_tasks.manager_based.manipulation.PegInHole_Middle_Chair_v1 import (
    hybrid_factory_env_cfg as base,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.coordinated_env_cfg import (
    OUTFEED_MIN_TRAVEL_M,
    drive_dynamic_frame_outfeed,
    drive_frame_outfeed,
    make_env_cfg,
    place_frame_fixture_pose,
    position_cameras,
    position_vlm_diagonal_audit_cameras,
    VLM_DIAGONAL_CAMERA_SOURCES,
    release_frame_for_outfeed,
    release_frame_to_prismatic_rail,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.mesh_geometry import (
    SocketGeometry,
    extract_socket_geometry,
    leg_grasp_center,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.raw_recorder import (
    ChairEpisodeRecorder,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.task_contract import (
    AGENTS,
    BUTTON_AGENT,
    LEGS,
    MAX_INSERTION_POSITION_ERROR_M,
    MIN_INSERTION_TRAVEL_M,
    MIN_SOCKET_AXIS_ALIGNMENT,
    SOCKETS,
    IndependentAgentRuntime,
    MemoryBank,
    TaskPlan,
    distance_rank_grounding,
    minimum_cost_plan,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.vlm_contract import (
    ASSIGNMENT_CAMERAS,
    COMPLETION_CAMERAS,
    COMPLETION_SCHEMA,
    SPATIAL_ASSIGNMENT_SCHEMA,
    cameras_for_contract,
    ground_assignment,
)


FRAME_NAME = base._dynamic_group_member_name(0, 0)
ITEM_FOR_LEG = {
    label: base._dynamic_group_member_name(0, index + 1)
    for index, label in enumerate(LEGS)
}
# Flipping the frame while preserving its north-facing edge mirrors local X.
# These are mesh-section keys; task/socket labels remain physical-world names.
MESH_SOCKET_FOR_AGENT = {
    "north_left": "north_left",
    "south_left": "south_right",
    "south_right": "south_left",
}
CHAIR_ASSET_DIR = base.HYBRID_FACTORY_ASSET_DIR / "Chair"
# The constant shaft runs from local-Y 0.4 to 7.4, so 3.9 is its geometric
# midpoint.  Once the leg has been lifted and reoriented, its settled
# grasp-to-leg transform turns the authored protrusion/root into a virtual EE
# point for the precision transfer and insertion.
LEG_GRASP_SECTION_Y = 3.90
# Time-parameterize the virtual connector point while the fixed physical
# grasp transform maps that point back to the tool pose solved by IK.
INSERTION_SPEED_M_PER_STEP = 0.0001
SOCKET_GOAL_FRAME_Y = 0.70
MAX_PRE_RELEASE_POSITION_ERROR_M = 0.0045
# Diagnostic-only threshold: this does not gate, clamp, or change any action.
APPROACH_DIAGNOSTIC_TOLERANCE_M = 0.050
ROTATION_STAGING_OFFSET = {
    "north_left": (0.0, 0.0, 0.10),
    "south_left": (0.0, 0.12, 0.05),
    "south_right": (0.0, 0.12, 0.05),
}


class Phase(Enum):
    SETTLE = auto()
    REQUEST = auto()
    ABOVE = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    ROTATE = auto()
    TRANSFER = auto()
    STAGE = auto()
    INSERT = auto()
    OPEN = auto()
    RETREAT = auto()
    RETURN_HOME = auto()
    VERIFY = auto()
    BUTTON_ABOVE = auto()
    BUTTON_PRESS = auto()
    BUTTON_RETURN_HOME = auto()
    OUTFIELD_VERIFY = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class JobGeometry:
    agent: str
    source_leg: str
    target_socket: str
    item: str
    grasp_pos: torch.Tensor
    grasp_quat: torch.Tensor
    above_pos: torch.Tensor
    goal_pos: torch.Tensor
    goal_quat: torch.Tensor
    transfer_pos: torch.Tensor
    preinsert_pos: torch.Tensor
    radial_outward_axis: torch.Tensor
    outward_axis: torch.Tensor
    insertion_axis: torch.Tensor
    connector_outward_local: torch.Tensor
    insertion_span_m: float
    leg_in_tool_pos: torch.Tensor | None = None
    leg_in_tool_quat: torch.Tensor | None = None
    grasp_reference_pos: torch.Tensor | None = None
    grasp_reference_quat: torch.Tensor | None = None
    measured_pick_pos: torch.Tensor | None = None
    measured_pick_quat: torch.Tensor | None = None


def action_slices(env) -> dict[str, slice]:
    result, offset = {}, 0
    for name, dimension in zip(
        env.action_manager.active_terms, env.action_manager.action_term_dim
    ):
        result[name] = slice(offset, offset + dimension)
        offset += dimension
    return result


def tool_pose(env, agent: str) -> tuple[torch.Tensor, torch.Tensor]:
    term = env.action_manager.get_term(f"{agent}_arm")
    robot = env.scene[term.cfg.asset_name]
    hand = robot.body_names.index("panda_hand")
    offset = torch.tensor([[0.0, 0.0, 0.107]], device=env.device)
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
    return math_utils.combine_frame_transforms(
        robot.data.body_pos_w[:, hand],
        robot.data.body_quat_w[:, hand],
        offset,
        identity,
    )


def target_pose_action(
    env,
    agent: str,
    target_pos,
    target_quat,
    *,
    max_rotation_step: float = 0.08,
):
    """Convert a world TCP target into the task's native relative EE action."""

    term = env.action_manager.get_term(f"{agent}_arm")
    robot = env.scene[term.cfg.asset_name]
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w,
        robot.data.root_quat_w,
        target_pos,
        target_quat,
    )
    current_pos_b, current_quat_b = term._compute_frame_pose()
    delta_position, delta_rotation = math_utils.compute_pose_error(
        current_pos_b,
        current_quat_b,
        target_pos_b,
        target_quat_b,
        rot_error_type="axis_angle",
    )
    position_error = float(torch.linalg.vector_norm(delta_position))
    rotation_error = float(torch.linalg.vector_norm(delta_rotation))
    delta_position *= min(1.0, 0.012 / max(position_error, 1.0e-8))
    delta_rotation *= min(1.0, max_rotation_step / max(rotation_error, 1.0e-8))
    return (
        torch.cat((delta_position, delta_rotation), dim=1) / term._scale,
        position_error,
        rotation_error,
    )


def set_collision_margins(env, item_name: str, *, contact: float, rest: float) -> None:
    root = env.sim.get_initial_stage().GetPrimAtPath(
        env.scene[item_name].root_physx_view.prim_paths[0]
    )
    changed = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(float(contact)).Set(float(contact))
        api.CreateRestOffsetAttr(float(rest)).Set(float(rest))
        changed += 1
    if not changed:
        raise RuntimeError(f"No collision shapes found under {item_name}")


def _top_down_grasp_quaternion(env, leg_quat: torch.Tensor, agent: str) -> torch.Tensor:
    long_axis = math_utils.quat_apply(
        leg_quat, torch.tensor([[0.0, 1.0, 0.0]], device=env.device)
    )
    x_axis = long_axis.clone()
    x_axis[:, 2] = 0.0
    x_axis /= torch.linalg.vector_norm(x_axis, dim=1, keepdim=True)
    # A parallel-jaw center grasp is invariant to a 180-degree turn around
    # tool Z. Select the equivalent branch that keeps the mirrored southeast
    # Panda away from its wrist limit during the later upright rotation.
    if agent == "south_right":
        x_axis = -x_axis
    z_axis = torch.tensor([[0.0, 0.0, -1.0]], device=env.device)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    y_axis /= torch.linalg.vector_norm(y_axis, dim=1, keepdim=True)
    rotation = torch.stack((x_axis[0], y_axis[0], z_axis[0]), dim=1).unsqueeze(0)
    return math_utils.quat_from_matrix(rotation)


def build_job_geometry(
    env,
    plan: TaskPlan,
    agent: str,
    sockets: dict[str, SocketGeometry],
) -> JobGeometry:
    assignment = plan.assignment_for(agent)
    item = ITEM_FOR_LEG[assignment.source_leg]
    leg = env.scene[item]
    grasp_center_local = leg_grasp_center(
        CHAIR_ASSET_DIR / "TriangleChair_Leg.obj", LEG_GRASP_SECTION_Y
    ) * base.CHAIR_GROUP_ASSET_SCALE
    grasp_local = torch.tensor(
        np.asarray(grasp_center_local, dtype=np.float32)[None], device=env.device
    )
    grasp_pos = leg.data.root_pos_w + math_utils.quat_apply(
        leg.data.root_quat_w, grasp_local
    )
    grasp_quat = _top_down_grasp_quaternion(env, leg.data.root_quat_w, agent)
    above_pos = grasp_pos + torch.tensor([[0.0, 0.0, 0.16]], device=env.device)

    frame = env.scene[FRAME_NAME]
    socket = sockets[MESH_SOCKET_FOR_AGENT[agent]]
    frame_rotation = math_utils.matrix_from_quat(frame.data.root_quat_w)[0]
    goal_local = torch.tensor(
        [[socket.root_xz[0], SOCKET_GOAL_FRAME_Y, socket.root_xz[1]]],
        dtype=torch.float32,
        device=env.device,
    ) * base.CHAIR_GROUP_ASSET_SCALE
    goal_pos = frame.data.root_pos_w + math_utils.quat_apply(
        frame.data.root_quat_w, goal_local
    )
    goal_rotation = frame_rotation @ torch.tensor(
        socket.leg_to_frame, dtype=torch.float32, device=env.device
    )
    goal_quat = math_utils.quat_from_matrix(goal_rotation.unsqueeze(0))
    radial_outward_local = torch.tensor(
        [socket.outward_xz[0], 0.0, socket.outward_xz[1]],
        dtype=torch.float32,
        device=env.device,
    )
    radial_outward_axis = frame_rotation @ radial_outward_local
    radial_outward_axis[2] = 0.0
    radial_outward_axis /= torch.linalg.vector_norm(radial_outward_axis)
    # The authored connector is a dovetail entering through the perimeter
    # opening, not a through-hole in the broad seat face. The frame may be
    # upside down on the rail, but insertion remains along this radial axis.
    outward_axis = radial_outward_axis
    insertion_axis = -outward_axis
    connector_outward_local = math_utils.quat_apply(
        math_utils.quat_inv(goal_quat), outward_axis.unsqueeze(0)
    )
    insertion_span_m = socket.socket_span_m
    preinsert_pos = goal_pos + (insertion_span_m + 0.006) * outward_axis.unsqueeze(0)
    transfer_pos = preinsert_pos + 0.10 * outward_axis.unsqueeze(0)
    return JobGeometry(
        agent=agent,
        source_leg=assignment.source_leg,
        target_socket=assignment.target_socket,
        item=item,
        grasp_pos=grasp_pos,
        grasp_quat=grasp_quat,
        above_pos=above_pos,
        goal_pos=goal_pos,
        goal_quat=goal_quat,
        transfer_pos=transfer_pos,
        preinsert_pos=preinsert_pos,
        radial_outward_axis=radial_outward_axis,
        outward_axis=outward_axis,
        insertion_axis=insertion_axis,
        connector_outward_local=connector_outward_local,
        insertion_span_m=insertion_span_m,
    )


def desired_tool_for_leg(
    geometry: JobGeometry, leg_pos: torch.Tensor, leg_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if geometry.leg_in_tool_pos is None or geometry.leg_in_tool_quat is None:
        raise RuntimeError("Physical grasp transform has not been measured")
    inverse_quat = math_utils.quat_inv(geometry.leg_in_tool_quat)
    inverse_pos = math_utils.quat_apply(inverse_quat, -geometry.leg_in_tool_pos)
    return math_utils.combine_frame_transforms(
        leg_pos, leg_quat, inverse_pos, inverse_quat
    )


def live_tool_target_for_leg(
    env, geometry: JobGeometry, leg_pos: torch.Tensor, leg_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a desired virtual connector pose to a physical TCP target.

    The long leg can move a few millimetres inside a frictional parallel-jaw
    grasp. Re-observing the current tool-to-leg transform closes the loop on
    the physical connector pose. This only computes a TCP target: object
    state is never written and the simulator receives native EE IK actions.
    """

    tcp_pos, tcp_quat = tool_pose(env, geometry.agent)
    leg = env.scene[geometry.item]
    live_leg_in_tool_pos, live_leg_in_tool_quat = math_utils.subtract_frame_transforms(
        tcp_pos,
        tcp_quat,
        leg.data.root_pos_w,
        leg.data.root_quat_w,
    )
    inverse_quat = math_utils.quat_inv(live_leg_in_tool_quat)
    inverse_pos = math_utils.quat_apply(inverse_quat, -live_leg_in_tool_pos)
    return math_utils.combine_frame_transforms(
        leg_pos, leg_quat, inverse_pos, inverse_quat
    )


def measure_leg_in_tool(env, geometry: JobGeometry) -> None:
    """Measure the physical grasp transform; never attach or move the leg."""

    tcp_pos, tcp_quat = tool_pose(env, geometry.agent)
    leg = env.scene[geometry.item]
    geometry.leg_in_tool_pos, geometry.leg_in_tool_quat = (
        math_utils.subtract_frame_transforms(
            tcp_pos,
            tcp_quat,
            leg.data.root_pos_w,
            leg.data.root_quat_w,
        )
    )


def grasp_retention_metrics(env, geometry: JobGeometry) -> dict[str, float | None]:
    """Measure live leg-in-tool drift without modifying the grasp reference."""

    fingers = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, -2:]
    metrics = {
        "finger_min_m": float(torch.min(fingers)),
        "finger_max_m": float(torch.max(fingers)),
        "leg_tool_position_drift_m": None,
        "leg_tool_rotation_drift_rad": None,
    }
    if geometry.grasp_reference_pos is None or geometry.grasp_reference_quat is None:
        return metrics
    tcp_pos, tcp_quat = tool_pose(env, geometry.agent)
    leg = env.scene[geometry.item]
    live_pos, live_quat = math_utils.subtract_frame_transforms(
        tcp_pos,
        tcp_quat,
        leg.data.root_pos_w,
        leg.data.root_quat_w,
    )
    _, rotation_delta = math_utils.compute_pose_error(
        geometry.grasp_reference_pos,
        geometry.grasp_reference_quat,
        live_pos,
        live_quat,
        rot_error_type="axis_angle",
    )
    metrics["leg_tool_position_drift_m"] = float(
        torch.linalg.vector_norm(live_pos - geometry.grasp_reference_pos)
    )
    metrics["leg_tool_rotation_drift_rad"] = float(
        torch.linalg.vector_norm(rotation_delta)
    )
    return metrics


def oracle_plan(env, sockets: dict[str, SocketGeometry]) -> TaskPlan:
    """Compile simulator truth into the GT assignment used for VLA labels."""

    costs = {agent: {} for agent in AGENTS}
    for agent in AGENTS:
        tcp_position, _ = tool_pose(env, agent)
        for leg_label in LEGS:
            leg = env.scene[ITEM_FOR_LEG[leg_label]]
            pickup_distance = float(
                torch.linalg.vector_norm(tcp_position - leg.data.root_pos_w)
            )
            geometry = sockets[MESH_SOCKET_FOR_AGENT[agent]]
            # The fixed socket part of the trip is constant per agent; include
            # it so future reachability penalties can use this same interface.
            socket_penalty = 0.05 * geometry.connector_depth_m
            costs[agent][leg_label] = pickup_distance + socket_penalty
    return minimum_cost_plan(costs)


def scene_distance_rank_grounding(env) -> dict[str, str]:
    return distance_rank_grounding(
        env.scene[FRAME_NAME].data.root_pos_w[0].cpu().tolist(),
        {
            leg: env.scene[ITEM_FOR_LEG[leg]].data.root_pos_w[0].cpu().tolist()
            for leg in LEGS
        },
    )


def oracle_assignment_target(
    plan: TaskPlan, spatial_to_internal: dict[str, str]
) -> dict:
    internal_to_spatial = {
        internal: spatial for spatial, internal in spatial_to_internal.items()
    }
    return {
        "schema": SPATIAL_ASSIGNMENT_SCHEMA,
        "assignments": {
            agent: {
                "source_leg": internal_to_spatial[plan.assignment_for(agent).source_leg],
                "target_socket": plan.assignment_for(agent).target_socket,
            }
            for agent in AGENTS
        },
    }


def insertion_metrics(env, geometry: JobGeometry) -> dict[str, float]:
    leg = env.scene[geometry.item]
    goal_delta = leg.data.root_pos_w[0] - geometry.goal_pos[0]
    axial_error = float(torch.dot(goal_delta, geometry.outward_axis))
    lateral_delta = goal_delta - axial_error * geometry.outward_axis
    position_error = float(torch.linalg.vector_norm(goal_delta))
    actual_outward = math_utils.quat_apply(
        leg.data.root_quat_w, geometry.connector_outward_local
    )[0]
    axis_alignment = float(torch.dot(actual_outward, geometry.outward_axis).clamp(-1.0, 1.0))
    _, rotation_delta = math_utils.compute_pose_error(
        leg.data.root_pos_w,
        leg.data.root_quat_w,
        geometry.goal_pos,
        geometry.goal_quat,
        rot_error_type="axis_angle",
    )
    insertion_travel = float(
        torch.dot(
            leg.data.root_pos_w[0] - geometry.preinsert_pos[0],
            geometry.insertion_axis,
        )
    )
    return {
        "position_error_m": position_error,
        "axial_error_m": axial_error,
        "lateral_error_m": float(torch.linalg.vector_norm(lateral_delta[:2])),
        "vertical_error_m": float(torch.abs(goal_delta[2])),
        "rotation_error_rad": float(torch.linalg.vector_norm(rotation_delta)),
        "socket_axis_alignment": axis_alignment,
        "insertion_travel_m": insertion_travel,
    }


def home_pose_metrics(env, home_targets) -> dict[str, dict[str, float]]:
    """Measure each live TCP against its episode-start home pose."""

    metrics = {}
    for agent in AGENTS:
        current_pos, current_quat = tool_pose(env, agent)
        home_pos, home_quat = home_targets[agent]
        position_delta, rotation_delta = math_utils.compute_pose_error(
            current_pos,
            current_quat,
            home_pos,
            home_quat,
            rot_error_type="axis_angle",
        )
        metrics[agent] = {
            "position_error_m": float(torch.linalg.vector_norm(position_delta)),
            "rotation_error_rad": float(torch.linalg.vector_norm(rotation_delta)),
        }
    return metrics


def capture_outfeed_reference(env, geometries: dict[str, JobGeometry]) -> dict:
    """Snapshot independent leg poses relative to the frame before transport."""

    frame = env.scene[FRAME_NAME]
    reference = {
        "frame_start_x": float(frame.data.root_pos_w[0, 0]),
        "legs": {},
    }
    for agent, geometry in geometries.items():
        leg = env.scene[geometry.item]
        relative_pos, relative_quat = math_utils.subtract_frame_transforms(
            frame.data.root_pos_w,
            frame.data.root_quat_w,
            leg.data.root_pos_w,
            leg.data.root_quat_w,
        )
        reference["legs"][agent] = {
            "relative_pos": relative_pos.clone(),
            "relative_quat": relative_quat.clone(),
            "world_start_x": float(leg.data.root_pos_w[0, 0]),
        }
    return reference


def outfeed_retention_metrics(
    env,
    reference: dict,
    geometries: dict[str, JobGeometry],
) -> dict:
    """Verify that the rail moved the chair and each free leg stayed seated."""

    frame = env.scene[FRAME_NAME]
    frame_travel = reference["frame_start_x"] - float(frame.data.root_pos_w[0, 0])
    legs = {}
    for agent, leg_reference in reference["legs"].items():
        leg = env.scene[geometries[agent].item]
        relative_pos, relative_quat = math_utils.subtract_frame_transforms(
            frame.data.root_pos_w,
            frame.data.root_quat_w,
            leg.data.root_pos_w,
            leg.data.root_quat_w,
        )
        _, relative_rotation_delta = math_utils.compute_pose_error(
            leg_reference["relative_pos"],
            leg_reference["relative_quat"],
            relative_pos,
            relative_quat,
            rot_error_type="axis_angle",
        )
        relative_position_drift = float(
            torch.linalg.vector_norm(relative_pos - leg_reference["relative_pos"])
        )
        relative_rotation_drift = float(torch.linalg.vector_norm(relative_rotation_delta))
        leg_travel = leg_reference["world_start_x"] - float(leg.data.root_pos_w[0, 0])
        legs[agent] = {
            "relative_position_drift_m": relative_position_drift,
            "relative_rotation_drift_rad": relative_rotation_drift,
            "world_x_travel_m": leg_travel,
            "retained": (
                relative_position_drift < 0.015
                and relative_rotation_drift < 0.25
                and leg_travel >= OUTFEED_MIN_TRAVEL_M - 0.03
            ),
        }
    return {"frame_travel_m": frame_travel, "legs": legs}


def preinsert_metrics(env, geometry: JobGeometry) -> tuple[float, float, float]:
    leg = env.scene[geometry.item]
    position_error = float(
        torch.linalg.vector_norm(leg.data.root_pos_w - geometry.preinsert_pos)
    )
    actual_outward = math_utils.quat_apply(
        leg.data.root_quat_w, geometry.connector_outward_local
    )[0]
    alignment = float(
        torch.dot(actual_outward, geometry.outward_axis).clamp(-1.0, 1.0)
    )
    _, rotation_delta = math_utils.compute_pose_error(
        leg.data.root_pos_w,
        leg.data.root_quat_w,
        geometry.preinsert_pos,
        geometry.goal_quat,
        rot_error_type="axis_angle",
    )
    return position_error, alignment, float(torch.linalg.vector_norm(rotation_delta))


def _button_targets(env):
    button = env.scene["rail_button_red"]
    center = button.data.root_pos_w.clone() + torch.tensor(
        [[0.0, -0.030, 0.105]], device=env.device
    )
    quaternion = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=env.device)
    return {
        "button_above": (
            center + torch.tensor([[0.0, 0.0, 0.12]], device=env.device),
            quaternion,
        ),
        "button_press": (
            center - torch.tensor([[0.0, 0.0, 0.025]], device=env.device),
            quaternion,
        ),
    }


def run_sequence(env, runner, output: Path, *, full: bool) -> None:
    slices = action_slices(env)
    home_targets = {agent: tuple(value.clone() for value in tool_pose(env, agent)) for agent in AGENTS}
    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    memory = MemoryBank(episode_id=args.seed)
    phase, age, stable, step = Phase.SETTLE, 0, 0, 0
    ready_latch_remaining = 0
    done_latch_remaining = 0
    plan = None
    geometry = None
    geometries: dict[str, JobGeometry] = {}
    fixed_targets = {}
    outfeed_reference = None
    recorder = None
    result = {
        "success": False,
        "inserted_sockets": [],
        "all_robots_clear": False,
        "all_robots_home": False,
        "button_pressed": False,
        "outfeed_verified": False,
        "home_pose_metrics": {},
        "outfeed_metrics": {},
        "object_attachment": False,
        "object_pose_replay": False,
        "diagnostic": None if full else "one_leg_native_ee_gate",
    }

    def transition(new_phase: Phase) -> None:
        nonlocal phase, age, stable, ready_latch_remaining, done_latch_remaining
        print(f"CHAIR_EE phase={phase.name}->{new_phase.name} step={step}", flush=True)
        phase, age, stable = new_phase, 0, 0
        if new_phase != Phase.STAGE:
            ready_latch_remaining = 0
        if new_phase != Phase.RETURN_HOME:
            done_latch_remaining = 0

    try:
        for step in range(args.max_steps):
            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            for agent in AGENTS:
                close = (
                    geometry is not None
                    and agent == geometry.agent
                    and phase
                    in {
                        Phase.CLOSE,
                        Phase.LIFT,
                        Phase.ROTATE,
                        Phase.TRANSFER,
                        Phase.STAGE,
                        Phase.INSERT,
                    }
                )
                action[:, slices[f"{agent}_gripper"]] = -1.0 if close else 1.0

            target = None
            position_error = rotation_error = 0.0
            if phase in {Phase.BUTTON_ABOVE, Phase.BUTTON_PRESS}:
                target = fixed_targets[
                    "button_above" if phase == Phase.BUTTON_ABOVE else "button_press"
                ]
                command, position_error, rotation_error = target_pose_action(
                    env, BUTTON_AGENT, *target
                )
                action[:, slices[f"{BUTTON_AGENT}_arm"]] = command
            elif phase == Phase.BUTTON_RETURN_HOME:
                target = home_targets[BUTTON_AGENT]
                command, position_error, rotation_error = target_pose_action(
                    env,
                    BUTTON_AGENT,
                    *target,
                    max_rotation_step=0.08,
                )
                action[:, slices[f"{BUTTON_AGENT}_arm"]] = command
            elif geometry is not None and phase not in {
                Phase.SETTLE,
                Phase.REQUEST,
                Phase.VERIFY,
                Phase.OUTFIELD_VERIFY,
                Phase.DONE,
                Phase.FAILED,
            }:
                if phase == Phase.ABOVE:
                    target = geometry.above_pos, geometry.grasp_quat
                elif phase in {Phase.DESCEND, Phase.CLOSE}:
                    target = geometry.grasp_pos, geometry.grasp_quat
                elif phase == Phase.LIFT:
                    target = desired_tool_for_leg(
                        geometry,
                        geometry.measured_pick_pos
                        + torch.tensor([[0.0, 0.0, 0.15]], device=env.device),
                        geometry.measured_pick_quat,
                    )
                elif phase == Phase.ROTATE:
                    rotated = desired_tool_for_leg(
                        geometry,
                        geometry.measured_pick_pos
                        + torch.tensor([[0.0, 0.0, 0.15]], device=env.device),
                        geometry.goal_quat,
                    )
                    target = fixed_targets["rotate_pos"], rotated[1]
                elif phase == Phase.TRANSFER:
                    target = desired_tool_for_leg(
                        geometry, geometry.transfer_pos, geometry.goal_quat
                    )
                elif phase in {Phase.STAGE, Phase.INSERT, Phase.OPEN}:
                    if phase == Phase.INSERT:
                        # Move the authored protrusion virtual point from the
                        # preinsert point to the known socket pose.  Progress
                        # is time-parameterized, not object-state chased: the
                        # only command is the IK-driven native EE action.
                        remaining = max(
                            geometry.insertion_span_m
                            + 0.006
                            - age * INSERTION_SPEED_M_PER_STEP,
                            0.0,
                        )
                        leg_target = geometry.goal_pos + (
                            remaining * geometry.outward_axis
                        ).unsqueeze(0)
                    else:
                        leg_target = (
                            geometry.goal_pos
                            if phase == Phase.OPEN
                            else geometry.preinsert_pos
                        )
                    target = live_tool_target_for_leg(
                        env, geometry, leg_target, geometry.goal_quat
                    )
                elif phase == Phase.RETREAT:
                    target = fixed_targets["retreat"]
                else:
                    target = home_targets[geometry.agent]
                command, position_error, rotation_error = target_pose_action(
                    env,
                    geometry.agent,
                    *target,
                    max_rotation_step=0.08,
                )
                action[:, slices[f"{geometry.agent}_arm"]] = command

            communication = {agent: (False, False, False) for agent in AGENTS}
            if phase == Phase.REQUEST:
                communication = {
                    agent: (
                        not memory.done[agent]
                        and (
                            full
                            or args.pilot_agent is None
                            or agent == args.pilot_agent
                        ),
                        False,
                        False,
                    )
                    for agent in AGENTS
                }
            elif phase == Phase.STAGE and ready_latch_remaining > 0:
                communication[geometry.agent] = (False, True, False)
            elif phase == Phase.RETURN_HOME and done_latch_remaining > 0:
                communication[geometry.agent] = (False, False, True)

            observed_stage = memory.stage_id
            if recorder is not None:
                recorder.capture(
                    env,
                    action,
                    memory,
                    control_step=step,
                    communication_labels=communication,
                    controller_phase=phase.name,
                )
            if phase == Phase.OUTFIELD_VERIFY:
                drive_dynamic_frame_outfeed(env)
            _, _, terminated, truncated, _ = runner.step(action)
            if bool(torch.any(terminated | truncated)):
                raise RuntimeError("Chair environment ended before teacher completion")
            age += 1
            if phase == Phase.RETREAT:
                # RETREAT uses the explicit outward-clearance gate below.
                position_tolerance = 0.035
            elif phase in {Phase.TRANSFER, Phase.STAGE, Phase.INSERT}:
                position_tolerance = 0.018
            else:
                position_tolerance = 0.012
            # Reorient the long physical leg about its measured grasp. Panda
            # may translate the TCP while resolving this large wrist branch;
            # TRANSFER subsequently closes that position error. The rotation
            # phase therefore gates only the coarse rotation it is
            # responsible for. TRANSFER and the strict STAGE check close
            # the remaining error at the socket before insertion.
            reached = (
                rotation_error < 0.40
                if phase == Phase.ROTATE
                else position_error < position_tolerance and rotation_error < 0.10
            )
            if phase == Phase.RETREAT:
                # Measure actual clearance from the released part. The
                # target can retain some error on a Panda wrist branch even
                # though the open fingers are already safe.
                current_tool_pos = tool_pose(env, geometry.agent)[0]
                outward_clearance = torch.sum(
                    (current_tool_pos - fixed_targets["retreat_start_pos"])
                    * geometry.outward_axis.unsqueeze(0),
                    dim=-1,
                )
                reached = float(outward_clearance[0]) >= 0.075
            if phase == Phase.ROTATE and age % 100 == 0:
                print(
                    f"CHAIR_ROTATE agent={geometry.agent} "
                    f"position_error={position_error:.5f} "
                    f"rotation_error={rotation_error:.5f}",
                    flush=True,
                )
            if phase == Phase.STAGE:
                preinsert_error, preinsert_alignment, preinsert_rotation = preinsert_metrics(
                    env, geometry
                )
                if age % 100 == 0:
                    print(
                        f"CHAIR_STAGE agent={geometry.agent} "
                        f"preinsert_error={preinsert_error:.5f} "
                        f"alignment={preinsert_alignment:.5f} "
                        f"rotation_error={preinsert_rotation:.5f}",
                        flush=True,
                    )
                reached = (
                    preinsert_error < 0.0040
                    and preinsert_alignment > 0.9999
                    and preinsert_rotation < 0.015
                )
            stable = stable + 1 if reached else 0

            if phase == Phase.SETTLE and age >= 60:
                plan = oracle_plan(env, sockets)
                spatial_to_internal = scene_distance_rank_grounding(env)
                recorder = None if args.no_record else ChairEpisodeRecorder(
                    output / args.episode_id,
                    spawn_seed=args.seed,
                    episode_id=args.episode_id,
                    oracle_plan=plan,
                    video_cameras=(
                        ("external_north", "external_south", "assembly_closeup")
                        if args.preview_only
                        else (
                            "north_left_wrist",
                            "south_left_wrist",
                            "south_right_wrist",
                            "overhead",
                            "external_north",
                            "external_south",
                            "assembly_closeup",
                        )
                    ),
                )
                if recorder is not None:
                    recorder.record_vlm_event(
                        env,
                        event="plan_leg_assignments",
                        image_frame=step,
                        camera_names=ASSIGNMENT_CAMERAS,
                        oracle_target=oracle_assignment_target(plan, spatial_to_internal),
                    )
                memory.start(
                    plan,
                    image_frame=step,
                    spatial_to_internal=spatial_to_internal,
                )
                print(
                    "CHAIR_ORACLE_PLAN "
                    + json.dumps(
                        {
                            "source": "simulator_oracle_plan_compiler",
                            "plan": plan.to_dict(),
                            "spawn": getattr(env, "_dynamic_group_spawn_record", {}),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                transition(Phase.REQUEST)
            elif phase == Phase.REQUEST:
                for agent in AGENTS:
                    if communication[agent][0]:
                        memory.request_access(
                            agent, stage_id=observed_stage, value=True
                        )
                owner = memory.arbitrate()
                if owner is None:
                    transition(Phase.FAILED)
                else:
                    geometry = build_job_geometry(env, plan, owner, sockets)
                    geometries[owner] = geometry
                    print(
                        "CHAIR_JOB "
                        + json.dumps(
                            {
                                "agent": owner,
                                "leg": geometry.source_leg,
                                "socket": geometry.target_socket,
                                "grasp": geometry.grasp_pos[0].tolist(),
                                "goal": geometry.goal_pos[0].tolist(),
                                "preinsert": geometry.preinsert_pos[0].tolist(),
                            }
                        ),
                        flush=True,
                    )
                    transition(Phase.ABOVE)
            elif phase == Phase.ABOVE and stable >= 15:
                transition(Phase.DESCEND)
            elif phase == Phase.DESCEND and stable >= 15:
                transition(Phase.CLOSE)
            elif phase == Phase.CLOSE and age >= 100:
                leg = env.scene[geometry.item]
                measure_leg_in_tool(env, geometry)
                geometry.grasp_reference_pos = geometry.leg_in_tool_pos.clone()
                geometry.grasp_reference_quat = geometry.leg_in_tool_quat.clone()
                geometry.measured_pick_pos = leg.data.root_pos_w.clone()
                geometry.measured_pick_quat = leg.data.root_quat_w.clone()
                transition(Phase.LIFT)
            elif phase == Phase.LIFT and stable >= 15:
                lift = float(
                    env.scene[geometry.item].data.root_pos_w[0, 2]
                    - geometry.measured_pick_pos[0, 2]
                )
                fingers = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, -2:]
                bilateral_aperture = bool(
                    float(torch.min(fingers)) > 0.003
                    and float(torch.max(fingers)) < 0.034
                )
                print(
                    f"CHAIR_GRASP agent={geometry.agent} lift={lift:.5f} "
                    f"fingers={fingers.tolist()}",
                    flush=True,
                )
                if lift >= 0.10 and bilateral_aperture:
                    if geometry.agent == "south_right":
                        fixed_targets["rotate_pos"] = desired_tool_for_leg(
                            geometry, geometry.preinsert_pos, geometry.goal_quat
                        )[0]
                    else:
                        fixed_targets["rotate_pos"] = tool_pose(
                            env, geometry.agent
                        )[0].clone() + torch.tensor(
                            [ROTATION_STAGING_OFFSET[geometry.agent]], device=env.device
                        )
                    memory.mark_grasped(
                        geometry.agent,
                        bilateral_finger_contact=True,
                        lifted=True,
                    )
                    transition(Phase.ROTATE)
                else:
                    transition(Phase.FAILED)
            elif phase == Phase.ROTATE and stable >= 20:
                # A parallel-jaw grasp is not perfectly rigid while the long
                # leg is lifted and reoriented.  Re-latch once after that
                # coarse motion has settled, then keep this transform frozen
                # throughout precision transfer, insertion, and release.
                measure_leg_in_tool(env, geometry)
                geometry.grasp_reference_pos = geometry.leg_in_tool_pos.clone()
                geometry.grasp_reference_quat = geometry.leg_in_tool_quat.clone()
                transition(Phase.TRANSFER)
            elif phase == Phase.TRANSFER and stable >= 20:
                transition(Phase.STAGE)
            elif phase == Phase.STAGE and ready_latch_remaining > 0:
                ready_latch_remaining -= 1
                if ready_latch_remaining == 0:
                    memory.publish_ready(
                        geometry.agent,
                        stage_id=memory.stage_id,
                        value=True,
                        physically_ready=True,
                    )
                    memory.grant_insert()
                    # Only collision detection envelopes are changed here;
                    # no robot stiffness or damping parameter is modified.
                    set_collision_margins(env, FRAME_NAME, contact=0.0001, rest=0.0)
                    set_collision_margins(
                        env, geometry.item, contact=0.0001, rest=-0.0040
                    )
                    geometry.grasp_reference_pos = geometry.leg_in_tool_pos.clone()
                    geometry.grasp_reference_quat = geometry.leg_in_tool_quat.clone()
                    transition(Phase.INSERT)
            elif phase == Phase.STAGE and stable >= 3:
                preinsert_error, preinsert_alignment, preinsert_rotation = preinsert_metrics(
                    env, geometry
                )
                print(
                    f"CHAIR_READY agent={geometry.agent} "
                    f"preinsert_error={preinsert_error:.5f} "
                    f"alignment={preinsert_alignment:.5f} "
                    f"rotation_error={preinsert_rotation:.5f}",
                    flush=True,
                )
                memory.begin_stage(geometry.agent, at_preinsert=True)
                # Hold READY for five 50 Hz rows (100 ms).  This guarantees
                # both the policy stream and at least one 10 Hz camera sample
                # observe the synchronization event before insertion begins.
                ready_latch_remaining = 5
            elif phase == Phase.INSERT and age >= 60 and age % 30 == 0:
                metrics = insertion_metrics(env, geometry)
                live_tcp_pos, live_tcp_quat = tool_pose(env, geometry.agent)
                leg = env.scene[geometry.item]
                live_grasp_pos, live_grasp_quat = math_utils.subtract_frame_transforms(
                    live_tcp_pos,
                    live_tcp_quat,
                    leg.data.root_pos_w,
                    leg.data.root_quat_w,
                )
                metrics["grip_translation_slip_m"] = float(
                    torch.linalg.vector_norm(
                        live_grasp_pos - geometry.grasp_reference_pos
                    )
                )
                _, grip_rotation_slip = math_utils.compute_pose_error(
                    geometry.grasp_reference_pos,
                    geometry.grasp_reference_quat,
                    live_grasp_pos,
                    live_grasp_quat,
                    rot_error_type="axis_angle",
                )
                metrics["grip_rotation_slip_rad"] = float(
                    torch.linalg.vector_norm(grip_rotation_slip)
                )
                print(
                    "CHAIR_INSERT "
                    + json.dumps({"agent": geometry.agent, **metrics}),
                    flush=True,
                )
                physically_inserted = (
                    metrics["position_error_m"] < MAX_PRE_RELEASE_POSITION_ERROR_M
                    and metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                    and metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                )
                if physically_inserted:
                    # Keep the insertion clearance after release. Expanding
                    # the collision skin again in this zero-clearance joint
                    # creates a depenetration impulse that ejects a correctly
                    # seated leg while the other agents finish their jobs.
                    memory.mark_inserted(
                        geometry.agent,
                        frame=step,
                        position_error_m=metrics["position_error_m"],
                        socket_axis_alignment=metrics["socket_axis_alignment"],
                        insertion_travel_m=metrics["insertion_travel_m"],
                    )
                    result["inserted_sockets"].append(geometry.target_socket)
                    transition(Phase.OPEN)
            elif phase == Phase.OPEN and age >= 60:
                release_metrics = insertion_metrics(env, geometry)
                retained = (
                    release_metrics["position_error_m"]
                    < MAX_INSERTION_POSITION_ERROR_M
                    and release_metrics["socket_axis_alignment"]
                    >= MIN_SOCKET_AXIS_ALIGNMENT
                    and release_metrics["insertion_travel_m"]
                    > MIN_INSERTION_TRAVEL_M
                )
                print(
                    "CHAIR_RELEASE "
                    + json.dumps(
                        {"agent": geometry.agent, "retained": retained, **release_metrics}
                    ),
                    flush=True,
                )
                if retained:
                    retreat_pos, retreat_quat = tool_pose(env, geometry.agent)
                    fixed_targets["retreat_start_pos"] = retreat_pos.clone()
                    fixed_targets["retreat"] = (
                        retreat_pos
                        + 0.10 * geometry.outward_axis.unsqueeze(0),
                        retreat_quat,
                    )
                transition(Phase.RETREAT if retained else Phase.FAILED)
            elif phase == Phase.RETREAT and stable >= 20:
                transition(Phase.RETURN_HOME)
            elif phase == Phase.RETURN_HOME and done_latch_remaining > 0:
                done_latch_remaining -= 1
                if done_latch_remaining == 0:
                    memory.finish_clear(
                        geometry.agent,
                        stage_id=memory.stage_id,
                        done_signal=True,
                        physically_clear=True,
                    )
                    if not full:
                        transition(Phase.DONE)
                    elif memory.phase == "verify":
                        transition(Phase.VERIFY)
                    else:
                        geometry = None
                        fixed_targets.clear()
                        transition(Phase.REQUEST)
            elif phase == Phase.RETURN_HOME and stable >= 20:
                # As with READY, expose DONE for five consecutive control rows
                # before committing the memory-bank transition.
                done_latch_remaining = 5
            elif phase == Phase.VERIFY:
                final_metrics = {
                    agent: insertion_metrics(env, geometries[agent]) for agent in AGENTS
                }
                final_home_metrics = home_pose_metrics(env, home_targets)
                seated = {
                    geometries[agent].target_socket: (
                        values["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                        and values["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                        and values["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                    )
                    for agent, values in final_metrics.items()
                }
                all_clear = all(memory.clear.values()) and memory.owner is None
                all_home = all(
                    values["position_error_m"] < 0.012
                    and values["rotation_error_rad"] < 0.10
                    for values in final_home_metrics.values()
                )
                complete = all(seated.values()) and all_clear and all_home
                completion_target = {
                    "schema": COMPLETION_SCHEMA,
                    "socket_seated": seated,
                    "all_agents_clear": all_clear,
                    "task_complete": complete,
                    "button_agent": BUTTON_AGENT if complete else None,
                    "hold_agents": (
                        [agent for agent in AGENTS if agent != BUTTON_AGENT]
                        if complete
                        else []
                    ),
                }
                print(
                    "CHAIR_COMPLETION_ORACLE "
                    + json.dumps(
                        {
                            "source": "simulator_oracle_scene_state",
                            "metrics": final_metrics,
                            "home_metrics": final_home_metrics,
                            "target": completion_target,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                if recorder is not None:
                    recorder.record_vlm_event(
                        env,
                        event="plan_completion",
                        image_frame=step,
                        camera_names=COMPLETION_CAMERAS,
                        oracle_target=completion_target,
                    )
                if not complete:
                    transition(Phase.FAILED)
                else:
                    result["home_pose_metrics"] = final_home_metrics
                    result["all_robots_home"] = True
                    memory.approve_completion(
                        task_complete=True,
                        button_agent=BUTTON_AGENT,
                        image_frame=step,
                    )
                    env._chair_button_authorized = True
                    fixed_targets = _button_targets(env)
                    transition(Phase.BUTTON_ABOVE)
            elif phase == Phase.BUTTON_ABOVE and stable >= 20:
                transition(Phase.BUTTON_PRESS)
            elif phase == Phase.BUTTON_PRESS and getattr(
                env, "_chair_button_pressed", False
            ):
                depth = float(base.rail_button_press_depth(env)[0, 0])
                memory.mark_button_pressed(agent=BUTTON_AGENT, depth_m=depth)
                result.update(
                    all_robots_clear=all(memory.clear.values()),
                    button_pressed=True,
                )
                outfeed_reference = capture_outfeed_reference(env, geometries)
                transition(Phase.BUTTON_RETURN_HOME)
            elif phase == Phase.BUTTON_RETURN_HOME and stable >= 20:
                button_home_metrics = home_pose_metrics(env, home_targets)
                result["home_pose_metrics"] = button_home_metrics
                result["all_robots_home"] = all(
                    values["position_error_m"] < 0.012
                    and values["rotation_error_rad"] < 0.10
                    for values in button_home_metrics.values()
                )
                if result["all_robots_home"]:
                    # Keep the chair latched during the button robot's return;
                    # only now release it onto the guided physical outfeed.
                    release_frame_to_prismatic_rail(env)
                transition(
                    Phase.OUTFIELD_VERIFY
                    if result["all_robots_home"]
                    else Phase.FAILED
                )
            elif phase == Phase.OUTFIELD_VERIFY:
                if outfeed_reference is None:
                    raise RuntimeError("Outfeed verification has no pre-transport reference")
                transport = outfeed_retention_metrics(env, outfeed_reference, geometries)
                if age % 25 == 0:
                    print(
                        "CHAIR_OUTFEED " + json.dumps(transport, sort_keys=True),
                        flush=True,
                    )
                if transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
                    retained = all(row["retained"] for row in transport["legs"].values())
                    result["outfeed_metrics"] = transport
                    result["outfeed_verified"] = retained
                    result["success"] = retained and result["all_robots_home"]
                    transition(Phase.DONE if result["success"] else Phase.FAILED)

            timeout = {
                Phase.ABOVE: 700,
                Phase.DESCEND: 500,
                Phase.LIFT: 700,
                Phase.ROTATE: 2800,
                Phase.TRANSFER: 900,
                Phase.STAGE: 1400,
                Phase.INSERT: 1600,
                Phase.RETREAT: 700,
                Phase.RETURN_HOME: 900,
                Phase.BUTTON_ABOVE: 700,
                Phase.BUTTON_PRESS: 700,
                Phase.BUTTON_RETURN_HOME: 900,
                Phase.OUTFIELD_VERIFY: 500,
            }.get(phase)
            if timeout is not None and age > timeout:
                print(
                    f"CHAIR_TIMEOUT phase={phase.name} pos={position_error:.5f} "
                    f"rot={rotation_error:.5f}",
                    flush=True,
                )
                transition(Phase.FAILED)
            if phase in {Phase.DONE, Phase.FAILED}:
                break

        result["one_leg_gate"] = not full and phase == Phase.DONE
        result["final_phase"] = phase.name
        result["steps"] = step + 1
        result["spawn"] = getattr(env, "_dynamic_group_spawn_record", {})
        print("CHAIR_EE_RESULT " + json.dumps(result, sort_keys=True), flush=True)
        if phase != Phase.DONE or (full and not result["success"]):
            raise RuntimeError(f"Physical chair EE teacher failed in {phase.name}")
    finally:
        if recorder is not None:
            recorder.close(result)


class LearnedEvaluationVideo:
    """Small 10 Hz physical rollout record; never used as policy state."""

    CAMERAS = ("external_north", "external_south", "assembly_closeup")

    def __init__(self, output: Path) -> None:
        import av

        self.av = av
        self.output = output
        self.streams = {}
        self.frames = 0

    def capture(self, env, control_step: int) -> None:
        if control_step % 5:
            return
        for camera in self.CAMERAS:
            pixels = env.scene[camera].data.output["rgb"][0, :, :, :3].cpu().numpy()
            if camera not in self.streams:
                container = self.av.open(str(self.output / f"{camera}.mp4"), mode="w")
                stream = container.add_stream("libx264", rate=10)
                stream.width, stream.height = pixels.shape[1], pixels.shape[0]
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "18", "preset": "fast"}
                self.streams[camera] = (container, stream)
            container, stream = self.streams[camera]
            frame = self.av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = self.frames
            for packet in stream.encode(frame):
                container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        for container, stream in self.streams.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()


def run_learned_sequence(env, runner, output: Path) -> None:
    """Run three learned policies; use simulator state only for safety/verdicts.

    No target pose or IK command is generated here. Geometry is inspected only
    to accept/reject grasp, staging, insertion, clearance, button, and outfeed
    events before they mutate the shared memory bank.
    """

    if args.policy_backend == "pi05":
        from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.multi_agent_pi05_policy import (
            ChairMultiAgentPi05Policy as ChairMultiAgentPolicy,
        )
    else:
        from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.multi_agent_policy import (
            ChairMultiAgentPolicy,
        )
    from isaaclab_tasks.manager_based.vla.groot.PegInHole_Middle_Chair_v1.vlm_client import (
        ChairVlmClient,
        VLM_OFF_ASSIGNMENT,
        vlm_off_completion_after_protocol_done,
    )

    output.mkdir(parents=True, exist_ok=False)
    trace = (output / "trace.jsonl").open("x")
    diagnostic_events = (output / "events.jsonl").open("x")
    action_pipeline = (output / "action_pipeline.jsonl").open("x")
    video = None if args.no_record else LearnedEvaluationVideo(output)
    policy = None
    runtime_assignment_cameras = cameras_for_contract(
        args.vlm_camera_contract, "assignment"
    )
    runtime_completion_cameras = cameras_for_contract(
        args.vlm_camera_contract, "completion"
    )
    vlm_client = (
        ChairVlmClient(
            args.vlm_endpoint, camera_contract=args.vlm_camera_contract
        )
        if args.coordinator == "vlm"
        else None
    )
    slices = action_slices(env)
    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    home_targets = {
        agent: tuple(value.clone() for value in tool_pose(env, agent)) for agent in AGENTS
    }
    memory = (
        IndependentAgentRuntime(episode_id=args.seed)
        if args.memory_bank_off
        else MemoryBank(episode_id=args.seed)
    )
    diagnostic_physical_state = initial_diagnostic_physical_state()
    latest_instructions = memory.static_dependency_instructions()
    plan = None
    geometry = None
    geometries: dict[str, JobGeometry] = {}
    pick_start_z = None
    ready_stable = done_stable = 0
    logical_age = 0
    logical_key = None
    independent_age = dict.fromkeys(AGENTS, 0)
    independent_key = dict.fromkeys(AGENTS)
    independent_pick_start_z = dict.fromkeys(AGENTS)
    independent_ready_stable = dict.fromkeys(AGENTS, 0)
    independent_done_stable = dict.fromkeys(AGENTS, 0)
    independent_global_age = 0
    independent_global_key = None
    outfeed_reference = None
    outfeed_started = False
    button_pressed = False
    last_gripper = dict.fromkeys(AGENTS, 1.0)
    inactive_hold_violation_active = dict.fromkeys(AGENTS, False)
    approach_verified = dict.fromkeys(AGENTS, False)
    dependency_pairs = (("north_left", "south_left"), ("south_left", "south_right"))
    dependency_interval_active = {pair: False for pair in dependency_pairs}
    dependency_condition_lost = {pair: False for pair in dependency_pairs}
    interventions = {
        "non_owner_motion_blocks": 0,
        "peer_button_motion_blocks": 0,
        "invalid_ready": 0,
        "invalid_done": 0,
        "inactive_hold_violation_events": 0,
        "inactive_hold_violation_steps": 0,
    }
    result = {
        "schema": "chair_learned_physical_rollout_v1",
        "controller": args.policy_backend,
        "policy_representation": "robot_base_relative_ee_axis_angle",
        "policy_done_source": (
            "joint_weighted_pi05_action_channels_from_base"
            if args.policy_backend == "pi05"
            else "joint_weighted_discrete_head_from_base"
        ),
        "motor_action_source": "three_learned_policy_servers",
        "oracle_motor_actions": False,
        "coordinator": args.coordinator,
        "vlm_camera_contract": args.vlm_camera_contract,
        "vlm_assignment_cameras": list(runtime_assignment_cameras),
        "vlm_completion_cameras": list(runtime_completion_cameras),
        "instruction_source": (
            f"episode_static_assignment_and_predecessor_from_{args.coordinator}_plan"
            if args.memory_contract == "ready_done6"
            else f"deterministic_compiler_from_{args.coordinator}_plan"
        ),
        "memory_contract": (
            "ready_done_latches_6d_v1"
            if args.memory_contract == "ready_done6"
            else "full_runtime_state_32d_v1"
        ),
        "memory_dim": 6 if args.memory_contract == "ready_done6" else 32,
        "policy_state_dim": 15 if args.memory_contract == "ready_done6" else 41,
        "control_hz": 50,
        "observation_stride": args.observation_stride,
        "observation_anchor_hz": 50.0 / args.observation_stride,
        "action_horizon": args.action_horizon,
        "max_steps": args.max_steps,
        "request_threshold": args.request_threshold,
        "ready_threshold": args.ready_threshold,
        "done_threshold": args.done_threshold,
        "memory_bank_visible": not args.memory_bank_off,
        "memory_bank_mode": (
            "off_independent_no_owner_no_sequential_grant"
            if args.memory_bank_off
            else "on_shared_owner_arbitration"
        ),
        "memory_runtime_class": type(memory).__name__,
        "shared_owner_arbitration_enabled": not args.memory_bank_off,
        "seed": args.seed,
        "success": False,
        "inserted_sockets": [],
        "all_robots_clear": False,
        "all_robots_home": False,
        "button_pressed": False,
        "outfeed_verified": False,
        "outfeed_metrics": {},
        "object_attachment": False,
        "object_pose_replay": False,
        # This refers to the Panda actuator/controller configuration.  The red
        # physical button has its own authored spring joint, but no robot
        # stiffness, damping, or controller gain is changed by this rollout.
        "stiffness_or_damping_changed": False,
        "phase_diagnostics_schema": "chair_episode_phase_diagnosis_v1",
        "events_file": "events.jsonl",
        "action_pipeline_file": "action_pipeline.jsonl",
        "action_pipeline_schema": "chair_action_pipeline_v1",
        "episode_diagnosis_file": "episode_diagnosis.json",
        "failure": None,
    }

    def event(name: str, step: int, **values) -> None:
        event_agent = values.get("agent")
        if event_agent in geometries:
            geometry_for_event = geometries[event_agent]
            values.setdefault(
                "job_id",
                f"{event_agent}:{geometry_for_event.source_leg}:{geometry_for_event.target_socket}",
            )
            values.setdefault("target_object", {
                "source_leg": geometry_for_event.source_leg,
                "target_socket": geometry_for_event.target_socket,
            })
        payload = standard_diagnostic_event(
            event=name,
            step=step,
            memory=memory.snapshot(),
            instructions=latest_instructions,
            memory_contract=args.memory_contract,
            physical_state=diagnostic_physical_state,
            agent=(
                event_agent
                if event_agent in (*AGENTS, "team", "supervisor/runtime")
                else None
            ),
            values=values,
            control_hz=50,
        )
        trace.write(json.dumps(payload, separators=(",", ":")) + "\n")
        trace.flush()
        diagnostic_events.write(json.dumps(payload, separators=(",", ":")) + "\n")
        diagnostic_events.flush()
        print("CHAIR_LEARNED " + json.dumps(payload, sort_keys=True), flush=True)

    def fail(
        reason: str,
        step: int,
        *,
        agent: str | None = None,
        physical_evidence: dict | None = None,
    ) -> None:
        if result["failure"] is None:
            result["failure"] = reason
            inferred_agent = reason.partition(":")[2]
            event(
                "failure",
                step,
                reason=reason,
                agent=agent or (inferred_agent if inferred_agent in AGENTS else None),
                physical_evidence=physical_evidence or {},
            )

    def home_metrics() -> dict:
        return home_pose_metrics(env, home_targets)

    def current_rgb(camera_names) -> dict[str, np.ndarray]:
        env.sim.render()
        env.scene.update(env.step_dt)
        return {
            camera: env.scene[camera].data.output["rgb"][0, :, :, :3]
            .cpu()
            .numpy()
            .copy()
            for camera in camera_names
        }

    def start_dependency_interval(consumer: str, step: int) -> None:
        """Open the physical preservation interval; never infer it from DONE alone."""

        index = AGENTS.index(consumer)
        if index == 0:
            event(
                "workspace_approach_started",
                step,
                agent=consumer,
                producer_agent=None,
                consumer_agent=consumer,
                dependency_established_at_use_start=None,
                physical_evidence={"first_job_has_no_partner_predecessor": True},
            )
            return
        pair = (AGENTS[index - 1], consumer)
        producer = pair[0]
        producer_geometry = geometries.get(producer)
        producer_done = bool(memory.done.get(producer, False))
        if producer_geometry is not None:
            metrics = insertion_metrics(env, producer_geometry)
            home = home_metrics()[producer]
            established = (
                producer_done
                and metrics["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                and metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                and metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                and home["position_error_m"] < 0.012
                and home["rotation_error_rad"] < 0.10
            )
        else:
            metrics, home, established = {}, {}, False
        dependency_interval_active[pair] = established
        event(
            "workspace_approach_started",
            step,
            agent=consumer,
            producer_agent=producer,
            consumer_agent=consumer,
            dependency_established_at_use_start=established,
            physical_evidence={
                "producer_done_latch": producer_done,
                "producer_insertion_metrics": metrics,
                "producer_home_metrics": home,
            },
        )

    def monitor_dependency_intervals(step: int) -> None:
        """Record loss/recovery only while the next physical job is using the condition."""

        if outfeed_started:
            return
        for pair in dependency_pairs:
            if not dependency_interval_active[pair]:
                continue
            producer, consumer = pair
            if bool(memory.done.get(consumer, False)):
                dependency_interval_active[pair] = False
                continue
            producer_geometry = geometries.get(producer)
            if producer_geometry is None:
                continue
            metrics = insertion_metrics(env, producer_geometry)
            home = home_metrics()[producer]
            retained = (
                metrics["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                and metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                and metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
            )
            clear = (
                home["position_error_m"] < 0.012
                and home["rotation_error_rad"] < 0.10
            )
            lost = not (retained and clear)
            evidence = {
                "retained": retained,
                "producer_clear": clear,
                "producer_insertion_metrics": metrics,
                "producer_home_metrics": home,
            }
            if lost and not dependency_condition_lost[pair]:
                dependency_condition_lost[pair] = True
                event(
                    "dependency_condition_lost", step, agent=producer,
                    producer_agent=producer, consumer_agent=consumer,
                    physical_evidence=evidence,
                )
            elif not lost and dependency_condition_lost[pair]:
                dependency_condition_lost[pair] = False
                event(
                    "dependency_condition_restored", step, agent=producer,
                    producer_agent=producer, consumer_agent=consumer,
                    physical_evidence=evidence,
                )

    def record_release_and_retention(
        agent: str, step: int, retained: bool, retained_metrics: dict
    ) -> None:
        """Log detector evidence without changing the pre-existing success gate."""

        fingers = env.scene[f"robot_{agent}"].data.joint_pos[0, -2:]
        finger_min = float(torch.min(fingers))
        finger_max = float(torch.max(fingers))
        release_observed = bool(last_gripper[agent] > 0.0 and finger_min >= 0.034)
        release_evidence = {
            "open_command_applied": last_gripper[agent] > 0.0,
            "finger_min_m": finger_min,
            "finger_max_m": finger_max,
            "release_observed": release_observed,
        }
        if release_observed:
            event(
                "physical_release_verified", step, agent=agent,
                physical_evidence=release_evidence,
            )
        if retained:
            event(
                "physical_post_release_retention_verified", step, agent=agent,
                physical_evidence={"retained": True, **retained_metrics},
            )
        if release_observed and retained:
            event(
                "physical_release_retention_verified", step, agent=agent,
                physical_evidence={
                    **release_evidence, "retained": True, **retained_metrics,
                },
            )

    def log_action_pipeline(
        step: int,
        provenance: dict,
        decoded: dict[str, np.ndarray],
        selected: dict[str, np.ndarray],
        reasons: dict[str, list[str]],
        memory_before: dict,
    ) -> None:
        """Audit-only action lineage in one common relative-EE representation."""

        row = {
            "schema": "chair_action_pipeline_v1",
            "frame": int(step),
            "sim_time_s": float(step) / 50.0,
            "control_representation": (
                "relative_ee_axis_angle_m_rad_gripper_binary_signals_probability_or_binary"
            ),
            "policy_call_index": provenance.get("policy_call_index"),
            "chunk_offset": provenance.get("chunk_offset"),
            "replanned": provenance.get("replanned"),
            "memory_before": memory_before,
            "agents": {},
        }
        raw = provenance.get("current_raw_proposal", {})
        for agent in AGENTS:
            decoded_values = decoded[agent].astype(float).tolist()
            selected_values = selected[agent].astype(float).tolist()
            row["agents"][agent] = {
                "vla_raw_proposal": raw.get(agent),
                "decoded_cartesian_gripper_signal_command": decoded_values,
                "supervisor_selected_command": selected_values,
                "actuator_applied_command": {
                    "relative_ee_axis_angle": selected_values[:6],
                    "gripper": selected_values[6],
                    "signals": None,
                },
                "difference_reason_codes": reasons[agent],
            }
        action_pipeline.write(json.dumps(row, separators=(",", ":")) + "\n")
        action_pipeline.flush()

    def process_independent_runtime(step: int, predictions: dict[str, np.ndarray]) -> None:
        """Advance all three local policies without shared ownership/arbitration."""

        nonlocal independent_global_age, independent_global_key
        nonlocal outfeed_reference, outfeed_started, button_pressed

        global_key = (memory.phase, button_pressed, outfeed_started)
        if global_key == independent_global_key:
            independent_global_age += 1
        else:
            independent_global_key, independent_global_age = global_key, 1

        if memory.phase == "parallel":
            for agent in AGENTS:
                if memory.done[agent]:
                    continue
                phase = memory.local_phase[agent]
                key = (phase, memory.stage_id[agent])
                if key == independent_key[agent]:
                    independent_age[agent] += 1
                else:
                    independent_key[agent], independent_age[agent] = key, 1

                if phase == "await_access":
                    if predictions[agent][7] >= args.request_threshold:
                        memory.request_access(
                            agent,
                            stage_id=memory.stage_id[agent],
                            value=True,
                        )
                        geometry_for_agent = build_job_geometry(env, plan, agent, sockets)
                        geometries[agent] = geometry_for_agent
                        independent_pick_start_z[agent] = float(
                            env.scene[geometry_for_agent.item].data.root_pos_w[0, 2]
                        )
                        independent_ready_stable[agent] = 0
                        independent_done_stable[agent] = 0
                        event(
                            "independent_start_emitted",
                            step,
                            agent=agent,
                            source_leg=geometry_for_agent.source_leg,
                            target_socket=geometry_for_agent.target_socket,
                        )
                        start_dependency_interval(agent, step)
                    elif independent_age[agent] > 500:
                        fail(
                            f"no_valid_REQUEST_within_500_steps:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                "request_score": float(predictions[agent][7]),
                                "phase_age_steps": independent_age[agent],
                                "per_agent_home_metrics": home_metrics(),
                            },
                        )

                elif phase == "pick":
                    geometry_for_agent = geometries[agent]
                    leg = env.scene[geometry_for_agent.item]
                    fingers = env.scene[f"robot_{agent}"].data.joint_pos[0, -2:]
                    tcp_position, _ = tool_pose(env, agent)
                    approach_error = float(torch.linalg.vector_norm(
                        tcp_position - geometry_for_agent.grasp_pos
                    ))
                    if (
                        not approach_verified[agent]
                        and approach_error <= APPROACH_DIAGNOSTIC_TOLERANCE_M
                    ):
                        approach_verified[agent] = True
                        event(
                            "physical_approach_verified",
                            step,
                            agent=agent,
                            grasp_target_position_error_m=approach_error,
                            approach_tolerance_m=APPROACH_DIAGNOSTIC_TOLERANCE_M,
                        )
                    lift = float(leg.data.root_pos_w[0, 2]) - float(
                        independent_pick_start_z[agent]
                    )
                    bilateral_aperture = bool(
                        float(torch.min(fingers)) > 0.003
                        and float(torch.max(fingers)) < 0.034
                    )
                    if lift >= 0.10 and bilateral_aperture:
                        measure_leg_in_tool(env, geometry_for_agent)
                        geometry_for_agent.grasp_reference_pos = (
                            geometry_for_agent.leg_in_tool_pos.clone()
                        )
                        geometry_for_agent.grasp_reference_quat = (
                            geometry_for_agent.leg_in_tool_quat.clone()
                        )
                        geometry_for_agent.measured_pick_pos = leg.data.root_pos_w.clone()
                        geometry_for_agent.measured_pick_quat = leg.data.root_quat_w.clone()
                        memory.mark_grasped(
                            agent,
                            bilateral_finger_contact=True,
                            lifted=True,
                        )
                        event("physical_grasp_verified", step, agent=agent, lift_m=lift)
                    elif independent_age[agent] > 4000:
                        fail(
                            f"pick_timeout:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                "approach_verified": approach_verified[agent],
                                "grasp_target_position_error_m": approach_error,
                                "approach_tolerance_m": APPROACH_DIAGNOSTIC_TOLERANCE_M,
                                "lift_m": lift,
                                "bilateral_aperture": bilateral_aperture,
                                "phase_age_steps": independent_age[agent],
                                **grasp_retention_metrics(env, geometry_for_agent),
                            },
                        )

                elif phase == "carry":
                    geometry_for_agent = geometries[agent]
                    position_error, alignment, rotation_error = preinsert_metrics(
                        env, geometry_for_agent
                    )
                    at_preinsert = (
                        position_error < 0.0040
                        and alignment > 0.9999
                        and rotation_error < 0.015
                    )
                    if at_preinsert:
                        memory.begin_stage(agent, at_preinsert=True)
                        independent_ready_stable[agent] = 0
                        event(
                            "physical_preinsert_verified",
                            step,
                            agent=agent,
                            position_error_m=position_error,
                            alignment=alignment,
                            rotation_error_rad=rotation_error,
                        )
                    elif independent_age[agent] > 5000:
                        fail(
                            f"carry_timeout:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                "position_error_m": position_error,
                                "alignment": alignment,
                                "rotation_error_rad": rotation_error,
                                "phase_age_steps": independent_age[agent],
                                **grasp_retention_metrics(env, geometry_for_agent),
                            },
                        )

                elif phase == "stage":
                    geometry_for_agent = geometries[agent]
                    position_error, alignment, rotation_error = preinsert_metrics(
                        env, geometry_for_agent
                    )
                    physically_ready = (
                        position_error < 0.0040
                        and alignment > 0.9999
                        and rotation_error < 0.015
                    )
                    ready_requested = predictions[agent][8] >= args.ready_threshold
                    independent_ready_stable[agent] = (
                        independent_ready_stable[agent] + 1
                        if ready_requested and physically_ready
                        else 0
                    )
                    if ready_requested and not physically_ready:
                        interventions["invalid_ready"] += 1
                    if independent_ready_stable[agent] >= 5:
                        memory.publish_ready(
                            agent,
                            stage_id=memory.stage_id[agent],
                            value=True,
                            physically_ready=True,
                        )
                        set_collision_margins(
                            env, FRAME_NAME, contact=0.0001, rest=0.0
                        )
                        set_collision_margins(
                            env, geometry_for_agent.item, contact=0.0001, rest=-0.0040
                        )
                        event("READY_accepted_without_shared_grant", step, agent=agent)
                    elif independent_age[agent] > 1500:
                        fail(
                            f"ready_timeout:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                "position_error_m": position_error,
                                "alignment": alignment,
                                "rotation_error_rad": rotation_error,
                                "ready_score": float(predictions[agent][8]),
                                "ready_stable_steps": independent_ready_stable[agent],
                                "phase_age_steps": independent_age[agent],
                            },
                        )

                elif phase == "insert":
                    geometry_for_agent = geometries[agent]
                    metrics = insertion_metrics(env, geometry_for_agent)
                    physically_inserted = (
                        metrics["position_error_m"] < MAX_PRE_RELEASE_POSITION_ERROR_M
                        and metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                        and metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                    )
                    if physically_inserted:
                        memory.mark_inserted(
                            agent,
                            frame=step,
                            position_error_m=metrics["position_error_m"],
                            socket_axis_alignment=metrics["socket_axis_alignment"],
                            insertion_travel_m=metrics["insertion_travel_m"],
                        )
                        result["inserted_sockets"].append(
                            geometry_for_agent.target_socket
                        )
                        independent_done_stable[agent] = 0
                        event(
                            "physical_insertion_verified", step, agent=agent, **metrics
                        )
                    elif independent_age[agent] > 2500:
                        fail(
                            f"insertion_timeout:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                **metrics,
                                "phase_age_steps": independent_age[agent],
                                **grasp_retention_metrics(env, geometry_for_agent),
                            },
                        )

                elif phase == "clear":
                    geometry_for_agent = geometries[agent]
                    retained_metrics = insertion_metrics(env, geometry_for_agent)
                    retained = (
                        retained_metrics["position_error_m"]
                        < MAX_INSERTION_POSITION_ERROR_M
                        and retained_metrics["socket_axis_alignment"]
                        >= MIN_SOCKET_AXIS_ALIGNMENT
                        and retained_metrics["insertion_travel_m"]
                        > MIN_INSERTION_TRAVEL_M
                    )
                    agent_home = home_metrics()[agent]
                    physically_clear = (
                        retained
                        and agent_home["position_error_m"] < 0.012
                        and agent_home["rotation_error_rad"] < 0.10
                    )
                    done_requested = predictions[agent][9] >= args.done_threshold
                    independent_done_stable[agent] = (
                        independent_done_stable[agent] + 1
                        if done_requested and physically_clear
                        else 0
                    )
                    if done_requested and not physically_clear:
                        interventions["invalid_done"] += 1
                    if independent_done_stable[agent] >= 5:
                        memory.finish_clear(
                            agent,
                            stage_id=memory.stage_id[agent],
                            done_signal=True,
                            physically_clear=True,
                        )
                        record_release_and_retention(
                            agent, step, retained, retained_metrics
                        )
                        event(
                            "home_retreat_verified", step, agent=agent,
                            physical_evidence=agent_home,
                        )
                        event(
                            "DONE_accepted", step, agent=agent,
                            physical_evidence={
                                "retained": retained,
                                "insertion_metrics": retained_metrics,
                                "home_position_error_m": agent_home["position_error_m"],
                                "home_rotation_error_rad": agent_home["rotation_error_rad"],
                            },
                        )
                    elif independent_age[agent] > 3000:
                        fail(
                            f"clear_or_DONE_timeout:{agent}",
                            step,
                            agent=agent,
                            physical_evidence={
                                "retained": retained,
                                "insertion_metrics": retained_metrics,
                                "home_position_error_m": agent_home["position_error_m"],
                                "home_rotation_error_rad": agent_home["rotation_error_rad"],
                                "done_score": float(predictions[agent][9]),
                                "done_stable_steps": independent_done_stable[agent],
                                "phase_age_steps": independent_age[agent],
                            },
                        )

        elif memory.phase == "verify":
            final_metrics = {
                agent: insertion_metrics(env, geometries[agent]) for agent in AGENTS
            }
            final_home = home_metrics()
            seated = {
                geometries[agent].target_socket: (
                    values["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                    and values["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                    and values["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                )
                for agent, values in final_metrics.items()
            }
            all_home = all(
                values["position_error_m"] < 0.012
                and values["rotation_error_rad"] < 0.10
                for values in final_home.values()
            )
            complete = all(seated.values()) and all(memory.clear.values()) and all_home
            if not complete:
                fail(
                    "completion_physical_verification_failed",
                    step,
                    agent="team",
                    physical_evidence={
                        "seated": seated,
                        "per_agent_insertion_metrics": final_metrics,
                        "per_agent_home_metrics": final_home,
                    },
                )
            else:
                event(
                    "physical_assembly_verified",
                    step,
                    agent="team",
                    physical_evidence={
                        "seated": seated,
                        "per_agent_insertion_metrics": final_metrics,
                        "per_agent_home_metrics": final_home,
                    },
                )
                if args.coordinator == "vlm":
                    try:
                        completion_answer = vlm_client.completion(
                            current_rgb(runtime_completion_cameras)
                        )
                    except ValueError as error:
                        fail(
                            "invalid_completion_schema",
                            step,
                            agent="supervisor/runtime",
                            physical_evidence={
                                "image_frame": step,
                                "camera_count": len(runtime_completion_cameras),
                                "vlm_completion_call_count": vlm_client.completion_calls,
                                "validation_error": str(error),
                            },
                        )
                        return
                elif args.coordinator == "baseline":
                    completion_answer = vlm_off_completion_after_protocol_done()
                else:
                    completion_answer = {
                        "schema": COMPLETION_SCHEMA,
                        "socket_seated": dict.fromkeys(SOCKETS, True),
                        "all_agents_clear": True,
                        "task_complete": True,
                        "button_agent": BUTTON_AGENT,
                        "hold_agents": [
                            agent for agent in AGENTS if agent != BUTTON_AGENT
                        ],
                    }
                if not completion_answer["task_complete"]:
                    fail(
                        "completion_coordinator_rejected",
                        step,
                        agent="supervisor/runtime",
                        physical_evidence={
                            "structured_completion": completion_answer,
                            "seated": seated,
                            "per_agent_home_metrics": final_home,
                        },
                    )
                else:
                    memory.approve_completion(
                        task_complete=True,
                        button_agent=completion_answer["button_agent"],
                        image_frame=step,
                    )
                    env._chair_button_authorized = True
                    result["all_robots_clear"] = True
                    event(
                        "completion_approved",
                        step,
                        source=args.coordinator,
                        seated=seated,
                        structured_completion=completion_answer,
                    )

        elif memory.phase == "button":
            if getattr(env, "_chair_button_pressed", False):
                depth = float(base.rail_button_press_depth(env)[0, 0])
                outfeed_reference = capture_outfeed_reference(env, geometries)
                memory.mark_button_pressed(agent=BUTTON_AGENT, depth_m=depth)
                button_pressed = True
                result["button_pressed"] = True
                event("button_press_verified", step, depth_m=depth)
            elif independent_global_age > 2500:
                fail(
                    "button_timeout",
                    step,
                    agent=BUTTON_AGENT,
                    physical_evidence={
                        "button_depth_m": float(base.rail_button_press_depth(env)[0, 0]),
                        "phase_age_steps": independent_global_age,
                    },
                )

        elif memory.phase == "done" and button_pressed:
            final_home = home_metrics()
            all_home = all(
                values["position_error_m"] < 0.012
                and values["rotation_error_rad"] < 0.10
                for values in final_home.values()
            )
            if all_home and not outfeed_started:
                result["all_robots_home"] = True
                release_frame_to_prismatic_rail(env)
                outfeed_started = True
                event("all_home_outfeed_started", step)
            elif not outfeed_started and independent_global_age > 2000:
                fail(
                    "button_agent_return_home_timeout",
                    step,
                    agent=BUTTON_AGENT,
                    physical_evidence={
                        "per_agent_home_metrics": final_home,
                        "phase_age_steps": independent_global_age,
                    },
                )
            if outfeed_started:
                transport = outfeed_retention_metrics(
                    env, outfeed_reference, geometries
                )
                if transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
                    retained = all(
                        row["retained"] for row in transport["legs"].values()
                    )
                    result["outfeed_metrics"] = transport
                    result["outfeed_verified"] = retained
                    result["success"] = retained and result["all_robots_home"]
                    if not retained:
                        fail(
                            "outfeed_leg_retention_failed",
                            step,
                            agent="team",
                            physical_evidence=transport,
                        )
                    event(
                        "rollout_complete",
                        step,
                        success=result["success"],
                        physical_evidence=transport,
                    )

    try:
        policy_kwargs = {}
        if args.policy_backend == "pi05":
            policy_kwargs["checkpoints"] = None
        policy = ChairMultiAgentPolicy(
            {
                "north_left": args.north_left_port,
                "south_left": args.south_left_port,
                "south_right": args.south_right_port,
            },
            horizon=args.action_horizon,
            observation_stride=args.observation_stride,
            seed=args.seed,
            memory_dim=6 if args.memory_contract == "ready_done6" else 32,
            **policy_kwargs,
        )
        for step in range(args.max_steps):
            if video is not None:
                video.capture(env, step)
            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            predictions = None
            provenance = None
            selected_commands: dict[str, np.ndarray] = {}
            action_reason_codes: dict[str, list[str]] = {}
            raw_motion_norms: dict[str, float] = {}
            applied_motion_norms: dict[str, float] = {}
            motion_blocked: dict[str, bool] = {}
            if plan is None:
                for agent in AGENTS:
                    action[:, slices[f"{agent}_gripper"]] = 1.0
            else:
                if args.memory_contract == "ready_done6":
                    memory_values = memory.ready_done_observation(
                        masked=args.memory_bank_off
                    )
                    instructions = memory.static_dependency_instructions()
                else:
                    memory_values = memory.observation(masked=args.memory_bank_off)
                    instructions = memory.instructions()
                latest_instructions = dict(instructions)
                images = {
                    "overhead": env.scene["overhead"].data.output["rgb"][0, :, :, :3]
                    .cpu()
                    .numpy(),
                    **{
                        f"{agent}_wrist": env.scene[f"{agent}_wrist"].data.output["rgb"][
                            0, :, :, :3
                        ]
                        .cpu()
                        .numpy()
                        for agent in AGENTS
                    },
                }
                joints = {
                    agent: env.scene[f"robot_{agent}"].data.joint_pos[0].cpu().tolist()
                    for agent in AGENTS
                }
                predictions = policy.select_action(
                    joints, images, memory_values, instructions
                )
                provenance = policy.action_provenance()
                memory_before_action = memory.snapshot()
                for agent in AGENTS:
                    command = predictions[agent][:7].copy()
                    reason_codes: list[str] = [
                        "gripper_probability_hysteresis_decode",
                        "signals_consumed_by_coordination_runtime_not_actuator",
                    ]
                    for command_slice, limit in ((slice(0, 3), 0.024), (slice(3, 6), 0.16)):
                        norm = float(np.linalg.norm(command[command_slice]))
                        if norm > limit:
                            command[command_slice] *= limit / norm
                            reason_codes.append(
                                "translation_norm_clamped" if command_slice.start == 0
                                else "rotation_norm_clamped"
                            )
                    quantized_gripper = -1.0 if command[6] < 0.0 else 1.0
                    if float(command[6]) != quantized_gripper:
                        reason_codes.append("gripper_binary_decode")
                    command[6] = quantized_gripper
                    raw_motion_norms[agent] = float(np.linalg.norm(command[:6]))
                    may_move = memory.owner == agent
                    if args.memory_bank_off and memory.phase == "parallel":
                        # There is no shared owner in the true Memory-OFF arm:
                        # all unfinished local policies may move concurrently.
                        may_move = not memory.done[agent]
                    if memory.phase == "button":
                        may_move = agent == BUTTON_AGENT
                    elif memory.phase == "done" and button_pressed:
                        may_move = agent == BUTTON_AGENT and not outfeed_started
                    if not may_move:
                        if float(np.linalg.norm(command[:6])) > 1.0e-5:
                            key = (
                                "peer_button_motion_blocks"
                                if memory.phase in {"button", "done"}
                                else "non_owner_motion_blocks"
                            )
                            interventions[key] += 1
                            reason_codes.append(
                                "blocked_peer_button_motion"
                                if key == "peer_button_motion_blocks"
                                else "blocked_non_owner_motion"
                            )
                        command[:6] = 0.0
                        command[6] = last_gripper[agent]
                    motion_blocked[agent] = not may_move
                    applied_motion_norms[agent] = float(np.linalg.norm(command[:6]))
                    last_gripper[agent] = float(command[6])
                    selected = predictions[agent].copy()
                    selected[:7] = command
                    phase_for_agent = memory.local_phase[agent] if args.memory_bank_off else memory.phase
                    for signal_index, (signal_name, threshold, valid_phases) in enumerate((
                        ("REQUEST", args.request_threshold, {"await_access"}),
                        ("READY", args.ready_threshold, {"stage"}),
                        ("DONE", args.done_threshold, {"clear"}),
                    ), start=7):
                        asserted = float(predictions[agent][signal_index]) >= threshold
                        owner_valid = (
                            args.memory_bank_off
                            or signal_name == "REQUEST"
                            or memory.owner == agent
                        )
                        selected[signal_index] = (
                            1.0
                            if asserted and phase_for_agent in valid_phases and owner_valid
                            else 0.0
                        )
                        if float(predictions[agent][signal_index]) != float(
                            selected[signal_index]
                        ):
                            reason_codes.append(f"{signal_name}_threshold_or_gate_decode")
                        if asserted and not owner_valid:
                            reason_codes.append(f"wrong_{signal_name}_non_owner")
                        elif asserted and phase_for_agent not in valid_phases:
                            reason_codes.append(
                                f"{'stale' if memory.done.get(agent, False) else 'premature'}_{signal_name}"
                            )
                        elif asserted:
                            reason_codes.append(f"{signal_name}_pending_physical_stability_gate")
                    selected_commands[agent] = selected
                    action_reason_codes[agent] = reason_codes or ["unchanged"]
                    action[:, slices[f"{agent}_arm"]] = torch.as_tensor(
                        command[:6], device=env.device
                    )
                    action[:, slices[f"{agent}_gripper"]] = float(command[6])

            if outfeed_started:
                drive_dynamic_frame_outfeed(env)
            _, _, terminated, truncated, _ = runner.step(action)
            if predictions is not None and provenance is not None:
                log_action_pipeline(
                    step, provenance, predictions, selected_commands,
                    action_reason_codes, memory_before_action,
                )
                monitor_dependency_intervals(step)
            if not args.memory_bank_off:
                active_agent = memory.owner
                if memory.phase in {"button", "done"} and not outfeed_started:
                    active_agent = BUTTON_AGENT
                if active_agent in AGENTS:
                    live_home = home_metrics()
                    for peer in AGENTS:
                        if peer == active_agent:
                            continue
                        values = live_home[peer]
                        violating = (
                            values["position_error_m"] >= 0.012
                            or values["rotation_error_rad"] >= 0.10
                        )
                        if violating:
                            interventions["inactive_hold_violation_steps"] += 1
                        if violating and not inactive_hold_violation_active[peer]:
                            interventions["inactive_hold_violation_events"] += 1
                            event(
                                "inactive_agent_hold_violation",
                                step,
                                agent=peer,
                                active_agent=active_agent,
                                physical_evidence=values,
                            )
                        elif not violating and inactive_hold_violation_active[peer]:
                            event(
                                "inactive_agent_hold_restored",
                                step,
                                agent=peer,
                                active_agent=active_agent,
                                physical_evidence=values,
                            )
                        inactive_hold_violation_active[peer] = violating
            if bool(torch.any(terminated | truncated)):
                fail(
                    "environment_terminated_before_success",
                    step,
                    agent="team",
                    physical_evidence={
                        "terminated": bool(torch.any(terminated)),
                        "truncated": bool(torch.any(truncated)),
                        "per_agent_home_metrics": home_metrics(),
                    },
                )
                break

            if plan is None:
                if step >= 59:
                    spatial_to_internal = scene_distance_rank_grounding(env)
                    if args.coordinator == "oracle":
                        plan = oracle_plan(env, sockets)
                        assignment_answer = oracle_assignment_target(
                            plan, spatial_to_internal
                        )
                    elif args.coordinator == "vlm":
                        try:
                            assignment_answer = vlm_client.assign(
                                current_rgb(runtime_assignment_cameras)
                            )
                        except ValueError as error:
                            fail(
                                "invalid_assignment_schema",
                                step,
                                agent="supervisor/runtime",
                                physical_evidence={
                                    "image_frame": step,
                                    "camera_count": len(runtime_assignment_cameras),
                                    "vlm_assignment_call_count": vlm_client.assignment_calls,
                                    "validation_error": str(error),
                                },
                            )
                            break
                        try:
                            plan = ground_assignment(
                                assignment_answer, spatial_to_internal
                            )
                        except ValueError as error:
                            fail(
                                "invalid_assignment_grounding",
                                step,
                                agent="supervisor/runtime",
                                physical_evidence={
                                    "image_frame": step,
                                    "camera_count": len(runtime_assignment_cameras),
                                    "grounded_leg_count": len(spatial_to_internal),
                                    "spatial_to_internal": spatial_to_internal,
                                    "validation_error": str(error),
                                },
                            )
                            break
                    else:
                        assignment_answer = VLM_OFF_ASSIGNMENT
                        try:
                            plan = ground_assignment(
                                assignment_answer, spatial_to_internal
                            )
                        except ValueError as error:
                            fail(
                                "invalid_assignment_grounding",
                                step,
                                agent="supervisor/runtime",
                                physical_evidence={
                                    "image_frame": step,
                                    "camera_count": 0,
                                    "grounded_leg_count": len(spatial_to_internal),
                                    "spatial_to_internal": spatial_to_internal,
                                    "validation_error": str(error),
                                },
                            )
                            break
                    spawn_record = getattr(env, "_dynamic_group_spawn_record", {})
                    feasibility = authored_plan_feasibility(plan, spawn_record, LEGS)
                    event(
                        "assignment_for_motor_eval",
                        step,
                        source=args.coordinator,
                        image_frame=step,
                        camera_count=len(runtime_assignment_cameras) if args.coordinator == "vlm" else 0,
                        structured_assignment=assignment_answer,
                        plan=plan.to_dict(),
                    )
                    event(
                        "target_grounding_verified",
                        step,
                        source=args.coordinator,
                        grounded_leg_count=len(spatial_to_internal),
                        spatial_to_internal=spatial_to_internal,
                        plan=plan.to_dict(),
                    )
                    if not feasibility["valid_spawn_scenario"]:
                        event(
                            "plan_feasibility_rejected",
                            step,
                            source=args.coordinator,
                            reason="invalid_spawn_scenario",
                            plan_feasibility=feasibility,
                        )
                        fail(
                            "invalid_spawn_scenario",
                            step,
                            agent="supervisor/runtime",
                            physical_evidence=feasibility,
                        )
                        break
                    if not feasibility["authored_reachability_feasible"]:
                        event(
                            "plan_feasibility_rejected",
                            step,
                            source=args.coordinator,
                            reason="physically_infeasible_plan",
                            plan_feasibility=feasibility,
                        )
                        fail(
                            "physically_infeasible_plan",
                            step,
                            agent="supervisor/runtime",
                            physical_evidence=feasibility,
                        )
                        break
                    event(
                        "plan_feasibility_verified",
                        step,
                        source=args.coordinator,
                        plan_feasibility=feasibility,
                    )
                    memory.start(
                        plan,
                        image_frame=step,
                        spatial_to_internal=spatial_to_internal,
                    )
                    latest_instructions = (
                        memory.static_dependency_instructions()
                        if args.memory_contract == "ready_done6"
                        else memory.instructions()
                    )
                continue

            if args.memory_bank_off:
                process_independent_runtime(step, predictions)
                event(
                    "control",
                    step,
                    discrete={
                        agent: predictions[agent][7:10].astype(float).tolist()
                        for agent in AGENTS
                    },
                    raw_motion_norms=raw_motion_norms,
                    applied_motion_norms=applied_motion_norms,
                    motion_blocked=motion_blocked,
                )
                if result["failure"] is not None or result["success"]:
                    break
                continue

            current_key = (memory.phase, memory.stage_id, button_pressed, outfeed_started)
            if current_key == logical_key:
                logical_age += 1
            else:
                logical_key, logical_age = current_key, 1

            if memory.phase == "await_access":
                observed_stage = memory.stage_id
                for agent in AGENTS:
                    if predictions[agent][7] >= args.request_threshold:
                        memory.request_access(agent, stage_id=observed_stage, value=True)
                owner = memory.arbitrate()
                if owner is not None:
                    geometry = build_job_geometry(env, plan, owner, sockets)
                    geometries[owner] = geometry
                    pick_start_z = float(env.scene[geometry.item].data.root_pos_w[0, 2])
                    ready_stable = done_stable = 0
                    event(
                        "access_granted",
                        step,
                        agent=owner,
                        source_leg=geometry.source_leg,
                        target_socket=geometry.target_socket,
                    )
                    start_dependency_interval(owner, step)
                elif logical_age > 500:
                    fail(
                        "no_valid_REQUEST_within_500_steps",
                        step,
                        agent="team",
                        physical_evidence={
                            "request_scores": {
                                agent: float(predictions[agent][7]) for agent in AGENTS
                            },
                            "phase_age_steps": logical_age,
                            "per_agent_home_metrics": home_metrics(),
                        },
                    )

            elif memory.phase == "pick":
                leg = env.scene[geometry.item]
                fingers = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, -2:]
                tcp_position, _ = tool_pose(env, geometry.agent)
                approach_error = float(torch.linalg.vector_norm(
                    tcp_position - geometry.grasp_pos
                ))
                if (
                    not approach_verified[geometry.agent]
                    and approach_error <= APPROACH_DIAGNOSTIC_TOLERANCE_M
                ):
                    approach_verified[geometry.agent] = True
                    event(
                        "physical_approach_verified",
                        step,
                        agent=geometry.agent,
                        grasp_target_position_error_m=approach_error,
                        approach_tolerance_m=APPROACH_DIAGNOSTIC_TOLERANCE_M,
                    )
                lift = float(leg.data.root_pos_w[0, 2]) - float(pick_start_z)
                bilateral_aperture = bool(
                    float(torch.min(fingers)) > 0.003
                    and float(torch.max(fingers)) < 0.034
                )
                if lift >= 0.10 and bilateral_aperture:
                    measure_leg_in_tool(env, geometry)
                    geometry.grasp_reference_pos = geometry.leg_in_tool_pos.clone()
                    geometry.grasp_reference_quat = geometry.leg_in_tool_quat.clone()
                    geometry.measured_pick_pos = leg.data.root_pos_w.clone()
                    geometry.measured_pick_quat = leg.data.root_quat_w.clone()
                    memory.mark_grasped(
                        geometry.agent,
                        bilateral_finger_contact=True,
                        lifted=True,
                    )
                    event("physical_grasp_verified", step, agent=geometry.agent, lift_m=lift)
                elif logical_age > 4000:
                    fail(
                        f"pick_timeout:{geometry.agent}",
                        step,
                        agent=geometry.agent,
                        physical_evidence={
                            "approach_verified": approach_verified[geometry.agent],
                            "grasp_target_position_error_m": approach_error,
                            "approach_tolerance_m": APPROACH_DIAGNOSTIC_TOLERANCE_M,
                            "lift_m": lift,
                            "bilateral_aperture": bilateral_aperture,
                            "phase_age_steps": logical_age,
                            **grasp_retention_metrics(env, geometry),
                        },
                    )

            elif memory.phase == "carry":
                position_error, alignment, rotation_error = preinsert_metrics(env, geometry)
                at_preinsert = (
                    position_error < 0.0040
                    and alignment > 0.9999
                    and rotation_error < 0.015
                )
                if at_preinsert:
                    memory.begin_stage(geometry.agent, at_preinsert=True)
                    ready_stable = 0
                    event(
                        "physical_preinsert_verified",
                        step,
                        agent=geometry.agent,
                        position_error_m=position_error,
                        alignment=alignment,
                        rotation_error_rad=rotation_error,
                    )
                elif logical_age > 5000:
                    fail(
                        f"carry_timeout:{geometry.agent}",
                        step,
                        agent=geometry.agent,
                        physical_evidence={
                            "position_error_m": position_error,
                            "alignment": alignment,
                            "rotation_error_rad": rotation_error,
                            "phase_age_steps": logical_age,
                            **grasp_retention_metrics(env, geometry),
                        },
                    )

            elif memory.phase == "stage":
                position_error, alignment, rotation_error = preinsert_metrics(env, geometry)
                physically_ready = (
                    position_error < 0.0040
                    and alignment > 0.9999
                    and rotation_error < 0.015
                )
                ready_requested = predictions[geometry.agent][8] >= args.ready_threshold
                ready_stable = ready_stable + 1 if ready_requested and physically_ready else 0
                if ready_requested and not physically_ready:
                    interventions["invalid_ready"] += 1
                if ready_stable >= 5:
                    memory.publish_ready(
                        geometry.agent,
                        stage_id=memory.stage_id,
                        value=True,
                        physically_ready=True,
                    )
                    memory.grant_insert()
                    set_collision_margins(env, FRAME_NAME, contact=0.0001, rest=0.0)
                    set_collision_margins(
                        env, geometry.item, contact=0.0001, rest=-0.0040
                    )
                    event("READY_accepted", step, agent=geometry.agent)
                elif logical_age > 1500:
                    fail(
                        f"ready_timeout:{geometry.agent}",
                        step,
                        agent=geometry.agent,
                        physical_evidence={
                            "position_error_m": position_error,
                            "alignment": alignment,
                            "rotation_error_rad": rotation_error,
                            "ready_score": float(predictions[geometry.agent][8]),
                            "ready_stable_steps": ready_stable,
                            "phase_age_steps": logical_age,
                            "per_agent_home_metrics": home_metrics(),
                        },
                    )

            elif memory.phase == "insert":
                metrics = insertion_metrics(env, geometry)
                physically_inserted = (
                    metrics["position_error_m"] < MAX_PRE_RELEASE_POSITION_ERROR_M
                    and metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                    and metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                )
                if physically_inserted:
                    memory.mark_inserted(
                        geometry.agent,
                        frame=step,
                        position_error_m=metrics["position_error_m"],
                        socket_axis_alignment=metrics["socket_axis_alignment"],
                        insertion_travel_m=metrics["insertion_travel_m"],
                    )
                    result["inserted_sockets"].append(geometry.target_socket)
                    done_stable = 0
                    event("physical_insertion_verified", step, agent=geometry.agent, **metrics)
                elif logical_age > 2500:
                    fail(
                        f"insertion_timeout:{geometry.agent}",
                        step,
                        agent=geometry.agent,
                        physical_evidence={
                            **metrics,
                            "phase_age_steps": logical_age,
                            **grasp_retention_metrics(env, geometry),
                        },
                    )

            elif memory.phase == "clear":
                retained_metrics = insertion_metrics(env, geometry)
                retained = (
                    retained_metrics["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                    and retained_metrics["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                    and retained_metrics["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                )
                agent_home = home_metrics()[geometry.agent]
                physically_clear = (
                    retained
                    and agent_home["position_error_m"] < 0.012
                    and agent_home["rotation_error_rad"] < 0.10
                )
                done_requested = predictions[geometry.agent][9] >= args.done_threshold
                done_stable = done_stable + 1 if done_requested and physically_clear else 0
                if done_requested and not physically_clear:
                    interventions["invalid_done"] += 1
                if done_stable >= 5:
                    finished_agent = geometry.agent
                    memory.finish_clear(
                        finished_agent,
                        stage_id=memory.stage_id,
                        done_signal=True,
                        physically_clear=True,
                    )
                    record_release_and_retention(
                        finished_agent, step, retained, retained_metrics
                    )
                    event(
                        "home_retreat_verified", step, agent=finished_agent,
                        physical_evidence=agent_home,
                    )
                    event(
                        "DONE_accepted", step, agent=finished_agent,
                        physical_evidence={
                            "retained": retained,
                            "insertion_metrics": retained_metrics,
                            "home_position_error_m": agent_home["position_error_m"],
                            "home_rotation_error_rad": agent_home["rotation_error_rad"],
                        },
                    )
                    geometry = None
                    ready_stable = done_stable = 0
                elif logical_age > 3000:
                    fail(
                        f"clear_or_DONE_timeout:{geometry.agent}",
                        step,
                        agent=geometry.agent,
                        physical_evidence={
                            "retained": retained,
                            "insertion_metrics": retained_metrics,
                            "home_position_error_m": agent_home["position_error_m"],
                            "home_rotation_error_rad": agent_home["rotation_error_rad"],
                            "done_score": float(predictions[geometry.agent][9]),
                            "done_stable_steps": done_stable,
                            "phase_age_steps": logical_age,
                        },
                    )

            elif memory.phase == "verify":
                final_metrics = {
                    agent: insertion_metrics(env, geometries[agent]) for agent in AGENTS
                }
                final_home = home_metrics()
                seated = {
                    geometries[agent].target_socket: (
                        values["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
                        and values["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
                        and values["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
                    )
                    for agent, values in final_metrics.items()
                }
                all_home = all(
                    values["position_error_m"] < 0.012
                    and values["rotation_error_rad"] < 0.10
                    for values in final_home.values()
                )
                complete = all(seated.values()) and all(memory.clear.values()) and all_home
                if not complete:
                    fail(
                        "completion_physical_verification_failed",
                        step,
                        agent="team",
                        physical_evidence={
                            "seated": seated,
                            "per_agent_insertion_metrics": final_metrics,
                            "per_agent_home_metrics": final_home,
                        },
                    )
                else:
                    event(
                        "physical_assembly_verified",
                        step,
                        agent="team",
                        physical_evidence={
                            "seated": seated,
                            "per_agent_insertion_metrics": final_metrics,
                            "per_agent_home_metrics": final_home,
                        },
                    )
                    if args.coordinator == "vlm":
                        try:
                            completion_answer = vlm_client.completion(
                                current_rgb(runtime_completion_cameras)
                            )
                        except ValueError as error:
                            fail(
                                "invalid_completion_schema",
                                step,
                                agent="supervisor/runtime",
                                physical_evidence={
                                    "image_frame": step,
                                    "camera_count": len(runtime_completion_cameras),
                                    "vlm_completion_call_count": vlm_client.completion_calls,
                                    "validation_error": str(error),
                                },
                            )
                            break
                    elif args.coordinator == "baseline":
                        completion_answer = vlm_off_completion_after_protocol_done()
                    else:
                        completion_answer = {
                            "schema": COMPLETION_SCHEMA,
                            "socket_seated": dict.fromkeys(SOCKETS, True),
                            "all_agents_clear": True,
                            "task_complete": True,
                            "button_agent": BUTTON_AGENT,
                            "hold_agents": [
                                agent for agent in AGENTS if agent != BUTTON_AGENT
                            ],
                        }
                    if not completion_answer["task_complete"]:
                        fail(
                            "completion_coordinator_rejected",
                            step,
                            agent="supervisor/runtime",
                            physical_evidence={
                                "structured_completion": completion_answer,
                                "seated": seated,
                                "per_agent_home_metrics": final_home,
                            },
                        )
                    else:
                        memory.approve_completion(
                            task_complete=True,
                            button_agent=completion_answer["button_agent"],
                            image_frame=step,
                        )
                        env._chair_button_authorized = True
                        result["all_robots_clear"] = True
                        event(
                            "completion_approved",
                            step,
                            source=args.coordinator,
                            seated=seated,
                            structured_completion=completion_answer,
                        )

            elif memory.phase == "button":
                if getattr(env, "_chair_button_pressed", False):
                    depth = float(base.rail_button_press_depth(env)[0, 0])
                    outfeed_reference = capture_outfeed_reference(env, geometries)
                    memory.mark_button_pressed(agent=BUTTON_AGENT, depth_m=depth)
                    button_pressed = True
                    result["button_pressed"] = True
                    event("button_press_verified", step, depth_m=depth)
                elif logical_age > 2500:
                    fail(
                        "button_timeout",
                        step,
                        agent=BUTTON_AGENT,
                        physical_evidence={
                            "button_depth_m": float(base.rail_button_press_depth(env)[0, 0]),
                            "phase_age_steps": logical_age,
                        },
                    )

            elif memory.phase == "done" and button_pressed:
                final_home = home_metrics()
                all_home = all(
                    values["position_error_m"] < 0.012
                    and values["rotation_error_rad"] < 0.10
                    for values in final_home.values()
                )
                if all_home and not outfeed_started:
                    result["all_robots_home"] = True
                    release_frame_to_prismatic_rail(env)
                    outfeed_started = True
                    event("all_home_outfeed_started", step)
                elif not outfeed_started and logical_age > 2000:
                    fail(
                        "button_agent_return_home_timeout",
                        step,
                        agent=BUTTON_AGENT,
                        physical_evidence={
                            "per_agent_home_metrics": final_home,
                            "phase_age_steps": logical_age,
                        },
                    )
                if outfeed_started:
                    transport = outfeed_retention_metrics(env, outfeed_reference, geometries)
                    if transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
                        retained = all(row["retained"] for row in transport["legs"].values())
                        result["outfeed_metrics"] = transport
                        result["outfeed_verified"] = retained
                        result["success"] = retained and result["all_robots_home"]
                        if not retained:
                            fail(
                                "outfeed_leg_retention_failed",
                                step,
                                agent="team",
                                physical_evidence=transport,
                            )
                        event(
                            "rollout_complete",
                            step,
                            success=result["success"],
                            physical_evidence=transport,
                        )
                        break

            event(
                "control",
                step,
                discrete={
                    agent: predictions[agent][7:10].astype(float).tolist()
                    for agent in AGENTS
                },
                raw_motion_norms=raw_motion_norms,
                applied_motion_norms=applied_motion_norms,
                motion_blocked=motion_blocked,
            )
            if result["failure"] is not None:
                break
        else:
            fail(
                "max_steps_exceeded",
                args.max_steps,
                agent="team",
                physical_evidence={
                    "max_steps": args.max_steps,
                    "per_agent_home_metrics": home_metrics(),
                },
            )
    except Exception as error:
        result["failure"] = f"runtime_error:{type(error).__name__}:{error}"
        try:
            event(
                "failure",
                step if "step" in locals() else 0,
                agent="supervisor/runtime",
                reason=result["failure"],
                physical_evidence={
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                },
            )
        except Exception:
            pass
        traceback.print_exc()
    finally:
        result["steps"] = min(step + 1, args.max_steps) if "step" in locals() else 0
        result["policy_calls"] = policy.call_index if policy is not None else 0
        result["vlm_assignment_calls"] = (
            vlm_client.assignment_calls if vlm_client is not None else 0
        )
        result["vlm_completion_calls"] = (
            vlm_client.completion_calls if vlm_client is not None else 0
        )
        result["interventions"] = interventions
        result["final_memory"] = memory.snapshot()
        result["final_home_pose_metrics"] = home_metrics()
        result["spawn"] = getattr(env, "_dynamic_group_spawn_record", {})
        trace.close()
        diagnostic_events.close()
        action_pipeline.close()
        if video is not None:
            video.close()
        if policy is not None:
            policy.close()
        diagnosis = write_episode_diagnosis(
            output,
            result,
            metadata={
                "model": args.evaluation_model,
                "checkpoint": args.evaluation_checkpoint,
                "condition": args.evaluation_condition,
            },
        )
        result["diagnostic_full_task_success"] = diagnosis["full_task_success"]
        (output / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print("CHAIR_LEARNED_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    if not result["success"]:
        raise RuntimeError(f"Chair learned rollout failed: {result['failure']}")


def replay_episode(env, runner, output: Path) -> None:
    """Replay every stored 50 Hz native EE action exactly once."""

    if args.replay_episode is None:
        raise ValueError("--mode replay requires --replay-episode")
    if args.replay_hold_steps <= 0:
        raise ValueError("--replay-hold-steps must be positive")
    source = args.replay_episode.expanduser().resolve()
    metadata = json.loads((source / "episode.json").read_text())
    rows = [
        json.loads(line)
        for line in (source / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Replay episode has no recorded frames")
    if metadata.get("spawn_seed") != args.seed:
        raise ValueError(
            f"Replay seed {args.seed} does not match source {metadata.get('spawn_seed')}"
        )
    if metadata.get("native_ee_execution") is not True:
        raise ValueError("Replay requires a native EE source episode")
    if metadata.get("action_representation") != (
        "robot_base_relative_xyz_axis_angle_plus_gripper_REQUEST_READY_DONE_50hz"
    ):
        raise ValueError("Replay source has the wrong action representation")
    if any(
        second["control_step"] - first["control_step"] != args.replay_hold_steps
        for first, second in zip(rows, rows[1:])
    ):
        raise ValueError("Recorded sample spacing does not match replay hold steps")

    output.mkdir(parents=True, exist_ok=False)
    plan = TaskPlan.from_dict(metadata["oracle_plan"])
    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    slices = action_slices(env)
    open_action = torch.zeros(
        (1, env.action_manager.total_action_dim), device=env.device
    )
    for agent in AGENTS:
        open_action[:, slices[f"{agent}_gripper"]] = 1.0
    for _ in range(rows[0]["control_step"]):
        runner.step(open_action)

    geometries = {
        agent: build_job_geometry(env, plan, agent, sockets) for agent in AGENTS
    }
    initial_joints = {
        agent: env.scene[f"robot_{agent}"].data.joint_pos[0].clone()
        for agent in AGENTS
    }
    max_joint_motion = dict.fromkeys(AGENTS, 0.0)
    max_joint_error = dict.fromkeys(AGENTS, 0.0)
    max_object_position_error = dict.fromkeys(("frame", *LEGS), 0.0)
    configured_insert_agents: set[str] = set()
    terminated_early = False
    max_button_depth = 0.0
    replay_outfeed_reference = None
    replay_pre_outfeed_metrics = None
    home_targets = {
        agent: tuple(value.clone() for value in tool_pose(env, agent))
        for agent in AGENTS
    }

    if args.vlm_diagonal_camera_audit:
        camera_sources = dict(VLM_DIAGONAL_CAMERA_SOURCES)
    elif not args.no_record:
        camera_sources = {
            camera: camera for camera in tuple(metadata["video_cameras"])
        }
    else:
        camera_sources = {}
    videos = {}

    def record_video(alias: str, sensor_name: str, frame_index: int) -> None:
        import av

        pixels = ChairEpisodeRecorder._rgb(env, sensor_name)
        if alias not in videos:
            container = av.open(str(output / f"{alias}.mp4"), mode="w")
            stream = container.add_stream("libx264", rate=metadata["camera_fps"])
            stream.width, stream.height = pixels.shape[1], pixels.shape[0]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            videos[alias] = (container, stream)
        container, stream = videos[alias]
        video_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        video_frame.pts = frame_index
        for packet in stream.encode(video_frame):
            container.mux(packet)

    try:
        previous_camera_frame = None
        outfeed_released = False
        for row_index, row in enumerate(rows):
            action = torch.zeros(
                (1, env.action_manager.total_action_dim), device=env.device
            )
            for agent in AGENTS:
                saved = torch.tensor(
                    row["agents"][agent]["action"],
                    dtype=torch.float32,
                    device=env.device,
                )
                if saved.shape != (10,) or not bool(torch.all(torch.isfinite(saved))):
                    raise ValueError(f"Invalid {agent} action at replay row {row_index}")
                action[:, slices[f"{agent}_arm"]] = saved[:6]
                action[:, slices[f"{agent}_gripper"]] = saved[6:7]

                current_joints = env.scene[f"robot_{agent}"].data.joint_pos[0]
                source_joints = torch.tensor(
                    row["agents"][agent]["state"][:9],
                    dtype=torch.float32,
                    device=env.device,
                )
                max_joint_error[agent] = max(
                    max_joint_error[agent],
                    float(torch.linalg.vector_norm(current_joints - source_joints)),
                )
                max_joint_motion[agent] = max(
                    max_joint_motion[agent],
                    float(
                        torch.linalg.vector_norm(
                            current_joints - initial_joints[agent]
                        )
                    ),
                )

            for member_index in range(4):
                key = "frame" if member_index == 0 else LEGS[member_index - 1]
                item_name = base._dynamic_group_member_name(0, member_index)
                current_position = env.scene[item_name].data.root_pos_w[0]
                source_position = torch.tensor(
                    row["objects"][key][:3], dtype=torch.float32, device=env.device
                )
                max_object_position_error[key] = max(
                    max_object_position_error[key],
                    float(torch.linalg.vector_norm(current_position - source_position)),
                )

            owner = row["memory_snapshot"].get("owner")
            if row["phase"] == "insert" and owner not in configured_insert_agents:
                geometry = geometries[owner]
                set_collision_margins(env, FRAME_NAME, contact=0.0001, rest=0.0)
                set_collision_margins(
                    env, geometry.item, contact=0.0001, rest=-0.0040
                )
                configured_insert_agents.add(owner)
            if row["phase"] == "button":
                env._chair_button_authorized = True

            controller_phase = row.get("controller_phase")
            if controller_phase == "OUTFIELD_VERIFY":
                if not outfeed_released:
                    replay_pre_outfeed_metrics = {
                        agent: insertion_metrics(env, geometry)
                        for agent, geometry in geometries.items()
                    }
                    replay_outfeed_reference = capture_outfeed_reference(
                        env, geometries
                    )
                    release_frame_to_prismatic_rail(env)
                    outfeed_released = True
                drive_dynamic_frame_outfeed(env)

            camera_frame = row.get("camera_frame")
            if camera_sources and camera_frame != previous_camera_frame:
                for alias, sensor_name in camera_sources.items():
                    record_video(alias, sensor_name, int(camera_frame))
                previous_camera_frame = camera_frame
            for _ in range(args.replay_hold_steps):
                _, _, terminated, truncated, _ = runner.step(action)
                max_button_depth = max(
                    max_button_depth,
                    float(base.rail_button_press_depth(env)[0, 0]),
                )
                if bool(torch.any(terminated | truncated)):
                    terminated_early = True
                    break
            if terminated_early:
                break
            if row_index % 100 == 0:
                print(
                    f"CHAIR_REPLAY row={row_index}/{len(rows)} phase={row['phase']}",
                    flush=True,
                )
    finally:
        for container, stream in videos.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()

    final_metrics = replay_pre_outfeed_metrics or {
        agent: insertion_metrics(env, geometry)
        for agent, geometry in geometries.items()
    }
    seated = {
        agent: (
            values["position_error_m"] < MAX_INSERTION_POSITION_ERROR_M
            and values["socket_axis_alignment"] >= MIN_SOCKET_AXIS_ALIGNMENT
            and values["insertion_travel_m"] > MIN_INSERTION_TRAVEL_M
        )
        for agent, values in final_metrics.items()
    }
    button_depth = float(base.rail_button_press_depth(env)[0, 0])
    final_home_metrics = home_pose_metrics(env, home_targets)
    all_robots_home = all(
        values["position_error_m"] < 0.012
        and values["rotation_error_rad"] < 0.10
        for values in final_home_metrics.values()
    )
    outfeed = (
        outfeed_retention_metrics(env, replay_outfeed_reference, geometries)
        if replay_outfeed_reference is not None
        else None
    )
    outfeed_verified = bool(
        outfeed is not None
        and outfeed["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M
        and all(value["retained"] for value in outfeed["legs"].values())
    )
    physical_success = bool(
        not terminated_early
        and all(seated.values())
        and max_button_depth >= 0.010
        and all_robots_home
        and outfeed_verified
    )
    report = {
        "schema": "chair_recorded_ee_sample_hold_replay_v1",
        "source": str(source),
        "spawn_seed": args.seed,
        "controller": "recorded_robot_base_relative_ee_axis_angle",
        "stored_hz": metadata["dataset_fps"],
        "camera_hz": metadata["camera_fps"],
        "environment_hz": metadata["control_fps"],
        "hold_steps": args.replay_hold_steps,
        "camera_contract": (
            "diagnostic_four_fixed_diagonal_v1"
            if args.vlm_diagonal_camera_audit
            else "source_episode"
        ),
        "camera_sources": camera_sources,
        "camera_geometry": getattr(
            env, "_chair_vlm_diagonal_camera_geometry", None
        ),
        "dataset_modified": False,
        "stiffness_or_damping_changed": False,
        "replayed_rows": row_index + 1,
        "source_rows": len(rows),
        "replay_complete": not terminated_early and row_index + 1 == len(rows),
        "object_attachment": False,
        "object_pose_replay": False,
        "max_joint_motion_l2_rad": max_joint_motion,
        "max_joint_state_error_l2_rad": max_joint_error,
        "max_object_position_error_m": max_object_position_error,
        "final_insertion_metrics": final_metrics,
        "socket_seated": seated,
        "button_depth_m": button_depth,
        "max_button_depth_m": max_button_depth,
        "home_pose_metrics": final_home_metrics,
        "all_robots_home": all_robots_home,
        "outfeed_metrics": outfeed,
        "outfeed_verified": outfeed_verified,
        "physical_success": physical_success,
    }
    (output / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("CHAIR_REPLAY_RESULT " + json.dumps(report, sort_keys=True), flush=True)
    if not physical_success:
        raise RuntimeError("Recorded 50 Hz Chair EE replay failed physical full-cycle gates")


def inspect(env, runner, output: Path) -> None:
    import imageio.v3 as iio

    slices = action_slices(env)
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    for agent in AGENTS:
        action[:, slices[f"{agent}_gripper"]] = 1.0
    for _ in range(80):
        runner.step(action)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "action_terms": dict(
            zip(env.action_manager.active_terms, env.action_manager.action_term_dim)
        ),
        "spawn": getattr(env, "_dynamic_group_spawn_record", {}),
        "members": {
            "frame" if index == 0 else LEGS[index - 1]: env.scene[
                base._dynamic_group_member_name(0, index)
            ].data.root_state_w[0].cpu().tolist()
            for index in range(4)
        },
        "robots": {
            agent: {
                "base": env.scene[f"robot_{agent}"].data.root_state_w[0, :7]
                .cpu()
                .tolist(),
                "tcp": [value[0].cpu().tolist() for value in tool_pose(env, agent)],
            }
            for agent in AGENTS
        },
    }
    for camera in (*ASSIGNMENT_CAMERAS, *COMPLETION_CAMERAS):
        rgb = env.scene[camera].data.output["rgb"][0, :, :, :3].cpu().numpy()
        iio.imwrite(output / f"seed_{args.seed}_{camera}.png", rgb)
    (output / f"seed_{args.seed}_inspection.json").write_text(
        json.dumps(report, indent=2)
    )
    print("CHAIR_INSPECTION " + json.dumps(report, sort_keys=True), flush=True)


def render_articulation_audit(env, runner, output: Path) -> None:
    """Prove that Panda physics motion is visible in the recorded RGB stream."""

    import imageio.v3 as iio
    from pxr import UsdGeom

    output.mkdir(parents=True, exist_ok=True)
    slices = action_slices(env)
    zero = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    for agent in AGENTS:
        zero[:, slices[f"{agent}_gripper"]] = 1.0
    for _ in range(100):
        runner.step(zero)

    agent = "north_left"
    robot = env.scene[f"robot_{agent}"]
    hand_index = robot.body_names.index("panda_hand")
    robot_root = env.sim.get_initial_stage().GetPrimAtPath(
        robot.root_physx_view.prim_paths[0]
    )
    hand_prims = [
        prim for prim in Usd.PrimRange(robot_root) if prim.GetName() == "panda_hand"
    ]
    if not hand_prims:
        raise RuntimeError(
            "Could not find a rendered panda_hand prim below the robot root"
        )
    # The Chair Franka asset contains a nested visual prim with the same base
    # name.  The articulation link is the shallowest panda_hand path.
    hand_prim = min(
        hand_prims,
        key=lambda prim: (str(prim.GetPath()).count("/"), len(str(prim.GetPath()))),
    )

    def usd_hand_position() -> np.ndarray:
        transform = UsdGeom.Xformable(hand_prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        value = transform.ExtractTranslation()
        return np.asarray((value[0], value[1], value[2]), dtype=np.float64)

    def camera_frame(camera: str) -> np.ndarray:
        env.sim.render()
        env.scene.update(env.step_dt)
        return (
            env.scene[camera]
            .data.output["rgb"][0, :, :, :3]
            .cpu()
            .numpy()
            .copy()
        )

    audit_cameras = ("external_north", "north_left_wrist")
    before_pixels = {camera: camera_frame(camera) for camera in audit_cameras}
    initial_joint = robot.data.joint_pos[0, :7].cpu().numpy().copy()
    initial_physx = robot.data.body_pos_w[0, hand_index].cpu().numpy().copy()
    initial_usd = usd_hand_position()
    current_pos, current_quat = tool_pose(env, agent)
    target = (
        current_pos + torch.tensor([[0.10, -0.13, 0.09]], device=env.device),
        current_quat.clone(),
    )
    middle_pixels = None
    for audit_step in range(300):
        action = zero.clone()
        command, _, _ = target_pose_action(env, agent, *target)
        action[:, slices[f"{agent}_arm"]] = command
        runner.step(action)
        if audit_step == 149:
            middle_pixels = {
                camera: camera_frame(camera) for camera in audit_cameras
            }
    after_pixels = {camera: camera_frame(camera) for camera in audit_cameras}
    final_joint = robot.data.joint_pos[0, :7].cpu().numpy().copy()
    final_physx = robot.data.body_pos_w[0, hand_index].cpu().numpy().copy()
    final_usd = usd_hand_position()

    camera_metrics = {}
    for camera in audit_cameras:
        iio.imwrite(output / f"render_audit_{camera}_before.png", before_pixels[camera])
        iio.imwrite(output / f"render_audit_{camera}_middle.png", middle_pixels[camera])
        iio.imwrite(output / f"render_audit_{camera}_after.png", after_pixels[camera])
        delta = np.abs(
            after_pixels[camera].astype(np.int16)
            - before_pixels[camera].astype(np.int16)
        )
        camera_metrics[camera] = {
            "mean_pixel_delta": float(delta.mean()),
            "changed_pixel_fraction": float(
                np.mean(np.max(delta, axis=2) >= 8)
            ),
        }

    report = {
        "schema": "chair_render_articulation_audit_v1",
        "agent": agent,
        "render_sync_backend": "fabric" if env.sim.cfg.use_fabric else "usd",
        "sim_device": str(env.sim.cfg.device),
        "robot_prim": str(robot_root.GetPath()),
        "render_hand_prim": str(hand_prim.GetPath()),
        "panda_hand_candidates": [str(prim.GetPath()) for prim in hand_prims],
        "joint_delta_l2_rad": float(np.linalg.norm(final_joint - initial_joint)),
        "physx_hand_delta_m": float(np.linalg.norm(final_physx - initial_physx)),
        "usd_hand_delta_m": float(np.linalg.norm(final_usd - initial_usd)),
        "physx_usd_final_error_m": float(np.linalg.norm(final_physx - final_usd)),
        "cameras": camera_metrics,
    }
    report["passed"] = bool(
        env.sim.cfg.use_fabric
        and report["joint_delta_l2_rad"] >= 0.10
        and report["physx_hand_delta_m"] >= 0.05
        and all(
            values["changed_pixel_fraction"] >= 0.01
            for values in camera_metrics.values()
        )
    )
    (output / "render_articulation_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("CHAIR_RENDER_AUDIT " + json.dumps(report, sort_keys=True), flush=True)
    if not report["passed"]:
        raise RuntimeError("Chair robot articulation render synchronization audit failed")


def audit_goal_poses(env, runner) -> None:
    """Test authored assembly poses outside demonstrations.

    Pose writes are intentionally confined to this diagnostic mode. Gravity is
    disabled so any displacement after stepping is collision depenetration,
    not a retention or controller effect.
    """

    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    plan = oracle_plan(env, sockets)
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    slices = action_slices(env)
    for robot_agent in AGENTS:
        action[:, slices[f"{robot_agent}_gripper"]] = 1.0
    stage = env.sim.get_initial_stage()
    for agent in AGENTS:
        geometry = build_job_geometry(env, plan, agent, sockets)
        item = env.scene[geometry.item]
        rigid_body_path = base._dynamic_item_rigid_body_path(item)
        body_prim = stage.GetPrimAtPath(rigid_body_path)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim).CreateDisableGravityAttr(True).Set(True)
        set_collision_margins(env, FRAME_NAME, contact=0.0001, rest=0.0)
        set_collision_margins(env, geometry.item, contact=0.0001, rest=-0.0015)
        item.write_root_pose_to_sim(torch.cat((geometry.goal_pos, geometry.goal_quat), dim=1))
        item.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
        samples = []
        for audit_step in range(101):
            if audit_step in (0, 1, 10, 100):
                samples.append(
                    {
                        "step": audit_step,
                        **insertion_metrics(env, geometry),
                    }
                )
            if audit_step < 100:
                runner.step(action)
        sweep = []
        if agent == "north_left":
            for outward_distance in np.linspace(0.030, 0.050, 6):
                for vertical_offset in np.linspace(-0.012, 0.012, 7):
                    commanded_pos = (
                        geometry.goal_pos
                        + (float(outward_distance) * geometry.radial_outward_axis).unsqueeze(0)
                        + torch.tensor(
                            [[0.0, 0.0, float(vertical_offset)]], device=env.device
                        )
                    )
                    item.write_root_pose_to_sim(
                        torch.cat((commanded_pos, geometry.goal_quat), dim=1)
                    )
                    item.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
                    for _ in range(3):
                        runner.step(action)
                    displacement = item.data.root_pos_w - commanded_pos
                    sweep.append(
                        {
                            "outward_distance_m": float(outward_distance),
                            "vertical_offset_m": float(vertical_offset),
                            "depenetration_m": float(torch.linalg.vector_norm(displacement)),
                        }
                    )
        print(
            "CHAIR_GOAL_POSE_AUDIT "
            + json.dumps(
                {"agent": agent, "samples": samples, "north_axis_sweep": sweep},
                sort_keys=True,
            ),
            flush=True,
        )


def audit_outfeed_transport(env, runner) -> None:
    """Fast physics-only audit of socket retention during rail-fixture motion.

    This is not a demonstration or dataset path: it initializes the three
    loose dynamic legs in their authored seated poses solely to test whether
    the completed geometry survives the powered outfeed.
    """

    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    plan = oracle_plan(env, sockets)
    geometries = {
        agent: build_job_geometry(env, plan, agent, sockets) for agent in AGENTS
    }
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    slices = action_slices(env)
    for agent in AGENTS:
        action[:, slices[f"{agent}_gripper"]] = 1.0
        geometry = geometries[agent]
        leg = env.scene[geometry.item]
        leg.write_root_pose_to_sim(
            torch.cat((geometry.goal_pos, geometry.goal_quat), dim=1)
        )
        leg.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    for _ in range(100):
        runner.step(action)
    reference = capture_outfeed_reference(env, geometries)
    release_frame_for_outfeed(env)
    transport = None
    for audit_step in range(200):
        drive_frame_outfeed(env)
        runner.step(action)
        transport = outfeed_retention_metrics(env, reference, geometries)
        if audit_step % 25 == 0 or transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
            print(
                "CHAIR_OUTFEED_AUDIT " + json.dumps(transport, sort_keys=True),
                flush=True,
            )
        if transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
            break
    if transport is None or transport["frame_travel_m"] < OUTFEED_MIN_TRAVEL_M:
        raise RuntimeError("Outfeed audit did not reach the required rail travel")
    if not all(row["retained"] for row in transport["legs"].values()):
        raise RuntimeError("One or more loose legs escaped the sockets during outfeed")


def audit_dynamic_outfeed_transport(env, runner) -> None:
    """Audit belt transport with a released dynamic frame and no pose writes."""

    sockets = extract_socket_geometry(
        CHAIR_ASSET_DIR, asset_scale=base.CHAIR_GROUP_ASSET_SCALE
    )
    plan = oracle_plan(env, sockets)
    geometries = {
        agent: build_job_geometry(env, plan, agent, sockets) for agent in AGENTS
    }
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    slices = action_slices(env)
    for agent in AGENTS:
        action[:, slices[f"{agent}_gripper"]] = 1.0
        geometry = geometries[agent]
        leg = env.scene[geometry.item]
        leg.write_root_pose_to_sim(
            torch.cat((geometry.goal_pos, geometry.goal_quat), dim=1)
        )
        leg.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    for _ in range(100):
        runner.step(action)
    reference = capture_outfeed_reference(env, geometries)
    release_frame_to_prismatic_rail(env)
    transport = None
    for audit_step in range(500):
        drive_dynamic_frame_outfeed(env)
        runner.step(action)
        transport = outfeed_retention_metrics(env, reference, geometries)
        if audit_step % 25 == 0 or transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
            print(
                "CHAIR_DYNAMIC_OUTFEED_AUDIT "
                + json.dumps(transport, sort_keys=True),
                flush=True,
            )
        if transport["frame_travel_m"] >= OUTFEED_MIN_TRAVEL_M:
            break
    if transport is None or transport["frame_travel_m"] < OUTFEED_MIN_TRAVEL_M:
        raise RuntimeError("Dynamic outfeed audit did not reach the required rail travel")
    if not all(row["retained"] for row in transport["legs"].values()):
        raise RuntimeError("One or more loose legs escaped during dynamic outfeed")


def main() -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = make_env_cfg(
        args.seed,
        cameras=args.enable_cameras,
        episode_seconds=max(240.0, args.max_steps / 50.0 + 5.0),
    )
    cfg.sim.device = args.device
    print(f"[chair-ee] creating environment on {cfg.sim.device}", flush=True)
    runner = gym.make(args.task, cfg=cfg)
    print("[chair-ee] environment created; resetting", flush=True)
    env = runner.unwrapped
    runner.reset(seed=args.seed)
    print("[chair-ee] reset complete; synchronizing fixture", flush=True)
    # A kinematic rigid body needs one physics synchronization before its
    # post-reset fixture pose becomes authoritative in the PhysX tensor view.
    # This warm-up is outside every demonstration and contains no task motion.
    place_frame_fixture_pose(env)
    warmup = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    warmup_slices = action_slices(env)
    for agent in AGENTS:
        warmup[:, warmup_slices[f"{agent}_gripper"]] = 1.0
    runner.step(warmup)
    print("[chair-ee] first physics step complete", flush=True)
    place_frame_fixture_pose(env)
    camera_geometry = None
    if args.enable_cameras:
        position_cameras(env)
        if args.vlm_diagonal_camera_audit:
            camera_geometry = position_vlm_diagonal_audit_cameras(env)
            env._chair_vlm_diagonal_camera_geometry = camera_geometry
            print(
                "CHAIR_VLM_DIAGONAL_CAMERA_AUDIT "
                + json.dumps(camera_geometry, sort_keys=True),
                flush=True,
            )
        for _ in range(5):
            env.sim.render()
            env.scene.update(env.step_dt)
    try:
        output = Path(args.output).expanduser().resolve()
        if args.vlm_diagonal_camera_audit:
            # This marker must exist even when the physical teacher later fails.
            # Camera-audit rollouts are diagnostic evidence only and must never
            # be mistaken for approved VLA or VLM training episodes.
            output.mkdir(parents=True, exist_ok=True)
            (output / "VLM_CAMERA_AUDIT_ONLY.json").write_text(
                json.dumps(
                    {
                        "schema": "chair_vlm_diagonal_camera_audit_only_v1",
                        "training_eligible": False,
                        "dataset_modified": False,
                        "object_pose_replay": False,
                        "stiffness_or_damping_changed": False,
                        "camera_geometry": camera_geometry,
                        "episode": str(output / args.episode_id),
                    },
                    indent=2,
                )
                + "\n"
            )
        if args.mode == "inspect":
            inspect(env, runner, output)
        elif args.mode == "render-audit":
            render_articulation_audit(env, runner, output)
        elif args.mode == "geometry-audit":
            audit_goal_poses(env, runner)
        elif args.mode == "outfeed-audit":
            audit_outfeed_transport(env, runner)
        elif args.mode == "outfeed-dynamic-audit":
            audit_dynamic_outfeed_transport(env, runner)
        elif args.mode == "replay":
            replay_episode(env, runner, output)
        elif args.mode == "learned-eval":
            run_learned_sequence(env, runner, output)
        else:
            run_sequence(env, runner, output, full=args.mode == "full")
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        print("[chair-ee] starting main", flush=True)
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
