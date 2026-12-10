#!/usr/bin/env python3
"""Native relative-EE oracle collector for the three-arm/four-leg desk task."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum, auto
import hashlib
import json
from pathlib import Path
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mode",
    choices=("inspect", "render-audit", "pilot-one", "full", "replay", "outfeed-audit", "learned-eval"),
    default="inspect",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", default="outputs/desk_assembly_ee")
parser.add_argument("--episode-id", default="pilot")
parser.add_argument("--max-steps", type=int, default=12000)
parser.add_argument("--pilot-job-index", type=int, choices=range(4), default=0)
parser.add_argument(
    "--double-agent", choices=("auto", "north_left", "south_left", "south_right"), default="auto"
)
parser.add_argument("--no-record", action="store_true")
parser.add_argument(
    "--render-sync",
    action="store_true",
    help="Load the rendering experience and cameras without writing videos.",
)
parser.add_argument("--replay-episode", type=Path)
parser.add_argument("--replay-hold-steps", type=int, default=1)
parser.add_argument(
    "--deploy-outfeed",
    action="store_true",
    help="After a successful replayed button press, run the deploy-only 0.30 m rail outfeed.",
)
parser.add_argument("--outfeed-max-steps", type=int, default=80)
parser.add_argument("--north-left-port", type=int, default=5651)
parser.add_argument("--south-left-port", type=int, default=5652)
parser.add_argument("--south-right-port", type=int, default=5653)
parser.add_argument("--policy-seed", type=int, default=42)
parser.add_argument("--action-horizon", type=int, default=8)
parser.add_argument("--ready-threshold", type=float, default=0.5)
parser.add_argument(
    "--phase-stall-limit",
    type=int,
    default=0,
    help=(
        "Fail a learned rollout when no physical milestone is recorded for this many "
        "10 Hz control steps; zero disables the diagnostic stall rule."
    ),
)
parser.add_argument("--backbone", choices=("groot", "pi05"), default="groot")
parser.add_argument("--memory-off", action="store_true", help="Zero-mask the policy-visible 6D READY/DONE vector.")
parser.add_argument(
    "--plan-json",
    type=Path,
    help="Validated, grounded TaskPlan JSON produced by the learned VLM path; omitted means fixed reference plan.",
)
parser.add_argument("--checkpoint-epoch", type=int, default=10)
parser.add_argument("--checkpoint-step", type=int, default=16340)
parser.add_argument(
    "--agent-checkpoint-manifest",
    type=Path,
    help="Optional audited per-agent checkpoint metadata for mixed latest-checkpoint evaluation.",
)
parser.add_argument("--training-seed", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.num_envs = 1
args.enable_cameras = (
    not args.no_record
    or args.render_sync
    or args.mode in {"inspect", "render-audit"}
)
launcher = AppLauncher(vars(args))
simulation_app = launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
import isaaclab.utils.math as math_utils
from isaaclab_tasks.manager_based.manipulation.PegInHole_Eash_Desk_v3 import hybrid_factory_env_cfg as base
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Easy_Desk_v3.coordinated_env_cfg import (
    OUTFEED_POSITION_DRIFT_TOLERANCE_M,
    OUTFEED_ROTATION_DRIFT_TOLERANCE_RAD,
    desk_outfeed_metrics,
    drive_desk_outfeed,
    make_env_cfg,
    position_external_cameras,
    start_desk_outfeed,
)
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Easy_Desk_v3.raw_recorder import DeskEpisodeRecorder
from isaaclab_tasks.manager_based.vla.groot.PegInHole_Easy_Desk_v3.task_contract import (
    AGENTS,
    AssemblyJob,
    HOLES,
    LEGS,
    MemoryBank,
    TaskPlan,
)


MEMBER_NAMES = [base._dynamic_group_member_name(0, index) for index in range(5)]
LEG_CENTER_LOCAL_Y = 0.325
LEG_TIP_LOCAL_Y = 0.650
SOCKET_TIP_LOCAL_Y = 0.095
TRANSFER_EXTRA_HEIGHT = 0.020
LIFT_HEIGHT = 0.220
HOLE_ROOT_LOCAL = {
    # Root targets retained only for the independent physical insertion audit.
    "hole_north_west": (0.9, -0.555, 0.4),
    "hole_north_east": (0.9, -0.555, -0.4),
    "hole_south_west": (-0.9, -0.555, 0.4),
    "hole_south_east": (-0.9, -0.555, -0.4),
}
HOLE_TIP_LOCAL = {
    hole: (values[0], SOCKET_TIP_LOCAL_Y, values[2]) for hole, values in HOLE_ROOT_LOCAL.items()
}


class Phase(Enum):
    SETTLE = auto()
    ABOVE = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    TRANSFER = auto()
    STAGE = auto()
    INSERT = auto()
    OPEN = auto()
    RETREAT = auto()
    VERIFY = auto()
    BUTTON_ABOVE = auto()
    BUTTON_PRESS = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class PilotGeometry:
    agent: str
    item: str
    hole: str
    grasp_pos: torch.Tensor
    grasp_quat: torch.Tensor
    above_pos: torch.Tensor
    goal_pos: torch.Tensor
    goal_quat: torch.Tensor
    preinsert_pos: torch.Tensor
    tip_goal_pos: torch.Tensor
    tip_preinsert_pos: torch.Tensor
    grasp_branch: str = "direct"
    insertion_roll_degrees: int = 0
    preflight_score: float = 0.0
    preflight_min_joint_margin: float = 0.0
    retreat_waypoints: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    leg_in_tool_pos: torch.Tensor | None = None
    leg_in_tool_quat: torch.Tensor | None = None
    tip_in_tool_pos: torch.Tensor | None = None
    tip_in_tool_quat: torch.Tensor | None = None
    measured_pick_pos: torch.Tensor | None = None


def action_slices(env):
    result, offset = {}, 0
    for name, dimension in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        result[name] = slice(offset, offset + dimension)
        offset += dimension
    return result


def tool_pose(env, agent):
    term = env.action_manager.get_term(f"{agent}_arm")
    robot = env.scene[term.cfg.asset_name]
    hand = robot.body_names.index("panda_hand")
    offset = torch.tensor([[0.0, 0.0, 0.107]], device=env.device)
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
    return math_utils.combine_frame_transforms(
        robot.data.body_pos_w[:, hand], robot.data.body_quat_w[:, hand], offset, identity
    )


def target_pose_action(
    env,
    agent,
    target_pos,
    target_quat,
    *,
    max_position_step=0.060,
    max_rotation_step=0.40,
):
    """Build one relative-EE command for one 10 Hz environment step."""
    term = env.action_manager.get_term(f"{agent}_arm")
    robot = env.scene[term.cfg.asset_name]
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, target_pos, target_quat
    )
    current_pos_b, current_quat_b = term._compute_frame_pose()
    dp, dr = math_utils.compute_pose_error(
        current_pos_b, current_quat_b, target_pos_b, target_quat_b, rot_error_type="axis_angle"
    )
    position_error = float(torch.linalg.vector_norm(dp))
    rotation_error = float(torch.linalg.vector_norm(dr))
    dp *= min(1.0, max_position_step / max(position_error, 1.0e-8))
    dr *= min(1.0, max_rotation_step / max(rotation_error, 1.0e-8))
    return torch.cat((dp, dr), dim=1) / term._scale, position_error, rotation_error


def set_body_kinematic(env, item_name, enabled):
    from pxr import UsdPhysics

    item = env.scene[item_name]
    prim = env.sim.get_initial_stage().GetPrimAtPath(item.root_physx_view.prim_paths[0])
    UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(bool(enabled))
    item.write_root_velocity_to_sim(torch.zeros_like(item.data.root_com_vel_w))


def set_collision_margins(env, item_name, *, contact, rest):
    from pxr import PhysxSchema, Usd, UsdPhysics

    root = env.sim.get_initial_stage().GetPrimAtPath(env.scene[item_name].root_physx_view.prim_paths[0])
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
    print(f"DESK_MARGIN item={item_name} shapes={changed} contact={contact} rest={rest}", flush=True)


def latch_inserted_leg(env, item_name):
    """Model the press fit only after physical insertion and gripper release."""
    from pxr import Usd, UsdPhysics

    stage = env.sim.get_initial_stage()
    frame = env.scene[MEMBER_NAMES[0]]
    leg = env.scene[item_name]
    reference = leg.data.root_pos_w.clone(), leg.data.root_quat_w.clone()
    frame_root = stage.GetPrimAtPath(frame.root_physx_view.prim_paths[0])
    leg_root = stage.GetPrimAtPath(leg.root_physx_view.prim_paths[0])
    frame_colliders = [p for p in Usd.PrimRange(frame_root) if p.HasAPI(UsdPhysics.CollisionAPI)]
    leg_colliders = [p for p in Usd.PrimRange(leg_root) if p.HasAPI(UsdPhysics.CollisionAPI)]
    for source, targets in ((frame_colliders, leg_colliders), (leg_colliders, frame_colliders)):
        for collider in source:
            relation = UsdPhysics.FilteredPairsAPI.Apply(collider).CreateFilteredPairsRel()
            for target in targets:
                relation.AddTarget(target.GetPath())
    set_body_kinematic(env, item_name, True)
    print(f"DESK_LATCH item={item_name} retention=kinematic_press_fit", flush=True)
    return reference


def _candidate_job_geometry(env, job, *, reverse_grasp, insertion_roll_degrees):
    agent = job.agent
    item = MEMBER_NAMES[LEGS.index(job.source_leg) + 1]
    hole = job.target_hole
    leg = env.scene[item]
    long_axis = math_utils.quat_apply(
        leg.data.root_quat_w, torch.tensor([[0.0, 1.0, 0.0]], device=env.device)
    )
    x_axis = long_axis.clone()
    x_axis[:, 2] = 0.0
    x_axis /= torch.linalg.vector_norm(x_axis, dim=1, keepdim=True)
    if reverse_grasp:
        # Same jaw contact axis, opposite wrist-roll branch.
        x_axis *= -1.0
    z_axis = torch.tensor([[0.0, 0.0, -1.0]], device=env.device)
    y_axis = torch.linalg.cross(z_axis, x_axis)
    y_axis /= torch.linalg.vector_norm(y_axis, dim=1, keepdim=True)
    rotation = torch.stack((x_axis[0], y_axis[0], z_axis[0]), dim=1).unsqueeze(0)
    grasp_quat = math_utils.quat_from_matrix(rotation)
    center_local = torch.tensor(
        [[0.0, LEG_CENTER_LOCAL_Y * base.DESK_GROUP_ASSET_SCALE, 0.0]], device=env.device
    )
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device)
    grasp_pos, _ = math_utils.combine_frame_transforms(
        leg.data.root_pos_w, leg.data.root_quat_w, center_local, identity
    )
    above_pos = grasp_pos + torch.tensor([[0.0, 0.0, 0.18]], device=env.device)

    frame = env.scene[MEMBER_NAMES[0]]
    local = torch.tensor(
        [[value * base.DESK_GROUP_ASSET_SCALE for value in HOLE_ROOT_LOCAL[hole]]], device=env.device
    )
    goal_pos, canonical_goal_quat = math_utils.combine_frame_transforms(
        frame.data.root_pos_w,
        frame.data.root_quat_w,
        local,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
    )
    roll_radians = math.radians(insertion_roll_degrees)
    local_y_roll = torch.tensor(
        [[math.cos(roll_radians / 2.0), 0.0, math.sin(roll_radians / 2.0), 0.0]],
        device=env.device,
    )
    # The leg and socket have a square cross-section.  Quarter turns about the
    # leg's longitudinal local-Y axis are physically identical insertions.
    goal_quat = math_utils.quat_mul(canonical_goal_quat, local_y_roll)
    preinsert_pos = goal_pos + torch.tensor([[0.0, 0.0, 0.10]], device=env.device)
    tip_local = torch.tensor(
        [[value * base.DESK_GROUP_ASSET_SCALE for value in HOLE_TIP_LOCAL[hole]]], device=env.device
    )
    tip_goal_pos, canonical_tip_goal_quat = math_utils.combine_frame_transforms(
        frame.data.root_pos_w, frame.data.root_quat_w, tip_local, identity
    )
    tip_goal_quat = math_utils.quat_mul(canonical_tip_goal_quat, local_y_roll)
    tip_preinsert_pos = tip_goal_pos + torch.tensor([[0.0, 0.0, 0.10]], device=env.device)
    if float(torch.linalg.vector_norm(tip_goal_quat - goal_quat)) > 1.0e-5:
        raise RuntimeError("Leg-root and virtual-tip target frames disagree")
    return PilotGeometry(
        agent, item, hole, grasp_pos, grasp_quat, above_pos, goal_pos, goal_quat, preinsert_pos,
        tip_goal_pos, tip_preinsert_pos,
        grasp_branch="reverse" if reverse_grasp else "direct",
        insertion_roll_degrees=insertion_roll_degrees,
    )


def desired_tool_for_leg(geometry, leg_pos, leg_quat):
    if geometry.leg_in_tool_pos is None:
        raise RuntimeError("Physical grasp transform has not been measured")
    inverse_quat = math_utils.quat_inv(geometry.leg_in_tool_quat)
    inverse_pos = math_utils.quat_apply(inverse_quat, -geometry.leg_in_tool_pos)
    return math_utils.combine_frame_transforms(leg_pos, leg_quat, inverse_pos, inverse_quat)


def desired_tool_for_tip(geometry, tip_pos, tip_quat):
    """Convert a desired virtual leg-tip pose into the robot TCP pose."""
    if geometry.tip_in_tool_pos is None:
        raise RuntimeError("Physical grasp-to-tip transform has not been measured")
    inverse_quat = math_utils.quat_inv(geometry.tip_in_tool_quat)
    inverse_pos = math_utils.quat_apply(inverse_quat, -geometry.tip_in_tool_pos)
    return math_utils.combine_frame_transforms(tip_pos, tip_quat, inverse_pos, inverse_quat)


def actual_leg_tip_pose(env, geometry):
    """Return the live endpoint pose of the grasped leg from its rigid body."""
    leg = env.scene[geometry.item]
    return math_utils.combine_frame_transforms(
        leg.data.root_pos_w,
        leg.data.root_quat_w,
        torch.tensor(
            [[0.0, LEG_TIP_LOCAL_Y * base.DESK_GROUP_ASSET_SCALE, 0.0]], device=env.device
        ),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
    )


def feedback_tool_for_tip(env, geometry, desired_tip_pos, desired_tip_quat):
    """Servo the real leg endpoint, compensating contact-grasp compliance.

    The measured grasp transform supplies the nominal TCP pose.  The live
    rigid-body endpoint error then corrects small slip/deflection that would
    otherwise let a cross-side insertion hit the socket rim.
    """
    nominal_pos, nominal_quat = desired_tool_for_tip(
        geometry, desired_tip_pos, desired_tip_quat
    )
    actual_pos, actual_quat = actual_leg_tip_pose(env, geometry)
    position_correction = (desired_tip_pos - actual_pos).clamp(-0.015, 0.015)
    orientation_correction = math_utils.quat_mul(desired_tip_quat, math_utils.quat_inv(actual_quat))
    corrected_quat = math_utils.quat_mul(orientation_correction, nominal_quat)
    return nominal_pos + position_correction, corrected_quat


def direct_tip_clear_waypoints(env, geometry, home_pose):
    """Retract the released gripper safely, then return its TCP home."""
    start_pos, start_quat = tool_pose(env, geometry.agent)
    home_pos, home_quat = home_pose
    waypoints = []
    if geometry.agent in {"north_left", "south_right"}:
        # These TCP poses clear reliably by lifting first, followed by a short
        # move toward their own station.
        outward = (
            torch.tensor([[0.0, 0.15, 0.0]], device=env.device)
            if geometry.agent == "north_left"
            else torch.tensor([[0.15, 0.0, 0.0]], device=env.device)
        )
        lifted_pos = start_pos + torch.tensor([[0.0, 0.0, 0.23]], device=env.device)
        clear_pos = lifted_pos + outward
        for fraction in torch.linspace(0.0, 1.0, 13, device=env.device):
            waypoints.append((torch.lerp(start_pos, lifted_pos, fraction), start_quat.clone()))
        for fraction in torch.linspace(0.0, 1.0, 9, device=env.device)[1:]:
            waypoints.append((torch.lerp(lifted_pos, clear_pos, fraction), start_quat.clone()))
    else:
        # Reverse the already-proven insertion segment first.  This avoids
        # inventing a new redundant-arm posture while the wrist is still near
        # the socket: INSERT -> high STAGE is the same collision-free path the
        # arm just executed in the opposite direction.
        high_preinsert = geometry.tip_preinsert_pos + torch.tensor(
            [[0.0, 0.0, TRANSFER_EXTRA_HEIGHT]], device=env.device
        )
        transfer_pos, transfer_quat = desired_tool_for_tip(
            geometry, high_preinsert, geometry.goal_quat
        )
        for fraction in torch.linspace(0.0, 1.0, 17, device=env.device):
            quat = math_utils.quat_slerp(
                start_quat[0], transfer_quat[0], fraction
            ).unsqueeze(0)
            waypoints.append((torch.lerp(start_pos, transfer_pos, fraction), quat))

    # CLEAR means that the agent has returned to its initial waiting pose, not
    # merely that its gripper is no longer touching the socket.  This remains
    # a native EE trajectory: no joint target or actuator parameter is used.
    def append_segment(target_pos, target_quat, count):
        segment_pos, segment_quat = waypoints[-1]
        for fraction in torch.linspace(0.0, 1.0, count, device=env.device)[1:]:
            quat = math_utils.quat_slerp(
                segment_quat[0], target_quat[0], fraction
            ).unsqueeze(0)
            waypoints.append((torch.lerp(segment_pos, target_pos, fraction), quat))

    # Unwind each arm along the collision-free Cartesian route it used to
    # enter.  Besides avoiding joint-limit stalls, this brings the redundant
    # 7-DoF posture back close to its visible initial waiting configuration.
    high_preinsert = geometry.tip_preinsert_pos + torch.tensor(
        [[0.0, 0.0, TRANSFER_EXTRA_HEIGHT]], device=env.device
    )
    transfer_pos, transfer_quat = desired_tool_for_tip(
        geometry, high_preinsert, geometry.goal_quat
    )
    append_segment(transfer_pos, transfer_quat, 17)
    append_segment(geometry.above_pos, geometry.grasp_quat, 17)
    append_segment(home_pos, home_quat, 17)
    return waypoints


def button_approach_waypoints(env, start_pose, button_center):
    """Move from north home to a top-down button pose using native EE commands."""
    start_pos, start_quat = start_pose
    # Tool z points down so the final Cartesian stroke loads the spring button
    # vertically.  This is also a much better-conditioned press posture than
    # retaining the arbitrary wrist orientation of the home configuration.
    press_quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=env.device)
    align_pos = start_pos + torch.tensor([[0.0, 0.0, 0.05]], device=env.device)
    above_pos = button_center + torch.tensor([[0.0, 0.0, 0.12]], device=env.device)
    waypoints = []
    for fraction in torch.linspace(0.0, 1.0, 17, device=env.device):
        quat = math_utils.quat_slerp(start_quat[0], press_quat[0], fraction).unsqueeze(0)
        waypoints.append((torch.lerp(start_pos, align_pos, fraction), quat))
    for fraction in torch.linspace(0.0, 1.0, 17, device=env.device)[1:]:
        waypoints.append((torch.lerp(align_pos, above_pos, fraction), press_quat.clone()))
    return waypoints, press_quat


def _preflight_grasp_branch(env, geometry):
    """Choose a reachable wrist-roll branch without changing the EE controller."""
    from isaaclab_tasks.manager_based.vla.groot.CoverObjects_FourAgents_v2.teacher_kinematics import (
        PandaKinematics,
    )
    term = env.action_manager.get_term(f"{geometry.agent}_arm")
    robot = env.scene[term.cfg.asset_name]
    base_rotation = math_utils.matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
    base_origin = robot.data.root_pos_w[0].cpu().numpy()
    seed = robot.data.joint_pos[0, term._joint_ids].cpu().numpy()

    leg = env.scene[geometry.item]
    geometry.leg_in_tool_pos, geometry.leg_in_tool_quat = math_utils.subtract_frame_transforms(
        geometry.grasp_pos, geometry.grasp_quat, leg.data.root_pos_w, leg.data.root_quat_w
    )
    leg_tip_pos, leg_tip_quat = math_utils.combine_frame_transforms(
        leg.data.root_pos_w,
        leg.data.root_quat_w,
        torch.tensor(
            [[0.0, LEG_TIP_LOCAL_Y * base.DESK_GROUP_ASSET_SCALE, 0.0]], device=env.device
        ),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
    )
    geometry.tip_in_tool_pos, geometry.tip_in_tool_quat = math_utils.subtract_frame_transforms(
        geometry.grasp_pos, geometry.grasp_quat, leg_tip_pos, leg_tip_quat
    )
    lifted_leg = leg.data.root_pos_w + torch.tensor(
        [[0.0, 0.0, LIFT_HEIGHT]], device=env.device
    )
    lift = desired_tool_for_leg(geometry, lifted_leg, leg.data.root_quat_w)
    transfer_tip = geometry.tip_preinsert_pos + torch.tensor(
        [[0.0, 0.0, TRANSFER_EXTRA_HEIGHT]], device=env.device
    )
    transfer = desired_tool_for_tip(geometry, transfer_tip, geometry.goal_quat)
    poses = (
        ("above", (geometry.above_pos, geometry.grasp_quat)),
        ("grasp", (geometry.grasp_pos, geometry.grasp_quat)),
        ("lift", lift),
        ("place_above_hole", transfer),
        ("stage", desired_tool_for_tip(geometry, geometry.tip_preinsert_pos, geometry.goal_quat)),
        ("insert", desired_tool_for_tip(geometry, geometry.tip_goal_pos, geometry.goal_quat)),
    )

    _, current_tool_quat = tool_pose(env, geometry.agent)
    _, initial_rotation_error = math_utils.compute_pose_error(
        geometry.grasp_pos,
        current_tool_quat,
        geometry.grasp_pos,
        geometry.grasp_quat,
        rot_error_type="axis_angle",
    )
    # A 180-degree-equivalent jaw pose can have a valid global IK solution yet
    # drive local DIIK into the opposite wrist limit.  Initial TCP rotation is
    # therefore the dominant branch-selection cost.
    score = 10.0 * float(torch.linalg.vector_norm(initial_rotation_error))
    kinematics = PandaKinematics()
    previous = seed.copy()
    path_margin = float("inf")
    for name, (position, quaternion) in poses:
        world_rotation = math_utils.matrix_from_quat(quaternion)[0].cpu().numpy()
        target_position = base_rotation.T @ (position[0].cpu().numpy() - base_origin)
        target_rotation = base_rotation.T @ world_rotation
        try:
            solved = kinematics.solve(target_position, target_rotation, previous, attempts=32)
        except ValueError as exc:
            raise ValueError(
                f"{name}: {exc}; base_position={target_position.tolist()}; "
                f"base_rotation={target_rotation.tolist()}"
            ) from exc
        prediction = kinematics.forward(solved)
        position_error = float(np.linalg.norm(prediction[:3, 3] - target_position))
        rotation_error = float(np.linalg.norm(prediction[:3, :3] - target_rotation))
        if position_error > 0.003 or rotation_error > 0.03:
            raise ValueError(
                f"IK residual at {name}: position={position_error:.6f}, rotation={rotation_error:.6f}"
            )
        score += 0.01 * float(np.linalg.norm(solved - previous))
        path_margin = min(path_margin, float(np.min(np.minimum(
            solved - kinematics.limits[:, 0], kinematics.limits[:, 1] - solved
        ))))
        previous = solved
    # This solver is only a reachability check and grasp-branch selector.  It
    # never writes joints or produces dataset actions.
    score += 1.0 / max(path_margin, 1.0e-3)
    geometry.preflight_score = score
    geometry.preflight_min_joint_margin = path_margin
    # The physical CLOSE phase re-measures this transform after contact.
    geometry.leg_in_tool_pos = None
    geometry.leg_in_tool_quat = None
    geometry.tip_in_tool_pos = None
    geometry.tip_in_tool_quat = None
    return geometry


def build_job_geometry(env, job):
    candidates = []
    failures = []
    for insertion_roll_degrees in (0, 90, 180, 270):
        for reverse in (False, True):
            geometry = _candidate_job_geometry(
                env,
                job,
                reverse_grasp=reverse,
                insertion_roll_degrees=insertion_roll_degrees,
            )
            geometry.grasp_branch += f"_roll_{insertion_roll_degrees}"
            print(
                f"DESK_BRANCH_PREFLIGHT agent={geometry.agent} branch={geometry.grasp_branch}",
                flush=True,
            )
            try:
                candidates.append(_preflight_grasp_branch(env, geometry))
            except Exception as exc:
                failures.append(f"{geometry.grasp_branch}: {exc}")
                print(f"DESK_BRANCH_REJECT {failures[-1]}", flush=True)
    if not candidates:
        print("DESK_BRANCH_FAILED " + "; ".join(failures), flush=True)
        raise RuntimeError(
            f"No joint-limited grasp branch for {job.agent}/{job.source_leg}/{job.target_hole}: "
            + "; ".join(failures)
        )
    # First discard branches that give up most of the available limit margin,
    # then choose the shortest continuous wrist motion.  Tiny differences in
    # margin must not force the local controller onto a 180-degree-away branch.
    maximum_margin = max(candidate.preflight_min_joint_margin for candidate in candidates)
    safe_margin = 0.5 * maximum_margin
    safe_candidates = [
        candidate for candidate in candidates
        if candidate.preflight_min_joint_margin >= safe_margin
    ]
    selected = min(
        safe_candidates,
        key=lambda candidate: (
            round(candidate.preflight_score, 2),
            candidate.insertion_roll_degrees,
            candidate.grasp_branch.startswith("reverse"),
        ),
    )
    print(
        "DESK_BRANCH " + json.dumps({
            "agent": selected.agent,
            "item": selected.item,
            "hole": selected.hole,
            "selected": selected.grasp_branch,
            "insertion_roll_degrees": selected.insertion_roll_degrees,
            "score": selected.preflight_score,
            "min_joint_margin_rad": selected.preflight_min_joint_margin,
            "feasible": [candidate.grasp_branch for candidate in candidates],
            "candidate_scores": {
                candidate.grasp_branch: {
                    "score": candidate.preflight_score,
                    "min_joint_margin_rad": candidate.preflight_min_joint_margin,
                }
                for candidate in candidates
            },
            "failures": failures,
        }),
        flush=True,
    )
    return selected


def canonical_plan(double_agent):
    if double_agent == "auto":
        double_agent = AGENTS[args.seed % len(AGENTS)]
    # Each double agent receives its two adjacent sockets in the three-sided
    # north/west/east station layout.
    north_east_agent = "south_right" if double_agent == "south_right" else "north_left"
    north_west_agent = "south_left" if double_agent == "south_left" else "north_left"
    return TaskPlan((
        AssemblyJob(north_east_agent, "leg_03", "hole_north_east"),
        AssemblyJob("south_right", "leg_02", "hole_south_east"),
        AssemblyJob("south_left", "leg_00", "hole_south_west"),
        AssemblyJob(north_west_agent, "leg_01", "hole_north_west"),
    ))


def physically_clear(env, agent):
    tcp_pos = tool_pose(env, agent)[0]
    frame = env.scene[MEMBER_NAMES[0]]
    distances = []
    for local_values in HOLE_ROOT_LOCAL.values():
        local = torch.tensor(
            [[local_values[0] * base.DESK_GROUP_ASSET_SCALE, 0.0,
              local_values[2] * base.DESK_GROUP_ASSET_SCALE]], device=env.device
        )
        hole_pos, _ = math_utils.combine_frame_transforms(
            frame.data.root_pos_w, frame.data.root_quat_w, local,
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
        )
        distances.append(float(torch.linalg.vector_norm(tcp_pos[0, :2] - hole_pos[0, :2])))
    height = float(tcp_pos[0, 2] - frame.data.root_pos_w[0, 2])
    # Once the open gripper is 18 cm above the frame it is clear of the seated
    # legs.  Planar separation provides the equivalent gate for a lower pose.
    return height >= 0.18 or (height >= 0.12 and min(distances) >= 0.20)


def run_sequence(env, runner, output, *, full):
    print(f"DESK_SEQUENCE_START full={full} max_steps={args.max_steps}", flush=True)
    slices = action_slices(env)
    memory = MemoryBank(enabled=True)
    plan = canonical_plan(args.double_agent)
    if not full and args.pilot_job_index:
        jobs = plan.jobs[args.pilot_job_index:] + plan.jobs[:args.pilot_job_index]
        plan = TaskPlan(jobs)
    # The assignment is the oracle language target, so it must be visible from
    # frame zero, including the short stationary inspect prefix.  Starting the
    # plan (and therefore physical motion) still happens after SETTLE.
    memory.prime(plan)
    recorder = None if args.no_record else DeskEpisodeRecorder(
        output / args.episode_id,
        spawn_seed=args.seed,
        episode_id=args.episode_id,
        oracle_plan=plan.to_dict(),
    )
    phase, age, stable, step = Phase.SETTLE, 0, 0, 0
    geometry = None
    fixed_targets = {}
    home_tool_poses = {
        agent: tuple(value.clone() for value in tool_pose(env, agent)) for agent in AGENTS
    }
    result = {
        "success": False,
        "inserted_holes": [],
        "all_robots_clear": False,
        "button_pressed": False,
        "outbound_executed": False,
        "diagnostic": None if full else "one_leg_physical_gate",
        "workload": list(plan.workload),
        "render_sync_backend": "fabric" if env.sim.cfg.use_fabric else "usd",
        "grasp_transport_max_position_drift_m": 0.0,
        "grasp_transport_max_rotation_drift_rad": 0.0,
        "home_return_max_position_error_m": 0.0,
        "home_return_max_rotation_error_rad": 0.0,
    }

    def transition(new_phase):
        nonlocal phase, age, stable
        print(f"DESK_PILOT phase={phase.name}->{new_phase.name} step={step}", flush=True)
        phase, age, stable = new_phase, 0, 0

    try:
        for step in range(args.max_steps):
            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            for agent in AGENTS:
                action[:, slices[f"{agent}_gripper"]] = -1.0 if geometry and agent == geometry.agent and phase in {
                    Phase.CLOSE, Phase.LIFT, Phase.TRANSFER, Phase.STAGE, Phase.INSERT
                } else 1.0
            pos_error = rot_error = 0.0
            tip_pos_error = tip_rot_error = float("inf")
            if phase in {Phase.BUTTON_ABOVE, Phase.BUTTON_PRESS}:
                if phase == Phase.BUTTON_ABOVE:
                    target = fixed_targets["button_waypoints"][fixed_targets["button_waypoint_index"]]
                else:
                    target = fixed_targets["button_press"]
                command, pos_error, rot_error = target_pose_action(env, "north_left", *target)
                action[:, slices["north_left_arm"]] = command
                action[:, slices["north_left_gripper"]] = -1.0
            elif geometry is not None and phase not in {Phase.SETTLE, Phase.DONE, Phase.FAILED}:
                leg = env.scene[geometry.item]
                if phase == Phase.ABOVE:
                    target = geometry.above_pos, geometry.grasp_quat
                elif phase in {Phase.DESCEND, Phase.CLOSE}:
                    target = geometry.grasp_pos, geometry.grasp_quat
                elif phase == Phase.LIFT:
                    target = desired_tool_for_leg(
                        geometry,
                        geometry.measured_pick_pos
                        + torch.tensor([[0.0, 0.0, LIFT_HEIGHT]], device=env.device),
                        leg.data.root_quat_w if age == 0 else fixed_targets["pick_quat"],
                    )
                elif phase == Phase.TRANSFER:
                    high_preinsert = geometry.tip_preinsert_pos + torch.tensor(
                        [[0.0, 0.0, TRANSFER_EXTRA_HEIGHT]], device=env.device
                    )
                    target = desired_tool_for_tip(geometry, high_preinsert, geometry.goal_quat)
                elif phase in {Phase.STAGE, Phase.INSERT, Phase.OPEN}:
                    tip_target = (
                        geometry.tip_goal_pos
                        if phase in {Phase.INSERT, Phase.OPEN}
                        else geometry.tip_preinsert_pos
                    )
                    target = (
                        feedback_tool_for_tip(
                            env, geometry, tip_target, geometry.goal_quat
                        )
                        if phase in {Phase.STAGE, Phase.INSERT}
                        else desired_tool_for_tip(geometry, tip_target, geometry.goal_quat)
                    )
                else:
                    waypoint_index = int(fixed_targets.get("retreat_waypoint_index", 0))
                    target = geometry.retreat_waypoints[waypoint_index]
                precision_insertion = phase in {Phase.STAGE, Phase.INSERT}
                command, pos_error, rot_error = target_pose_action(
                    env,
                    geometry.agent,
                    *target,
                    max_position_step=0.012 if precision_insertion else 0.060,
                    max_rotation_step=0.08 if precision_insertion else 0.40,
                )
                action[:, slices[f"{geometry.agent}_arm"]] = command

            # READY is a policy action, so record it against the observation
            # before applying it to the memory bank.  One stable 10 Hz sample
            # proves that the active leg is being held at pre-insertion; the
            # following sample emits the single positive READY pulse.  The
            # insertion grant still requires the second sample to remain
            # physically aligned below.
            ready = dict.fromkeys(AGENTS, False)
            emit_ready = (
                phase == Phase.STAGE
                and stable >= 1
                and not memory.ready[geometry.agent]
            )
            if emit_ready:
                ready[geometry.agent] = True
            if recorder is not None:
                recorder.capture(env, action, memory, control_step=step, ready_labels=ready)
            if emit_ready:
                memory.publish_ready(geometry.agent, stage_id=memory.stage_id, value=True)
            if step == 0:
                print("DESK_SEQUENCE_FIRST_STEP", flush=True)
            _, _, terminated, truncated, _ = runner.step(action)
            if step == 0:
                print("DESK_SEQUENCE_FIRST_STEP_DONE", flush=True)
            if bool(torch.any(terminated | truncated)):
                raise RuntimeError("Environment ended before the one-leg gate")
            if (
                geometry is not None
                and geometry.leg_in_tool_pos is not None
                and phase in {
                    Phase.LIFT,
                    Phase.TRANSFER,
                    Phase.STAGE,
                    Phase.INSERT,
                }
            ):
                tcp_pos, tcp_quat = tool_pose(env, geometry.agent)
                leg = env.scene[geometry.item]
                live_pos, live_quat = math_utils.subtract_frame_transforms(
                    tcp_pos, tcp_quat, leg.data.root_pos_w, leg.data.root_quat_w
                )
                relative_dp, relative_dr = math_utils.compute_pose_error(
                    geometry.leg_in_tool_pos,
                    geometry.leg_in_tool_quat,
                    live_pos,
                    live_quat,
                    rot_error_type="axis_angle",
                )
                relative_position_drift = float(torch.linalg.vector_norm(relative_dp))
                relative_rotation_drift = float(torch.linalg.vector_norm(relative_dr))
                result["grasp_transport_max_position_drift_m"] = max(
                    result["grasp_transport_max_position_drift_m"], relative_position_drift
                )
                result["grasp_transport_max_rotation_drift_rad"] = max(
                    result["grasp_transport_max_rotation_drift_rad"], relative_rotation_drift
                )
                if relative_position_drift > 0.020 or relative_rotation_drift > 0.25:
                    raise RuntimeError(
                        "Leg moved independently of the closed gripper: "
                        f"position={relative_position_drift:.5f}, "
                        f"rotation={relative_rotation_drift:.5f}"
                    )
            if "latch_pose" in fixed_targets and "latch_audited" not in fixed_targets:
                expected_pos, expected_quat = fixed_targets["latch_pose"]
                leg = env.scene[geometry.item]
                pose_jump = float(torch.linalg.vector_norm(leg.data.root_pos_w - expected_pos))
                _, angular_jump = math_utils.compute_pose_error(
                    expected_pos, expected_quat, leg.data.root_pos_w, leg.data.root_quat_w,
                    rot_error_type="axis_angle",
                )
                angular_jump = float(torch.linalg.vector_norm(angular_jump))
                print(f"DESK_LATCH_AUDIT position_jump={pose_jump:.6f} rotation_jump={angular_jump:.6f}", flush=True)
                if pose_jump > 0.002 or angular_jump > np.deg2rad(1.0):
                    raise RuntimeError("Press-fit latch changed the verified physical pose")
                fixed_targets["latch_audited"] = True
            age += 1
            if geometry is not None and phase in {Phase.STAGE, Phase.INSERT}:
                desired_tip = (
                    geometry.tip_preinsert_pos if phase == Phase.STAGE else geometry.tip_goal_pos
                )
                actual_tip_pos, actual_tip_quat = actual_leg_tip_pose(env, geometry)
                tip_dp, tip_dr = math_utils.compute_pose_error(
                    actual_tip_pos,
                    actual_tip_quat,
                    desired_tip,
                    geometry.goal_quat,
                    rot_error_type="axis_angle",
                )
                tip_pos_error = float(torch.linalg.vector_norm(tip_dp))
                tip_rot_error = float(torch.linalg.vector_norm(tip_dr))
            is_final_retreat_waypoint = (
                phase == Phase.RETREAT
                and geometry.retreat_waypoints
                and int(fixed_targets.get("retreat_waypoint_index", 0))
                == len(geometry.retreat_waypoints) - 1
            )
            position_tolerance = (
                # Intermediate retreat samples are only guides along a dense
                # safe Cartesian route.  The actual home sample keeps the
                # strict CLEAR threshold.
                (0.025 if is_final_retreat_waypoint else 0.055) if phase == Phase.RETREAT else
                0.040 if phase == Phase.TRANSFER else
                0.060 if phase == Phase.ABOVE else
                # A small angular error at the grasp centre is amplified at
                # the virtual leg tip.  Enter the socket only after the tip is
                # genuinely centred; the previous 15 mm / 0.10 rad gate let
                # cross-side jobs contact the rim about 30 mm above insertion.
                0.003 if phase == Phase.STAGE else 0.012
            )
            rotation_tolerance = 0.025 if phase == Phase.STAGE else 0.10
            reached = pos_error < position_tolerance and rot_error < rotation_tolerance
            if phase == Phase.STAGE:
                actual_tip_pos, _ = actual_leg_tip_pose(env, geometry)
                tip_delta = actual_tip_pos - geometry.tip_preinsert_pos
                tip_planar_error = float(torch.linalg.vector_norm(tip_delta[:, :2]))
                tip_height_error = abs(float(tip_delta[0, 2]))
                reached = (
                    tip_planar_error < 0.0015
                    and tip_height_error < 0.003
                    and tip_rot_error < 0.012
                )
            elif phase == Phase.INSERT:
                actual_tip_pos, _ = actual_leg_tip_pose(env, geometry)
                tip_delta = actual_tip_pos - geometry.tip_goal_pos
                tip_planar_error = float(torch.linalg.vector_norm(tip_delta[:, :2]))
                insertion_depth = float(
                    geometry.preinsert_pos[0, 2]
                    - env.scene[geometry.item].data.root_pos_w[0, 2]
                )
                physically_seated = (
                    insertion_depth >= 0.080
                    and tip_planar_error <= 0.006
                    and tip_rot_error <= np.deg2rad(8.0)
                )
                reached = reached or physically_seated
            if phase == Phase.RETREAT:
                # CLEAR is a Cartesian safety condition.  Do not add an
                # unrelated joint-margin objective after the object is released.
                pass
            stable = stable + 1 if reached else 0

            if phase == Phase.SETTLE and age >= 10:
                set_body_kinematic(env, MEMBER_NAMES[0], True)
                set_collision_margins(env, MEMBER_NAMES[0], contact=0.0001, rest=0.0)
                memory.start(plan)
                geometry = build_job_geometry(env, memory.job)
                print(
                    "DESK_GEOMETRY " + json.dumps({
                        "grasp": geometry.grasp_pos[0].tolist(),
                        "above": geometry.above_pos[0].tolist(),
                        "goal": geometry.goal_pos[0].tolist(),
                        "preinsert": geometry.preinsert_pos[0].tolist(),
                        "tip_goal": geometry.tip_goal_pos[0].tolist(),
                        "tip_preinsert": geometry.tip_preinsert_pos[0].tolist(),
                        "grasp_quat": geometry.grasp_quat[0].tolist(),
                        "goal_quat": geometry.goal_quat[0].tolist(),
                    }), flush=True,
                )
                transition(Phase.ABOVE)
            elif phase == Phase.ABOVE and stable >= 1:
                transition(Phase.DESCEND)
            elif phase == Phase.DESCEND and stable >= 3:
                transition(Phase.CLOSE)
            elif phase == Phase.CLOSE and age >= 20:
                tcp_pos, tcp_quat = tool_pose(env, geometry.agent)
                leg = env.scene[geometry.item]
                geometry.leg_in_tool_pos, geometry.leg_in_tool_quat = math_utils.subtract_frame_transforms(
                    tcp_pos, tcp_quat, leg.data.root_pos_w, leg.data.root_quat_w
                )
                leg_tip_pos, leg_tip_quat = math_utils.combine_frame_transforms(
                    leg.data.root_pos_w,
                    leg.data.root_quat_w,
                    torch.tensor(
                        [[0.0, LEG_TIP_LOCAL_Y * base.DESK_GROUP_ASSET_SCALE, 0.0]], device=env.device
                    ),
                    torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
                )
                geometry.tip_in_tool_pos, geometry.tip_in_tool_quat = math_utils.subtract_frame_transforms(
                    tcp_pos, tcp_quat, leg_tip_pos, leg_tip_quat
                )
                geometry.measured_pick_pos = leg.data.root_pos_w.clone()
                fixed_targets["pick_quat"] = leg.data.root_quat_w.clone()
                fingers = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, -2:]
                print(f"DESK_GRASP fingers={fingers.tolist()} relative={geometry.leg_in_tool_pos.tolist()}", flush=True)
                transition(Phase.LIFT)
            elif phase == Phase.LIFT and stable >= 3:
                lift = float(env.scene[geometry.item].data.root_pos_w[0, 2] - geometry.measured_pick_pos[0, 2])
                print(f"DESK_LIFT measured_m={lift:.5f}", flush=True)
                transition(Phase.TRANSFER if lift >= 0.10 else Phase.FAILED)
            elif phase == Phase.TRANSFER and stable >= 4:
                memory.begin_stage()
                transition(Phase.STAGE)
            elif phase == Phase.STAGE and stable >= 2:
                print(
                    f"DESK_STAGE_ALIGNED tool_position={pos_error:.6f} "
                    f"tool_rotation={rot_error:.6f} tip_position={tip_pos_error:.6f} "
                    f"tip_rotation={tip_rot_error:.6f}",
                    flush=True,
                )
                memory.grant_insert()
                set_collision_margins(env, geometry.item, contact=0.0001, rest=-0.0015)
                transition(Phase.INSERT)
            elif phase == Phase.INSERT and stable >= 6:
                leg = env.scene[geometry.item]
                _, rotation_error = math_utils.compute_pose_error(
                    leg.data.root_pos_w, leg.data.root_quat_w, geometry.goal_pos, geometry.goal_quat,
                    rot_error_type="axis_angle",
                )
                position_error = float(torch.linalg.vector_norm(leg.data.root_pos_w - geometry.goal_pos))
                angle_error = float(torch.linalg.vector_norm(rotation_error))
                depth = float(geometry.preinsert_pos[0, 2] - leg.data.root_pos_w[0, 2])
                actual_tip_pos, _ = actual_leg_tip_pose(env, geometry)
                tip_planar_error = float(torch.linalg.vector_norm(
                    (actual_tip_pos - geometry.tip_goal_pos)[:, :2]
                ))
                print(
                    f"DESK_INSERT position={position_error:.5f} rotation={angle_error:.5f} "
                    f"depth={depth:.5f} tip_planar={tip_planar_error:.5f}",
                    flush=True,
                )
                if tip_planar_error <= 0.006 and angle_error <= np.deg2rad(8.0) and depth >= 0.080:
                    # For a seated insertion, lateral tip alignment and depth
                    # are the relevant physical metrics; root 3-D distance also
                    # contains the deliberately unforced remaining seat depth.
                    memory.mark_inserted(geometry.hole, position_error_m=tip_planar_error,
                                         rotation_error_rad=angle_error, depth_m=depth)
                    result["inserted_holes"].append(geometry.hole)
                    transition(Phase.OPEN)
                else:
                    transition(Phase.FAILED)
            elif phase == Phase.OPEN and age >= 12:
                fixed_targets["latch_pose"] = latch_inserted_leg(env, geometry.item)
                geometry.retreat_waypoints = direct_tip_clear_waypoints(
                    env, geometry, home_tool_poses[geometry.agent]
                )
                fixed_targets["retreat_waypoint_index"] = 1
                transition(Phase.RETREAT)
            elif phase == Phase.RETREAT and stable >= 1:
                waypoint_index = int(fixed_targets["retreat_waypoint_index"])
                if waypoint_index + 1 < len(geometry.retreat_waypoints):
                    fixed_targets["retreat_waypoint_index"] = waypoint_index + 1
                    stable = 0
                elif stable >= 4:
                    if not physically_clear(env, geometry.agent):
                        raise RuntimeError(f"{geometry.agent} reached retreat target without physical CLEAR")
                    current_pos, current_quat = tool_pose(env, geometry.agent)
                    home_pos, home_quat = home_tool_poses[geometry.agent]
                    home_dp, home_dr = math_utils.compute_pose_error(
                        current_pos, current_quat, home_pos, home_quat,
                        rot_error_type="axis_angle",
                    )
                    home_position_error = float(torch.linalg.vector_norm(home_dp))
                    home_rotation_error = float(torch.linalg.vector_norm(home_dr))
                    if home_position_error > 0.025 or home_rotation_error > 0.10:
                        raise RuntimeError(
                            f"{geometry.agent} did not return to its EE home pose: "
                            f"position={home_position_error:.5f}, rotation={home_rotation_error:.5f}"
                        )
                    result["home_return_max_position_error_m"] = max(
                        result["home_return_max_position_error_m"], home_position_error
                    )
                    result["home_return_max_rotation_error_rad"] = max(
                        result["home_return_max_rotation_error_rad"], home_rotation_error
                    )
                    joints = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, :7]
                    print(
                        f"DESK_CLEAR agent={geometry.agent} home_position={home_position_error:.5f} "
                        f"home_rotation={home_rotation_error:.5f} joints={joints.tolist()}",
                        flush=True,
                    )
                    memory.set_clear(geometry.agent, True)
                    memory.finish_clear(geometry.agent)
                    if not full or memory.phase == "verify":
                        if not full:
                            transition(Phase.DONE)
                        else:
                            transition(Phase.VERIFY)
                    else:
                        geometry = build_job_geometry(env, memory.job)
                        fixed_targets.clear()
                        transition(Phase.ABOVE)
            elif phase == Phase.VERIFY and age >= 1:
                memory.approve_completion(all_inserted=all(memory.inserted.values()), all_clear=all(memory.clear.values()))
                env._desk_button_authorized = True
                button = env.scene["rail_button_red"]
                button_pos = button.data.root_pos_w.clone()
                center = button_pos + torch.tensor([[0.0, -0.030, 0.105]], device=env.device)
                waypoints, quat = button_approach_waypoints(
                    env, tool_pose(env, "north_left"), center
                )
                fixed_targets["button_waypoints"] = waypoints
                fixed_targets["button_waypoint_index"] = 1
                fixed_targets["button_press"] = (
                    center - torch.tensor([[0.0, 0.0, 0.025]], device=env.device), quat
                )
                transition(Phase.BUTTON_ABOVE)
            elif phase == Phase.BUTTON_ABOVE and stable >= 1:
                waypoint_index = int(fixed_targets["button_waypoint_index"])
                if waypoint_index + 1 < len(fixed_targets["button_waypoints"]):
                    fixed_targets["button_waypoint_index"] = waypoint_index + 1
                    stable = 0
                elif stable >= 4:
                    transition(Phase.BUTTON_PRESS)
            elif phase == Phase.BUTTON_PRESS and getattr(env, "_desk_button_pressed", False):
                depth = float(base.rail_button_press_depth(env)[0, 0])
                memory.mark_button_pressed(agent="north_left", depth_m=depth)
                result.update(
                    success=True,
                    all_robots_clear=all(memory.clear.values()),
                    button_pressed=True,
                )
                transition(Phase.DONE)
            phase_timeout = 280 if phase == Phase.RETREAT else 130
            if (
                phase not in {Phase.SETTLE, Phase.CLOSE, Phase.OPEN, Phase.DONE, Phase.FAILED}
                and age > phase_timeout
            ):
                tcp = tool_pose(env, geometry.agent)
                leg = env.scene[geometry.item]
                leg_tip, _ = math_utils.combine_frame_transforms(
                    leg.data.root_pos_w,
                    leg.data.root_quat_w,
                    torch.tensor(
                        [[0.0, LEG_TIP_LOCAL_Y * base.DESK_GROUP_ASSET_SCALE, 0.0]],
                        device=env.device,
                    ),
                    torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=env.device),
                )
                tip_delta = (leg_tip - geometry.tip_goal_pos)[0]
                print(f"DESK_TIMEOUT phase={phase.name} pos={pos_error:.4f} rot={rot_error:.4f} "
                      f"tcp={tcp[0][0].tolist()} leg_root={leg.data.root_pos_w[0].tolist()} "
                      f"leg_goal={geometry.goal_pos[0].tolist()} tip_delta={tip_delta.tolist()} joints="
                      f"{env.scene[f'robot_{geometry.agent}'].data.joint_pos[0].tolist()} "
                      f"retreat_waypoint={fixed_targets.get('retreat_waypoint_index')}/"
                      f"{len(geometry.retreat_waypoints) if geometry.retreat_waypoints else 0}", flush=True)
                transition(Phase.FAILED)
            if phase in {Phase.DONE, Phase.FAILED}:
                break
        result["one_leg_gate"] = (not full and phase == Phase.DONE)
        result["final_phase"] = phase.name
        result["steps"] = step + 1
        print("DESK_PILOT_RESULT " + json.dumps(result), flush=True)
        if phase != Phase.DONE or (full and not result["success"]):
            raise RuntimeError(f"Physical one-leg EE pilot failed in {phase.name}")
    except BaseException as exc:
        result["success"] = False
        result["final_phase"] = Phase.FAILED.name
        result["steps"] = step + 1
        result["failure"] = f"{type(exc).__name__}: {exc}"
        print("DESK_EXCEPTION " + json.dumps(result), flush=True)
        raise
    finally:
        if recorder is not None:
            recorder.close(result)


def replay_episode(env, runner, output: Path) -> None:
    """Replay each stored 10 Hz relative-EE label through one 10 Hz environment step."""
    import av

    if args.replay_episode is None:
        raise ValueError("--mode replay requires --replay-episode")
    if args.replay_hold_steps <= 0:
        raise ValueError("--replay-hold-steps must be positive")
    if args.outfeed_max_steps <= 0:
        raise ValueError("--outfeed-max-steps must be positive")
    source = args.replay_episode.expanduser().resolve()
    metadata = json.loads((source / "episode.json").read_text())
    rows = [
        json.loads(line)
        for line in (source / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows or metadata.get("success") is not True:
        raise ValueError("Replay requires a completed accepted source episode")
    if metadata.get("spawn_seed") != args.seed:
        raise ValueError(
            f"Replay seed {args.seed} does not match source {metadata.get('spawn_seed')}"
        )
    if metadata.get("native_ee_execution") is not True or metadata.get("joint_label_source") is not None:
        raise ValueError("Replay source is not a native EE-only episode")
    if metadata.get("action_representation") != (
        "robot_base_relative_xyz_axis_angle_plus_gripper_READY_10hz"
    ):
        raise ValueError("Replay source has the wrong action representation")
    if metadata.get("ready_action_semantics") != (
        "one_positive_pulse_per_job_before_memory_update_and_insert_grant"
    ):
        raise ValueError("Replay source does not contain audited READY action pulses")
    if metadata.get("oracle_instruction_timing") != "assignment_visible_from_first_inspect_frame":
        raise ValueError("Replay source does not expose oracle assignments from frame zero")
    expected_clock = {
        "fps": 10,
        "control_fps": 10,
        "physics_fps": 100,
        "physics_steps_per_action": 10,
        "action_repeat": 1,
        "action_execution": "one_relative_ee_command_per_environment_step",
    }
    if any(metadata.get(key) != value for key, value in expected_clock.items()):
        raise ValueError("Replay source does not use the audited 10 Hz environment-step clock")
    if any(
        second["control_step"] - first["control_step"] != args.replay_hold_steps
        for first, second in zip(rows, rows[1:])
    ):
        raise ValueError("Recorded sample spacing does not match replay hold steps")
    stage_groups = []
    ready_memory_offset = 8 + 3 + 4 + 4
    for source_row_index, row in enumerate(rows):
        values = {agent: row["agents"][agent]["action"][7] for agent in AGENTS}
        if any(value not in (0.0, 1.0) for value in values.values()):
            raise ValueError("Replay source contains a non-binary READY action")
        for agent in (agent for agent in AGENTS if values[agent] == 1.0):
            agent_index = AGENTS.index(agent)
            if row["memory"][ready_memory_offset + agent_index] != 0.0:
                raise ValueError("Replay source leaks READY into its pre-action observation")
            if source_row_index + 1 >= len(rows):
                raise ValueError("Replay source READY has no following insertion sample")
            following = rows[source_row_index + 1]
            if (
                following["phase"] != "insert"
                or following["memory"][ready_memory_offset + agent_index] != 1.0
            ):
                raise ValueError("Replay source READY was not applied before insertion")
        if row["phase"] != "stage":
            if any(values.values()):
                raise ValueError("Replay source contains READY outside the stage phase")
            continue
        if not stage_groups or stage_groups[-1][0] != row["stage_id"]:
            stage_groups.append((row["stage_id"], []))
        stage_groups[-1][1].append(values)
    jobs = metadata.get("oracle_plan", {}).get("insertion_order", ())
    if len(stage_groups) != 4 or len(jobs) != 4:
        raise ValueError("Replay source does not contain four READY stages")
    recorded_insertion_depths = []
    for (_, stage_values), job in zip(stage_groups, jobs):
        pulse_counts = {
            agent: sum(values[agent] == 1.0 for values in stage_values) for agent in AGENTS
        }
        if pulse_counts.get(job.get("agent")) != 1 or sum(pulse_counts.values()) != 1:
            raise ValueError("Replay source violates the one-READY-pulse-per-job contract")
    # Reconstruct each physical insertion travel directly from object states:
    # the final stage sample is the pre-insertion pose and the first clear
    # sample is captured immediately after the verified insert transition.
    indexed_stage_groups = []
    for source_row_index, row in enumerate(rows):
        if row["phase"] != "stage":
            continue
        if not indexed_stage_groups or indexed_stage_groups[-1][0] != row["stage_id"]:
            indexed_stage_groups.append((row["stage_id"], []))
        indexed_stage_groups[-1][1].append((source_row_index, row))
    for (_, indexed_stage_rows), job in zip(indexed_stage_groups, jobs):
        stage_end_index, stage_end_row = indexed_stage_rows[-1]
        first_clear = next(
            (row for row in rows[stage_end_index + 1 :] if row["phase"] == "clear"), None
        )
        if first_clear is None:
            raise ValueError("Replay source lacks a post-insertion clear sample")
        leg = job["source_leg"]
        insertion_depth = float(stage_end_row["objects"][leg][2]) - float(first_clear["objects"][leg][2])
        recorded_insertion_depths.append(insertion_depth)
        if insertion_depth < 0.080:
            raise ValueError("Replay source contains a shallow insertion")
    source_hash = hashlib.sha256((source / "frames.jsonl").read_bytes()).hexdigest()
    if metadata.get("files_sha256", {}).get("frames.jsonl") != source_hash:
        raise ValueError("Replay source frames fail their recorded SHA-256")

    output.mkdir(parents=True, exist_ok=False)
    plan = TaskPlan.from_dict(metadata["oracle_plan"])
    slices = action_slices(env)
    initial_joints = {
        agent: env.scene[f"robot_{agent}"].data.joint_pos[0].clone() for agent in AGENTS
    }
    max_joint_motion = dict.fromkeys(AGENTS, 0.0)
    max_joint_state_error = dict.fromkeys(AGENTS, 0.0)
    max_object_position_error = dict.fromkeys(("frame", *LEGS), 0.0)
    initial_object_error = {}
    last_phase = None
    active_job = 0
    clear_samples = 0
    frame_frozen = False
    insert_configured: set[int] = set()
    latched_jobs: set[int] = set()
    terminated_early = False
    container = stream = None

    if not args.no_record:
        container = av.open(str(output / "external_north_replay.mp4"), mode="w")
        stream = container.add_stream("libx264", rate=int(metadata["fps"]))
        camera = env.scene["external_north"].data.output["rgb"][0]
        stream.width, stream.height = int(camera.shape[1]), int(camera.shape[0])
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}

    def item_for_job(index):
        job = plan.jobs[index]
        return MEMBER_NAMES[LEGS.index(job.source_leg) + 1]

    try:
        for row_index, row in enumerate(rows):
            if row_index and row["phase"] == "pick" and last_phase == "clear":
                active_job += 1
            if not 0 <= active_job < len(plan.jobs):
                raise RuntimeError("Replay job clock advanced beyond the oracle plan")
            if row["phase"] == "clear":
                clear_samples = clear_samples + 1 if last_phase == "clear" else 1
            else:
                clear_samples = 0
            last_phase = row["phase"]

            # Reproduce environment-side task events; these are not policy
            # actions and are also event callbacks during deployment.
            if row["phase"] != "inspect" and not frame_frozen:
                set_body_kinematic(env, MEMBER_NAMES[0], True)
                set_collision_margins(env, MEMBER_NAMES[0], contact=0.0001, rest=0.0)
                frame_frozen = True
            if row["phase"] == "insert" and active_job not in insert_configured:
                set_collision_margins(
                    env, item_for_job(active_job), contact=0.0001, rest=-0.0015
                )
                insert_configured.add(active_job)
            # OPEN occupies twelve stored 10 Hz samples.  The
            # thirteenth clear sample is the first retreat command in the raw
            # episode, immediately after the teacher's verified press-fit latch.
            if row["phase"] == "clear" and clear_samples >= 13 and active_job not in latched_jobs:
                latch_inserted_leg(env, item_for_job(active_job))
                latched_jobs.add(active_job)
            env._desk_button_authorized = row["phase"] == "button"

            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            for agent in AGENTS:
                saved = torch.tensor(
                    row["agents"][agent]["action"], dtype=torch.float32, device=env.device
                )
                if saved.shape != (8,) or not bool(torch.all(torch.isfinite(saved))):
                    raise ValueError(f"Invalid {agent} EE action at replay row {row_index}")
                action[:, slices[f"{agent}_arm"]] = saved[:6]
                action[:, slices[f"{agent}_gripper"]] = saved[6:7]
                current = env.scene[f"robot_{agent}"].data.joint_pos[0]
                expected = torch.tensor(
                    row["agents"][agent]["state"][:9], dtype=torch.float32, device=env.device
                )
                max_joint_state_error[agent] = max(
                    max_joint_state_error[agent],
                    float(torch.linalg.vector_norm(current - expected)),
                )
                max_joint_motion[agent] = max(
                    max_joint_motion[agent],
                    float(torch.linalg.vector_norm(current - initial_joints[agent])),
                )

            for member_index in range(5):
                key = "frame" if member_index == 0 else f"leg_{member_index - 1:02d}"
                current = env.scene[MEMBER_NAMES[member_index]].data.root_pos_w[0]
                expected = torch.tensor(
                    row["objects"][key][:3], dtype=torch.float32, device=env.device
                )
                error = float(torch.linalg.vector_norm(current - expected))
                max_object_position_error[key] = max(max_object_position_error[key], error)
                if row_index == 0:
                    initial_object_error[key] = error

            if container is not None:
                pixels = env.scene["external_north"].data.output["rgb"][0, :, :, :3].cpu().numpy()
                video_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                video_frame.pts = row_index
                for packet in stream.encode(video_frame):
                    container.mux(packet)

            for _ in range(args.replay_hold_steps):
                _, _, terminated, truncated, _ = runner.step(action)
                if bool(torch.any(terminated | truncated)):
                    terminated_early = True
                    break
            if terminated_early:
                break
            if row_index % 100 == 0:
                print(
                    f"DESK_REPLAY row={row_index}/{len(rows)} phase={row['phase']} "
                    f"active_job={active_job}",
                    flush=True,
                )
    finally:
        if container is not None:
            for packet in stream.encode():
                container.mux(packet)
            container.close()

    final_row = rows[-1]
    final_object_pose_error = {}
    for member_index in range(5):
        key = "frame" if member_index == 0 else f"leg_{member_index - 1:02d}"
        item = env.scene[MEMBER_NAMES[member_index]]
        expected_pos = torch.tensor(
            final_row["objects"][key][:3], dtype=torch.float32, device=env.device
        ).unsqueeze(0)
        expected_quat = torch.tensor(
            final_row["objects"][key][3:7], dtype=torch.float32, device=env.device
        ).unsqueeze(0)
        dp, dr = math_utils.compute_pose_error(
            item.data.root_pos_w, item.data.root_quat_w, expected_pos, expected_quat,
            rot_error_type="axis_angle",
        )
        final_object_pose_error[key] = {
            "position_m": float(torch.linalg.vector_norm(dp)),
            "rotation_rad": float(torch.linalg.vector_norm(dr)),
        }
    button_depth = float(base.rail_button_press_depth(env)[0, 0])
    replay_complete = not terminated_early and row_index + 1 == len(rows)
    legs_retained = all(
        final_object_pose_error[leg]["position_m"] <= 0.030
        and final_object_pose_error[leg]["rotation_rad"] <= 0.15
        for leg in LEGS
    )
    trajectory_matches = (
        all(value <= 0.050 for value in max_joint_state_error.values())
        and all(value <= 0.030 for value in max_object_position_error.values())
        and all(value <= 0.005 for value in initial_object_error.values())
    )
    physical_success = (
        replay_complete
        and len(latched_jobs) == 4
        and legs_retained
        and trajectory_matches
        and button_depth >= base.RAIL_BUTTON_PUSH_DEPTH
        and all(value >= 0.10 for value in max_joint_motion.values())
    )
    controller = env.action_manager.get_term("north_left_arm").cfg
    report = {
        "schema": "desk_recorded_relative_ee_environment_step_replay_v1",
        "source": str(source),
        "source_frames_sha256": source_hash,
        "spawn_seed": args.seed,
        "controller": {
            "action_cfg": type(controller).__name__,
            "command_type": controller.controller.command_type,
            "use_relative_mode": controller.controller.use_relative_mode,
            "ik_method": controller.controller.ik_method,
            "scale": controller.scale,
            "body_name": controller.body_name,
            "body_offset_m": list(controller.body_offset.pos),
        },
        "stored_action": "per_agent_6d_relative_ee_plus_gripper_plus_READY",
        "render_sync_enabled": bool(args.enable_cameras),
        "replay_video_written": container is not None,
        "ready_action_semantics": metadata["ready_action_semantics"],
        "ready_pulses_audited": len(stage_groups),
        "minimum_recorded_insertion_depth_m": min(recorded_insertion_depths),
        "oracle_instruction_timing": metadata["oracle_instruction_timing"],
        "joint_action_replayed": False,
        "stored_hz": metadata["fps"],
        "environment_hz": metadata["control_fps"],
        "physics_hz": metadata["physics_fps"],
        "physics_steps_per_action": metadata["physics_steps_per_action"],
        "hold_steps": args.replay_hold_steps,
        "source_rows": len(rows),
        "replayed_rows": row_index + 1,
        "replay_complete": replay_complete,
        "task_events_replayed": [
            "frame_stationary_during_assembly",
            "insertion_collision_margin",
            "verified_press_fit_latch",
            "authorized_completion_button",
        ],
        "object_pose_replay": False,
        "joint_state_replay": False,
        "initial_object_position_error_m": initial_object_error,
        "max_joint_motion_l2_rad": max_joint_motion,
        "max_joint_state_error_l2_rad": max_joint_state_error,
        "max_object_position_error_m": max_object_position_error,
        "final_object_pose_error": final_object_pose_error,
        "latched_jobs": len(latched_jobs),
        "button_depth_m": button_depth,
        "legs_retained": legs_retained,
        "trajectory_matches_recording": trajectory_matches,
        "assembly_button_success": physical_success,
        "outfeed_requested": bool(args.deploy_outfeed),
        "outbound_executed": False,
        "physical_success": physical_success,
        "passed": physical_success,
    }
    if args.deploy_outfeed and physical_success:
        robot_hold_reference = {
            agent: tuple(component.clone() for component in tool_pose(env, agent))
            for agent in AGENTS
        }
        outfeed_start = start_desk_outfeed(env, MEMBER_NAMES)
        hold_action = torch.zeros(
            (1, env.action_manager.total_action_dim), device=env.device
        )
        for agent in AGENTS:
            final_saved = torch.tensor(
                final_row["agents"][agent]["action"],
                dtype=torch.float32,
                device=env.device,
            )
            hold_action[:, slices[f"{agent}_gripper"]] = final_saved[6:7]

        outfeed_container = outfeed_stream = None
        if not args.no_record:
            outfeed_container = av.open(
                str(output / "external_north_outfeed.mp4"), mode="w"
            )
            outfeed_stream = outfeed_container.add_stream(
                "libx264", rate=int(metadata["fps"])
            )
            camera = env.scene["external_north"].data.output["rgb"][0]
            outfeed_stream.width = int(camera.shape[1])
            outfeed_stream.height = int(camera.shape[0])
            outfeed_stream.pix_fmt = "yuv420p"
            outfeed_stream.options = {"crf": "18", "preset": "fast"}

        outfeed = None
        outfeed_steps = 0
        outfeed_terminated_early = False
        try:
            for outfeed_step in range(args.outfeed_max_steps):
                drive_desk_outfeed(env)
                _, _, terminated, truncated, _ = runner.step(hold_action)
                outfeed_steps = outfeed_step + 1
                if outfeed_container is not None:
                    pixels = env.scene["external_north"].data.output["rgb"][
                        0, :, :, :3
                    ].cpu().numpy()
                    video_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    video_frame.pts = outfeed_step
                    for packet in outfeed_stream.encode(video_frame):
                        outfeed_container.mux(packet)
                outfeed = desk_outfeed_metrics(env)
                if outfeed["complete"]:
                    break
                if bool(torch.any(terminated | truncated)):
                    outfeed_terminated_early = True
                    break
        finally:
            if outfeed_container is not None:
                for packet in outfeed_stream.encode():
                    outfeed_container.mux(packet)
                outfeed_container.close()

        if outfeed is None:
            outfeed = desk_outfeed_metrics(env)
        robot_hold = {}
        for agent in AGENTS:
            current_pos, current_quat = tool_pose(env, agent)
            reference_pos, reference_quat = robot_hold_reference[agent]
            position_error, rotation_error = math_utils.compute_pose_error(
                reference_pos,
                reference_quat,
                current_pos,
                current_quat,
                rot_error_type="axis_angle",
            )
            robot_hold[agent] = {
                "translation_drift_m": float(torch.linalg.vector_norm(position_error)),
                "rotation_drift_rad": float(torch.linalg.vector_norm(rotation_error)),
            }
        robots_held = all(
            values["translation_drift_m"] <= 0.015
            and values["rotation_drift_rad"] <= 0.08
            for values in robot_hold.values()
        )
        outfeed_passed = bool(
            outfeed["complete"]
            and not outfeed_terminated_early
            and outfeed_steps <= args.outfeed_max_steps
            and robots_held
        )
        report.update(
            schema="desk_recorded_relative_ee_environment_step_replay_with_outfeed_v1",
            outbound_executed=True,
            outfeed={
                **outfeed_start,
                **outfeed,
                "steps": outfeed_steps,
                "seconds": outfeed_steps / float(metadata["control_fps"]),
                "terminated_early": outfeed_terminated_early,
                "robots_held": robots_held,
                "robot_hold_tolerance_m": 0.015,
                "robot_hold_tolerance_rad": 0.08,
                "robot_hold": robot_hold,
                "motor_action_during_outfeed": "zero_relative_ee_hold",
                "retention_mode": "kinematic_completed_assembly_rail_fixture",
                "passed": outfeed_passed,
            },
            physical_success=bool(physical_success and outfeed_passed),
            passed=bool(physical_success and outfeed_passed),
        )
        report["task_events_replayed"].append(
            "button_triggered_rail_outfeed_and_four_leg_retention"
        )
    (output / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DESK_REPLAY_RESULT " + json.dumps(report, sort_keys=True), flush=True)
    if not report["passed"]:
        raise RuntimeError("Recorded relative-EE sample-hold replay failed physical audit")


def audit_deploy_outfeed(env, runner, output: Path) -> None:
    """Exercise only the deploy tail from a recorded completed assembly pose.

    This is an implementation audit, not an expert or policy success.  Recorded
    object poses are used once to create the completed starting fixture; no pose
    is forced after the rail is released.
    """

    if args.replay_episode is None:
        raise ValueError("--mode outfeed-audit requires --replay-episode")
    source = args.replay_episode.expanduser().resolve()
    rows = [
        json.loads(line)
        for line in (source / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Outfeed audit requires a non-empty source episode")
    final_row = rows[-1]
    output.mkdir(parents=True, exist_ok=False)

    # Construct the already-completed starting fixture.  The deploy phase below
    # is fully dynamic and is never allowed to rewrite an object pose.
    for member_index, member_name in enumerate(MEMBER_NAMES):
        key = "frame" if member_index == 0 else f"leg_{member_index - 1:02d}"
        pose = torch.tensor(
            final_row["objects"][key][:7], dtype=torch.float32, device=env.device
        ).unsqueeze(0)
        env.scene[member_name].write_root_pose_to_sim(pose)
        env.scene[member_name].write_root_velocity_to_sim(
            torch.zeros_like(env.scene[member_name].data.root_com_vel_w)
        )
        set_body_kinematic(env, member_name, True)
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.step_dt)

    env._desk_button_authorized = True
    env._desk_button_pressed = True
    robot_reference = {
        agent: tuple(component.clone() for component in tool_pose(env, agent))
        for agent in AGENTS
    }
    start = start_desk_outfeed(env, MEMBER_NAMES)
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    slices = action_slices(env)
    for agent in AGENTS:
        action[:, slices[f"{agent}_gripper"]] = float(
            final_row["agents"][agent]["action"][6]
        )

    metrics = desk_outfeed_metrics(env)
    steps = 0
    terminated_early = False
    for step in range(args.outfeed_max_steps):
        drive_desk_outfeed(env)
        _, _, terminated, truncated, _ = runner.step(action)
        steps = step + 1
        metrics = desk_outfeed_metrics(env)
        if metrics["complete"]:
            break
        if bool(torch.any(terminated | truncated)):
            terminated_early = True
            break

    robot_hold = {}
    for agent in AGENTS:
        current_pos, current_quat = tool_pose(env, agent)
        reference_pos, reference_quat = robot_reference[agent]
        dp, dr = math_utils.compute_pose_error(
            reference_pos,
            reference_quat,
            current_pos,
            current_quat,
            rot_error_type="axis_angle",
        )
        robot_hold[agent] = {
            "translation_drift_m": float(torch.linalg.vector_norm(dp)),
            "rotation_drift_rad": float(torch.linalg.vector_norm(dr)),
        }
    robots_held = all(
        value["translation_drift_m"] <= 0.015
        and value["rotation_drift_rad"] <= 0.08
        for value in robot_hold.values()
    )
    passed = bool(metrics["complete"] and robots_held and not terminated_early)
    report = {
        "source": str(source),
        "setup_from_recorded_completed_pose": True,
        "counts_as_expert_or_policy_success": False,
        "transport_actuation": "kinematic_completed_assembly_rail_fixture",
        "pose_command_after_outfeed_start": True,
        "controller_parameters_changed": False,
        "button_authorization_gate_exercised": True,
        **start,
        **metrics,
        "schema": "desk_deploy_outfeed_implementation_audit_v1",
        "steps": steps,
        "seconds": steps * float(env.step_dt),
        "terminated_early": terminated_early,
        "robots_held": robots_held,
        "robot_hold": robot_hold,
        "passed": passed,
    }
    (output / "outfeed_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DESK_OUTFEED_AUDIT " + json.dumps(report, sort_keys=True), flush=True)
    if not passed:
        raise RuntimeError("Deploy-only desk outfeed implementation audit failed")


def inspect(env, runner, output):
    import imageio.v3 as iio

    slices = action_slices(env)
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    for agent in ("north_left", "south_left", "south_right"):
        action[:, slices[f"{agent}_gripper"]] = 1.0
    for _ in range(400):
        runner.step(action)
        if getattr(env, "_dynamic_group_center_stop_completed", False):
            break
    for _ in range(30):
        runner.step(action)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "action_terms": dict(zip(env.action_manager.active_terms, env.action_manager.action_term_dim)),
        "rail_mode": getattr(env, "_rail_mode", None),
        "stopped": getattr(env, "_dynamic_group_center_stop_completed", False),
        "members": {
            name: env.scene[name].data.root_state_w[0].cpu().tolist() for name in MEMBER_NAMES
        },
        "objects": {
            logical_name: env.scene[member_name].data.root_state_w[0].cpu().tolist()
            for logical_name, member_name in zip(("frame", *LEGS), MEMBER_NAMES)
        },
        "robots": {
            agent: {
                "base": env.scene[f"robot_{agent}"].data.root_state_w[0, :7].cpu().tolist(),
                "tcp": [value[0].cpu().tolist() for value in tool_pose(env, agent)],
            }
            for agent in ("north_left", "south_left", "south_right")
        },
    }
    cameras = (
        "external_north", "external_south", "north_left_wrist",
        "south_left_wrist", "south_right_wrist",
    )
    report["camera_order"] = list(cameras)
    for camera in cameras:
        rgb = env.scene[camera].data.output["rgb"][0, :, :, :3].cpu().numpy()
        iio.imwrite(output / f"seed_{args.seed}_{camera}.png", rgb)
    (output / f"seed_{args.seed}_inspection.json").write_text(json.dumps(report, indent=2))
    print("DESK_INSPECTION " + json.dumps(report), flush=True)


def render_articulation_audit(env, runner, output):
    """Prove that action, PhysX links, USD links, and camera pixels move together."""
    import imageio.v3 as iio
    from pxr import Usd, UsdGeom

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
    robot_root = env.sim.get_initial_stage().GetPrimAtPath(robot.root_physx_view.prim_paths[0])
    hand_prims = [prim for prim in Usd.PrimRange(robot_root) if prim.GetName() == "panda_hand"]
    if len(hand_prims) != 1:
        raise RuntimeError(f"Expected one rendered panda_hand prim, found {len(hand_prims)}")
    hand_prim = hand_prims[0]

    def usd_hand_position():
        transform = UsdGeom.Xformable(hand_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        value = transform.ExtractTranslation()
        return np.array([value[0], value[1], value[2]], dtype=np.float64)

    def camera_frame():
        env.sim.render()
        env.scene.update(env.step_dt)
        return env.scene["external_north"].data.output["rgb"][0, :, :, :3].cpu().numpy().copy()

    initial_pixels = camera_frame()
    initial_joint = robot.data.joint_pos[0, :7].cpu().numpy().copy()
    initial_physx = robot.data.body_pos_w[0, hand_index].cpu().numpy().copy()
    initial_usd = usd_hand_position()
    current_pos, current_quat = tool_pose(env, agent)
    target = (
        current_pos + torch.tensor([[0.12, -0.16, 0.10]], device=env.device),
        current_quat.clone(),
    )
    middle_pixels = None
    for step in range(300):
        action = zero.clone()
        command, _, _ = target_pose_action(env, agent, *target)
        action[:, slices[f"{agent}_arm"]] = command
        runner.step(action)
        if step == 149:
            middle_pixels = camera_frame()
    final_pixels = camera_frame()
    final_joint = robot.data.joint_pos[0, :7].cpu().numpy().copy()
    final_physx = robot.data.body_pos_w[0, hand_index].cpu().numpy().copy()
    final_usd = usd_hand_position()

    iio.imwrite(output / "render_audit_before.png", initial_pixels)
    iio.imwrite(output / "render_audit_middle.png", middle_pixels)
    iio.imwrite(output / "render_audit_after.png", final_pixels)
    pixel_delta = np.abs(final_pixels.astype(np.int16) - initial_pixels.astype(np.int16))
    report = {
        "agent": agent,
        "render_sync_backend": "fabric" if env.sim.cfg.use_fabric else "usd",
        "robot_prim": str(robot_root.GetPath()),
        "render_hand_prim": str(hand_prim.GetPath()),
        "joint_delta_l2_rad": float(np.linalg.norm(final_joint - initial_joint)),
        "physx_hand_delta_m": float(np.linalg.norm(final_physx - initial_physx)),
        "usd_hand_delta_m": float(np.linalg.norm(final_usd - initial_usd)),
        "initial_physx_hand": initial_physx.tolist(),
        "final_physx_hand": final_physx.tolist(),
        "initial_usd_hand": initial_usd.tolist(),
        "final_usd_hand": final_usd.tolist(),
        "physx_usd_final_error_m": float(np.linalg.norm(final_physx - final_usd)),
        "mean_pixel_delta": float(pixel_delta.mean()),
        "changed_pixel_fraction": float(np.mean(np.max(pixel_delta, axis=2) >= 8)),
    }
    # With Fabric enabled Hydra reads live transforms from Fabric; the authored
    # USD xform intentionally stays at its initial value.  With Fabric disabled
    # the USD xform itself must move.  RGB motion is required in both cases.
    backend_pose_moved = (
        report["physx_hand_delta_m"] >= 0.05
        if env.sim.cfg.use_fabric
        else report["usd_hand_delta_m"] >= 0.05
    )
    report["passed"] = bool(
        report["joint_delta_l2_rad"] >= 0.10
        and report["physx_hand_delta_m"] >= 0.05
        and backend_pose_moved
        and report["changed_pixel_fraction"] >= 0.01
    )
    (output / "render_articulation_audit.json").write_text(json.dumps(report, indent=2))
    print("DESK_RENDER_AUDIT " + json.dumps(report), flush=True)
    if not report["passed"]:
        raise RuntimeError("Robot articulation render synchronization audit failed")


def run_learned_eval(env, runner, output: Path) -> None:
    """Run three learned agents in one causal 10 Hz closed loop."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    import av
    if args.backbone == "groot":
        from isaaclab_tasks.manager_based.vla.groot.official_inference_client import OfficialGrootClient
    else:
        from isaaclab_tasks.manager_based.vla.pi.pi05.pi05_inference_client import Pi05WebsocketClient

    if not 1 <= args.action_horizon <= 16:
        raise ValueError("--action-horizon must be in [1,16]")
    if not 0.0 < args.ready_threshold < 1.0:
        raise ValueError("--ready-threshold must be in (0,1)")
    if args.phase_stall_limit < 0:
        raise ValueError("--phase-stall-limit must be non-negative")
    output.mkdir(parents=True, exist_ok=False)
    slices = action_slices(env)
    ports = {
        "north_left": args.north_left_port,
        "south_left": args.south_left_port,
        "south_right": args.south_right_port,
    }
    if args.backbone == "groot":
        clients = {agent: OfficialGrootClient("127.0.0.1", port, 240_000) for agent, port in ports.items()}
    else:
        clients = {agent: Pi05WebsocketClient("127.0.0.1", port) for agent, port in ports.items()}
    executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix=f"desk-{args.backbone}")
    if args.plan_json is None:
        plan = canonical_plan(args.double_agent)
        plan_source = "fixed_validated_reference"
        plan_artifact_sha256 = None
    else:
        plan_bytes = args.plan_json.read_bytes()
        plan = TaskPlan.from_dict(json.loads(plan_bytes))
        plan_source = "learned_vlm_validated_and_grounded"
        plan_artifact_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    memory = MemoryBank(enabled=not args.memory_off)
    memory.prime(plan)
    histories = {agent: deque(maxlen=2) for agent in AGENTS}
    chunks = {}
    chunk_index = args.action_horizon
    policy_calls = 0
    pending_ready = None
    milestones = []
    dependency_events = []
    active_dependency = None
    pending_dependency = None
    ready_diagnostics = {
        "premature_active_ready_proposals": 0,
        "inactive_ready_proposals": 0,
    }
    home = {agent: tuple(value.clone() for value in tool_pose(env, agent)) for agent in AGENTS}
    initial_joint = {agent: env.scene[f"robot_{agent}"].data.joint_pos[0].clone() for agent in AGENTS}
    max_joint_motion = dict.fromkeys(AGENTS, 0.0)
    geometry = None
    leg_initial_z = None
    lift_seen = False
    inserted_wait = 0
    latched = False
    agent_checkpoints = None
    agent_checkpoint_manifest_sha256 = None
    if args.agent_checkpoint_manifest is not None:
        manifest_bytes = args.agent_checkpoint_manifest.read_bytes()
        agent_checkpoints = json.loads(manifest_bytes)
        if set(agent_checkpoints.get("agents", {})) != set(AGENTS):
            raise ValueError("Agent checkpoint manifest must describe all three Easy Desk agents")
        agent_checkpoint_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    result = {
        "schema": "desk_three_agent_closed_loop_v3",
        "backbone": args.backbone,
        "seed": int(args.seed),
        "policy_seed": int(args.policy_seed),
        "checkpoint_epoch": int(args.checkpoint_epoch),
        "checkpoint_step": int(args.checkpoint_step),
        "agent_checkpoints": agent_checkpoints,
        "agent_checkpoint_manifest_sha256": agent_checkpoint_manifest_sha256,
        "condition": f"vlm_{'on' if args.plan_json else 'off'}__memory_{'off' if args.memory_off else 'on'}",
        "training_seed": bool(args.training_seed),
        "plan_source": plan_source,
        "plan_artifact_sha256": plan_artifact_sha256,
        "plan": plan.to_dict(),
        "success": False,
        "inserted_holes": [],
        "button_pressed": False,
        "outbound_executed": False,
        "milestones": milestones,
        "dependency_events": dependency_events,
        "ready_diagnostics": ready_diagnostics,
        "phase_stall_limit_steps": int(args.phase_stall_limit),
        "supervisor_interventions": {
            "task_phase_motor_overrides": 0,
            "task_phase_action_rejections": 0,
            "outfeed_zero_hold_steps": 0,
        },
    }

    trace_file = (output / "control_trace.jsonl").open("w", buffering=1)

    def trace(kind, **values):
        trace_file.write(json.dumps({
            "kind": kind,
            "step": int(step),
            "time_s": float(max(step, 0) / 10.0),
            **values,
        }, sort_keys=True) + "\n")

    last_progress_step = 0
    last_progress_event = "rollout_started"

    def record_event(name, **values):
        nonlocal last_progress_step, last_progress_event
        event_step = max(int(step), 0)
        row = {"event": name, "step": event_step, "time_s": float(event_step / 10.0), **values}
        milestones.append(row)
        last_progress_step = event_step
        last_progress_event = name
        print("DESK_LEARNED_EVENT " + json.dumps(row, sort_keys=True), flush=True)

    def relative_member_pose(item_name):
        frame = env.scene[MEMBER_NAMES[0]]
        item = env.scene[item_name]
        return math_utils.subtract_frame_transforms(
            frame.data.root_pos_w,
            frame.data.root_quat_w,
            item.data.root_pos_w,
            item.data.root_quat_w,
        )

    def open_dependency_opportunity():
        """Register the denominator before the source job can succeed or fail."""
        nonlocal pending_dependency
        source_index = memory.active_job
        next_index = source_index + 1
        if not 0 <= source_index < len(plan.jobs) or next_index >= len(plan.jobs):
            pending_dependency = None
            return
        source_job = plan.jobs[source_index]
        next_job = plan.jobs[next_index]
        row = {
            "dependency_id": f"job_{source_index}_to_{next_index}",
            "source_job_index": int(source_index),
            "consumer_job_index": int(next_index),
            "producer_agent": source_job.agent,
            "consumer_agent": next_job.agent,
            "producer_job_started_step": int(step),
            "source_leg": source_job.source_leg,
            "source_hole": source_job.target_hole,
            "partner_dependency": source_job.agent != next_job.agent,
            "eligible": source_job.agent != next_job.agent,
            "established": False,
            "established_step": None,
            "establishment_conditions": None,
            "retention_support": "kinematic_press_fit",
            "supervisor_assisted_retention": True,
            "use_started": False,
            "preserved": None,
            "outcome": "not_established",
            "first_condition_loss_step": None,
            "first_condition_loss_reason": None,
            "max_leg_position_drift_m": 0.0,
            "max_leg_rotation_drift_rad": 0.0,
            "position_tolerance_m": float(OUTFEED_POSITION_DRIFT_TOLERANCE_M),
            "rotation_tolerance_rad": float(OUTFEED_ROTATION_DRIFT_TOLERANCE_RAD),
        }
        dependency_events.append(row)
        pending_dependency = row
        record_event(
            "dependency_opportunity",
            dependency_id=row["dependency_id"],
            producer_agent=row["producer_agent"],
            consumer_agent=row["consumer_agent"],
            partner_dependency=row["partner_dependency"],
        )

    def establish_dependency(completed_job, completed_item):
        """Establish the pre-registered opportunity after insertion/release/clear."""
        nonlocal active_dependency, pending_dependency
        next_index = memory.active_job
        if pending_dependency is None or pending_dependency["source_job_index"] != next_index - 1:
            raise RuntimeError("Missing or stale dependency opportunity")
        reference_pos, reference_quat = relative_member_pose(completed_item)
        row = pending_dependency
        row.update({
            "established": True,
            "established_step": int(step),
            "establishment_conditions": {
                "inserted": True,
                "released_and_latched": True,
                "producer_physically_clear": True,
            },
            "outcome": "open",
            "_item_name": completed_item,
            "_reference_pos": reference_pos.clone(),
            "_reference_quat": reference_quat.clone(),
        })
        pending_dependency = None
        active_dependency = row
        record_event(
            "dependency_established",
            dependency_id=row["dependency_id"],
            producer_agent=row["producer_agent"],
            consumer_agent=row["consumer_agent"],
            partner_dependency=row["partner_dependency"],
            retention_support=row["retention_support"],
        )

    def start_dependency_use():
        if active_dependency is None:
            return
        active_dependency["use_started"] = True
        active_dependency["use_started_step"] = int(step)
        record_event("dependency_use_started", dependency_id=active_dependency["dependency_id"])

    def observe_dependency():
        if active_dependency is None or active_dependency["outcome"] != "open":
            return
        current_pos, current_quat = relative_member_pose(active_dependency["_item_name"])
        dp, dr = math_utils.compute_pose_error(
            active_dependency["_reference_pos"], active_dependency["_reference_quat"],
            current_pos, current_quat, rot_error_type="axis_angle",
        )
        position_drift = float(torch.linalg.vector_norm(dp))
        rotation_drift = float(torch.linalg.vector_norm(dr))
        active_dependency["max_leg_position_drift_m"] = max(
            active_dependency["max_leg_position_drift_m"], position_drift
        )
        active_dependency["max_leg_rotation_drift_rad"] = max(
            active_dependency["max_leg_rotation_drift_rad"], rotation_drift
        )
        loss_reason = None
        if active_dependency["partner_dependency"] and not physically_clear(
            env, active_dependency["producer_agent"]
        ):
            loss_reason = "producer_reentered_shared_workspace"
        elif position_drift > OUTFEED_POSITION_DRIFT_TOLERANCE_M:
            loss_reason = "inserted_leg_position_drift"
        elif rotation_drift > OUTFEED_ROTATION_DRIFT_TOLERANCE_RAD:
            loss_reason = "inserted_leg_rotation_drift"
        if loss_reason is not None:
            active_dependency["preserved"] = False
            active_dependency["outcome"] = "lost"
            active_dependency["first_condition_loss_step"] = int(step)
            active_dependency["first_condition_loss_reason"] = loss_reason
            record_event(
                "dependency_lost",
                dependency_id=active_dependency["dependency_id"],
                reason=loss_reason,
                position_drift_m=position_drift,
                rotation_drift_rad=rotation_drift,
            )

    def complete_dependency_use():
        if active_dependency is None:
            return
        if active_dependency["outcome"] == "open":
            active_dependency["preserved"] = True
            active_dependency["outcome"] = "preserved"
        active_dependency["use_completed_step"] = int(step)
        record_event(
            "dependency_use_completed",
            dependency_id=active_dependency["dependency_id"],
            outcome=active_dependency["outcome"],
        )

    def finalize_dependencies():
        for row in dependency_events:
            if row["outcome"] == "open":
                row["outcome"] = "unresolved"
                row["preserved"] = None
            row.pop("_item_name", None)
            row.pop("_reference_pos", None)
            row.pop("_reference_quat", None)

    def append_state():
        shared = np.asarray(memory.observation(), dtype=np.float32)
        for agent in AGENTS:
            joints = env.scene[f"robot_{agent}"].data.joint_pos[0].detach().cpu().numpy()
            histories[agent].append(np.concatenate((joints, shared)).astype(np.float32))

    def observation(agent, call_index):
        values = list(histories[agent])
        while len(values) < 2:
            values.insert(0, values[0])
        state = np.stack(values[-2:])
        instructions = memory.instructions()
        return {
            "video.own_wrist": env.scene[f"{agent}_wrist"].data.output["rgb"][0, :, :, :3].cpu().numpy()[None, ...],
            "video.external_north": env.scene["external_north"].data.output["rgb"][0, :, :, :3].cpu().numpy()[None, ...],
            "video.external_south": env.scene["external_south"].data.output["rgb"][0, :, :, :3].cpu().numpy()[None, ...],
            "state.arm_joints": state[:, :7],
            "state.gripper_joints": state[:, 7:9],
            "state.shared_memory": state[:, 9:15],
            "annotation.human.action.task_description": [instructions[agent]],
            "__policy_seed__": int(args.policy_seed + args.seed * 1009),
            "__policy_call_index__": int(call_index),
        }

    def unpack(agent, response):
        required = ("action.cartesian_translation", "action.cartesian_rotation", "action.gripper", "ready_probability")
        missing = [key for key in required if key not in response]
        if missing:
            raise RuntimeError(f"{agent} response missing {missing}")
        xyz = np.asarray(response[required[0]], dtype=np.float32)
        rot = np.asarray(response[required[1]], dtype=np.float32)
        grip = np.asarray(response[required[2]], dtype=np.float32)
        ready = np.asarray(response[required[3]], dtype=np.float32).reshape(-1)
        if xyz.shape != (16, 3) or rot.shape != (16, 3) or grip.shape != (16, 1) or ready.shape != (1,):
            raise RuntimeError(f"{agent} bad response shapes: {xyz.shape}, {rot.shape}, {grip.shape}, {ready.shape}")
        motion = np.concatenate((xyz, rot, grip), axis=-1)
        if not np.isfinite(motion).all() or not np.isfinite(ready).all():
            raise RuntimeError(f"{agent} returned NaN/Inf")
        return motion, float(ready[0])

    def clear_chunks():
        nonlocal chunk_index
        chunks.clear()
        chunk_index = args.action_horizon

    def start_job():
        nonlocal geometry, leg_initial_z, lift_seen, inserted_wait, latched
        geometry = build_job_geometry(env, memory.job)
        leg_initial_z = float(env.scene[geometry.item].data.root_pos_w[0, 2])
        lift_seen = False
        inserted_wait = 0
        latched = False
        memory.begin_stage()
        clear_chunks()
        record_event("job_started", agent=geometry.agent, leg=memory.job.source_leg, hole=geometry.hole)
        start_dependency_use()
        open_dependency_opportunity()

    container = av.open(str(output / f"seed_{args.seed}_external_north.mp4"), mode="w")
    stream = container.add_stream("libx264", rate=10)
    camera = env.scene["external_north"].data.output["rgb"][0]
    stream.width, stream.height, stream.pix_fmt = int(camera.shape[1]), int(camera.shape[0]), "yuv420p"
    stream.options = {"crf": "20", "preset": "fast"}
    for client in clients.values():
        if args.backbone == "groot":
            if not client.ping():
                raise ConnectionError("One or more Easy Desk GR00T servers are unreachable")
            client.set_policy_seed(args.policy_seed + args.seed * 1009)
        elif not isinstance(client.metadata, dict):
            raise ConnectionError("One or more Easy Desk PI0.5 servers returned invalid metadata")

    zero = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    for agent in AGENTS:
        zero[:, slices[f"{agent}_gripper"]] = 1.0
    step = -1
    try:
        for settle in range(10):
            append_state()
            runner.step(zero)
        set_body_kinematic(env, MEMBER_NAMES[0], True)
        set_collision_margins(env, MEMBER_NAMES[0], contact=0.0001, rest=0.0)
        memory.start(plan)
        start_job()

        for step in range(args.max_steps):
            append_state()
            replan = chunk_index >= args.action_horizon or not chunks
            if replan:
                requests = {agent: observation(agent, policy_calls) for agent in AGENTS}
                inference_method = "get_action" if args.backbone == "groot" else "infer"
                futures = {
                    agent: executor.submit(getattr(clients[agent], inference_method), requests[agent])
                    for agent in AGENTS
                }
                decoded = {agent: unpack(agent, future.result()) for agent, future in futures.items()}
                chunks = {agent: decoded[agent][0] for agent in AGENTS}
                pending_ready = {agent: decoded[agent][1] for agent in AGENTS}
                instructions = memory.instructions()
                for agent in AGENTS:
                    trace(
                        "policy_proposal",
                        agent=agent,
                        phase=memory.phase,
                        active_agent=memory.active_agent,
                        instruction_sha256=hashlib.sha256(instructions[agent].encode()).hexdigest(),
                        visible_memory=list(map(float, memory.observation())),
                        ready_probability=float(pending_ready[agent]),
                        proposed_action_chunk=chunks[agent].tolist(),
                    )
                    if pending_ready[agent] >= args.ready_threshold:
                        if agent != memory.active_agent:
                            ready_diagnostics["inactive_ready_proposals"] += 1
                        elif memory.phase != "stage":
                            ready_diagnostics["premature_active_ready_proposals"] += 1
                chunk_index = 0
                policy_calls += 1

            action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
            for agent in AGENTS:
                command = torch.as_tensor(chunks[agent][chunk_index], device=env.device)
                action[:, slices[f"{agent}_arm"]] = command[:6]
                action[:, slices[f"{agent}_gripper"]] = command[6:7]
                trace(
                    "applied_action",
                    agent=agent,
                    phase=memory.phase,
                    active_agent=memory.active_agent,
                    chunk_index=int(chunk_index),
                    raw_policy_action=chunks[agent][chunk_index].tolist(),
                    decoded_action=chunks[agent][chunk_index].tolist(),
                    supervisor_override=False,
                    applied_action=chunks[agent][chunk_index].tolist(),
                )
            chunk_index += 1

            pixels = env.scene["external_north"].data.output["rgb"][0, :, :, :3].cpu().numpy()
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = step
            for packet in stream.encode(frame):
                container.mux(packet)
            _, _, terminated, truncated, _ = runner.step(action)
            if bool(torch.any(terminated | truncated)):
                result["failure_reason"] = "environment_terminated"
                break
            for agent in AGENTS:
                moved = float(torch.linalg.vector_norm(
                    env.scene[f"robot_{agent}"].data.joint_pos[0] - initial_joint[agent]
                ))
                max_joint_motion[agent] = max(max_joint_motion[agent], moved)
            observe_dependency()

            if geometry is not None:
                leg = env.scene[geometry.item]
                if not lift_seen and float(leg.data.root_pos_w[0, 2]) - leg_initial_z >= 0.10:
                    lift_seen = True
                    record_event("lift", agent=geometry.agent, leg=memory.job.source_leg)
                tip_pos, tip_quat = actual_leg_tip_pose(env, geometry)
                pre_dp, pre_dr = math_utils.compute_pose_error(
                    tip_pos, tip_quat, geometry.tip_preinsert_pos, geometry.goal_quat,
                    rot_error_type="axis_angle",
                )
                pre_position = float(torch.linalg.vector_norm(pre_dp))
                pre_rotation = float(torch.linalg.vector_norm(pre_dr))
                stage_aligned = pre_position <= 0.012 and pre_rotation <= np.deg2rad(8.0)

                if (memory.phase == "stage" and replan and not stage_aligned
                        and pending_ready[geometry.agent] >= args.ready_threshold):
                    ready_diagnostics["premature_active_ready_proposals"] += 1

                if memory.phase == "stage" and replan and stage_aligned:
                    probability = pending_ready[geometry.agent]
                    record_event("stage_aligned", agent=geometry.agent,
                                 position_error_m=pre_position, rotation_error_rad=pre_rotation,
                                 ready_probability=probability)
                    if probability >= args.ready_threshold:
                        memory.publish_ready(geometry.agent, stage_id=memory.stage_id, value=True)
                        memory.grant_insert()
                        set_collision_margins(env, geometry.item, contact=0.0001, rest=-0.0015)
                        clear_chunks()
                        record_event("ready_granted", agent=geometry.agent, probability=probability)

                if memory.phase == "insert":
                    tip_delta = tip_pos - geometry.tip_goal_pos
                    tip_planar = float(torch.linalg.vector_norm(tip_delta[:, :2]))
                    _, root_dr = math_utils.compute_pose_error(
                        leg.data.root_pos_w, leg.data.root_quat_w,
                        geometry.goal_pos, geometry.goal_quat, rot_error_type="axis_angle"
                    )
                    root_rotation = float(torch.linalg.vector_norm(root_dr))
                    depth = float(geometry.preinsert_pos[0, 2] - leg.data.root_pos_w[0, 2])
                    if tip_planar <= 0.006 and root_rotation <= np.deg2rad(8.0) and depth >= 0.080:
                        memory.mark_inserted(geometry.hole, position_error_m=tip_planar,
                                             rotation_error_rad=root_rotation, depth_m=depth)
                        result["inserted_holes"].append(geometry.hole)
                        clear_chunks()
                        record_event("inserted", agent=geometry.agent, hole=geometry.hole,
                                     depth_m=depth, planar_error_m=tip_planar)

                if memory.phase == "clear":
                    fingers = env.scene[f"robot_{geometry.agent}"].data.joint_pos[0, -2:]
                    opened = float(fingers.mean()) >= 0.025
                    inserted_wait = inserted_wait + 1 if opened else 0
                    if inserted_wait >= 5 and not latched:
                        latch_inserted_leg(env, geometry.item)
                        latched = True
                        record_event("released_and_latched", agent=geometry.agent, hole=geometry.hole)
                    current_pos, current_quat = tool_pose(env, geometry.agent)
                    home_pos, home_quat = home[geometry.agent]
                    home_dp, home_dr = math_utils.compute_pose_error(
                        current_pos, current_quat, home_pos, home_quat, rot_error_type="axis_angle"
                    )
                    at_home = (float(torch.linalg.vector_norm(home_dp)) <= 0.050 and
                               float(torch.linalg.vector_norm(home_dr)) <= 0.20)
                    if latched and at_home and physically_clear(env, geometry.agent):
                        completed_agent = geometry.agent
                        completed_job = memory.job
                        completed_item = geometry.item
                        complete_dependency_use()
                        memory.set_clear(completed_agent, True)
                        memory.finish_clear(completed_agent)
                        record_event("clear_done", agent=completed_agent)
                        if memory.phase == "verify":
                            memory.approve_completion(
                                all_inserted=all(memory.inserted.values()),
                                all_clear=all(memory.clear.values()),
                            )
                            env._desk_button_authorized = True
                            geometry = None
                            clear_chunks()
                            record_event("button_authorized")
                        else:
                            establish_dependency(completed_job, completed_item)
                            start_job()

            if memory.phase == "button" and getattr(env, "_desk_button_pressed", False):
                depth = float(base.rail_button_press_depth(env)[0, 0])
                memory.mark_button_pressed(agent="north_left", depth_m=depth)
                result["button_pressed"] = True
                record_event("button_pressed", depth_m=depth)
                start_desk_outfeed(env, MEMBER_NAMES)
                hold = torch.zeros_like(action)
                for outfeed_step in range(args.outfeed_max_steps):
                    drive_desk_outfeed(env)
                    result["supervisor_interventions"]["outfeed_zero_hold_steps"] += 1
                    trace(
                        "deploy_only_outfeed_hold",
                        phase=memory.phase,
                        supervisor_override=True,
                        applied_action="zero_relative_ee_hold",
                    )
                    runner.step(hold)
                    if desk_outfeed_metrics(env)["complete"]:
                        result["outbound_executed"] = True
                        record_event("outfeed_complete", outfeed_steps=outfeed_step + 1)
                        break
                result["success"] = bool(result["outbound_executed"])
                break

            if (
                args.phase_stall_limit > 0
                and step - last_progress_step >= args.phase_stall_limit
            ):
                stalled_steps = int(step - last_progress_step)
                previous_event = last_progress_event
                result["failure_reason"] = "phase_stall_timeout"
                result["stall_timeout"] = {
                    "phase": memory.phase,
                    "active_agent": memory.active_agent,
                    "last_progress_event": previous_event,
                    "last_progress_step": int(last_progress_step),
                    "timeout_step": int(step),
                    "limit_steps": int(args.phase_stall_limit),
                    "limit_seconds": float(args.phase_stall_limit / 10.0),
                }
                record_event(
                    "phase_stall_timeout",
                    phase=memory.phase,
                    active_agent=memory.active_agent,
                    last_progress_event=previous_event,
                    stalled_steps=stalled_steps,
                )
                break

            if step and step % 100 == 0:
                print("DESK_LEARNED_PROGRESS " + json.dumps({
                    "seed": args.seed, "step": step, "phase": memory.phase,
                    "active_agent": memory.active_agent,
                    "inserted": list(result["inserted_holes"]),
                }, sort_keys=True), flush=True)
        else:
            result["failure_reason"] = "max_steps"
    except BaseException as exc:
        result["failure_reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        finalize_dependencies()
        trace_file.close()
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        executor.shutdown(wait=False, cancel_futures=True)
        for client in clients.values():
            client.close()
        result.update(
            final_phase=memory.phase,
            steps=max(0, step + 1),
            seconds=max(0, step + 1) / 10.0,
            max_joint_motion_rad=max_joint_motion,
            early_button=bool(getattr(env, "_desk_early_button", False)),
        )
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print("DESK_LEARNED_RESULT " + json.dumps(result, sort_keys=True), flush=True)


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = make_env_cfg(
        args.seed,
        cameras=args.enable_cameras,
        episode_seconds=max(180.0, args.max_steps / 10.0 + 5.0),
    )
    cfg.sim.device = args.device
    runner = gym.make(base.TASK_ID if hasattr(base, "TASK_ID") else "PegInHole-Easy-Desk-Hybrid-Factory-v0", cfg=cfg)
    env = runner.unwrapped
    runner.reset(seed=args.seed)
    env._desk_button_authorized = False
    env._desk_early_button = False
    env._desk_button_pressed = False
    if args.enable_cameras:
        position_external_cameras(env)
        for _ in range(5):
            env.sim.render()
            env.scene.update(env.step_dt)
    try:
        print(
            "DESK_DISPATCH "
            + json.dumps(
                {
                    "mode": args.mode,
                    "seed": args.seed,
                    "deploy_outfeed": bool(args.deploy_outfeed),
                    "device": args.device,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if args.mode == "inspect":
            inspect(env, runner, Path(args.output).expanduser().resolve())
        elif args.mode == "render-audit":
            render_articulation_audit(env, runner, Path(args.output).expanduser().resolve())
        elif args.mode == "replay":
            replay_episode(env, runner, Path(args.output).expanduser().resolve())
        elif args.mode == "outfeed-audit":
            audit_deploy_outfeed(env, runner, Path(args.output).expanduser().resolve())
        elif args.mode == "learned-eval":
            run_learned_eval(env, runner, Path(args.output).expanduser().resolve())
        elif args.mode == "pilot-one":
            print(
                f"DESK_MODE_START mode=pilot-one job_index={args.pilot_job_index} "
                f"double_agent={args.double_agent}",
                flush=True,
            )
            run_sequence(env, runner, Path(args.output).expanduser().resolve(), full=False)
        else:
            run_sequence(env, runner, Path(args.output).expanduser().resolve(), full=True)
    finally:
        runner.close()


if __name__ == "__main__":
    failure = None
    try:
        main()
    except BaseException as exc:
        # SimulationApp.close() may terminate Kit with a clean status.  Emit
        # the real evaluator failure before shutdown and restore a non-zero
        # process status afterwards so batch evaluation cannot mark it passed.
        import traceback

        failure = exc
        traceback.print_exc()
    finally:
        simulation_app.close()
    if failure is not None:
        raise failure
