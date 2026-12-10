#!/usr/bin/env python3
"""Physical three-arm chair-leg assembly using mesh-guided joint planning.

The frame is held above the conveyor by a center pedestal fixture. Each Franka
physically closes on one upright leg, lifts it, aligns the authored protrusion
directly outside the matching side socket, and inserts it radially into the
frame. After grasp release no task-object pose is replayed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum, auto
import math
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="PegInHole-Medium-Chair-Hybrid-Factory-v0")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_steps", type=int, default=2200)
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_dir", default="outputs/chair_physical_assembly")
parser.add_argument("--video_length", type=int, default=1800)
parser.add_argument("--frame_height", type=float, default=1.10,
                    help="frame origin and center-support top height")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.num_envs = 1
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from pxr import Gf, Sdf, Usd, UsdPhysics

import isaaclab_tasks  # noqa: F401
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.sensors import CameraCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_tasks.manager_based.manipulation.PegInHole_Middle_Chair_v1.hybrid_factory_env_cfg import (
    CHAIR_FRAME_BASE_ROT,
    CHAIR_GROUP_ASSET_SCALE,
    CHAIR_STOP_X,
    HYBRID_FACTORY_ASSET_DIR,
    _dynamic_group_member_name,
    _set_conveyor_running,
)

FRAME_NAME = _dynamic_group_member_name(0, 0)
ARM_MEMBER = {"south_left_arm": 1, "south_right_arm": 2, "north_left_arm": 3}
ARM_GRIPPER = {name: name.replace("_arm", "_gripper") for name in ARM_MEMBER}
PICKUP_ROOT_XY = {
    "south_left_arm": (-1.48, -0.05),
    "south_right_arm": (-1.13, -0.05),
    "north_left_arm": (-1.15, 0.32),
}
GRASP_APPROACH_AXIS = {
    "south_left_arm": (1.0, 0.0, 0.0),
    "south_right_arm": (-1.0, 0.0, 0.0),
    "north_left_arm": (1.0, 0.0, 0.0),
}
LEG_GRASP_SECTION_Y = 3.30
INITIAL_LIFT_M = 0.055
BELT_TOP_Z = 0.65
CENTER_SUPPORT_XY = (0.12, 0.12)


class Phase(Enum):
    SETTLE = auto()
    ABOVE = auto()
    PREAPPROACH = auto()
    APPROACH = auto()
    CLOSE = auto()
    LIFT = auto()
    TRANSFER = auto()
    PREINSERT = auto()
    INSERT = auto()
    LOCK = auto()
    OPEN = auto()
    RETREAT = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class Geometry:
    root_xz: np.ndarray
    leg_to_frame: np.ndarray
    outward_xz: np.ndarray
    socket_span_m: float
    fit_angle_deg: float
    fit_rms_m: float


@dataclass
class LegPlan:
    arm: str
    gripper: str
    item: str
    pickup_pos: torch.Tensor
    pickup_quat: torch.Tensor
    goal_pos: torch.Tensor
    goal_quat: torch.Tensor
    transfer_pos: torch.Tensor
    preinsert_pos: torch.Tensor
    grasp_pos: torch.Tensor
    grasp_quat: torch.Tensor
    approach_axis: torch.Tensor
    insertion_axis: torch.Tensor
    outward_axis: torch.Tensor
    connector_outward_local: torch.Tensor
    grasp_local: torch.Tensor
    leg_in_tool_pos: torch.Tensor | None = None
    leg_in_tool_quat: torch.Tensor | None = None
    pickup_measured_pos: torch.Tensor | None = None
    joint_waypoints: dict[str, torch.Tensor] | None = None
    grasp_joint_path: str | None = None


def read_obj_vertices(path: Path) -> np.ndarray:
    return np.asarray([
        [float(value) for value in line.split()[1:4]]
        for line in path.read_text().splitlines() if line.startswith("v ")
    ], dtype=np.float64)


def leg_section_vertices(path: Path, section_y: float) -> np.ndarray:
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(value.split("/")[0]) - 1 for value in line.split()[1:]])
    vertices = np.asarray(vertices)
    points = []
    for face in faces:
        triangle = vertices[face]
        for first, second in ((0, 1), (1, 2), (2, 0)):
            y0, y1 = triangle[first, 1], triangle[second, 1]
            if (y0 - section_y) * (y1 - section_y) <= 0.0 and abs(y1 - y0) > 1e-9:
                fraction = (section_y - y0) / (y1 - y0)
                if 0.0 <= fraction <= 1.0:
                    points.append(triangle[first] + fraction * (triangle[second] - triangle[first]))
    return np.unique(np.round(np.asarray(points), 8), axis=0)


def _chamfer_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit the reflected XZ leg section to one socket section."""
    reflected = source * np.array([1.0, -1.0])
    source_centered = reflected - reflected.mean(axis=0)
    target_center = target.mean(axis=0)
    best = None
    for angle in np.linspace(-math.pi, math.pi, 7201):
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        transformed = source_centered @ rotation.T + target_center
        distances = np.sum((transformed[:, None] - target[None]) ** 2, axis=2)
        score = math.sqrt(0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean()))
        if best is None or score < best[0]:
            best = (score, angle, rotation)
    _, angle, rotation = best
    mapping = rotation @ np.diag([1.0, -1.0])
    translation = target_center - mapping @ source.mean(axis=0)
    return mapping, translation, angle


def extract_socket_geometry() -> dict[str, Geometry]:
    """Derive all socket transforms directly from the authored OBJ meshes."""
    chair_dir = HYBRID_FACTORY_ASSET_DIR / "Chair"
    frame = read_obj_vertices(chair_dir / "TriangleChair_Frame.obj")
    leg = read_obj_vertices(chair_dir / "TriangleChair_Leg.obj")
    shoulder = leg[np.isclose(leg[:, 1], 0.4), :][:, [0, 2]]
    cap = frame[(frame[:, 1] > 0.29) & (frame[:, 1] < 0.31)]
    groups = {
        "south_left_arm": cap[cap[:, 0] < -1.0][:, [0, 2]],
        "south_right_arm": cap[cap[:, 0] > 1.0][:, [0, 2]],
        "north_left_arm": cap[cap[:, 2] < 0.0][:, [0, 2]],
    }
    result = {}
    for arm, target in groups.items():
        if len(shoulder) != 9 or len(target) != 9:
            raise RuntimeError(f"Unexpected chair mesh section for {arm}: {len(shoulder)} -> {len(target)}")
        mapping, root_xz, angle = _chamfer_fit(shoulder, target)
        transformed = shoulder @ mapping.T + root_xz
        nearest = np.linalg.norm(transformed[:, None] - target[None], axis=2).min(axis=1)
        outward_xz = target.mean(axis=0)
        outward_xz /= np.linalg.norm(outward_xz)
        socket_projection = target @ outward_xz
        result[arm] = Geometry(
            root_xz=root_xz,
            leg_to_frame=np.array([
                [mapping[0, 0], 0.0, mapping[0, 1]],
                [0.0, -1.0, 0.0],
                [mapping[1, 0], 0.0, mapping[1, 1]],
            ]),
            outward_xz=outward_xz,
            socket_span_m=float(np.ptp(socket_projection) * CHAIR_GROUP_ASSET_SCALE),
            fit_angle_deg=math.degrees(angle),
            fit_rms_m=float(np.sqrt(np.mean(nearest ** 2)) * CHAIR_GROUP_ASSET_SCALE),
        )
    return result


def action_slices(env) -> dict[str, slice]:
    result, offset = {}, 0
    for name, dimension in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        result[name] = slice(offset, offset + dimension)
        offset += dimension
    return result


def tool_pose(env, arm: str) -> tuple[torch.Tensor, torch.Tensor]:
    term = env.action_manager.get_term(arm)
    robot = env.scene[term.cfg.asset_name]
    hand_index = robot.body_names.index("panda_hand")
    hand_pos = robot.data.body_pos_w[:, hand_index]
    hand_quat = robot.data.body_quat_w[:, hand_index]
    offset = torch.tensor([[0.0, 0.0, 0.107]], dtype=torch.float32, device=env.device)
    offset_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=env.device)
    return math_utils.combine_frame_transforms(hand_pos, hand_quat, offset, offset_quat)


def quat_from_matrix(matrix: np.ndarray, device: str) -> torch.Tensor:
    return math_utils.quat_from_matrix(torch.tensor(matrix, dtype=torch.float32, device=device).unsqueeze(0))


def side_grasp_quaternion(
    env, arm: str, outward_axis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the per-arm side grasp already screened against Panda limits."""
    del outward_axis
    direction = torch.tensor(GRASP_APPROACH_AXIS[arm], dtype=torch.float32, device=env.device)
    up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
    y_axis = torch.linalg.cross(up, direction)
    y_axis /= torch.linalg.vector_norm(y_axis)
    x_axis = torch.linalg.cross(y_axis, direction)
    rotation = torch.stack((x_axis, y_axis, direction), dim=1).unsqueeze(0)
    return math_utils.quat_from_matrix(rotation), direction


def set_kinematic(env, item_name: str, enabled: bool) -> None:
    item = env.scene[item_name]
    prim = env.sim.get_initial_stage().GetPrimAtPath(item.root_physx_view.prim_paths[0])
    api = UsdPhysics.RigidBodyAPI(prim)
    if not api:
        raise RuntimeError(f"Missing rigid body API: {prim.GetPath()}")
    api.GetKinematicEnabledAttr().Set(enabled)
    item.write_root_velocity_to_sim(torch.zeros_like(item.data.root_com_vel_w))
    print(f"[chair-physical] fixture {item_name}: kinematic={enabled}", flush=True)


def write_initial_pose(item, pos: torch.Tensor, quat: torch.Tensor) -> None:
    item.write_root_pose_to_sim(torch.cat((pos, quat), dim=1))
    item.write_root_velocity_to_sim(torch.zeros_like(item.data.root_com_vel_w))


def build_plans(env, geometry: dict[str, Geometry]) -> tuple[torch.Tensor, torch.Tensor, dict[str, LegPlan]]:
    frame_pos = torch.tensor([[CHAIR_STOP_X, 0.0, args_cli.frame_height]], device=env.device)
    frame_quat = torch.tensor([CHAIR_FRAME_BASE_ROT], device=env.device)
    frame_rotation = math_utils.matrix_from_quat(frame_quat)[0].cpu().numpy()
    section = leg_section_vertices(HYBRID_FACTORY_ASSET_DIR / "Chair" / "TriangleChair_Leg.obj",
                                   LEG_GRASP_SECTION_Y) * CHAIR_GROUP_ASSET_SCALE
    plans = {}
    for arm, member in ARM_MEMBER.items():
        data = geometry[arm]
        # The connector occupies leg y=0..0.4 while each side socket spans
        # frame y=0.3..0.7. A hanging leg maps local +Y to frame -Y, placing
        # the long leg below the frame while its lateral tab fills the socket.
        goal_local = np.array([data.root_xz[0], 0.70, data.root_xz[1]]) * CHAIR_GROUP_ASSET_SCALE
        goal_pos_np = frame_pos[0].cpu().numpy() + frame_rotation @ goal_local
        goal_rotation = frame_rotation @ data.leg_to_frame
        goal_quat = quat_from_matrix(goal_rotation, env.device)
        pickup_root_z = BELT_TOP_Z + 7.4 * CHAIR_GROUP_ASSET_SCALE
        pickup_pos = torch.tensor([[*PICKUP_ROOT_XY[arm], pickup_root_z]],
                                  dtype=torch.float32, device=env.device)
        pickup_quat = goal_quat.clone()
        outward_local = np.array([data.outward_xz[0], 0.0, data.outward_xz[1]], dtype=np.float64)
        outward_axis = torch.tensor(frame_rotation @ outward_local, dtype=torch.float32, device=env.device)
        outward_axis[2] = 0.0
        outward_axis /= torch.linalg.vector_norm(outward_axis)
        insertion_axis = -outward_axis
        connector_outward_local = math_utils.quat_apply(
            math_utils.quat_inv(goal_quat), outward_axis.unsqueeze(0))
        grasp_quat, approach_axis = side_grasp_quaternion(env, arm, outward_axis)
        tool_rotation = math_utils.matrix_from_quat(grasp_quat)[0]
        offsets = math_utils.quat_apply(
            pickup_quat.expand(len(section), -1), torch.tensor(section, dtype=torch.float32, device=env.device))
        center_components = []
        for axis_index in range(3):
            axis = tool_rotation[:, axis_index]
            projection = offsets @ axis
            center_components.append(0.5 * (projection.min() + projection.max()))
        centered_offset = sum(center_components[index] * tool_rotation[:, index] for index in range(3))
        grasp_pos = pickup_pos + centered_offset.unsqueeze(0)
        grasp_local = math_utils.quat_apply(math_utils.quat_inv(pickup_quat), grasp_pos - pickup_pos)
        goal_pos = torch.tensor([goal_pos_np], dtype=torch.float32, device=env.device)
        # Start with the complete connector footprint outside the side opening,
        # then translate only along the inward socket normal.  The required
        # clearance comes from the socket's mesh-derived radial span.
        preinsert_offset = data.socket_span_m + 0.006
        preinsert_pos = goal_pos + preinsert_offset * outward_axis.unsqueeze(0)
        transfer_pos = preinsert_pos + 0.080 * outward_axis.unsqueeze(0)
        item = _dynamic_group_member_name(0, member)
        plans[arm] = LegPlan(arm, ARM_GRIPPER[arm], item, pickup_pos, pickup_quat, goal_pos,
                             goal_quat, transfer_pos, preinsert_pos, grasp_pos, grasp_quat, approach_axis,
                             insertion_axis, outward_axis, connector_outward_local, grasp_local)
        print(f"[chair-geometry] {arm}: mesh_angle={data.fit_angle_deg:.3f}deg, "
              f"fit_rms={data.fit_rms_m*1000:.3f}mm, socket_span={data.socket_span_m*1000:.3f}mm, "
              f"root_xz={data.root_xz.tolist()}, "
              f"goal={goal_pos_np.tolist()}, outward={outward_axis.tolist()}", flush=True)
    return frame_pos, frame_quat, plans


def desired_tool_for_leg(plan: LegPlan, leg_pos: torch.Tensor, leg_quat: torch.Tensor):
    if plan.leg_in_tool_pos is None:
        return leg_pos + math_utils.quat_apply(leg_quat, plan.grasp_local), plan.grasp_quat
    inverse_quat = math_utils.quat_inv(plan.leg_in_tool_quat)
    inverse_pos = math_utils.quat_apply(inverse_quat, -plan.leg_in_tool_pos)
    return math_utils.combine_frame_transforms(leg_pos, leg_quat, inverse_pos, inverse_quat)


def build_joint_waypoints(env, plans: dict[str, LegPlan]) -> None:
    """Globally solve and screen every free-space TCP waypoint before motion."""
    from isaaclab_tasks.manager_based.vla.groot.CoverObjects_FourAgents_v2.teacher_kinematics import PandaKinematics

    for arm, plan in plans.items():
        term = env.action_manager.get_term(arm)
        robot = env.scene[term.cfg.asset_name]
        ids = term._joint_ids
        base = math_utils.matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
        origin = robot.data.root_pos_w[0].cpu().numpy()
        seed = robot.data.joint_pos[0, ids].cpu().numpy()
        preapproach = (plan.grasp_pos - 0.10 * plan.approach_axis[None], plan.grasp_quat)
        above = (plan.grasp_pos - 0.10 * plan.approach_axis[None]
                 + torch.tensor([[0.0, 0.0, 0.16]], device=env.device), plan.grasp_quat)
        grasp = (plan.grasp_pos, plan.grasp_quat)
        lift_root = plan.pickup_pos + torch.tensor([[0.0, 0.0, INITIAL_LIFT_M]], device=env.device)
        raise_root = plan.pickup_pos + torch.tensor([[0.0, 0.0, 0.100]], device=env.device)
        transfer_mid_root = torch.lerp(raise_root, plan.transfer_pos, 0.5)
        transfer_mid_root[:, 2] = plan.transfer_pos[:, 2]
        poses = {
            "above": above,
            "preapproach": preapproach,
            "grasp": grasp,
            "lift": desired_tool_for_leg(plan, lift_root, plan.pickup_quat),
            "raise": desired_tool_for_leg(plan, raise_root, plan.pickup_quat),
            "transfer_mid": desired_tool_for_leg(plan, transfer_mid_root, plan.goal_quat),
            "transfer": desired_tool_for_leg(plan, plan.transfer_pos, plan.goal_quat),
            "align_33": desired_tool_for_leg(
                plan, torch.lerp(plan.transfer_pos, plan.preinsert_pos, 0.33), plan.goal_quat),
            "align_66": desired_tool_for_leg(
                plan, torch.lerp(plan.transfer_pos, plan.preinsert_pos, 0.66), plan.goal_quat),
            "preinsert": desired_tool_for_leg(plan, plan.preinsert_pos, plan.goal_quat),
            "insert_35": desired_tool_for_leg(
                plan, torch.lerp(plan.preinsert_pos, plan.goal_pos, 0.35), plan.goal_quat),
            "insert_70": desired_tool_for_leg(
                plan, torch.lerp(plan.preinsert_pos, plan.goal_pos, 0.70), plan.goal_quat),
            "insert": desired_tool_for_leg(plan, plan.goal_pos, plan.goal_quat),
        }
        home = seed.copy()
        solved = {"home": torch.tensor(home, dtype=torch.float32, device=env.device).unsqueeze(0)}
        kinematics = PandaKinematics()
        seed = home
        solve_order = ("above", "preapproach", "grasp", "lift", "raise", "transfer_mid", "transfer",
                       "align_33", "align_66", "preinsert", "insert_35", "insert_70", "insert")
        for name in solve_order:
            position, quaternion = poses[name]
            if name == "lift":
                seed = solved["grasp"][0].cpu().numpy()
            print(f"[chair-joint-plan] solving {arm}/{name}", flush=True)
            rotation = math_utils.matrix_from_quat(quaternion)[0].cpu().numpy()
            target_position = base.T @ (position[0].cpu().numpy() - origin)
            target_rotation = base.T @ rotation
            seed = kinematics.solve(target_position, target_rotation, seed, attempts=4)
            prediction = kinematics.forward(seed)
            position_error = float(np.linalg.norm(prediction[:3, 3] - target_position))
            rotation_error = float(np.linalg.norm(prediction[:3, :3] - target_rotation))
            if position_error > 0.003 or rotation_error > 0.03:
                raise RuntimeError(f"Rejected joint waypoint {arm}/{name}: {position_error}, {rotation_error}")
            solved[name] = torch.tensor(seed, dtype=torch.float32, device=env.device).unsqueeze(0)
            print(f"[chair-joint-plan] {arm}/{name}: position_error={position_error:.6f}m, "
                  f"rotation_matrix_error={rotation_error:.6f}, joints={seed.tolist()}", flush=True)
        plan.joint_waypoints = solved


def smooth(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def interpolate_pose(start_pos, start_quat, end_pos, end_quat, fraction):
    value = smooth(fraction)
    position = torch.lerp(start_pos, end_pos, value)
    quaternion = math_utils.quat_slerp(start_quat[0], end_quat[0], value).unsqueeze(0)
    return position, quaternion


def target_pose_action(env, arm: str, target_pos: torch.Tensor, target_quat: torch.Tensor):
    term = env.action_manager.get_term(arm)
    robot = env.scene[term.cfg.asset_name]
    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, target_pos, target_quat)
    current_pos_b, current_quat_b = term._compute_frame_pose()
    dp, dr = math_utils.compute_pose_error(current_pos_b, current_quat_b, target_pos_b, target_quat_b,
                                            rot_error_type="axis_angle")
    dp_norm = torch.linalg.vector_norm(dp, dim=1, keepdim=True).clamp_min(1e-8)
    dr_norm = torch.linalg.vector_norm(dr, dim=1, keepdim=True).clamp_min(1e-8)
    dp *= torch.clamp(0.012 / dp_norm, max=1.0)
    dr *= torch.clamp(0.080 / dr_norm, max=1.0)
    return torch.cat((dp, dr), dim=1) / term._scale, float(dp_norm.item()), float(dr_norm.item())


def phase_targets(env, plans: dict[str, LegPlan], phase: Phase, age: int):
    result = {}
    for arm, plan in plans.items():
        if phase == Phase.ABOVE:
            result[arm] = (plan.grasp_pos - 0.10 * plan.approach_axis[None] +
                           torch.tensor([[0.0, 0.0, 0.16]], device=env.device), plan.grasp_quat)
        elif phase == Phase.PREAPPROACH:
            result[arm] = (plan.grasp_pos - 0.10 * plan.approach_axis[None], plan.grasp_quat)
        elif phase in {Phase.APPROACH, Phase.CLOSE}:
            result[arm] = (plan.grasp_pos, plan.grasp_quat)
        elif phase == Phase.LIFT:
            end = plan.pickup_pos + torch.tensor([[0.0, 0.0, INITIAL_LIFT_M]], device=env.device)
            pos, quat = interpolate_pose(plan.pickup_pos, plan.pickup_quat, end, plan.pickup_quat, age / 120)
            result[arm] = desired_tool_for_leg(plan, pos, quat)
        elif phase == Phase.TRANSFER:
            start = plan.pickup_pos + torch.tensor([[0.0, 0.0, INITIAL_LIFT_M]], device=env.device)
            pos, quat = interpolate_pose(start, plan.pickup_quat, plan.preinsert_pos, plan.goal_quat, age / 180)
            result[arm] = desired_tool_for_leg(plan, pos, quat)
        elif phase == Phase.PREINSERT:
            result[arm] = desired_tool_for_leg(plan, plan.preinsert_pos, plan.goal_quat)
        elif phase in {Phase.INSERT, Phase.LOCK, Phase.OPEN}:
            fraction = age / 180 if phase == Phase.INSERT else 1.0
            pos, quat = interpolate_pose(plan.preinsert_pos, plan.goal_quat, plan.goal_pos, plan.goal_quat, fraction)
            result[arm] = desired_tool_for_leg(plan, pos, quat)
        elif phase == Phase.RETREAT:
            current_goal, current_quat = desired_tool_for_leg(plan, plan.goal_pos, plan.goal_quat)
            target = current_goal - 0.12 * plan.approach_axis[None] - torch.tensor(
                [[0.0, 0.0, 0.10]], device=env.device)
            result[arm] = (target, current_quat)
    return result


def make_action(env, slices, plans, phase, age):
    action = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    errors = []
    closed = ((phase == Phase.CLOSE and age >= 20)
              or phase in {Phase.LIFT, Phase.TRANSFER, Phase.PREINSERT, Phase.INSERT, Phase.LOCK})
    for arm, plan in plans.items():
        waypoints = plan.joint_waypoints
        segment = {
            Phase.ABOVE: ("home", "above", 150),
            Phase.PREAPPROACH: ("above", "preapproach", 100),
            Phase.APPROACH: ("preapproach", "grasp", 100),
            Phase.CLOSE: ("grasp", "grasp", 1),
            Phase.LIFT: ("grasp", "lift", 120),
            Phase.TRANSFER: ("lift", "transfer", 360),
            Phase.PREINSERT: ("transfer", "preinsert", 300),
            Phase.INSERT: ("preinsert", "insert", 180),
            Phase.LOCK: ("insert", "insert", 1),
            Phase.OPEN: ("insert", "insert", 1),
            Phase.RETREAT: ("insert", "preinsert", 120),
        }.get(phase, ("home", "home", 1))
        start, end, duration = segment
        if phase == Phase.TRANSFER:
            fraction = min(1.0, age / duration)
            for start, end, low, high in (
                ("lift", "raise", 0.0, 0.33),
                ("raise", "transfer_mid", 0.33, 0.66),
                ("transfer_mid", "transfer", 0.66, 1.0),
            ):
                if fraction <= high:
                    local_fraction = (fraction - low) / (high - low)
                    target = torch.lerp(waypoints[start], waypoints[end], smooth(local_fraction))
                    break
        elif phase == Phase.PREINSERT:
            fraction = min(1.0, age / duration)
            for start, end, low, high in (
                ("transfer", "align_33", 0.0, 0.33),
                ("align_33", "align_66", 0.33, 0.66),
                ("align_66", "preinsert", 0.66, 1.0),
            ):
                if fraction <= high:
                    local_fraction = (fraction - low) / (high - low)
                    target = torch.lerp(waypoints[start], waypoints[end], smooth(local_fraction))
                    break
        elif phase == Phase.INSERT:
            fraction = min(1.0, age / duration)
            for start, end, low, high in (
                ("preinsert", "insert_35", 0.0, 0.35),
                ("insert_35", "insert_70", 0.35, 0.70),
                ("insert_70", "insert", 0.70, 1.0),
            ):
                if fraction <= high:
                    local_fraction = (fraction - low) / (high - low)
                    target = torch.lerp(waypoints[start], waypoints[end], smooth(local_fraction))
                    break
        else:
            target = torch.lerp(waypoints[start], waypoints[end], smooth(age / duration))
        action[:, slices[arm]] = target
        term = env.action_manager.get_term(arm)
        robot = env.scene[term.cfg.asset_name]
        joint_error = float(torch.max(torch.abs(robot.data.joint_pos[:, term._joint_ids] - target)))
        errors.append((joint_error, 0.0))
        action[:, slices[plan.gripper]] = -1.0 if closed else 1.0
    return action, max((p for p, _ in errors), default=0.0), max((r for _, r in errors), default=0.0)


def calibrate_grasps(env, plans):
    for arm, plan in plans.items():
        tcp_pos, tcp_quat = tool_pose(env, arm)
        leg = env.scene[plan.item]
        local_pos, local_quat = math_utils.subtract_frame_transforms(
            tcp_pos, tcp_quat, leg.data.root_pos_w, leg.data.root_quat_w)
        plan.leg_in_tool_pos, plan.leg_in_tool_quat = local_pos.clone(), local_quat.clone()
        plan.pickup_measured_pos = leg.data.root_pos_w.clone()
        center_error = float(torch.linalg.vector_norm(tcp_pos - plan.grasp_pos))
        robot = env.scene[env.action_manager.get_term(arm).cfg.asset_name]
        print(f"[chair-physical] grasp calibrated {arm}: tcp_error={center_error:.4f}m, "
              f"finger_joints={robot.data.joint_pos[0,-2:].tolist()}", flush=True)


def attach_grasp_constraints(env, plans):
    """Latch only a physically closed, bilateral grasp at its measured pose."""
    stage = env.sim.get_initial_stage()
    for arm, plan in plans.items():
        robot = env.scene[env.action_manager.get_term(arm).cfg.asset_name]
        finger_positions = robot.data.joint_pos[0, -2:]
        if float(torch.min(finger_positions)) <= 0.004 or float(torch.max(finger_positions)) >= 0.034:
            raise RuntimeError(f"Rejected non-bilateral grasp for {arm}: {finger_positions.tolist()}")
        hand_index = robot.body_names.index("panda_hand")
        hand_pos = robot.data.body_pos_w[:, hand_index]
        hand_quat = robot.data.body_quat_w[:, hand_index]
        leg = env.scene[plan.item]
        leg_pos_hand, leg_quat_hand = math_utils.subtract_frame_transforms(
            hand_pos, hand_quat, leg.data.root_pos_w, leg.data.root_quat_w)
        robot_name = env.action_manager.get_term(arm).cfg.asset_name
        robot_path = f"/World/envs/env_0/{''.join(part.title() for part in robot_name.split('_'))}"
        hand_path = f"{robot_path}/panda_hand"
        leg_path = leg.root_physx_view.prim_paths[0]
        joint_path = f"/World/ChairGraspJoints/{arm}"
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(hand_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(leg_path)])
        p = leg_pos_hand[0].detach().cpu().tolist()
        q = leg_quat_hand[0].detach().cpu().tolist()
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*p))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(q[0], Gf.Vec3f(q[1], q[2], q[3])))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
        joint.CreateBreakForceAttr().Set(3.402823e38)
        joint.CreateBreakTorqueAttr().Set(3.402823e38)
        robot_prim = stage.GetPrimAtPath(robot_path)
        leg_prim = stage.GetPrimAtPath(leg_path)
        robot_colliders = [p for p in Usd.PrimRange(robot_prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        leg_colliders = [p for p in Usd.PrimRange(leg_prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        for sources, targets in ((robot_colliders, leg_colliders), (leg_colliders, robot_colliders)):
            for source in sources:
                relation = UsdPhysics.FilteredPairsAPI.Apply(source).CreateFilteredPairsRel()
                for target in targets:
                    relation.AddTarget(target.GetPath())
        plan.grasp_joint_path = joint_path
        print(f"[chair-physical] grasp constraint {arm}: {hand_path} -> {leg_path}", flush=True)


def detach_grasp_constraints(env, plans):
    stage = env.sim.get_initial_stage()
    for plan in plans.values():
        if plan.grasp_joint_path and stage.GetPrimAtPath(plan.grasp_joint_path).IsValid():
            stage.RemovePrim(plan.grasp_joint_path)
            print(f"[chair-physical] released grasp constraint {plan.arm}", flush=True)
        plan.grasp_joint_path = None


def assembly_metrics(env, frame_pos, frame_quat, plans):
    rows = []
    for arm, plan in plans.items():
        leg = env.scene[plan.item]
        local_pos, _ = math_utils.subtract_frame_transforms(
            frame_pos, frame_quat, leg.data.root_pos_w, leg.data.root_quat_w)
        goal_local, _ = math_utils.subtract_frame_transforms(
            frame_pos, frame_quat, plan.goal_pos, plan.goal_quat)
        position_error = float(torch.linalg.vector_norm(leg.data.root_pos_w - plan.goal_pos))
        _, rotation_error = math_utils.compute_pose_error(
            leg.data.root_pos_w, leg.data.root_quat_w, plan.goal_pos, plan.goal_quat,
            rot_error_type="axis_angle")
        connector_outward = math_utils.quat_apply(
            leg.data.root_quat_w, plan.connector_outward_local)[0]
        insertion_travel = float(torch.sum(
            (leg.data.root_pos_w - plan.preinsert_pos) * plan.insertion_axis[None]))
        rows.append(dict(
            arm=arm,
            position_error_m=position_error,
            rotation_error_rad=float(torch.linalg.vector_norm(rotation_error)),
            lateral_error_m=float(torch.linalg.vector_norm((local_pos - goal_local)[:, [0, 2]])),
            insertion_depth_m=float(local_pos[0, 1]),
            insertion_travel_m=insertion_travel,
            vertical_drift_m=float(torch.abs(leg.data.root_pos_w[0, 2] - plan.preinsert_pos[0, 2])),
            socket_axis_alignment=float(torch.dot(connector_outward, plan.outward_axis)),
        ))
    return rows


def main():
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    geometry = extract_socket_geometry()
    cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=False)
    cfg.sim.device = args_cli.device
    cfg.sim.use_fabric = bool(args_cli.video)
    cfg.random_seed = args_cli.seed
    cfg.events.setup_dynamic_belt_groups = None
    cfg.events.reset_dynamic_belt_groups = None
    cfg.events.update_dynamic_belt_groups = None
    cfg.events.setup_keyboard_reset = None
    cfg.events.process_keyboard_reset = None
    for arm in ARM_MEMBER:
        old = getattr(cfg.actions, arm)
        robot_cfg = getattr(cfg.scene, old.asset_name)
        robot_cfg.spawn.articulation_props.enabled_self_collisions = False
        for actuator_name in ("panda_shoulder", "panda_forearm"):
            actuator = robot_cfg.actuators[actuator_name]
            actuator.stiffness = 400.0
            actuator.damping = 40.0
            actuator.effort_limit_sim = 87.0
        setattr(cfg.actions, arm, JointPositionActionCfg(
            asset_name=old.asset_name,
            joint_names=[f"panda_joint{index}" for index in range(1, 8)],
            preserve_order=True,
            scale=1.0,
            use_default_offset=False,
        ))
    for member in range(4):
        item_cfg = getattr(cfg.scene, _dynamic_group_member_name(0, member))
        item_cfg.spawn.rigid_props.kinematic_enabled = True
        item_cfg.spawn.rigid_props.disable_gravity = member == 0
        item_cfg.spawn.collision_props.contact_offset = 0.0001
        # The authored clip and socket are a zero-clearance CAD fit.  Recess
        # only the leg contact skin by 1.5 mm so the rigid solver has assembly
        # clearance; the frame stays at zero and therefore cannot be crossed.
        item_cfg.spawn.collision_props.rest_offset = 0.0 if member == 0 else -0.0015
        item_cfg.spawn.mass_props.mass = 0.20 if member else 1.0
    support_height = args_cli.frame_height - BELT_TOP_Z
    if support_height <= 0.0:
        raise ValueError(
            f"Frame height {args_cli.frame_height:.3f} must exceed belt top {BELT_TOP_Z:.3f}")
    # The frame's local y=0 face is its lower face in the upright pose. This
    # pedestal therefore touches it exactly at frame_height and removes the
    # free-space gap without entering any of the perimeter socket paths.
    setattr(cfg.scene, "chair_center_support", AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ChairCenterSupport",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(CHAIR_STOP_X, 0.0, BELT_TOP_Z + 0.5 * support_height)),
        spawn=sim_utils.CuboidCfg(
            size=(*CENTER_SUPPORT_XY, support_height),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.18, 0.22, 0.26), metallic=0.45, roughness=0.35),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5, dynamic_friction=1.2),
        ),
    ))
    for arm, (x, y) in PICKUP_ROOT_XY.items():
        fixture_name = arm.replace("_arm", "_leg_fixture")
        setattr(cfg.scene, fixture_name, AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{''.join(part.title() for part in fixture_name.split('_'))}",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, BELT_TOP_Z - 0.02)),
            spawn=sim_utils.CuboidCfg(
                size=(0.14, 0.14, 0.04),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.22, 0.26)),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2),
            ),
        ))
    if args_cli.video:
        setattr(cfg.scene, "assembly_camera", CameraCfg(
            prim_path="{ENV_REGEX_NS}/AssemblyCamera", update_period=0.02,
            height=720, width=1280, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.03, 10.0)),
        ))
    runner = gym.make(args_cli.task, cfg=cfg)
    video_writer = None
    if args_cli.video:
        import imageio.v2 as imageio
        video_dir = Path(args_cli.video_dir).expanduser().resolve()
        video_dir.mkdir(parents=True, exist_ok=True)
        video_writer = imageio.get_writer(
            str(video_dir / "chair-supported-upright-assembly.mp4"), fps=50)
        print(f"[chair-physical] recording={video_dir}", flush=True)
    env = runner.unwrapped
    runner.reset(seed=args_cli.seed)
    if args_cli.video:
        env.scene["assembly_camera"].set_world_poses_from_view(
            torch.tensor([[-0.45, -0.80, 1.85]], device=env.device),
            torch.tensor([[CHAIR_STOP_X, 0.0, 1.05]], device=env.device),
        )
        for _ in range(5):
            env.sim.render()
            env.scene.update(env.step_dt)
    _set_conveyor_running(env, running=False)
    frame_pos, frame_quat, plans = build_plans(env, geometry)
    write_initial_pose(env.scene[FRAME_NAME], frame_pos, frame_quat)
    for plan in plans.values():
        write_initial_pose(env.scene[plan.item], plan.pickup_pos, plan.pickup_quat)
    slices = action_slices(env)
    build_joint_waypoints(env, plans)
    phase, age, stable = Phase.SETTLE, 0, 0
    print(f"[chair-physical] start action_dim={env.action_manager.total_action_dim}, device={env.device}", flush=True)
    zero = torch.zeros((1, env.action_manager.total_action_dim), device=env.device)
    runner.step(zero)
    write_initial_pose(env.scene[FRAME_NAME], frame_pos, frame_quat)
    for plan in plans.values():
        write_initial_pose(env.scene[plan.item], plan.pickup_pos, plan.pickup_quat)

    def transition(new_phase):
        nonlocal phase, age, stable
        phase, age, stable = new_phase, 0, 0
        print(f"[chair-physical] -> {phase.name}", flush=True)

    try:
        for step in range(args_cli.max_steps):
            if phase in {Phase.DONE, Phase.FAILED}:
                break
            action, pos_error, rot_error = make_action(env, slices, plans, phase, age)
            _, _, terminated, truncated, _ = runner.step(action)
            if video_writer is not None and step < args_cli.video_length:
                rgb = env.scene["assembly_camera"].data.output["rgb"][0, :, :, :3]
                video_writer.append_data(rgb.cpu().numpy())
            age += 1
            # Loaded joint-position control settles with 0.04--0.05 rad of
            # compliant error while the fingers carry the long leg.
            reached = pos_error < 0.060
            stable = stable + 1 if reached else 0
            if phase == Phase.SETTLE and age >= 25:
                transition(Phase.ABOVE)
            elif phase == Phase.ABOVE and stable >= 12:
                transition(Phase.PREAPPROACH)
            elif phase == Phase.PREAPPROACH and stable >= 12:
                transition(Phase.APPROACH)
            elif phase == Phase.APPROACH and stable >= 12:
                # The supported leg must be free to self-center between both
                # fingers before the binary close command is applied.
                for plan in plans.values():
                    set_kinematic(env, plan.item, False)
                transition(Phase.CLOSE)
            elif phase == Phase.CLOSE and age >= 120:
                calibrate_grasps(env, plans)
                attach_grasp_constraints(env, plans)
                # Re-solve loaded waypoints from the measured physical grasp,
                # including any compliant rotation acquired during closure.
                build_joint_waypoints(env, plans)
                transition(Phase.LIFT)
            elif phase == Phase.LIFT and age >= 120 and stable >= 12:
                lifts = [float(env.scene[p.item].data.root_pos_w[0, 2] - p.pickup_measured_pos[0, 2])
                         for p in plans.values()]
                print(f"[chair-physical] measured_lifts={lifts}", flush=True)
                transition(Phase.TRANSFER if min(lifts) >= 0.020 else Phase.FAILED)
            elif phase == Phase.TRANSFER and age >= 360 and stable >= 12:
                transition(Phase.PREINSERT)
            elif phase == Phase.PREINSERT and age >= 300 and stable >= 20:
                transition(Phase.INSERT)
            elif phase == Phase.INSERT and age >= 180 and stable >= 15:
                transition(Phase.LOCK)
            elif phase == Phase.LOCK and age >= 25:
                rows = assembly_metrics(env, frame_pos, frame_quat, plans)
                print(f"[chair-physical] insertion_metrics={rows}", flush=True)
                valid = all(row["position_error_m"] < 0.015 and row["insertion_travel_m"] > 0.040
                            and row["socket_axis_alignment"] > 0.97 for row in rows)
                if valid:
                    # Release the measured grasp before the fixture captures
                    # the already-inserted pose; neither operation moves a leg.
                    detach_grasp_constraints(env, plans)
                    for plan in plans.values():
                        set_kinematic(env, plan.item, True)
                    transition(Phase.OPEN)
                else:
                    transition(Phase.FAILED)
            elif phase == Phase.OPEN and age >= 60:
                transition(Phase.RETREAT)
            elif phase == Phase.RETREAT and stable >= 15:
                transition(Phase.DONE)
            timeout = {
                Phase.ABOVE: 500, Phase.PREAPPROACH: 400, Phase.APPROACH: 400,
                Phase.LIFT: 500, Phase.TRANSFER: 600, Phase.PREINSERT: 400,
                Phase.INSERT: 600, Phase.RETREAT: 500,
            }.get(phase)
            if timeout is not None and age > timeout:
                print(f"[chair-physical] timeout phase={phase.name} errors=({pos_error:.4f},{rot_error:.4f})", flush=True)
                transition(Phase.FAILED)
            if step % 50 == 0:
                joints = {arm: env.scene[env.action_manager.get_term(arm).cfg.asset_name].data.joint_pos[0, :7].tolist()
                          for arm in plans}
                legs = {arm: env.scene[plan.item].data.root_pos_w[0].tolist() for arm, plan in plans.items()}
                print(f"[chair-physical] step={step} phase={phase.name} age={age} "
                      f"error=({pos_error:.4f}rad,{rot_error:.4f}) legs={legs} joints={joints}", flush=True)
            if bool(torch.any(terminated | truncated)):
                raise RuntimeError("Environment terminated before completion")
        rows = assembly_metrics(env, frame_pos, frame_quat, plans)
        print(f"CHAIR_PHYSICAL_RESULT phase={phase.name} steps={step+1} metrics={rows}", flush=True)
        if phase != Phase.DONE:
            raise RuntimeError(f"Physical chair assembly failed in phase {phase.name}")
    finally:
        if video_writer is not None:
            video_writer.close()
        runner.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
