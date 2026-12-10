# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Hybrid factory environment with one seeded chair group on the conveyor."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import MISSING
from pathlib import Path

import torch
from isaacsim.core.utils.extensions import enable_extension
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import schemas
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.utils import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from .assembly_cell import HybridFactoryBackgroundCfg

enable_extension("isaacsim.asset.gen.conveyor")

HYBRID_FACTORY_ASSET_DIR = Path(__file__).resolve().parent / "assets"
HYBRID_CONVEYOR_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "hybrid_conveyor.usd")

RAIL_BUTTON_FRAME = str(HYBRID_FACTORY_ASSET_DIR / "RailButton" / "RailButton_Frame.usd")
RAIL_BUTTON_BUTTON = str(HYBRID_FACTORY_ASSET_DIR / "RailButton" / "RailButton_Button.usd")

# The frame and red button share one root pose because the source meshes are
# modeled with the button already resting on top of the frame.
RAIL_BUTTON_ROOT_POS = (-1.63877,0.67349,0.63998)
RAIL_BUTTON_ROOT_ROT = (0.7071068, 0.7071068, 0.0, 0.0)
RAIL_BUTTON_ASSET_SCALE = 0.03
RAIL_BUTTON_PUSH_DEPTH = 0.010
RAIL_BUTTON_MAX_TRAVEL = 0.032
RAIL_BUTTON_RELEASE_DEPTH = 0.004
RAIL_BUTTON_DRIVE_STIFFNESS = 350.0
RAIL_BUTTON_DRIVE_DAMPING = 12.0
RAIL_BUTTON_DRIVE_MAX_FORCE = 80.0
RAIL_BUTTON_TERMINATION_DELAY_S = 3.0
RAIL_DEBUG_ENABLED = True
RAIL_DEBUG_DEPTH_LOG_STEP = 0.002

CHAIR_FRAME_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Chair" / "TriangleChair_Frame.usd")
CHAIR_LEG_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Chair" / "TriangleChair_Leg.usd")
CHAIR_LEG_COUNT = 3
SOUTH_LEFT_ROBOT_X = -1.63881
SOUTH_RIGHT_ROBOT_X = -0.97446

ROBOT_STATIONS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("robot_north_left", (-1.30308,0.6426,0.65161), (0.7071068, 0.0, 0.0, -0.7071068)),
    ("robot_south_left", (SOUTH_LEFT_ROBOT_X, -0.64172, 0.65161), (0.7071068, 0.0, 0.0, 0.7071068)),
    ("robot_south_right", (SOUTH_RIGHT_ROBOT_X, -0.64172, 0.65161), (0.7071068, 0.0, 0.0, 0.7071068)),
)


FRANKA_DEFAULT_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.569,
    "panda_joint3": 0.0,
    "panda_joint4": -2.810,
    "panda_joint5": 0.0,
    "panda_joint6": 3.037,
    "panda_joint7": 0.741,
    "panda_finger_joint.*": 0.04,
}

DYNAMIC_GROUP_ROOT_PATH = "/World/DynamicAssemblyGroups"

# The chair frame defines the group center. One leg is placed to its left and
# two legs form a Y-separated column on its right. The chair stops halfway
# between the two south robots after a short 0.35 m conveyor approach.
CHAIR_STOP_X = 0.5 * (SOUTH_LEFT_ROBOT_X + SOUTH_RIGHT_ROBOT_X)
DYNAMIC_GROUP_SPAWN_OFFSET_TOWARD_FIRST_CONVEYOR = 0.35
DYNAMIC_GROUP_SPAWN_CENTER = (
    CHAIR_STOP_X + DYNAMIC_GROUP_SPAWN_OFFSET_TOWARD_FIRST_CONVEYOR,
    0.0,
    0.65,
)
DEFAULT_DYNAMIC_GROUP_SPAWN_SEED = 0

# Translation noise is applied only in X and Y (metres). The chair frame has a
# fixed world-Z yaw.  At zero yaw, the frame's two-hole local +Z face points
# toward the two south robots and its one-hole local -Z face points north.
# The lying legs point away from the frame:
# +90 degrees on the left and -90 degrees on the right, with seeded yaw noise
# around them.
DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY = (0.01, 0.01)
DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY = (0.003, 0.003)
# VLA collection randomly permutes the three visual leg identities across
# reachable pickup zones. The identity-to-zone permutation and the continuous
# jitter are both seeded. This preserves a real visual assignment problem
# without sampling poses that require a robot to reach through the chair frame.
# Values are relative to the frame/group center.
CHAIR_PICKUP_ZONE_OFFSETS = {
    "north_left": (0.18, 0.27),
    "south_left": (-0.17, -0.27),
    "south_right": (0.19, -0.27),
}
CHAIR_PICKUP_ZONE_JITTER_XY = (0.04, 0.035)
CHAIR_PICKUP_ZONE_YAW_DEG = {
    "north_left": -155.0,
    "south_left": 90.0,
    "south_right": -90.0,
}
CHAIR_PICKUP_ZONE_YAW_NOISE_DEG = 15.0
CHAIR_FRAME_DEFAULT_YAW_DEG = 0.0
CHAIR_LEFT_LEG_DEFAULT_YAW_DEG = 90.0
CHAIR_RIGHT_LEG_DEFAULT_YAW_DEG = -90.0
DYNAMIC_GROUP_ORIENTATION_NOISE_YAW_DEG = 45.0
# Match the sum of the two 5 mm PhysX contact offsets, so objects are not only
# geometrically separate but also start outside one another's contact envelope.
DYNAMIC_GROUP_MIN_MEMBER_CLEARANCE = 0.010
DYNAMIC_GROUP_POSE_SAMPLE_ATTEMPTS = 100
CHAIR_GROUP_ASSET_SCALE = 0.045
CHAIR_GROUP_LEG_X_SPACING = 0.22
CHAIR_GROUP_LEG_Y_OFFSET = 0.15
# Source-mesh bounds used by the planar OBB test. The frame's +90-degree X
# rotation maps its local X/Z axes onto the conveyor plane. A lying leg keeps
# its local X/Y axes in the conveyor plane.
CHAIR_FRAME_LOCAL_X_BOUNDS = (-3.70932, 3.70932)
CHAIR_FRAME_LOCAL_Z_BOUNDS = (-2.1666, 3.7)
CHAIR_LEG_LOCAL_X_BOUNDS = (-0.870271, 0.757935)
CHAIR_LEG_LOCAL_Y_BOUNDS = (0.0, 7.4)
CHAIR_LEG_LOCAL_Z_BOUNDS = (-0.106952, 1.080113)
# Member index is simulator provenance only. The learned coordinator sees the
# corresponding color/count code in RGB and receives no member index.
CHAIR_LEG_LABELS = ("LEG_A", "LEG_B", "LEG_C")
CHAIR_LEG_LABEL_COLORS = (
    (0.90, 0.08, 0.06),  # LEG_A: one red band
    (0.05, 0.78, 0.12),  # LEG_B: two green bands
    (0.05, 0.20, 0.95),  # LEG_C: three blue bands
)
CHAIR_LEG_LYING_SPAWN_Z = (
    DYNAMIC_GROUP_SPAWN_CENTER[2] - CHAIR_LEG_LOCAL_Z_BOUNDS[0] * CHAIR_GROUP_ASSET_SCALE
)
CHAIR_FRAME_BASE_ROT = (0.7071068, 0.7071068, 0.0, 0.0)
CHAIR_LEG_LYING_ROT = (1.0, 0.0, 0.0, 0.0)
DYNAMIC_GROUP_POOL_SIZE = 1
DYNAMIC_GROUP_DELETE_Z_BELOW = 0.15

RAIL_SPEED = 0.25
RAIL_RESTART_WAKE_SPEED = 0.01


def _prim_position_along_conveyor_axis(prim: Usd.Prim, axis_sign: float, belt_axis: int) -> float:
    """Return a stable ordering value for conveyor segments along the belt axis."""

    xformable = UsdGeom.Xformable(prim)
    if xformable:
        world_from_prim = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        if belt_axis == 0:
            world_translation = float(world_from_prim.ExtractTranslation()[0])
        elif belt_axis == 1:
            world_translation = float(world_from_prim.ExtractTranslation()[1])
        elif belt_axis == 2:
            world_translation = float(world_from_prim.ExtractTranslation()[2])
        return axis_sign * world_translation
    return 0.0


def spawn_conveyor_with_surface_velocity(
    prim_path: str,
    cfg: "ConveyorUsdFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the conveyor USD and apply PhysX surface velocity to its belt physics prims."""

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    conveyor_prim = stage.GetPrimAtPath(prim_path)

    target_prims_by_path: dict[str, Usd.Prim] = {}
    for candidate_prim in Usd.PrimRange(conveyor_prim):
        prim_name = candidate_prim.GetName().lower()
        prim_path_text = str(candidate_prim.GetPath()).lower()
        is_graph_prim = "conveyorbeltgraph" in prim_path_text or "conveyornode" in prim_path_text
        is_belt_prim = "belt" in prim_name or "/belt" in prim_path_text
        has_surface_api = candidate_prim.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI)
        has_rigid_or_collision = candidate_prim.HasAPI(UsdPhysics.RigidBodyAPI) or candidate_prim.HasAPI(
            UsdPhysics.CollisionAPI
        )

        if is_graph_prim:
            continue
        if has_surface_api:
            target_prims_by_path[str(candidate_prim.GetPath())] = candidate_prim
        elif is_belt_prim and has_rigid_or_collision:
            target_prims_by_path[str(candidate_prim.GetPath())] = candidate_prim

    target_prims = list(target_prims_by_path.values())

    if cfg.surface_velocity[0] != 0.0:
        belt_direction = 1.0 if cfg.surface_velocity[0] >= 0.0 else -1.0
        belt_axis = 0
    elif cfg.surface_velocity[1] != 0.0:
        belt_direction = 1.0 if cfg.surface_velocity[1] >= 0.0 else -1.0
        belt_axis = 1
    elif cfg.surface_velocity[2] != 0.0:
        belt_direction = 1.0 if cfg.surface_velocity[2] >= 0.0 else -1.0
        belt_axis = 2

    ordered_target_prims = sorted(
        target_prims,
        key=lambda target_prim: (
            _prim_position_along_conveyor_axis(target_prim, belt_direction, belt_axis),
            str(target_prim.GetPath()),
        ),
    )
    stopped_target_paths = set()
    if cfg.stopped_head_segment_count > 0:
        stopped_target_paths = {
            str(target_prim.GetPath()) for target_prim in ordered_target_prims[: cfg.stopped_head_segment_count]
        }

    for target_prim in target_prims:
        target_path = str(target_prim.GetPath())
        target_velocity = cfg.head_segment_velocity if target_path in stopped_target_paths else cfg.surface_velocity
        velocity = Gf.Vec3f(*target_velocity)
        has_rigid_ancestor = False
        parent_prim = target_prim.GetParent()
        while parent_prim.IsValid() and parent_prim != conveyor_prim:
            if parent_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                has_rigid_ancestor = True
                break
            parent_prim = parent_prim.GetParent()

        if target_prim.HasAPI(UsdPhysics.CollisionAPI) and target_prim.GetTypeName() == "Mesh":
            schemas.define_mesh_collision_properties(
                target_path,
                schemas.SDFMeshPropertiesCfg(),
                stage=stage,
            )
        if target_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_api = UsdPhysics.RigidBodyAPI.Apply(target_prim)
            rigid_api.CreateKinematicEnabledAttr(True).Set(True)
        elif not has_rigid_ancestor:
            rigid_api = UsdPhysics.RigidBodyAPI.Apply(target_prim)
            rigid_api.CreateKinematicEnabledAttr(True).Set(True)
        surface_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(target_prim)
        surface_api.CreateSurfaceVelocityEnabledAttr(True).Set(True)
        surface_api.CreateSurfaceVelocityLocalSpaceAttr(True).Set(cfg.surface_velocity_local_space)
        surface_api.CreateSurfaceVelocityAttr().Set(velocity)

        mesh_collision_api = UsdPhysics.MeshCollisionAPI(target_prim)
        collision_approximation = mesh_collision_api.GetApproximationAttr().Get() if mesh_collision_api else "n/a"
        print(
            "[INFO]: Applied conveyor surface velocity "
            f"{tuple(velocity)} to {target_prim.GetPath()} "
            f"(type={target_prim.GetTypeName()}, rigid={target_prim.HasAPI(UsdPhysics.RigidBodyAPI)}, "
            f"collision={target_prim.HasAPI(UsdPhysics.CollisionAPI)}, "
            f"approximation={collision_approximation}, "
            f"rigid_ancestor={has_rigid_ancestor})"
        )

    if not target_prims:
        print(f"[WARN]: No conveyor belt physics prims found under {prim_path}; surface velocity not applied.")
    else:
        print(f"[INFO]: Conveyor surface velocity target count: {len(target_prims)}")

    graph_prims = [
        graph_prim
        for graph_prim in stage.Traverse()
        if graph_prim.GetName() == "ConveyorBeltGraph" and str(graph_prim.GetPath()).startswith(prim_path)
    ]
    ordered_graph_prims = sorted(
        graph_prims,
        key=lambda graph_prim: (
            _prim_position_along_conveyor_axis(graph_prim, belt_direction, belt_axis),
            str(graph_prim.GetPath()),
        ),
    )
    stopped_graph_paths = set()
    if cfg.stopped_head_segment_count > 0:
        stopped_graph_paths = {
            str(graph_prim.GetPath()) for graph_prim in ordered_graph_prims[: cfg.stopped_head_segment_count]
        }
    for graph_prim in stage.Traverse():
        if graph_prim.GetName() != "ConveyorBeltGraph":
            continue
        graph_path = str(graph_prim.GetPath())
        if not graph_path.startswith(prim_path):
            continue
        graph_velocity = (
            abs(float(cfg.head_segment_velocity[belt_axis]))
            if graph_path in stopped_graph_paths
            else abs(float(cfg.surface_velocity[belt_axis]))
        )
        velocity_attr = graph_prim.GetAttribute("graph:variable:Velocity")
        if velocity_attr.IsValid():
            velocity_attr.Set(graph_velocity)
        conveyor_node = stage.GetPrimAtPath(f"{graph_path}/ConveyorNode")
        if not conveyor_node.IsValid():
            continue
        direction_attr = conveyor_node.GetAttribute("inputs:direction")

        if direction_attr.IsValid():
            if belt_axis == 0:
                direction_attr.Set(Gf.Vec3f(belt_direction, 0.0, 0.0))
            elif belt_axis == 1:
                direction_attr.Set(Gf.Vec3f(0.0, belt_direction, 0.0))
            elif belt_axis == 2:
                direction_attr.Set(Gf.Vec3f(0.0, 0.0, belt_direction))

        animate_direction_attr = conveyor_node.GetAttribute("inputs:animateDirection")

        if animate_direction_attr.IsValid():
            if belt_axis == 0:
                animate_direction_attr.Set(Gf.Vec2f(belt_direction, 0.0))
            elif belt_axis == 1:
                animate_direction_attr.Set(Gf.Vec2f(0.0, belt_direction))

        velocity_input_attr = conveyor_node.GetAttribute("inputs:velocity")
        if velocity_input_attr.IsValid():
            velocity_input_attr.Set(graph_velocity)
        print(f"[INFO]: Set conveyor graph velocity {graph_velocity} at {graph_path}")

    return prim


@configclass
class ConveyorUsdFileCfg(sim_utils.UsdFileCfg):
    """USD spawn config that applies moving-surface physics to conveyor belt prims."""

    func: Callable = spawn_conveyor_with_surface_velocity
    surface_velocity: tuple[float, float, float] = (-RAIL_SPEED, 0, 0.0)
    surface_velocity_local_space: bool = False
    stopped_head_segment_count: int = 0
    head_segment_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


@configclass
class ItemUsdFileCfg(sim_utils.UsdFileCfg):
    physics_material: sim_utils.RigidBodyMaterialCfg | None = None
    mesh_sdf_resolution: int = 256


def spawn_item_as_rigid_object(
    prim_path: str,
    cfg: ItemUsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a visual USD and define the physics schemas needed by ``RigidObject``.

    ``UsdFileCfg`` only modifies existing physics schemas in referenced USD files. The local assembly assets do not
    contain those schemas, so we define them after the files are referenced into the stage.
    """

    rigid_props = cfg.rigid_props
    collision_props = cfg.collision_props
    mass_props = cfg.mass_props
    physics_material = cfg.physics_material

    cfg.rigid_props = None
    cfg.collision_props = None
    cfg.mass_props = None

    try:
        prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    finally:
        cfg.rigid_props = rigid_props
        cfg.collision_props = collision_props
        cfg.mass_props = mass_props

    stage = sim_utils.get_current_stage()
    prim_paths = sim_utils.find_matching_prim_paths(prim_path, stage=stage)

    if not prim_paths:
        prim_paths = [str(prim.GetPath())]

    for prim_path in prim_paths:
        material_path = f"{prim_path}/physicsMaterial"
        if physics_material is not None:
            physics_material.func(material_path, physics_material)

        prim_object = stage.GetPrimAtPath(prim_path)
        existing_rigid_prims = [prim for prim in Usd.PrimRange(prim_object) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        rigid_prims = existing_rigid_prims if existing_rigid_prims else [prim_object]

        for rigid_prim in rigid_prims:
            rigid_prim_path = str(rigid_prim.GetPath())
            if rigid_props is not None:
                schemas.define_rigid_body_properties(rigid_prim_path, rigid_props, stage=stage)
            if mass_props is not None:
                schemas.define_mass_properties(rigid_prim_path, mass_props, stage=stage)

        for child_prim in Usd.PrimRange(prim_object):
            # Imported OBJ/USD assets can contain more than one render mesh.
            # Give every geometric child a collider so no visible part is
            # accidentally non-physical.
            if child_prim.IsA(UsdGeom.Gprim):
                child_path = str(child_prim.GetPath())
                if collision_props is not None:
                    schemas.define_collision_properties(child_path, collision_props, stage=stage)
                if child_prim.IsA(UsdGeom.Mesh):
                    schemas.define_mesh_collision_properties(
                        child_path,
                        schemas.SDFMeshPropertiesCfg(
                            sdf_margin=0.0,
                            sdf_resolution=cfg.mesh_sdf_resolution,
                        ),
                        stage=stage,
                    )
                if physics_material is not None:
                    sim_utils.bind_physics_material(child_path, material_path, stage=stage)

    return prim


def spawn_rail_button_with_prismatic_joint(
    prim_path: str,
    cfg: "RailButtonUsdFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the red button and constrain it to spring-loaded Z travel."""

    prim = spawn_item_as_rigid_object(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    stage = sim_utils.get_current_stage()
    button_paths = sim_utils.find_matching_prim_paths(prim_path, stage=stage) or [str(prim.GetPath())]
    for button_path in button_paths:
        parent_path, _ = button_path.rsplit("/", 1)
        frame_path = f"{parent_path}/{cfg.frame_prim_name}"
        joint_path = f"{parent_path}/{cfg.joint_prim_name}"
        frame_prim = stage.GetPrimAtPath(frame_path)
        button_prim = stage.GetPrimAtPath(button_path)
        if not frame_prim.IsValid():
            raise RuntimeError(f"Rail button frame must be spawned before the red button: {frame_path}")
        frame_body = next((child for child in Usd.PrimRange(frame_prim) if child.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        button_body = next(
            (child for child in Usd.PrimRange(button_prim) if child.HasAPI(UsdPhysics.RigidBodyAPI)), None
        )
        if frame_body is None or button_body is None:
            raise RuntimeError("Rail button frame and red button must each contain one rigid body.")

        joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([frame_body.GetPath()])
        joint.CreateBody1Rel().SetTargets([button_body.GetPath()])
        # The imported meshes are rotated +90 degrees about X, so their local
        # +Y axis is world +Z. Negative joint travel is therefore a downward press.
        joint.CreateAxisAttr(UsdPhysics.Tokens.y)
        joint.CreateLowerLimitAttr(-cfg.max_travel)
        joint.CreateUpperLimitAttr(0.0)
        joint.CreateCollisionEnabledAttr(False)

        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        drive.CreateStiffnessAttr(cfg.drive_stiffness)
        drive.CreateDampingAttr(cfg.drive_damping)
        drive.CreateMaxForceAttr(cfg.drive_max_force)
        print(f"[INFO]: Created spring-loaded rail button joint at {joint_path}")
    return prim


@configclass
class RailButtonUsdFileCfg(ItemUsdFileCfg):
    """USD config for the movable red rail button."""

    func: Callable = spawn_rail_button_with_prismatic_joint
    frame_prim_name: str = "RailButtonFrame"
    joint_prim_name: str = "RailButtonJoint"
    max_travel: float = RAIL_BUTTON_MAX_TRAVEL
    drive_stiffness: float = RAIL_BUTTON_DRIVE_STIFFNESS
    drive_damping: float = RAIL_BUTTON_DRIVE_DAMPING
    drive_max_force: float = RAIL_BUTTON_DRIVE_MAX_FORCE


def _rail_button_asset_cfg(*, movable: bool) -> RigidObjectCfg:
    """Create the fixed frame or spring-loaded red button asset config."""

    usd_path = RAIL_BUTTON_BUTTON if movable else RAIL_BUTTON_FRAME
    prim_name = "RailButtonRed" if movable else "RailButtonFrame"
    spawn_cfg_type = RailButtonUsdFileCfg if movable else ItemUsdFileCfg
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(pos=RAIL_BUTTON_ROOT_POS, rot=RAIL_BUTTON_ROOT_ROT),
        spawn=spawn_cfg_type(
            func=spawn_rail_button_with_prismatic_joint if movable else spawn_item_as_rigid_object,
            usd_path=usd_path,
            scale=(RAIL_BUTTON_ASSET_SCALE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=not movable,
                disable_gravity=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.20 if movable else 1.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0,
                dynamic_friction=0.8,
                restitution=0.0,
            ),
        ),
    )


def _dynamic_group_member_count(group_index: int) -> int:
    return 1 + CHAIR_LEG_COUNT


def _dynamic_group_member_name(group_index: int, member_index: int) -> str:
    return f"assembly_{group_index:06d}_member_{member_index:02d}"


def _dynamic_group_member_path(group_index: int, member_index: int) -> str:
    return f"{DYNAMIC_GROUP_ROOT_PATH}/Group_{group_index:06d}/Member_{member_index:02d}"


def _dynamic_group_storage_pos(group_index: int, member_index: int) -> tuple[float, float, float]:
    """Keep collidable inactive members separated below and outside the cell."""

    return (10.0 + group_index, -4.0 + 1.5 * member_index, -3.0)


def _dynamic_group_member_base_orientation(
    group_index: int, member_index: int
) -> tuple[float, float, float, float]:
    """Return the frame pose or a leg pose lying flat on the conveyor."""

    return CHAIR_FRAME_BASE_ROT if member_index == 0 else CHAIR_LEG_LYING_ROT


def _dynamic_group_member_asset_cfg(group_index: int, member_index: int) -> RigidObjectCfg:
    """Create one collidable member of the chair group."""

    if not 0 <= member_index <= CHAIR_LEG_COUNT:
        raise ValueError(f"Invalid member index {member_index} for assembly group {group_index}")
    usd_path = CHAIR_FRAME_USD_PATH if member_index == 0 else CHAIR_LEG_USD_PATH
    return RigidObjectCfg(
        prim_path=_dynamic_group_member_path(group_index, member_index),
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=_dynamic_group_storage_pos(group_index, member_index),
            rot=_dynamic_group_member_base_orientation(group_index, member_index),
        ),
        spawn=ItemUsdFileCfg(
            func=spawn_item_as_rigid_object,
            usd_path=usd_path,
            scale=(CHAIR_GROUP_ASSET_SCALE,) * 3,
            # The side sockets are only 18 mm high.  A high-resolution frame
            # SDF preserves their authored opening instead of voxel-closing it.
            mesh_sdf_resolution=1024 if member_index == 0 else 512,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.005,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5,
                dynamic_friction=1.5,
                restitution=0.0,
            ),
        ),
    )


def _set_dynamic_item_visible(stage: Usd.Stage, item_path: str, visible: bool) -> None:
    item_prim = stage.GetPrimAtPath(item_path)
    if not item_prim.IsValid():
        return
    imageable = UsdGeom.Imageable(item_prim)
    imageable.MakeVisible() if visible else imageable.MakeInvisible()


def _sync_dynamic_item_usd_pose(
    stage: Usd.Stage,
    rigid_body_path: str,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float],
) -> None:
    """Mirror a rigid body's world pose to USD for an aligned viewport frame."""

    rigid_body_prim = stage.GetPrimAtPath(rigid_body_path)
    if not rigid_body_prim.IsValid():
        raise RuntimeError(f"Cannot synchronize missing rigid-body prim: {rigid_body_path}")

    local_position, local_orientation = sim_utils.convert_world_pose_to_local(
        position,
        orientation,
        ref_prim=rigid_body_prim.GetParent(),
    )
    translation_attr = rigid_body_prim.GetAttribute("xformOp:translate")
    orientation_attr = rigid_body_prim.GetAttribute("xformOp:orient")
    current_translation = translation_attr.Get() if translation_attr.IsValid() else None
    current_orientation = orientation_attr.Get() if orientation_attr.IsValid() else None
    if current_translation is None or current_orientation is None:
        sim_utils.standardize_xform_ops(
            rigid_body_prim,
            translation=local_position,
            orientation=local_orientation,
        )
        return

    translation_attr.Set(type(current_translation)(Gf.Vec3d(*local_position)))
    orientation_attr.Set(type(current_orientation)(Gf.Quatd(*local_orientation)))


def _dynamic_item_rigid_body_path(item) -> str:
    """Return the USD prim path controlled by a dynamic item's PhysX view."""

    rigid_body_paths = item.root_physx_view.prim_paths
    if not rigid_body_paths:
        raise RuntimeError(f"Dynamic item has no PhysX rigid-body prim: {item.cfg.prim_path}")
    return str(rigid_body_paths[0])


def _write_dynamic_item_state(
    env,
    item_name: str,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float],
    *,
    visible: bool,
) -> None:
    stage = env.sim.get_initial_stage()
    viewport_stage = sim_utils.get_current_stage()
    item = env.scene[item_name]
    item_path = str(item.cfg.prim_path)
    rigid_body_path = _dynamic_item_rigid_body_path(item)
    root_pose = torch.tensor(
        [[*position, *orientation]],
        device=item.device,
    )
    root_velocity = torch.zeros((1, 6), device=item.device)
    _sync_dynamic_item_usd_pose(viewport_stage, rigid_body_path, position, orientation)
    item.write_root_pose_to_sim(root_pose)
    rigid_api = UsdPhysics.RigidBodyAPI(viewport_stage.GetPrimAtPath(rigid_body_path))
    kinematic = bool(rigid_api and rigid_api.GetKinematicEnabledAttr().Get())
    if not kinematic:
        item.write_root_velocity_to_sim(root_velocity)
    _set_dynamic_item_visible(stage, item_path, visible)


def _quaternion_multiply(
    lhs: tuple[float, float, float, float], rhs: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Multiply two WXYZ quaternions."""

    lw, lx, ly, lz = lhs
    rw, rx, ry, rz = rhs
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _orientation_with_world_yaw(
    base_orientation: tuple[float, float, float, float], yaw_rad: float
) -> tuple[float, float, float, float]:
    """Apply world-frame Z yaw to a member's collision-safe base pose."""

    half_yaw = 0.5 * yaw_rad
    yaw_orientation = (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))
    orientation = _quaternion_multiply(yaw_orientation, base_orientation)
    norm = math.sqrt(sum(component * component for component in orientation))
    return tuple(component / norm for component in orientation)


def _rotate_xy(vector: tuple[float, float], yaw_rad: float) -> tuple[float, float]:
    cos_yaw = math.cos(yaw_rad)
    sin_yaw = math.sin(yaw_rad)
    return (
        cos_yaw * vector[0] - sin_yaw * vector[1],
        sin_yaw * vector[0] + cos_yaw * vector[1],
    )


def _chair_member_planar_obb(
    member_index: int, position: tuple[float, float, float], yaw_rad: float
) -> tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]:
    """Return (center, X axis, Y axis, half extents) for a chair member."""

    if member_index == 0:
        x_bounds = CHAIR_FRAME_LOCAL_X_BOUNDS
        second_axis_bounds = CHAIR_FRAME_LOCAL_Z_BOUNDS
        second_axis_sign = -1.0
    else:
        x_bounds = CHAIR_LEG_LOCAL_X_BOUNDS
        second_axis_bounds = CHAIR_LEG_LOCAL_Y_BOUNDS
        second_axis_sign = 1.0

    # The frame maps local +Z to planar -Y; a lying leg maps local +Y to planar +Y.
    local_center = (
        0.5 * sum(x_bounds) * CHAIR_GROUP_ASSET_SCALE,
        second_axis_sign * 0.5 * sum(second_axis_bounds) * CHAIR_GROUP_ASSET_SCALE,
    )
    half_extents = (
        0.5 * (x_bounds[1] - x_bounds[0]) * CHAIR_GROUP_ASSET_SCALE,
        0.5 * (second_axis_bounds[1] - second_axis_bounds[0]) * CHAIR_GROUP_ASSET_SCALE,
    )

    center_offset = _rotate_xy(local_center, yaw_rad)
    center = (position[0] + center_offset[0], position[1] + center_offset[1])
    x_axis = _rotate_xy((1.0, 0.0), yaw_rad)
    y_axis = _rotate_xy((0.0, 1.0), yaw_rad)
    return center, x_axis, y_axis, half_extents


def _planar_obbs_overlap(
    first: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    second: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    clearance: float,
) -> bool:
    """Test two 2-D oriented boxes with an additional required clearance."""

    first_center, first_x_axis, first_y_axis, first_half_extents = first
    second_center, second_x_axis, second_y_axis, second_half_extents = second
    center_delta = (
        second_center[0] - first_center[0],
        second_center[1] - first_center[1],
    )

    for axis in (first_x_axis, first_y_axis, second_x_axis, second_y_axis):
        center_distance = abs(center_delta[0] * axis[0] + center_delta[1] * axis[1])
        first_radius = first_half_extents[0] * abs(
            first_x_axis[0] * axis[0] + first_x_axis[1] * axis[1]
        ) + first_half_extents[1] * abs(first_y_axis[0] * axis[0] + first_y_axis[1] * axis[1])
        second_radius = second_half_extents[0] * abs(
            second_x_axis[0] * axis[0] + second_x_axis[1] * axis[1]
        ) + second_half_extents[1] * abs(second_y_axis[0] * axis[0] + second_y_axis[1] * axis[1])
        if center_distance >= first_radius + second_radius + clearance:
            return False
    return True


def _chair_spawn_poses_are_collision_safe(
    positions: list[tuple[float, float, float]], yaw_values: list[float]
) -> bool:
    boxes = [
        _chair_member_planar_obb(member_index, position, yaw_values[member_index])
        for member_index, position in enumerate(positions)
    ]
    return all(
        not _planar_obbs_overlap(boxes[first_index], boxes[second_index], DYNAMIC_GROUP_MIN_MEMBER_CLEARANCE)
        for first_index in range(len(boxes))
        for second_index in range(first_index + 1, len(boxes))
    )


def _group_spawn_values_are_distinct(
    positions: list[tuple[float, float, float]], yaw_values: list[float]
) -> bool:
    """Return whether every member has a distinct X, Y, and world-Z yaw."""

    member_count = len(positions)
    return (
        len({position[0] for position in positions}) == member_count
        and len({position[1] for position in positions}) == member_count
        and len(set(yaw_values)) == member_count
    )


def _reset_dynamic_group_spawn_rng(env) -> None:
    """Reset the private pose RNG from ``random_seed`` or the environment seed."""

    # ManagerBasedEnv.seed() calls torch.manual_seed(), so this also reflects a
    # seed passed directly to env.reset(seed=...). Unlike the module-level
    # random generator, this RNG cannot be perturbed by unrelated task code.
    configured_seed = getattr(env.cfg, "random_seed", None)
    spawn_seed = int(torch.initial_seed() if configured_seed is None else configured_seed)
    env._dynamic_group_spawn_seed = spawn_seed
    env._dynamic_group_spawn_rng = random.Random(spawn_seed)
    env._dynamic_group_spawn_sequence_index = 0


def _sample_group_spawn_poses(
    env, group_index: int
) -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Sample fixed-Z poses with distinct XY/yaw values and no planar overlap.

    ``scatter_chair_legs`` selects the labelled, reachable-zone VLA task. Leg
    identities are shuffled between zones and receive continuous XY/yaw
    randomization. The grouped legacy layout remains available for diagnostics.
    """

    member_count = _dynamic_group_member_count(group_index)
    rng = env._dynamic_group_spawn_rng
    center_x = DYNAMIC_GROUP_SPAWN_CENTER[0] + rng.uniform(
        -DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY[0], DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY[0]
    )
    center_y = DYNAMIC_GROUP_SPAWN_CENTER[1] + rng.uniform(
        -DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY[1], DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY[1]
    )

    pickup_zone_names = list(CHAIR_PICKUP_ZONE_OFFSETS)
    if getattr(env.cfg, "scatter_chair_legs", False):
        rng.shuffle(pickup_zone_names)

    for attempt in range(DYNAMIC_GROUP_POSE_SAMPLE_ATTEMPTS):
        positions: list[tuple[float, float, float]] = []
        yaw_values: list[float] = []
        orientations: list[tuple[float, float, float, float]] = []
        for member_index in range(member_count):
            if member_index == 0:
                x_offset = 0.0
                y_offset = 0.0
            elif getattr(env.cfg, "scatter_chair_legs", False):
                zone_name = pickup_zone_names[member_index - 1]
                zone_x, zone_y = CHAIR_PICKUP_ZONE_OFFSETS[zone_name]
                x_offset = zone_x + rng.uniform(
                    -CHAIR_PICKUP_ZONE_JITTER_XY[0], CHAIR_PICKUP_ZONE_JITTER_XY[0]
                )
                y_offset = zone_y + rng.uniform(
                    -CHAIR_PICKUP_ZONE_JITTER_XY[1], CHAIR_PICKUP_ZONE_JITTER_XY[1]
                )
            else:
                repeated_part_index = member_index - 1
                is_left_leg = repeated_part_index == 0
                if is_left_leg:
                    x_offset = -CHAIR_GROUP_LEG_X_SPACING
                    y_offset = 0.0
                else:
                    x_offset = CHAIR_GROUP_LEG_X_SPACING
                    y_offset = -CHAIR_GROUP_LEG_Y_OFFSET if repeated_part_index == 1 else CHAIR_GROUP_LEG_Y_OFFSET
            x = center_x + x_offset + rng.uniform(
                -DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY[0],
                DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY[0],
            )
            y = center_y + y_offset + rng.uniform(
                -DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY[1],
                DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY[1],
            )
            z = DYNAMIC_GROUP_SPAWN_CENTER[2] if member_index == 0 else CHAIR_LEG_LYING_SPAWN_Z
            if member_index == 0:
                yaw_rad = math.radians(CHAIR_FRAME_DEFAULT_YAW_DEG)
            else:
                if getattr(env.cfg, "scatter_chair_legs", False):
                    zone_name = pickup_zone_names[member_index - 1]
                    yaw_rad = math.radians(
                        CHAIR_PICKUP_ZONE_YAW_DEG[zone_name]
                        + rng.uniform(
                            -CHAIR_PICKUP_ZONE_YAW_NOISE_DEG,
                            CHAIR_PICKUP_ZONE_YAW_NOISE_DEG,
                        )
                    )
                else:
                    leg_default_yaw_deg = (
                        CHAIR_LEFT_LEG_DEFAULT_YAW_DEG if is_left_leg else CHAIR_RIGHT_LEG_DEFAULT_YAW_DEG
                    )
                    yaw_rad = math.radians(
                        leg_default_yaw_deg
                        + rng.uniform(-DYNAMIC_GROUP_ORIENTATION_NOISE_YAW_DEG, DYNAMIC_GROUP_ORIENTATION_NOISE_YAW_DEG)
                    )
            position = (x, y, z)
            positions.append(position)
            yaw_values.append(yaw_rad)
            orientations.append(
                _orientation_with_world_yaw(
                    _dynamic_group_member_base_orientation(group_index, member_index),
                    yaw_rad,
                )
            )

        values_are_distinct = _group_spawn_values_are_distinct(positions, yaw_values)
        poses_are_collision_safe = _chair_spawn_poses_are_collision_safe(positions, yaw_values)
        if values_are_distinct and poses_are_collision_safe:
            sequence_index = env._dynamic_group_spawn_sequence_index
            env._dynamic_group_spawn_sequence_index += 1
            env._dynamic_group_spawn_record = {
                "seed": int(env._dynamic_group_spawn_seed),
                "sequence": int(sequence_index),
                "scatter_chair_legs": bool(getattr(env.cfg, "scatter_chair_legs", False)),
                "members": {
                    "frame" if member_index == 0 else CHAIR_LEG_LABELS[member_index - 1]: {
                        "member_index": member_index,
                        "position": list(position),
                        "yaw_rad": float(yaw_rad),
                        **(
                            {"pickup_zone": pickup_zone_names[member_index - 1]}
                            if member_index > 0 and getattr(env.cfg, "scatter_chair_legs", False)
                            else {}
                        ),
                    }
                    for member_index, (position, yaw_rad) in enumerate(zip(positions, yaw_values))
                },
            }
            print(
                "[INFO]: Sampled collision-safe chair spawn poses: "
                f"seed={env._dynamic_group_spawn_seed}, sequence={sequence_index}, attempts={attempt + 1}"
            )
            for member_index, (position, yaw_rad) in enumerate(zip(positions, yaw_values)):
                print(
                    f"[SPAWN POSE]: group={group_index}, member={member_index}, "
                    f"position={position}, yaw_deg={math.degrees(yaw_rad):.6f}"
                )
            return list(zip(positions, orientations))

    raise RuntimeError(
        "Could not sample a distinct, non-overlapping chair group after "
        f"{DYNAMIC_GROUP_POSE_SAMPLE_ATTEMPTS} attempts. Adjust pose noise or increase member spacing."
    )


def _setup_chair_leg_visual_labels(env) -> None:
    """Attach visual-only color/count codes to the three physical legs.

    One red, two green, and three blue bands encode LEG_A/B/C. Repeated bands
    remain distinguishable in grayscale, inherit the rigid-body transform, and
    add no collision shape or mass.
    """

    if getattr(env, "_chair_visual_labels_ready", False):
        return
    stage = env.sim.get_initial_stage()
    for member_index, (label, color) in enumerate(
        zip(CHAIR_LEG_LABELS, CHAIR_LEG_LABEL_COLORS), start=1
    ):
        item = env.scene[_dynamic_group_member_name(0, member_index)]
        root_path = item.root_physx_view.prim_paths[0]
        for band_index in range(member_index):
            cube = UsdGeom.Cube.Define(
                stage, f"{root_path}/VisualLabel_{label}_{band_index}"
            )
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            cube.CreateDisplayOpacityAttr([1.0])
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(
                Gf.Vec3d(0.0, 2.95 + 0.42 * band_index, 0.49)
            )
            xform.AddScaleOp().Set(Gf.Vec3d(1.72, 0.20, 1.24))
        print(
            f"[INFO]: Added visual label {label}: bands={member_index}, "
            f"color={color}, member={member_index}"
        )
    env._chair_visual_labels_ready = True


def _activate_dynamic_group(env, group_index: int) -> None:
    """Activate the frame and every repeated part in the same event tick."""

    poses = _sample_group_spawn_poses(env, group_index)
    for member_index, (position, orientation) in enumerate(poses):
        _write_dynamic_item_state(
            env,
            _dynamic_group_member_name(group_index, member_index),
            position,
            orientation,
            visible=True,
        )
    env._dynamic_belt_active_group_indices.append(group_index)
    print(f"[INFO]: Activated chair group {group_index} together: 1 frame + {CHAIR_LEG_COUNT} legs")


def _deactivate_dynamic_group(env, group_index: int) -> None:
    for member_index in range(_dynamic_group_member_count(group_index)):
        _write_dynamic_item_state(
            env,
            _dynamic_group_member_name(group_index, member_index),
            _dynamic_group_storage_pos(group_index, member_index),
            _dynamic_group_member_base_orientation(group_index, member_index),
            visible=False,
        )


def setup_dynamic_belt_groups(env, env_ids) -> None:
    """Initialize the seeded chair group."""

    _setup_chair_leg_visual_labels(env)
    reset_dynamic_belt_groups(env, env_ids)
    print(f"[INFO]: Dynamic chair group ready upstream of the south-robot midpoint x={CHAIR_STOP_X:.6f}.")


def reset_dynamic_belt_groups(env, env_ids) -> None:
    _reset_dynamic_group_spawn_rng(env)
    env._dynamic_belt_active_group_indices = []
    env._dynamic_group_center_stop_completed = False

    for group_index in range(DYNAMIC_GROUP_POOL_SIZE):
        _deactivate_dynamic_group(env, group_index)

    _activate_dynamic_group(env, 0)
    print(f"[INFO]: Dynamic chair group reset with spawn seed {env._dynamic_group_spawn_seed}.")


def _dynamic_group_center_x(env, group_index: int) -> float:
    """Return the chair-frame X position, which defines the group center."""

    chair_frame = env.scene[_dynamic_group_member_name(group_index, 0)]
    return float(chair_frame.data.root_pos_w[0, 0])


def _stop_dynamic_group_at_south_robot_midpoint(env, group_index: int) -> None:
    """Center the chair between the south robots and zero every member's velocity."""

    position_correction_x = CHAIR_STOP_X - _dynamic_group_center_x(env, group_index)
    for member_index in range(_dynamic_group_member_count(group_index)):
        item = env.scene[_dynamic_group_member_name(group_index, member_index)]
        root_pose = torch.cat((item.data.root_pos_w, item.data.root_quat_w), dim=-1).clone()
        root_pose[:, 0] += position_correction_x
        item.write_root_pose_to_sim(root_pose)
        prim = env.sim.get_initial_stage().GetPrimAtPath(_dynamic_item_rigid_body_path(item))
        rigid_api = UsdPhysics.RigidBodyAPI(prim)
        if not bool(rigid_api and rigid_api.GetKinematicEnabledAttr().Get()):
            item.write_root_velocity_to_sim(torch.zeros_like(item.data.root_com_vel_w))


def update_dynamic_belt_groups(env, env_ids) -> None:
    """Stop the rail when the chair reaches the midpoint between the south robots."""

    live_group_indices = []
    for group_index in getattr(env, "_dynamic_belt_active_group_indices", []):
        group_center_x = _dynamic_group_center_x(env, group_index)
        member_z_values = [
            float(env.scene[_dynamic_group_member_name(group_index, member_index)].data.root_pos_w[0, 2])
            for member_index in range(_dynamic_group_member_count(group_index))
        ]

        if not env._dynamic_group_center_stop_completed and group_center_x <= CHAIR_STOP_X:
            _set_conveyor_running(env, running=False)
            _stop_dynamic_group_at_south_robot_midpoint(env, group_index)
            env._dynamic_group_center_stop_completed = True
            print(
                "[INFO]: Chair reached the midpoint between the south robots: "
                f"x={CHAIR_STOP_X:.6f}, rail_off"
            )

        if min(member_z_values) < DYNAMIC_GROUP_DELETE_Z_BELOW:
            _deactivate_dynamic_group(env, group_index)
        else:
            live_group_indices.append(group_index)
    env._dynamic_belt_active_group_indices = live_group_indices


def sync_dynamic_item_coordinate_frames(env, env_ids) -> None:
    """Keep every active member's USD frame on its live PhysX rigid body."""

    stage = sim_utils.get_current_stage()
    for group_index in getattr(env, "_dynamic_belt_active_group_indices", []):
        for member_index in range(_dynamic_group_member_count(group_index)):
            item_name = _dynamic_group_member_name(group_index, member_index)
            item = env.scene[item_name]
            live_pose = item.data.root_link_pose_w[0].detach().cpu()
            position = (float(live_pose[0]), float(live_pose[1]), float(live_pose[2]))
            orientation = (
                float(live_pose[3]),
                float(live_pose[4]),
                float(live_pose[5]),
                float(live_pose[6]),
            )
            _sync_dynamic_item_usd_pose(
                stage,
                _dynamic_item_rigid_body_path(item),
                position,
                orientation,
            )


def _wake_active_assembly_objects(env) -> int:
    """Wake stopped belt cargo so a restored surface velocity affects it immediately."""

    wake_count = 0
    for group_index in getattr(env, "_dynamic_belt_active_group_indices", []):
        for member_index in range(_dynamic_group_member_count(group_index)):
            item_name = _dynamic_group_member_name(group_index, member_index)
            item = env.scene[item_name]
            prim = env.sim.get_initial_stage().GetPrimAtPath(_dynamic_item_rigid_body_path(item))
            rigid_api = UsdPhysics.RigidBodyAPI(prim)
            if bool(rigid_api and rigid_api.GetKinematicEnabledAttr().Get()):
                continue
            root_velocity = item.data.root_com_vel_w.clone()
            nearly_stopped = torch.abs(root_velocity[:, 0]) < RAIL_RESTART_WAKE_SPEED
            if not bool(torch.any(nearly_stopped).item()):
                continue
            # A non-zero tensor velocity wakes a sleeping PhysX rigid body. The
            # small -X nudge agrees with the belt direction, after which contact
            # friction accelerates the object to the normal conveyor speed.
            root_velocity[nearly_stopped, 0] = -RAIL_RESTART_WAKE_SPEED
            item.write_root_velocity_to_sim(root_velocity)
            wake_count += int(torch.count_nonzero(nearly_stopped).item())
    return wake_count


def _set_conveyor_running(env, *, running: bool) -> None:
    """Start or stop every belt's contact and animation velocity together."""

    stage = env.sim.get_initial_stage()
    conveyor_root = stage.GetPrimAtPath("/World/HybridFactoryConveyorVisual")
    if not conveyor_root.IsValid():
        print("[WARN]: Cannot change rail mode; conveyor root was not found.")
        return

    velocity = (-RAIL_SPEED, 0.0, 0.0) if running else (0.0, 0.0, 0.0)
    graph_speed = RAIL_SPEED if running else 0.0
    surface_count = 0
    graph_count = 0
    for prim in Usd.PrimRange(conveyor_root):
        prim_name = prim.GetName().lower()
        prim_path_text = str(prim.GetPath()).lower()
        is_graph_prim = "conveyorbeltgraph" in prim_path_text or "conveyornode" in prim_path_text
        is_belt_prim = "belt" in prim_name or "/belt" in prim_path_text
        has_physics = prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
        has_surface_velocity = prim.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI)

        # Apply/update the API on every physical belt prim. This mirrors the
        # spawn-time selection and prevents one belt segment from being missed.
        if not is_graph_prim and (has_surface_velocity or (is_belt_prim and has_physics)):
            surface_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(prim)
            surface_api.CreateSurfaceVelocityEnabledAttr(True).Set(True)
            surface_api.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(*velocity))
            surface_count += 1

        if prim.GetName() == "ConveyorBeltGraph":
            graph_velocity_attr = prim.GetAttribute("graph:variable:Velocity")
            if graph_velocity_attr.IsValid():
                graph_velocity_attr.Set(graph_speed)
            conveyor_node = stage.GetPrimAtPath(f"{prim.GetPath()}/ConveyorNode")
            if conveyor_node.IsValid():
                velocity_input_attr = conveyor_node.GetAttribute("inputs:velocity")
                if velocity_input_attr.IsValid():
                    velocity_input_attr.Set(graph_speed)
            graph_count += 1

    if surface_count == 0:
        print("[WARN]: Rail state changed, but no physical belt prims were found.")
    env._rail_mode = "rail_on" if running else "rail_off"
    wake_count = _wake_active_assembly_objects(env) if running else 0
    print(
        f"[INFO]: Rail mode={env._rail_mode}, velocity={velocity}, "
        f"surface_targets={surface_count}, graph_targets={graph_count}, woken_objects={wake_count}"
    )


def _rail_button_joint_paths(env) -> list[str]:
    cached_paths = getattr(env, "_rail_button_joint_paths", None)
    if cached_paths is not None:
        return cached_paths

    stage = env.sim.get_initial_stage()
    button_paths = sim_utils.find_matching_prim_paths(env.scene["rail_button_red"].cfg.prim_path, stage=stage)
    joint_paths = [f"{button_path.rsplit('/', 1)[0]}/RailButtonJoint" for button_path in button_paths]
    env._rail_button_joint_paths = joint_paths
    return joint_paths


def _set_rail_button_drive_target(env, target_depth: float) -> None:
    """Set the spring detent, where positive depth means downward travel."""

    stage = env.sim.get_initial_stage()
    for joint_path in _rail_button_joint_paths(env):
        joint_prim = stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            print(f"[WARN]: Rail button joint was not found: {joint_path}")
            continue
        drive = UsdPhysics.DriveAPI(joint_prim, "linear")
        drive.GetTargetPositionAttr().Set(-target_depth)
        drive.GetTargetVelocityAttr().Set(0.0)


def reset_rail_button_state(env, env_ids) -> None:
    """Restore the released button and conveyor to the initial rail-on state."""

    button = env.scene["rail_button_red"]
    env._rail_button_origin_z = float(button.data.default_root_state[0, 2])
    env._rail_button_armed = True
    env._rail_terminal_deadline_s = None
    env._rail_debug_last_depth = None
    env._rail_debug_last_mode = None
    _set_rail_button_drive_target(env, 0.0)
    _set_conveyor_running(env, running=True)


def setup_rail_button_state(env, env_ids) -> None:
    env._rail_button_joint_paths = None
    reset_rail_button_state(env, env_ids)
    print(
        "[INFO]: Rail button ready: initial_mode=rail_on, "
        f"terminal_press_depth={RAIL_BUTTON_PUSH_DEPTH:.3f} m, "
        f"termination_delay={RAIL_BUTTON_TERMINATION_DELAY_S:.1f} s"
    )


def update_rail_button_state(env, env_ids) -> None:
    """Restart the stopped rail and begin the terminal countdown after a press."""

    if getattr(env, "_rail_terminal_deadline_s", None) is not None:
        return

    button_z = float(env.scene["rail_button_red"].data.root_pos_w[0, 2])
    press_depth = env._rail_button_origin_z - button_z
    if RAIL_DEBUG_ENABLED:
        _debug_rail_button_motion(env, button_z=button_z, press_depth=press_depth)
    if not env._rail_button_armed:
        if press_depth <= RAIL_BUTTON_RELEASE_DEPTH:
            env._rail_button_armed = True
        return

    if press_depth >= RAIL_BUTTON_PUSH_DEPTH:
        if getattr(env, "_rail_mode", "rail_on") != "rail_off" or not getattr(
            env, "_dynamic_group_center_stop_completed", False
        ):
            env._rail_button_armed = False
            print("[INFO]: Rail button press ignored until the chair stops between the south robots.")
            return

        _set_rail_button_drive_target(env, 0.0)
        _set_conveyor_running(env, running=True)
        env._rail_button_armed = False
        current_time_s = float(env.common_step_counter) * float(env.step_dt)
        env._rail_terminal_deadline_s = current_time_s + RAIL_BUTTON_TERMINATION_DELAY_S
        print(
            f"[INFO]: Rail button pressed: {env._rail_mode}. "
            f"Episode will terminate after {RAIL_BUTTON_TERMINATION_DELAY_S:.1f} seconds."
        )
        if RAIL_DEBUG_ENABLED:
            dump_rail_debug_state(env, reason="button restarted rail and terminal countdown")


def _debug_rail_button_motion(env, *, button_z: float, press_depth: float) -> None:
    """Log button travel in useful increments without printing every simulation step."""

    mode = getattr(env, "_rail_mode", "unknown")
    last_depth = getattr(env, "_rail_debug_last_depth", None)
    last_mode = getattr(env, "_rail_debug_last_mode", None)
    depth_changed = last_depth is None or abs(press_depth - last_depth) >= RAIL_DEBUG_DEPTH_LOG_STEP
    if not depth_changed and mode == last_mode:
        return

    print(
        "[RAIL DEBUG]: "
        f"mode={mode}, button_z={button_z:.5f}, depth={press_depth:.5f}, "
        f"trigger_depth={RAIL_BUTTON_PUSH_DEPTH:.5f}, armed={getattr(env, '_rail_button_armed', False)}"
    )
    env._rail_debug_last_depth = press_depth
    env._rail_debug_last_mode = mode


def dump_rail_debug_state(env, *, reason: str) -> None:
    """Print button state and verify every authored belt/graph velocity."""

    stage = env.sim.get_initial_stage()
    conveyor_root = stage.GetPrimAtPath("/World/HybridFactoryConveyorVisual")
    if not conveyor_root.IsValid():
        print(f"[RAIL DEBUG][FAIL] {reason}: conveyor root not found")
        return

    expected_surface = (-RAIL_SPEED, 0.0, 0.0) if env._rail_mode == "rail_on" else (0.0, 0.0, 0.0)
    expected_graph = RAIL_SPEED if env._rail_mode == "rail_on" else 0.0
    surface_results: list[tuple[str, tuple[float, float, float]]] = []
    graph_results: list[tuple[str, float | None, float | None]] = []
    for prim in Usd.PrimRange(conveyor_root):
        if prim.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI):
            value = PhysxSchema.PhysxSurfaceVelocityAPI(prim).GetSurfaceVelocityAttr().Get()
            velocity = tuple(float(component) for component in value) if value is not None else (float("nan"),) * 3
            surface_results.append((str(prim.GetPath()), velocity))
        if prim.GetName() == "ConveyorBeltGraph":
            graph_attr = prim.GetAttribute("graph:variable:Velocity")
            graph_value = float(graph_attr.Get()) if graph_attr.IsValid() and graph_attr.Get() is not None else None
            node = stage.GetPrimAtPath(f"{prim.GetPath()}/ConveyorNode")
            node_attr = node.GetAttribute("inputs:velocity") if node.IsValid() else None
            node_attr_value = node_attr.Get() if node_attr is not None and node_attr.IsValid() else None
            node_value = float(node_attr_value) if node_attr_value is not None else None
            graph_results.append((str(prim.GetPath()), graph_value, node_value))

    tolerance = 1.0e-6
    surface_ok = bool(surface_results) and all(
        all(abs(actual - expected) <= tolerance for actual, expected in zip(velocity, expected_surface))
        for _, velocity in surface_results
    )
    graph_ok = all(
        graph_value is not None
        and node_value is not None
        and abs(graph_value - expected_graph) <= tolerance
        and abs(node_value - expected_graph) <= tolerance
        for _, graph_value, node_value in graph_results
    )
    button_z = float(env.scene["rail_button_red"].data.root_pos_w[0, 2])
    press_depth = env._rail_button_origin_z - button_z
    result = "PASS" if surface_ok and graph_ok else "FAIL"
    print(
        f"[RAIL DEBUG][{result}] {reason}: mode={env._rail_mode}, button_z={button_z:.5f}, "
        f"depth={press_depth:.5f}, surfaces={len(surface_results)}, graphs={len(graph_results)}"
    )
    for path, velocity in surface_results:
        print(f"[RAIL DEBUG]: surface {path} velocity={velocity} expected={expected_surface}")
    for path, graph_value, node_value in graph_results:
        print(
            f"[RAIL DEBUG]: graph {path} variable={graph_value}, node={node_value}, expected={expected_graph}"
        )


def rail_button_press_depth(env) -> torch.Tensor:
    """Return positive downward button travel for each environment."""

    button = env.scene["rail_button_red"]
    origin_z_w = button.data.default_root_state[:, 2:3] + env.scene.env_origins[:, 2:3]
    return origin_z_w - button.data.root_pos_w[:, 2:3]


def rail_terminal_delay_elapsed(env) -> torch.Tensor:
    """Terminate the episode three seconds after the button restarts the rail."""

    deadline_s = getattr(env, "_rail_terminal_deadline_s", None)
    delay_elapsed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if deadline_s is None:
        return delay_elapsed

    current_time_s = float(env.common_step_counter) * float(env.step_dt)
    if current_time_s >= deadline_s:
        delay_elapsed[:] = True
        env._rail_button_terminal_message_pending = delay_elapsed.clone()
    return delay_elapsed


def print_episode_termination(env, env_ids) -> None:
    """Print once when the delayed terminal episode is reset."""

    pending = getattr(env, "_rail_button_terminal_message_pending", None)
    if pending is None or not bool(torch.any(pending[env_ids]).item()):
        return
    print("Episode had terminated.")
    pending[env_ids] = False


def rail_mode_observation(env) -> torch.Tensor:
    """Return one for rail-on and zero for rail-off."""

    button_z = env.scene["rail_button_red"].data.root_pos_w[:, 2:3]
    return torch.full_like(button_z, 1.0 if getattr(env, "_rail_mode", "rail_on") == "rail_on" else 0.0)


def setup_keyboard_reset(env, env_ids) -> None:
    if not env.sim.has_gui():
        return

    try:
        import carb
        import omni.appwindow
    except Exception as exc:
        print(f"[WARN]: Could not set up keyboard reset: {exc}")
        return

    if getattr(env, "_hybrid_keyboard_reset_subscription", None) is not None:
        return

    app_window = omni.appwindow.get_default_app_window()
    keyboard = app_window.get_keyboard()
    input_interface = carb.input.acquire_input_interface()

    def _on_keyboard_event(event, *args):
        import time

        key = event.input.name if hasattr(event.input, "name") else str(event.input)
        event_type = event.type.name if hasattr(event.type, "name") else str(event.type)
        key = key.upper()
        if "PRESS" not in event_type.upper() or key not in {"R", "T", "D"}:
            return True

        now = time.monotonic()
        last_request_time = getattr(env, "_hybrid_keyboard_last_request_time", -1.0)
        if now - last_request_time < 0.25:
            return True
        env._hybrid_keyboard_last_request_time = now
        if key == "R":
            env._hybrid_keyboard_reset_requested = True
        elif key == "T":
            env._hybrid_keyboard_rail_toggle_requested = True
        elif key == "D":
            env._hybrid_keyboard_rail_dump_requested = True
        return True

    env._hybrid_keyboard_reset_requested = False
    env._hybrid_keyboard_rail_toggle_requested = False
    env._hybrid_keyboard_rail_dump_requested = False
    env._hybrid_keyboard_last_request_time = -1.0
    env._hybrid_keyboard_reset_subscription = input_interface.subscribe_to_keyboard_events(keyboard, _on_keyboard_event)
    print("[INFO]: Rail debug keys enabled: R=reset, T=force rail toggle, D=dump rail state.")


def process_keyboard_reset(env, env_ids) -> None:
    if getattr(env, "_hybrid_keyboard_reset_requested", False):
        env._hybrid_keyboard_reset_requested = False
        print("[INFO]: R pressed. Resetting environment.")
        env.reset()
        return

    if getattr(env, "_hybrid_keyboard_rail_toggle_requested", False):
        env._hybrid_keyboard_rail_toggle_requested = False
        new_running = getattr(env, "_rail_mode", "rail_on") != "rail_on"
        print(f"[RAIL DEBUG]: T pressed. Forcing {'rail_on' if new_running else 'rail_off'}.")
        _set_conveyor_running(env, running=new_running)
        dump_rail_debug_state(env, reason="manual toggle")

    if getattr(env, "_hybrid_keyboard_rail_dump_requested", False):
        env._hybrid_keyboard_rail_dump_requested = False
        dump_rail_debug_state(env, reason="manual dump")


def _static_cuboid(size, color, *, friction: float = 2.0) -> sim_utils.CuboidCfg:
    return sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=friction,
            dynamic_friction=friction,
            restitution=0.0,
        ),
    )


@configclass
class HybridFactoryCubeSceneCfg(InteractiveSceneCfg):
    """Hybrid-factory layout with grouped assembly parts on the main belt."""

    background = AssetBaseCfg(
        prim_path="/World/HybridFactoryBackground",
        spawn=HybridFactoryBackgroundCfg(detail="paper"),
    )

    floor = AssetBaseCfg(
        prim_path="/World/HybridFactoryFloor",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.275, 0.0, -0.03)),
        spawn=_static_cuboid((8.95, 6.5, 0.04), (0.17, 0.19, 0.21)),
    )

    conveyor_visual = AssetBaseCfg(
        prim_path="/World/HybridFactoryConveyorVisual",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.5, 0.0, 0.0)),
        spawn=ConveyorUsdFileCfg(
            usd_path=HYBRID_CONVEYOR_USD_PATH,
            scale=(1.00, 0.5, 0.35),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
    )

    # Spawn order matters: the movable red button authors a prismatic joint to
    # the already-existing kinematic frame. Both share the modeled root pose.
    rail_button_frame = _rail_button_asset_cfg(movable=False)
    rail_button_red = _rail_button_asset_cfg(movable=True)

    pedestal_railbutton = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalRailButton",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.63877,0.67349,0.29927)),
        spawn=_static_cuboid((0.3, 0.3, 0.70), (0.075, 0.09, 0.105)),
    )

    pedestal_north_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalNorthLeft",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.3039,0.67759,0.29927)),
        spawn=_static_cuboid((0.3, 0.3, 0.70), (0.075, 0.09, 0.105)),
    )

    pedestal_south_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouthLeft",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.63877,-0.67583,0.29927)),
        spawn=_static_cuboid((0.3, 0.3, 0.70), (0.075, 0.09, 0.105)),
    )
    pedestal_south_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouthRight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.9655,-0.67583,0.29927)),
        spawn=_static_cuboid((0.3, 0.3, 0.70), (0.075, 0.09, 0.105)),
    )

    robot_north_left: ArticulationCfg = MISSING
    robot_south_left: ArticulationCfg = MISSING
    robot_south_right: ArticulationCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/HybridFactoryLight",
        spawn=sim_utils.DomeLightCfg(color=(0.80, 0.86, 0.95), intensity=2200.0),
    )


def _ik_action(asset_name: str) -> DifferentialInverseKinematicsActionCfg:
    return DifferentialInverseKinematicsActionCfg(
        asset_name=asset_name,
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
    )


def _gripper_action(asset_name: str) -> BinaryJointPositionActionCfg:
    return BinaryJointPositionActionCfg(
        asset_name=asset_name,
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class HybridFactoryCubeActionsCfg:
    north_left_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_north_left")
    north_left_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_north_left")
    south_left_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_south_left")
    south_left_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_south_left")
    south_right_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_south_right")
    south_right_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_south_right")


@configclass
class HybridFactoryCubeObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        north_left_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_north_left")}
        )
        south_left_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_south_left")}
        )
        south_right_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_south_right")}
        )
        rail_button_press_depth = ObsTerm(func=rail_button_press_depth)
        rail_mode = ObsTerm(func=rail_mode_observation)
        actions = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class HybridFactoryCubeRewardsCfg:
    pass


@configclass
class HybridFactoryCubeTerminationsCfg:
    rail_terminal_delay_elapsed = DoneTerm(func=rail_terminal_delay_elapsed)


@configclass
class HybridFactoryAssemblyEventsCfg:
    print_episode_termination = EventTerm(func=print_episode_termination, mode="reset")
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    setup_dynamic_belt_groups = EventTerm(func=setup_dynamic_belt_groups, mode="startup")
    setup_rail_button_state = EventTerm(func=setup_rail_button_state, mode="startup")
    reset_dynamic_belt_groups = EventTerm(func=reset_dynamic_belt_groups, mode="reset")
    reset_rail_button_state = EventTerm(func=reset_rail_button_state, mode="reset")
    update_dynamic_belt_groups = EventTerm(
        func=update_dynamic_belt_groups,
        mode="interval",
        interval_range_s=(0.05, 0.05),
    )
    sync_dynamic_item_coordinate_frames = EventTerm(
        func=sync_dynamic_item_coordinate_frames,
        mode="interval",
        interval_range_s=(0.02, 0.02),
    )
    update_rail_button_state = EventTerm(
        func=update_rail_button_state,
        mode="interval",
        interval_range_s=(0.02, 0.02),
    )

    setup_keyboard_reset = EventTerm(func=setup_keyboard_reset, mode="startup")

    process_keyboard_reset = EventTerm(
        func=process_keyboard_reset,
        mode="interval",
        interval_range_s=(0.05, 0.05),
    )


@configclass
class HybridFactoryCubeEnvCfg(ManagerBasedRLEnvCfg):
    random_seed: int | None = None
    """Seed for the chair-group spawn poses; when unset, the standard environment seed is used."""

    scatter_chair_legs: bool = False
    """Use broad full-yaw loose-leg randomization for VLM/VLA collection."""

    scene: HybridFactoryCubeSceneCfg = HybridFactoryCubeSceneCfg(
        num_envs=1,
        env_spacing=13.0,
        replicate_physics=False,
    )
    observations: HybridFactoryCubeObservationsCfg = HybridFactoryCubeObservationsCfg()
    actions: HybridFactoryCubeActionsCfg = HybridFactoryCubeActionsCfg()
    rewards: HybridFactoryCubeRewardsCfg = HybridFactoryCubeRewardsCfg()
    terminations: HybridFactoryCubeTerminationsCfg = HybridFactoryCubeTerminationsCfg()
    events: HybridFactoryAssemblyEventsCfg = HybridFactoryAssemblyEventsCfg()
    commands: object | None = None
    curriculum: object | None = None

    def __post_init__(self):
        if self.random_seed is not None:
            self.seed = int(self.random_seed)
        elif self.seed is None:
            self.seed = DEFAULT_DYNAMIC_GROUP_SPAWN_SEED

        self.decimation = 2
        self.episode_length_s = 1.0e9
        self.sim.device = "cpu"
        self.sim.dt = 0.01
        self.sim.use_fabric = False
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        )
        self.viewer.eye = (5.0, -5.0, 3.2)
        self.viewer.lookat = (-0.6, 0.0, 0.9)

        for asset_name, position, rotation in ROBOT_STATIONS:
            robot_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{''.join(part.title() for part in asset_name.split('_'))}"
            )
            robot_cfg.init_state.pos = position
            robot_cfg.init_state.rot = rotation
            robot_cfg.init_state.joint_pos = FRANKA_DEFAULT_JOINT_POS.copy()
            robot_cfg.init_state.joint_vel = {}
            setattr(self.scene, asset_name, robot_cfg)

        for group_index in range(DYNAMIC_GROUP_POOL_SIZE):
            for member_index in range(_dynamic_group_member_count(group_index)):
                setattr(
                    self.scene,
                    _dynamic_group_member_name(group_index, member_index),
                    _dynamic_group_member_asset_cfg(group_index, member_index),
                )


class PegInHoleMediumChairHybridFactoryEnvCfg(HybridFactoryCubeEnvCfg):
    """Configuration entry point for the medium chair peg-in-hole task."""

    pass
