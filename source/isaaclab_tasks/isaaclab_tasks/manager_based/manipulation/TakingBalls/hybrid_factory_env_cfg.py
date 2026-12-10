# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Taking-balls factory environment with seeded basket groups on one conveyor."""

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
RAIL_BUTTON_ROOT_POS = (-1.82533, 0.66314, 0.502)
RAIL_BUTTON_ROOT_ROT = (0.7071068, 0.7071068, 0.0, 0.0)
RAIL_BUTTON_ASSET_SCALE = 0.03
# Downward travel at which the released button counts as pressed.
RAIL_BUTTON_PUSH_DEPTH = 0.010
RAIL_BUTTON_TERMINATION_DELAY_S = 3.0
RAIL_BUTTON_MAX_TRAVEL = 0.032
RAIL_BUTTON_RELEASE_DEPTH = 0.004
RAIL_BUTTON_DRIVE_STIFFNESS = 350.0
RAIL_BUTTON_DRIVE_DAMPING = 12.0
RAIL_BUTTON_DRIVE_MAX_FORCE = 80.0
RAIL_DEBUG_ENABLED = True
RAIL_DEBUG_DEPTH_LOG_STEP = 0.002

BASKET_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Basket" / "Basket.usd")
RED_BALL_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Ball" / "RedBall.usd")
BLUE_BALL_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Ball" / "BlueBall.usd")

ROBOT_STATIONS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("robot_north", (-1.49015, 0.61309, 0.60591), (0.7071068, 0.0, 0.0, -0.7071068)),
    ("robot_south", (-1.49015, -0.64296, 0.60591), (0.7071068, 0.0, 0.0, 0.7071068)),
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

SOUTH_MIDDLE_PEDESTAL_POS = (-1.353945, -0.9, 0.25)
BASKET_ASSET_SCALE = 0.10
PEDESTAL_BASKET_ASSET_SCALE = 0.09
BALL_ASSET_SCALE = 0.03
BALL_COUNT_PER_COLOR = 5
BALL_COUNT_PER_BASKET = 2 * BALL_COUNT_PER_COLOR
BALL_CENTER_Z_OFFSET = 0.050
# Ball centers are sampled continuously inside this local XY square. The limit
# leaves clearance from the basket's inner walls, while the minimum distance
# leaves a gap between the approximately 0.075 m diameter ball colliders.
BALL_RANDOM_XY_LIMIT = 0.180
BALL_MIN_CENTER_DISTANCE = 0.085
BALL_POSITION_SAMPLE_ATTEMPTS = 2_000

BASKET_GROUP_ROOT_PATH = "/World/DynamicBasketGroups"
BASKET_GROUP_MEMBER_COUNT = 1 + BALL_COUNT_PER_BASKET
# The scaled belt surface is approximately z=0.6232. Spawn the basket with
# about 7 mm of clearance so it settles without initial collider penetration.
# Start 0.35 m before the center of ``ConveyorTrack_01``, toward ``ConveyorTrack``.
CONVEYOR_TRACK_01_CENTER_X = -1.5000058
BASKET_GROUP_SPAWN_OFFSET_TOWARD_TRACK = 0.35
BASKET_GROUP_SPAWN_CENTER = (
    CONVEYOR_TRACK_01_CENTER_X + BASKET_GROUP_SPAWN_OFFSET_TOWARD_TRACK,
    0.0,
    0.63,
)
BASKET_GROUP_INITIAL_YAW_RAD = math.radians(180.0)
BASKET_GROUP_POOL_SIZE = 1
BASKET_GROUP_DELETE_Z_BELOW = 0.40
# Used when no ``--seed`` argument is supplied by the launcher.
DEFAULT_BALL_SPAWN_SEED = 104729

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
        configured_velocity = (
            cfg.head_segment_velocity if target_path in stopped_target_paths else cfg.surface_velocity
        )
        target_velocity = configured_velocity if cfg.initially_running else (0.0, 0.0, 0.0)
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
        configured_graph_velocity = (
            abs(float(cfg.head_segment_velocity[belt_axis]))
            if graph_path in stopped_graph_paths
            else abs(float(cfg.surface_velocity[belt_axis]))
        )
        graph_velocity = configured_graph_velocity if cfg.initially_running else 0.0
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
    initially_running: bool = True
    stopped_head_segment_count: int = 0
    head_segment_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


@configclass
class ItemUsdFileCfg(sim_utils.UsdFileCfg):
    physics_material: sim_utils.RigidBodyMaterialCfg | None = None


def spawn_item_as_rigid_object(
    prim_path: str,
    cfg: ItemUsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a visual USD and define the physics schemas needed by ``RigidObject``.

    ``UsdFileCfg`` only modifies existing physics schemas in referenced USD files. The local mesh assets do not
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
                        schemas.SDFMeshPropertiesCfg(),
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


def _pedestal_basket_asset_cfg(*, prim_name: str, position: tuple[float, float, float]) -> RigidObjectCfg:
    """Create a fixed basket placed on a basket pedestal."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=position,
            rot=(0.7071068, 0.7071068, 0.0, 0.0),
        ),
        spawn=ItemUsdFileCfg(
            func=spawn_item_as_rigid_object,
            usd_path=BASKET_USD_PATH,
            scale=(PEDESTAL_BASKET_ASSET_SCALE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=2.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.2,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )


def _sample_non_overlapping_ball_offsets(rng: random.Random) -> list[tuple[float, float]]:
    """Sample an irregular ball layout with guaranteed pairwise clearance."""

    ball_offsets: list[tuple[float, float]] = []
    for ball_index in range(BALL_COUNT_PER_BASKET):
        for _ in range(BALL_POSITION_SAMPLE_ATTEMPTS):
            candidate = (
                rng.uniform(-BALL_RANDOM_XY_LIMIT, BALL_RANDOM_XY_LIMIT),
                rng.uniform(-BALL_RANDOM_XY_LIMIT, BALL_RANDOM_XY_LIMIT),
            )
            if all(
                math.hypot(candidate[0] - existing[0], candidate[1] - existing[1])
                >= BALL_MIN_CENTER_DISTANCE
                for existing in ball_offsets
            ):
                ball_offsets.append(candidate)
                break
        else:
            raise RuntimeError(
                f"Could not place ball {ball_index} without overlap after "
                f"{BALL_POSITION_SAMPLE_ATTEMPTS} attempts."
            )
    return ball_offsets


def _basket_group_member_description(member_index: int) -> tuple[str, int | None]:
    """Return the member kind and per-color ball index."""

    if member_index == 0:
        return "basket", None
    if member_index not in range(BASKET_GROUP_MEMBER_COUNT):
        raise ValueError(f"Invalid basket-group member index: {member_index}")

    zero_based_ball_index = member_index - 1
    color_index, ball_index = divmod(zero_based_ball_index, BALL_COUNT_PER_COLOR)
    return ("red" if color_index == 0 else "blue"), ball_index


def _basket_group_member_name(group_index: int, member_index: int) -> str:
    member_kind, ball_index = _basket_group_member_description(member_index)
    if member_kind == "basket":
        return f"basket_group_{group_index:06d}_basket"
    return f"basket_group_{group_index:06d}_{member_kind}_ball_{ball_index:02d}"


def _basket_group_member_path(group_index: int, member_index: int) -> str:
    member_kind, ball_index = _basket_group_member_description(member_index)
    prim_name = "Basket" if member_kind == "basket" else f"{member_kind.title()}Ball_{ball_index:02d}"
    return f"{BASKET_GROUP_ROOT_PATH}/Group_{group_index:06d}/{prim_name}"


def _basket_group_storage_pos(group_index: int, member_index: int) -> tuple[float, float, float]:
    """Keep inactive collidable basket members separated outside the cell."""

    return (10.0 + group_index, -8.0 + 0.75 * member_index, -3.0)


def _basket_group_member_asset_cfg(group_index: int, member_index: int) -> RigidObjectCfg:
    member_kind, _ = _basket_group_member_description(member_index)
    is_basket = member_kind == "basket"
    if is_basket:
        usd_path = BASKET_USD_PATH
    elif member_kind == "red":
        usd_path = RED_BALL_USD_PATH
    else:
        usd_path = BLUE_BALL_USD_PATH

    return RigidObjectCfg(
        prim_path=_basket_group_member_path(group_index, member_index),
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=_basket_group_storage_pos(group_index, member_index),
            rot=(0.7071068, 0.7071068, 0.0, 0.0),
        ),
        spawn=ItemUsdFileCfg(
            func=spawn_item_as_rigid_object,
            usd_path=usd_path,
            scale=((BASKET_ASSET_SCALE if is_basket else BALL_ASSET_SCALE),) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16 if is_basket else 8,
                solver_velocity_iteration_count=2,
                max_angular_velocity=100.0,
                max_linear_velocity=10.0,
                max_depenetration_velocity=1.0,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=2.0 if is_basket else 0.05),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.2 if is_basket else 0.8,
                dynamic_friction=1.0 if is_basket else 0.7,
                restitution=0.0 if is_basket else 0.1,
            ),
        ),
    )


def _set_dynamic_item_visible(stage: Usd.Stage, item_path: str, visible: bool) -> None:
    item_prim = stage.GetPrimAtPath(item_path)
    if not item_prim.IsValid():
        return
    imageable = UsdGeom.Imageable(item_prim)
    imageable.MakeVisible() if visible else imageable.MakeInvisible()


def _write_basket_group_member_state(
    env,
    item_name: str,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float],
    *,
    visible: bool,
) -> None:
    stage = env.sim.get_initial_stage()
    item = env.scene[item_name]
    root_pose = torch.tensor(
        [[*position, *orientation]],
        device=item.device,
    )
    root_velocity = torch.zeros((1, 6), device=item.device)
    item.write_root_pose_to_sim(root_pose)
    item.write_root_velocity_to_sim(root_velocity)
    _set_dynamic_item_visible(stage, str(item.cfg.prim_path), visible)


def _yawed_asset_orientation(yaw: float) -> tuple[float, float, float, float]:
    """Compose the assets' +90-degree X rotation with a world-Z yaw."""

    half_yaw = 0.5 * yaw
    sin_yaw = math.sin(half_yaw)
    cos_yaw = math.cos(half_yaw)
    half_sqrt = math.sqrt(0.5)
    return (
        half_sqrt * cos_yaw,
        half_sqrt * cos_yaw,
        half_sqrt * sin_yaw,
        half_sqrt * sin_yaw,
    )


def _activate_basket_group(env, group_index: int) -> None:
    """Activate the single basket with a seed-controlled ball layout."""

    seed = int(env.cfg.seed if env.cfg.seed is not None else DEFAULT_BALL_SPAWN_SEED)
    rng = random.Random(seed)

    basket_position = BASKET_GROUP_SPAWN_CENTER
    basket_yaw = BASKET_GROUP_INITIAL_YAW_RAD
    orientation = _yawed_asset_orientation(basket_yaw)
    _write_basket_group_member_state(
        env,
        _basket_group_member_name(group_index, 0),
        basket_position,
        orientation,
        visible=True,
    )

    # Continuous rejection sampling avoids a visible row/column pattern while
    # guaranteeing that the initial ball colliders do not overlap.
    ball_offsets = _sample_non_overlapping_ball_offsets(rng)
    cos_yaw = math.cos(basket_yaw)
    sin_yaw = math.sin(basket_yaw)
    for member_index, (local_x, local_y) in enumerate(ball_offsets, start=1):
        ball_position = (
            basket_position[0] + cos_yaw * local_x - sin_yaw * local_y,
            basket_position[1] + sin_yaw * local_x + cos_yaw * local_y,
            basket_position[2] + BALL_CENTER_Z_OFFSET,
        )
        _write_basket_group_member_state(
            env,
            _basket_group_member_name(group_index, member_index),
            ball_position,
            orientation,
            visible=True,
        )
    env._basket_active_group_indices.append(group_index)
    env._basket_group_seed_by_index[group_index] = seed
    print(
        f"[INFO]: Spawned basket group {group_index}: seed={seed}, "
        f"yaw={math.degrees(basket_yaw):.2f} deg, red_balls={BALL_COUNT_PER_COLOR}, "
        f"blue_balls={BALL_COUNT_PER_COLOR}"
    )


def _deactivate_basket_group(env, group_index: int) -> None:
    for member_index in range(BASKET_GROUP_MEMBER_COUNT):
        _write_basket_group_member_state(
            env,
            _basket_group_member_name(group_index, member_index),
            _basket_group_storage_pos(group_index, member_index),
            (0.7071068, 0.7071068, 0.0, 0.0),
            visible=False,
        )
    getattr(env, "_basket_group_seed_by_index", {}).pop(group_index, None)


def setup_basket_groups(env, env_ids) -> None:
    """Initialize the seeded basket-and-ball cargo pool."""

    reset_basket_groups(env, env_ids)
    print(
        f"[INFO]: Basket group pool ready: pool_size={BASKET_GROUP_POOL_SIZE}, "
        f"members_per_group={BASKET_GROUP_MEMBER_COUNT}"
    )


def reset_basket_groups(env, env_ids) -> None:
    env._basket_active_group_indices = []
    env._basket_available_group_indices = list(range(BASKET_GROUP_POOL_SIZE))
    env._basket_group_seed_by_index = {}
    env._basket_center_stop_completed = False

    for group_index in range(BASKET_GROUP_POOL_SIZE):
        _deactivate_basket_group(env, group_index)

    first_group_index = env._basket_available_group_indices.pop(0)
    _activate_basket_group(env, first_group_index)
    print("[INFO]: Basket group pool reset.")


def _stop_basket_group_at_track_center(env, group_index: int) -> None:
    """Place the basket center exactly on ConveyorTrack_01 and stop all group members."""

    basket_name = _basket_group_member_name(group_index, 0)
    basket_x = float(env.scene[basket_name].data.root_pos_w[0, 0])
    position_correction_x = CONVEYOR_TRACK_01_CENTER_X - basket_x

    for member_index in range(BASKET_GROUP_MEMBER_COUNT):
        item = env.scene[_basket_group_member_name(group_index, member_index)]
        root_pose = torch.cat((item.data.root_pos_w, item.data.root_quat_w), dim=-1).clone()
        root_pose[:, 0] += position_correction_x
        item.write_root_pose_to_sim(root_pose)
        item.write_root_velocity_to_sim(torch.zeros_like(item.data.root_com_vel_w))


def update_basket_groups(env, env_ids) -> None:
    """Stop the rail at ConveyorTrack_01, then deactivate the basket only if it falls."""

    live_group_indices = []
    for group_index in getattr(env, "_basket_active_group_indices", []):
        basket_name = _basket_group_member_name(group_index, 0)
        basket_x = float(env.scene[basket_name].data.root_pos_w[0, 0])
        basket_z = float(env.scene[basket_name].data.root_pos_w[0, 2])

        if not env._basket_center_stop_completed and basket_x <= CONVEYOR_TRACK_01_CENTER_X:
            _set_conveyor_running(env, running=False)
            _stop_basket_group_at_track_center(env, group_index)
            env._basket_center_stop_completed = True
            print(
                "[INFO]: Basket reached the center of ConveyorTrack_01: "
                f"x={CONVEYOR_TRACK_01_CENTER_X:.7f}, rail_off"
            )

        if basket_z < BASKET_GROUP_DELETE_Z_BELOW:
            _deactivate_basket_group(env, group_index)
            env._basket_available_group_indices.append(group_index)
        else:
            live_group_indices.append(group_index)
    env._basket_active_group_indices = live_group_indices


def _wake_active_basket_objects(env) -> int:
    """Wake stopped belt cargo so a restored surface velocity affects it immediately."""

    wake_count = 0
    for group_index in getattr(env, "_basket_active_group_indices", []):
        for member_index in range(BASKET_GROUP_MEMBER_COUNT):
            item_name = _basket_group_member_name(group_index, member_index)
            item = env.scene[item_name]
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
    wake_count = _wake_active_basket_objects(env) if running else 0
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
    """Restart the stopped rail and start the terminal countdown after a press."""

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
            env, "_basket_center_stop_completed", False
        ):
            env._rail_button_armed = False
            print("[INFO]: Rail button press ignored until the basket stops at ConveyorTrack_01.")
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
        if getattr(env, "_rail_terminal_deadline_s", None) is not None:
            print("[RAIL DEBUG]: T ignored while the terminal countdown is active.")
        else:
            new_running = getattr(env, "_rail_mode", "rail_off") != "rail_on"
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
    """Hybrid-factory layout with seeded ball baskets on the main belt."""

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
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.8259, 0.66216, 0.25)),
        spawn=_static_cuboid((0.3, 0.3, 0.50), (0.075, 0.09, 0.105)),
    )

    pedestal_north = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalNorth",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.50774, 0.65968, 0.31806)),
        spawn=_static_cuboid((0.3, 0.3, 0.6), (0.075, 0.09, 0.105)),
    )

    pedestal_basket_north = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalBasketNorth",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.08853, 0.76458, 0.31806)),
        spawn=_static_cuboid((0.5, 0.5, 0.6), (0.075, 0.09, 0.105)),
    )

    basket_north = _pedestal_basket_asset_cfg(
        prim_name="BasketNorth",
        position=(-1.08853, 0.76458, 0.620),
    )

    pedestal_south = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouth",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.50774, -0.68294, 0.31806)),
        spawn=_static_cuboid((0.3, 0.3, 0.6), (0.075, 0.09, 0.105)),
    )

    pedestal_basket_south = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalBasketSouth",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.93706, -0.7876, 0.31806)),
        spawn=_static_cuboid((0.5, 0.5, 0.6), (0.075, 0.09, 0.105)),
    )

    basket_south = _pedestal_basket_asset_cfg(
        prim_name="BasketSouth",
        position=(-1.93706, -0.7876, 0.620),
    )

    robot_north: ArticulationCfg = MISSING
    robot_south: ArticulationCfg = MISSING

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
    north_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_north")
    north_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_north")
    south_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_south")
    south_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_south")


@configclass
class HybridFactoryCubeObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        north_left_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_north")}
        )
        south_left_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_south")}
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
    setup_basket_groups = EventTerm(func=setup_basket_groups, mode="startup")
    setup_rail_button_state = EventTerm(func=setup_rail_button_state, mode="startup")
    reset_basket_groups = EventTerm(func=reset_basket_groups, mode="reset")
    reset_rail_button_state = EventTerm(func=reset_rail_button_state, mode="reset")
    update_basket_groups = EventTerm(
        func=update_basket_groups,
        mode="interval",
        interval_range_s=(0.05, 0.05),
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
        if self.seed is None:
            self.seed = DEFAULT_BALL_SPAWN_SEED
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

        for group_index in range(BASKET_GROUP_POOL_SIZE):
            for member_index in range(BASKET_GROUP_MEMBER_COUNT):
                setattr(
                    self.scene,
                    _basket_group_member_name(group_index, member_index),
                    _basket_group_member_asset_cfg(group_index, member_index),
                )


class TakingBallsHybridFactoryEnvCfg(HybridFactoryCubeEnvCfg):
    """Entry point used by the TakingBalls package registration."""

    pass
