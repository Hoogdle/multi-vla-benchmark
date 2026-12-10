# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Four-agent factory environment for covering one seeded object."""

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

# Keep the button next to the north robot without moving any of the original
# CoverObjects_v0 equipment. The two source meshes share the same modeled pose.
RAIL_BUTTON_ROOT_POS = (-2.28776, 0.82729, 0.73785)
RAIL_BUTTON_ROOT_ROT = (0.7071068, 0.7071068, 0.0, 0.0)
RAIL_BUTTON_ASSET_SCALE = 0.03
RAIL_BUTTON_PUSH_DEPTH = 0.010
RAIL_BUTTON_TERMINATION_DELAY_S = 3.0
RAIL_BUTTON_MAX_TRAVEL = 0.032
RAIL_BUTTON_DRIVE_STIFFNESS = 350.0
RAIL_BUTTON_DRIVE_DAMPING = 12.0
RAIL_BUTTON_DRIVE_MAX_FORCE = 80.0

RECTANGLE_OBJECT_PATH = str(HYBRID_FACTORY_ASSET_DIR / "RectangleObject.usd")
RECTANGLE_CASE_PATH = str(HYBRID_FACTORY_ASSET_DIR / "RectangleCase.usd")
CYLINDER_OBJECT_PATH = str(HYBRID_FACTORY_ASSET_DIR / "CylinderObject.usd")
CYLINDER_CASE_PATH = str(HYBRID_FACTORY_ASSET_DIR / "CylinderCase.usd")
TRIANGLE_OBJECT_PATH = str(HYBRID_FACTORY_ASSET_DIR / "TriangleObject.usd")
TRIANGLE_CASE_PATH = str(HYBRID_FACTORY_ASSET_DIR / "TriangleCase.usd")

ROBOT_STATIONS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("robot_north_left", (-2.19496, 0.48229, 0.70), (1.0, 0.0, 0.0, 0.0)),
    ("robot_north_right", (-1.25517, 0.48229, 0.70), (0.0, 0.0, 0.0, 1.0)),
    ("robot_south_left", (-2.19496, -0.44721, 0.70), (1.0, 0.0, 0.0, 0.0)),
    ("robot_south_right", (-1.25517, -0.44721, 0.70), (0.0, 0.0, 0.0, 1.0)),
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

OBJECT_SPAWN_Z = 0.9
COVER_SPAWN_Z = 0.9
DEFAULT_SHAPE = "rectangle"
DEFAULT_SPAWN_SEED = 104729
SUPPORTED_SHAPES = ("rectangle", "cylinder", "triangle")
SHAPE_ASSET_PATHS = {
    "rectangle": (RECTANGLE_OBJECT_PATH, RECTANGLE_CASE_PATH),
    "cylinder": (CYLINDER_OBJECT_PATH, CYLINDER_CASE_PATH),
    "triangle": (TRIANGLE_OBJECT_PATH, TRIANGLE_CASE_PATH),
}

# Randomized XY bounds are deliberately conservative. The X range stays close
# to the centerline of each cross conveyor, while Y remains well inside the
# first conveyor module. Z remains fixed at the original spawn translation.
OBJECT_SPAWN_XY_BOUNDS: tuple[tuple[float, float], ...] = (
    (-1.85, -1.75),
    (-1.80734, -1.64734),
)
COVER_SPAWN_XY_BOUNDS: tuple[tuple[float, float], ...] = (
    (-1.85, -1.75),
    (1.65319, 1.81319),
)
SPAWN_YAW_RANGE_RAD = (-math.pi, math.pi)

# The object and cover use separate deterministic streams derived from the
# same configured seed.
COVER_RANDOM_STREAM_OFFSET = 10_000_019

RAIL_SPEED = 0.5
RAIL_CONTROLLED_SEGMENT_INDEX = 1
RAIL_CONTROLLED_SEGMENT_CARGO_MARGIN = 0.25

# The button changes only the second module (zero-based index 1 in travel order)
# of the center conveyor. Its running speed matches the other center modules.
RAIL_CONTROLLED_CONVEYOR_CONFIGS: tuple[
    tuple[str, tuple[float, float, float], tuple[float, float, float], int], ...
] = (
    (
        "/World/HybridFactoryConveyorVisual",
        (-RAIL_SPEED, 0.0, 0.0),
        (-RAIL_SPEED, 0.0, 0.0),
        RAIL_CONTROLLED_SEGMENT_INDEX,
    ),
)

# The center conveyor starts with its second module stopped. The cross
# conveyors retain their existing behavior of stopping their final module.
CONVEYOR_INITIAL_VELOCITY_PROFILES: tuple[
    tuple[str, tuple[float, float, float], int, tuple[float, float, float]], ...
] = (
    ("/World/HybridFactoryConveyorVisual", (-RAIL_SPEED, 0.0, 0.0), RAIL_CONTROLLED_SEGMENT_INDEX, (0.0, 0.0, 0.0),),
    ("/World/HybridFactoryNorthCrossConveyor", (0.0, -RAIL_SPEED, 0.0), -1, (0.0, 0.0, 0.0)),
    ("/World/HybridFactorySouthCrossConveyor", (0.0, RAIL_SPEED, 0.0), -1, (0.0, 0.0, 0.0)),
)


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


def _belt_axis_and_direction(surface_velocity: tuple[float, float, float]) -> tuple[int, float]:
    """Return the active world axis and its direction for a conveyor velocity."""

    for belt_axis, component in enumerate(surface_velocity):
        if component != 0.0:
            return belt_axis, 1.0 if component > 0.0 else -1.0
    raise ValueError("Conveyor surface velocity must contain one non-zero component.")


def _conveyor_segment_path(prim: Usd.Prim, conveyor_prim: Usd.Prim) -> str:
    """Return the direct conveyor child that owns a belt or graph prim."""

    segment_prim = prim
    while segment_prim.GetParent().IsValid() and segment_prim.GetParent() != conveyor_prim:
        segment_prim = segment_prim.GetParent()
    return str(segment_prim.GetPath())


def _conveyor_segment_paths_at_index(
    prims: list[Usd.Prim], conveyor_prim: Usd.Prim, belt_direction: float, belt_axis: int, segment_index: int,
) -> set[str]:
    """Select one complete module by its zero-based index in belt travel order."""

    segment_prims_by_path: dict[str, Usd.Prim] = {}
    for prim in prims:
        segment_path = _conveyor_segment_path(prim, conveyor_prim)
        segment_prims_by_path[segment_path] = conveyor_prim.GetStage().GetPrimAtPath(segment_path)
    ordered_segment_prims = sorted(
        segment_prims_by_path.values(),
        key=lambda segment_prim: (
            _prim_position_along_conveyor_axis(segment_prim, belt_direction, belt_axis),
            str(segment_prim.GetPath()),
        ),
    )
    if not -len(ordered_segment_prims) <= segment_index < len(ordered_segment_prims):
        return set()
    return {str(ordered_segment_prims[segment_index].GetPath())}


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

    belt_axis, belt_direction = _belt_axis_and_direction(cfg.surface_velocity)
    override_target_segment_paths = _conveyor_segment_paths_at_index(
        target_prims, conveyor_prim, belt_direction, belt_axis, cfg.velocity_override_segment_index,
    )

    for target_prim in target_prims:
        target_segment_path = _conveyor_segment_path(target_prim, conveyor_prim)
        target_velocity = (
            cfg.velocity_override if target_segment_path in override_target_segment_paths else cfg.surface_velocity
        )
        velocity = Gf.Vec3f(*target_velocity)
        has_rigid_ancestor = False
        parent_prim = target_prim.GetParent()
        while parent_prim.IsValid() and parent_prim != conveyor_prim:
            if parent_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                has_rigid_ancestor = True
                break
            parent_prim = parent_prim.GetParent()

        if target_prim.HasAPI(UsdPhysics.CollisionAPI) and target_prim.GetTypeName() == "Mesh":
            UsdPhysics.MeshCollisionAPI.Apply(target_prim)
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

        print(
            "[INFO]: Applied conveyor surface velocity "
            f"{tuple(velocity)} to {target_prim.GetPath()} "
            f"(type={target_prim.GetTypeName()}, rigid={target_prim.HasAPI(UsdPhysics.RigidBodyAPI)}, "
            f"collision={target_prim.HasAPI(UsdPhysics.CollisionAPI)}, rigid_ancestor={has_rigid_ancestor})"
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
    override_graph_segment_paths = _conveyor_segment_paths_at_index(
        graph_prims, conveyor_prim, belt_direction, belt_axis, cfg.velocity_override_segment_index,
    )
    for graph_prim in stage.Traverse():
        if graph_prim.GetName() != "ConveyorBeltGraph":
            continue
        graph_path = str(graph_prim.GetPath())
        if not graph_path.startswith(prim_path):
            continue
        graph_segment_path = _conveyor_segment_path(graph_prim, conveyor_prim)
        graph_velocity = (
            abs(float(cfg.velocity_override[belt_axis]))
            if graph_segment_path in override_graph_segment_paths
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
    surface_velocity: tuple[float, float, float] = (-RAIL_SPEED, 0.0, 0.0)
    surface_velocity_local_space: bool = False
    velocity_override_segment_index: int = -1
    velocity_override: tuple[float, float, float] = (0.0, 0.0, 0.0)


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

    ``UsdFileCfg`` only modifies existing physics schemas in referenced USD files. The local door asset does not
    contain those schemas, so we define them after the file is referenced into the stage.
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
            if child_prim.GetTypeName() == "Mesh":
                child_path = str(child_prim.GetPath())
                if collision_props is not None:
                    schemas.define_collision_properties(child_path, collision_props, stage=stage)
                schemas.define_mesh_collision_properties(
                    child_path, schemas.SDFMeshPropertiesCfg(), stage=stage,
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
    """Spawn the red button and constrain it to spring-loaded downward travel."""

    prim = spawn_item_as_rigid_object(prim_path, cfg, translation=translation, orientation=orientation, **kwargs,)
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
        frame_body = next(
            (child for child in Usd.PrimRange(frame_prim) if child.HasAPI(UsdPhysics.RigidBodyAPI)), None,
        )
        button_body = next(
            (child for child in Usd.PrimRange(button_prim) if child.HasAPI(UsdPhysics.RigidBodyAPI)), None,
        )
        if frame_body is None or button_body is None:
            raise RuntimeError("Rail button frame and red button must each contain one rigid body.")

        joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([frame_body.GetPath()])
        joint.CreateBody1Rel().SetTargets([button_body.GetPath()])
        # The imported meshes are rotated +90 degrees about X, so local +Y is
        # world +Z and negative prismatic travel is a downward button press.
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
    """Create either the fixed frame or the spring-loaded red button asset."""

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
                collision_enabled=True, contact_offset=0.002, rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.20 if movable else 1.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=0.8, restitution=0.0,
            ),
        ),
    )


def _yawed_asset_orientation(yaw: float) -> tuple[float, float, float, float]:
    """Compose the assets' required +90-degree X rotation with world-Z yaw."""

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


def _seeded_spawn_transform(
    random_seed: int, item_kind: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return a deterministic spawn pose for the object or its cover."""

    if item_kind == "object":
        rng = random.Random(random_seed)
        spawn_xy_bounds = OBJECT_SPAWN_XY_BOUNDS
        spawn_z = OBJECT_SPAWN_Z
    elif item_kind == "cover":
        rng = random.Random(random_seed + COVER_RANDOM_STREAM_OFFSET)
        spawn_xy_bounds = COVER_SPAWN_XY_BOUNDS
        spawn_z = COVER_SPAWN_Z
    else:
        raise ValueError(f"Unsupported item kind: {item_kind!r}")

    position = (
        rng.uniform(*spawn_xy_bounds[0]),
        rng.uniform(*spawn_xy_bounds[1]),
        spawn_z,
    )
    yaw = rng.uniform(*SPAWN_YAW_RANGE_RAD)
    return position, _yawed_asset_orientation(yaw)


def _cargo_asset_cfg(item_kind: str, shape: str, random_seed: int) -> RigidObjectCfg:
    """Configure the single object or cover selected for this environment."""

    object_usd_path, cover_usd_path = SHAPE_ASSET_PATHS[shape]
    position, orientation = _seeded_spawn_transform(random_seed, item_kind)
    usd_path = object_usd_path if item_kind == "object" else cover_usd_path
    prim_name = "Object" if item_kind == "object" else "Cover"

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=orientation),
        spawn=ItemUsdFileCfg(
            func=spawn_item_as_rigid_object,
            usd_path=usd_path,
            scale=(0.25, 0.25, 0.25),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
                sleep_threshold=0.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5, dynamic_friction=1.5, restitution=0.0,
            ),
        ),
    )


def reset_object_and_cover(env, env_ids) -> None:
    """Reset the only object and cover to poses selected by the configured seed."""

    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)

    random_seed = env.cfg.random_seed
    if random_seed is None:
        random_seed = env.cfg.seed if env.cfg.seed is not None else DEFAULT_SPAWN_SEED
    random_seed = int(random_seed)

    for item_kind in ("object", "cover"):
        item = env.scene[item_kind]
        position, orientation = _seeded_spawn_transform(random_seed, item_kind)
        root_pose = torch.empty((len(env_ids), 7), dtype=torch.float32, device=item.device)
        root_pose[:, :3] = torch.tensor(position, dtype=torch.float32, device=item.device)
        root_pose[:, :3] += env.scene.env_origins[env_ids]
        root_pose[:, 3:] = torch.tensor(orientation, dtype=torch.float32, device=item.device)
        item.write_root_pose_to_sim(root_pose, env_ids=env_ids)
        item.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=item.device), env_ids=env_ids)

    print(f"[INFO]: Reset one {env.cfg.shape} object/cover pair with random_seed={random_seed}.")


def _physical_belt_prims(conveyor_prim: Usd.Prim) -> list[Usd.Prim]:
    """Collect the physical belt prim from each authored conveyor module."""

    target_prims_by_path: dict[str, Usd.Prim] = {}
    for prim in Usd.PrimRange(conveyor_prim):
        prim_name = prim.GetName().lower()
        prim_path_text = str(prim.GetPath()).lower()
        is_graph_prim = "conveyorbeltgraph" in prim_path_text or "conveyornode" in prim_path_text
        is_belt_prim = "belt" in prim_name or "/belt" in prim_path_text
        has_physics = prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
        if not is_graph_prim and (prim.HasAPI(PhysxSchema.PhysxSurfaceVelocityAPI) or (is_belt_prim and has_physics)):
            target_prims_by_path[str(prim.GetPath())] = prim
    return list(target_prims_by_path.values())


def _conveyor_graph_prims(stage: Usd.Stage, conveyor_root_path: str) -> list[Usd.Prim]:
    return [
        prim
        for prim in stage.Traverse()
        if prim.GetName() == "ConveyorBeltGraph" and str(prim.GetPath()).startswith(conveyor_root_path)
    ]


def _set_conveyor_velocity_profile(
    stage: Usd.Stage,
    conveyor_root_path: str,
    normal_velocity: tuple[float, float, float],
    velocity_override_segment_index: int,
    velocity_override: tuple[float, float, float],
) -> tuple[int, int]:
    """Apply an explicit initial velocity to every physical and visual belt module."""

    conveyor_prim = stage.GetPrimAtPath(conveyor_root_path)
    if not conveyor_prim.IsValid():
        print(f"[WARN]: Cannot initialize conveyor; root was not found: {conveyor_root_path}")
        return 0, 0

    belt_axis, belt_direction = _belt_axis_and_direction(normal_velocity)
    target_prims = _physical_belt_prims(conveyor_prim)
    override_target_segment_paths = _conveyor_segment_paths_at_index(
        target_prims, conveyor_prim, belt_direction, belt_axis, velocity_override_segment_index,
    )
    for target_prim in target_prims:
        target_segment_path = _conveyor_segment_path(target_prim, conveyor_prim)
        target_velocity = velocity_override if target_segment_path in override_target_segment_paths else normal_velocity
        surface_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(target_prim)
        surface_api.CreateSurfaceVelocityEnabledAttr(True).Set(True)
        surface_api.CreateSurfaceVelocityLocalSpaceAttr(False).Set(False)
        surface_api.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(*target_velocity))

    graph_prims = _conveyor_graph_prims(stage, conveyor_root_path)
    override_graph_segment_paths = _conveyor_segment_paths_at_index(
        graph_prims, conveyor_prim, belt_direction, belt_axis, velocity_override_segment_index,
    )
    for graph_prim in graph_prims:
        graph_segment_path = _conveyor_segment_path(graph_prim, conveyor_prim)
        graph_velocity = (
            abs(float(velocity_override[belt_axis]))
            if graph_segment_path in override_graph_segment_paths
            else abs(float(normal_velocity[belt_axis]))
        )
        graph_velocity_attr = graph_prim.GetAttribute("graph:variable:Velocity")
        if graph_velocity_attr.IsValid():
            graph_velocity_attr.Set(graph_velocity)
        conveyor_node = stage.GetPrimAtPath(f"{graph_prim.GetPath()}/ConveyorNode")
        if not conveyor_node.IsValid():
            continue
        velocity_input_attr = conveyor_node.GetAttribute("inputs:velocity")
        if velocity_input_attr.IsValid():
            velocity_input_attr.Set(graph_velocity)
        direction_attr = conveyor_node.GetAttribute("inputs:direction")
        if direction_attr.IsValid():
            direction = [0.0, 0.0, 0.0]
            direction[belt_axis] = belt_direction
            direction_attr.Set(Gf.Vec3f(*direction))
        animate_direction_attr = conveyor_node.GetAttribute("inputs:animateDirection")
        if animate_direction_attr.IsValid() and belt_axis < 2:
            animate_direction = [0.0, 0.0]
            animate_direction[belt_axis] = belt_direction
            animate_direction_attr.Set(Gf.Vec2f(*animate_direction))
    return len(target_prims), len(graph_prims)


def initialize_conveyor_velocity_profiles(env, env_ids) -> None:
    """Restore all conveyor modules to their required initial velocity profile."""

    stage = env.sim.get_initial_stage()
    for (
        conveyor_root_path,
        normal_velocity,
        velocity_override_segment_index,
        velocity_override,
    ) in CONVEYOR_INITIAL_VELOCITY_PROFILES:
        surface_count, graph_count = _set_conveyor_velocity_profile(
            stage, conveyor_root_path, normal_velocity, velocity_override_segment_index, velocity_override,
        )
        print(
            f"[INFO]: Initialized conveyor={conveyor_root_path}, "
            f"normal_velocity={normal_velocity}, "
            f"velocity_override_segment_index={velocity_override_segment_index}, "
            f"velocity_override={velocity_override}, "
            f"surface_targets={surface_count}, graph_targets={graph_count}"
        )


def _set_conveyor_segment_running(
    stage: Usd.Stage,
    conveyor_root_path: str,
    normal_velocity: tuple[float, float, float],
    running_velocity: tuple[float, float, float],
    segment_index: int,
    *,
    running: bool,
) -> tuple[int, int]:
    """Toggle one conveyor module and leave every other module unchanged."""

    conveyor_prim = stage.GetPrimAtPath(conveyor_root_path)
    if not conveyor_prim.IsValid():
        print(f"[WARN]: Cannot change rail mode; conveyor root was not found: {conveyor_root_path}")
        return 0, 0

    belt_axis, belt_direction = _belt_axis_and_direction(normal_velocity)
    target_prims = _physical_belt_prims(conveyor_prim)
    controlled_target_segment_paths = _conveyor_segment_paths_at_index(
        target_prims, conveyor_prim, belt_direction, belt_axis, segment_index
    )
    controlled_target_count = 0
    for target_prim in target_prims:
        target_segment_path = _conveyor_segment_path(target_prim, conveyor_prim)
        if target_segment_path not in controlled_target_segment_paths:
            continue
        velocity = running_velocity if running else (0.0, 0.0, 0.0)
        surface_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(target_prim)
        surface_api.CreateSurfaceVelocityEnabledAttr(True).Set(True)
        surface_api.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(*velocity))
        controlled_target_count += 1

    graph_prims = _conveyor_graph_prims(stage, conveyor_root_path)
    controlled_graph_segment_paths = _conveyor_segment_paths_at_index(
        graph_prims, conveyor_prim, belt_direction, belt_axis, segment_index
    )
    controlled_graph_count = 0
    for graph_prim in graph_prims:
        graph_segment_path = _conveyor_segment_path(graph_prim, conveyor_prim)
        if graph_segment_path not in controlled_graph_segment_paths:
            continue
        graph_speed = abs(float(running_velocity[belt_axis])) if running else 0.0
        graph_velocity_attr = graph_prim.GetAttribute("graph:variable:Velocity")
        if graph_velocity_attr.IsValid():
            graph_velocity_attr.Set(graph_speed)
        conveyor_node = stage.GetPrimAtPath(f"{graph_prim.GetPath()}/ConveyorNode")
        if conveyor_node.IsValid():
            velocity_input_attr = conveyor_node.GetAttribute("inputs:velocity")
            if velocity_input_attr.IsValid():
                velocity_input_attr.Set(graph_speed)
        controlled_graph_count += 1
    return controlled_target_count, controlled_graph_count


def _segment_axis_interval(
    stage: Usd.Stage, conveyor_root_path: str, normal_velocity: tuple[float, float, float], segment_index: int,
) -> tuple[int, float, float, tuple[float, float, float]] | None:
    """Return one module's world-axis interval and conveyor center."""

    conveyor_prim = stage.GetPrimAtPath(conveyor_root_path)
    if not conveyor_prim.IsValid():
        return None
    belt_axis, belt_direction = _belt_axis_and_direction(normal_velocity)
    # The graph is authored directly below each of the three conveyor modules,
    # so it gives a stable module footprint even when the referenced collision
    # prims have not finished loading yet. Fall back to physical belt prims for
    # conveyor assets that do not contain the graph.
    target_prims = _conveyor_graph_prims(stage, conveyor_root_path)
    if not target_prims:
        target_prims = _physical_belt_prims(conveyor_prim)
    segment_prims_by_path: dict[str, Usd.Prim] = {}
    for target_prim in target_prims:
        segment_path = _conveyor_segment_path(target_prim, conveyor_prim)
        segment_prims_by_path[segment_path] = stage.GetPrimAtPath(segment_path)
    ordered_segment_prims = sorted(
        segment_prims_by_path.values(),
        key=lambda segment_prim: (
            _prim_position_along_conveyor_axis(segment_prim, belt_direction, belt_axis),
            str(segment_prim.GetPath()),
        ),
    )
    if not ordered_segment_prims:
        return None

    resolved_segment_index = segment_index if segment_index >= 0 else len(ordered_segment_prims) + segment_index
    if not 0 <= resolved_segment_index < len(ordered_segment_prims):
        return None

    segment_centers = [
        float(
            UsdGeom.Xformable(segment_prim)
            .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            .ExtractTranslation()[belt_axis]
        )
        for segment_prim in ordered_segment_prims
    ]
    target_center = segment_centers[resolved_segment_index]
    neighbor_distances = [
        abs(target_center - segment_centers[neighbor_index])
        for neighbor_index in (resolved_segment_index - 1, resolved_segment_index + 1)
        if 0 <= neighbor_index < len(segment_centers)
    ]
    segment_length = min(neighbor_distances) if neighbor_distances else 2.0
    interval_min = target_center - 0.5 * segment_length - RAIL_CONTROLLED_SEGMENT_CARGO_MARGIN
    interval_max = target_center + 0.5 * segment_length + RAIL_CONTROLLED_SEGMENT_CARGO_MARGIN
    conveyor_center_value = (
        UsdGeom.Xformable(conveyor_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    )
    conveyor_center = tuple(float(component) for component in conveyor_center_value)
    return belt_axis, interval_min, interval_max, conveyor_center


def _set_controlled_segment_cargo_velocity(env, *, running: bool) -> int:
    """Synchronize cargo on the controlled module with its button state."""

    stage = env.sim.get_initial_stage()
    updated_count = 0
    cargo_names = ("object", "cover")
    for conveyor_root_path, normal_velocity, running_velocity, segment_index in RAIL_CONTROLLED_CONVEYOR_CONFIGS:
        interval = _segment_axis_interval(stage, conveyor_root_path, normal_velocity, segment_index)
        if interval is None:
            continue
        belt_axis, interval_min, interval_max, conveyor_center = interval
        lateral_axis = 1 if belt_axis == 0 else 0
        target_component = float(running_velocity[belt_axis]) if running else 0.0

        for item_name in cargo_names:
            item = env.scene[item_name]
            root_position = item.data.root_pos_w
            on_controlled_axis = (root_position[:, belt_axis] >= interval_min) & (
                root_position[:, belt_axis] <= interval_max
            )
            on_main_belt_width = torch.abs(root_position[:, lateral_axis] - conveyor_center[lateral_axis]) <= 0.6
            restore_mask = on_controlled_axis & on_main_belt_width
            if not bool(torch.any(restore_mask).item()):
                continue
            root_velocity = item.data.root_com_vel_w.clone()
            # Give the cargo the belt's velocity immediately instead of waiting
            # for contact friction to accelerate it from rest.
            root_velocity[restore_mask, belt_axis] = target_component
            item.write_root_velocity_to_sim(root_velocity)

            if running:
                # The tensor velocity setter does not guarantee that a sleeping
                # PhysX body is reactivated. Explicitly wake the matching object
                # instances after writing their restart velocity.
                wake_indices = torch.nonzero(restore_mask, as_tuple=False).flatten()
                item.root_physx_view.wake_up(wake_indices)
            updated_count += int(torch.count_nonzero(restore_mask).item())
    return updated_count


def _set_conveyor_running(env, *, running: bool) -> None:
    """Start or stop only ``HybridFactoryConveyorVisual`` from the button."""

    stage = env.sim.get_initial_stage()
    surface_count = 0
    graph_count = 0
    for conveyor_root_path, normal_velocity, running_velocity, segment_index in RAIL_CONTROLLED_CONVEYOR_CONFIGS:
        conveyor_surface_count, conveyor_graph_count = _set_conveyor_segment_running(
            stage, conveyor_root_path, normal_velocity, running_velocity, segment_index, running=running,
        )
        surface_count += conveyor_surface_count
        graph_count += conveyor_graph_count
    env._rail_mode = "rail_on" if running else "rail_off"
    updated_cargo_count = _set_controlled_segment_cargo_velocity(env, running=running)
    print(
        f"[INFO]: Rail mode={env._rail_mode}, surface_targets={surface_count}, "
        f"graph_targets={graph_count}, updated_cargo={updated_cargo_count}"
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
    """Set the button detent, where positive depth means downward travel."""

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
    """Restore the released button and the initially stopped target module."""

    button = env.scene["rail_button_red"]
    env._rail_button_origin_z = float(button.data.default_root_state[0, 2])
    env._rail_terminal_deadline_s = None
    _set_rail_button_drive_target(env, 0.0)
    _set_conveyor_running(env, running=False)


def setup_rail_button_state(env, env_ids) -> None:
    env._rail_button_joint_paths = None
    reset_rail_button_state(env, env_ids)
    print(
        "[INFO]: Rail button ready: initial_mode=rail_off, "
        f"trigger_depth={RAIL_BUTTON_PUSH_DEPTH:.3f} m, "
        f"termination_delay={RAIL_BUTTON_TERMINATION_DELAY_S:.1f} s"
    )


def update_rail_button_state(env, env_ids) -> None:
    """Start the stopped rail and its terminal countdown after one press."""

    if getattr(env, "_rail_terminal_deadline_s", None) is not None:
        return

    button_z = float(env.scene["rail_button_red"].data.root_pos_w[0, 2])
    press_depth = env._rail_button_origin_z - button_z

    if press_depth >= RAIL_BUTTON_PUSH_DEPTH:
        _set_rail_button_drive_target(env, 0.0)
        _set_conveyor_running(env, running=True)
        current_time_s = float(env.common_step_counter) * float(env.step_dt)
        env._rail_terminal_deadline_s = current_time_s + RAIL_BUTTON_TERMINATION_DELAY_S
        print(
            f"[INFO]: Rail button pressed: {env._rail_mode}. "
            f"Episode will terminate after {RAIL_BUTTON_TERMINATION_DELAY_S:.1f} seconds."
        )


def rail_button_press_depth(env) -> torch.Tensor:
    button = env.scene["rail_button_red"]
    origin_z_w = button.data.default_root_state[:, 2:3] + env.scene.env_origins[:, 2:3]
    return origin_z_w - button.data.root_pos_w[:, 2:3]


def rail_terminal_delay_elapsed(env) -> torch.Tensor:
    """Terminate all environments three seconds after the rail button is pressed."""

    terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    deadline_s = getattr(env, "_rail_terminal_deadline_s", None)
    if deadline_s is None:
        return terminated

    current_time_s = float(env.common_step_counter) * float(env.step_dt)
    if current_time_s >= deadline_s:
        terminated[:] = True
        env._rail_button_terminal_message_pending = terminated.clone()
    return terminated


def print_episode_termination(env, env_ids) -> None:
    """Report the delayed terminal transition once, when the episode resets."""

    pending = getattr(env, "_rail_button_terminal_message_pending", None)
    if pending is None or not bool(torch.any(pending[env_ids]).item()):
        return
    print("[INFO]: Episode terminated three seconds after the rail button was pressed.")
    pending[env_ids] = False


def rail_mode_observation(env) -> torch.Tensor:
    button_z = env.scene["rail_button_red"].data.root_pos_w[:, 2:3]
    rail_on = 1.0 if getattr(env, "_rail_mode", "rail_on") == "rail_on" else 0.0
    return torch.full_like(button_z, rail_on)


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
    """Hybrid-factory layout containing exactly one object and one cover."""

    background = AssetBaseCfg(
        prim_path="/World/HybridFactoryBackground", spawn=HybridFactoryBackgroundCfg(detail="paper"),
    )

    floor = AssetBaseCfg(
        prim_path="/World/HybridFactoryFloor",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.275, 0.0, -0.03)),
        spawn=_static_cuboid((8.95, 6.5, 0.04), (0.17, 0.19, 0.21)),
    )

    conveyor_visual = AssetBaseCfg(
        prim_path="/World/HybridFactoryConveyorVisual",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.7, 0.0, 0.0)),
        spawn=ConveyorUsdFileCfg(
            usd_path=HYBRID_CONVEYOR_USD_PATH,
            scale=(0.85, 0.3, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            surface_velocity=(-RAIL_SPEED, 0.0, 0.0),
            surface_velocity_local_space=False,
            velocity_override_segment_index=RAIL_CONTROLLED_SEGMENT_INDEX,
            velocity_override=(0.0, 0.0, 0.0),
        ),
    )

    # Spawn order matters: the movable cap creates a joint to the already
    # spawned kinematic frame. Both assets share the same modeled root pose.
    rail_button_frame = _rail_button_asset_cfg(movable=False)
    rail_button_red = _rail_button_asset_cfg(movable=True)

    north_cross_conveyor = AssetBaseCfg(
        prim_path="/World/HybridFactoryNorthCrossConveyor",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.8, 1.92042, -0.20), rot=(0.70710678, 0.0, 0.0, 0.70710678),),
        spawn=ConveyorUsdFileCfg(
            usd_path=HYBRID_CONVEYOR_USD_PATH,
            scale=(0.27, 0.3, 0.5),
            surface_velocity=(0.0, -RAIL_SPEED, 0.0),
            surface_velocity_local_space=False,
            velocity_override_segment_index=-1,
            velocity_override=(0.0, 0.0, 0.0),
        ),
    )

    south_cross_conveyor = AssetBaseCfg(
        prim_path="/World/HybridFactorySouthCrossConveyor",
        collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.80, -1.92941, -0.20), rot=(0.70710678, 0.0, 0.0, -0.70710678),),
        spawn=ConveyorUsdFileCfg(
            usd_path=HYBRID_CONVEYOR_USD_PATH,
            scale=(0.27, 0.3, 0.5),
            surface_velocity=(0.0, RAIL_SPEED, 0.0),
            surface_velocity_local_space=False,
            velocity_override_segment_index=-1,
            velocity_override=(0.0, 0.0, 0.0),
        ),
    )

    pedestal_north_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalNorthLeft",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.23838, 0.4734, 0.36214)),
        spawn=_static_cuboid((0.3, 0.3, 0.68), (0.075, 0.09, 0.105)),
    )
    pedestal_north_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalNorthRight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.21541, 0.4734, 0.36214)),
        spawn=_static_cuboid((0.3, 0.3, 0.68), (0.075, 0.09, 0.105)),
    )
    pedestal_rail_button = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalRailButton",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.28739, 0.82462, 0.378876)),
        spawn=_static_cuboid((0.25, 0.25, 0.72), (0.075, 0.09, 0.105)),
    )
    pedestal_south_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouthLeft",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.23838, -0.45282, 0.36214)),
        spawn=_static_cuboid((0.3, 0.3, 0.68), (0.075, 0.09, 0.105)),
    )
    pedestal_south_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouthRight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.21541, -0.45282, 0.36214)),
        spawn=_static_cuboid((0.3, 0.3, 0.68), (0.075, 0.09, 0.105)),
    )

    object: RigidObjectCfg = MISSING
    cover: RigidObjectCfg = MISSING

    robot_north_left: ArticulationCfg = MISSING
    robot_north_right: ArticulationCfg = MISSING
    robot_south_left: ArticulationCfg = MISSING
    robot_south_right: ArticulationCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/HybridFactoryLight", spawn=sim_utils.DomeLightCfg(color=(0.80, 0.86, 0.95), intensity=2200.0),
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
    north_right_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_north_right")
    north_right_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_north_right")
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
        north_right_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_north_right")}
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
class HybridFactoryObjectAndCoverEventsCfg:
    print_episode_termination = EventTerm(func=print_episode_termination, mode="reset")
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    setup_object_and_cover = EventTerm(func=reset_object_and_cover, mode="startup")
    reset_object_and_cover = EventTerm(func=reset_object_and_cover, mode="reset")
    setup_conveyor_velocity_profiles = EventTerm(func=initialize_conveyor_velocity_profiles, mode="startup")
    reset_conveyor_velocity_profiles = EventTerm(func=initialize_conveyor_velocity_profiles, mode="reset")
    setup_rail_button_state = EventTerm(func=setup_rail_button_state, mode="startup")
    reset_rail_button_state = EventTerm(func=reset_rail_button_state, mode="reset")

    update_rail_button_state = EventTerm(func=update_rail_button_state, mode="interval", interval_range_s=(0.02, 0.02),)


@configclass
class HybridFactoryCubeEnvCfg(ManagerBasedRLEnvCfg):
    shape: str = DEFAULT_SHAPE
    """Object/cover shape: ``rectangle``, ``cylinder``, or ``triangle``."""

    random_seed: int | None = None
    """Seed for object/cover spawn poses; when unset, the standard environment ``seed`` is used."""

    scene: HybridFactoryCubeSceneCfg = HybridFactoryCubeSceneCfg(
        num_envs=1, env_spacing=13.0, replicate_physics=False,
    )
    observations: HybridFactoryCubeObservationsCfg = HybridFactoryCubeObservationsCfg()
    actions: HybridFactoryCubeActionsCfg = HybridFactoryCubeActionsCfg()
    rewards: HybridFactoryCubeRewardsCfg = HybridFactoryCubeRewardsCfg()
    terminations: HybridFactoryCubeTerminationsCfg = HybridFactoryCubeTerminationsCfg()
    events: HybridFactoryObjectAndCoverEventsCfg = HybridFactoryObjectAndCoverEventsCfg()
    commands: object | None = None
    curriculum: object | None = None

    def __post_init__(self):
        self.shape = self.shape.strip().lower()
        if self.shape not in SUPPORTED_SHAPES:
            valid_shapes = ", ".join(SUPPORTED_SHAPES)
            raise ValueError(f"Unsupported shape {self.shape!r}. Expected one of: {valid_shapes}.")

        if self.random_seed is not None:
            self.seed = int(self.random_seed)
        elif self.seed is None:
            self.seed = DEFAULT_SPAWN_SEED
        spawn_seed = int(self.random_seed if self.random_seed is not None else self.seed)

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

        self.scene.object = _cargo_asset_cfg("object", self.shape, spawn_seed)
        self.scene.cover = _cargo_asset_cfg("cover", self.shape, spawn_seed)


class CoverObjectsFourApplyButtonHybridFactoryEnvCfg(HybridFactoryCubeEnvCfg):
    """Entry point used by the four-agent cover-objects registration."""

    pass
