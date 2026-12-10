# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Hybrid factory smoke environment with a procedural cube on a moving belt.

This file intentionally avoids the external box USD used by the downloaded
prototype.  The moving contact surface is a simple cuboid so we can verify the
pipeline locally before sending it to another machine.
"""

from __future__ import annotations

from isaaclab.sim.spawners.from_files import spawn_from_usd
from collections.abc import Callable
from dataclasses import MISSING
from pathlib import Path

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, DifferentialInverseKinematicsActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.shapes.shapes import spawn_cuboid
from isaaclab.utils import configclass
from isaacsim.core.utils.extensions import enable_extension
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

from isaaclab.utils.math import random_orientation

from isaaclab.utils.math import quat_from_euler_xyz

from isaaclab.sim import schemas

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from .assembly_cell import HybridFactoryBackgroundCfg
from .pad_cartesian_action import PadCartesianAction

enable_extension("isaacsim.asset.gen.conveyor")

HYBRID_FACTORY_ASSET_DIR = Path(__file__).resolve().parent / "assets"
HYBRID_CONVEYOR_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "hybrid_conveyor.usd")

# TakingBalls에서 검증한 spring-loaded rail button을 이 task 안에 독립적으로 둔다.
# 다른 task package를 runtime import하면 해당 환경의 scene/event까지 함께 결합되므로,
# USD와 최소 joint authoring contract만 FlipBoxes_v2 asset으로 복제한다.
FLIP_BUTTON_FRAME_USD_PATH = str(
    HYBRID_FACTORY_ASSET_DIR / "RailButton" / "RailButton_Frame.usd"
)
FLIP_BUTTON_RED_USD_PATH = str(
    HYBRID_FACTORY_ASSET_DIR / "RailButton" / "RailButton_Button.usd"
)
# South robot이 box flipping을 끝낸 뒤 rail 밖에서 누를 수 있도록 TakingBalls 위치를
# south 쪽으로 mirror한다. Conveyor/box working envelope(|y| <= 약 0.34 m)와 분리되어
# approach/flip 중 우발적으로 눌리지 않는다.
# TakingBalls 원본 높이는 이 환경의 25.75 cm hand-mounted pad를 world-down으로
# 세웠을 때 Franka 하단 wrist workspace 밖이다. 버튼 mesh/스프링 구조는 그대로
# 유지하고 cap을 conveyor 높이와 비슷한 약 0.882 m에 둔다. 이에 대응하는 wrist
# 접근/누름 높이는 약 1.220/1.124 m로 실제 도달 범위 안이다.
# 180-degree down flip 뒤 south pad의 검증 pose는 대략 (-1.41, -0.01, 0.81)
# 부근이다. 원본 y=-0.60은 59 cm 횡이동을 요구해 그 wrist branch의 작업반경을
# 벗어났다. TakingBalls asset/스프링은 그대로 두고, box와 x 구간이 겹치지 않는
# 플립 직후 south pad가 짧은 Cartesian 이동으로 닿는 위치다. 장식 frame과
# pedestal은 아래에서 visual-only로 두고, 실제 충돌과 10 mm travel은 빨간 cap만
# 담당한다. 따라서 이 가까운 위치가 양팔 clamp 경로를 가로막지 않는다.
FLIP_BUTTON_ROOT_POS = (-1.25000, -0.30000, 0.782)
FLIP_BUTTON_ROOT_ROT = (0.7071068, 0.7071068, 0.0, 0.0)
FLIP_BUTTON_ASSET_SCALE = 0.03
FLIP_BUTTON_PUSH_DEPTH_M = 0.010
FLIP_BUTTON_MAX_TRAVEL_M = 0.032
FLIP_BUTTON_DRIVE_STIFFNESS = 350.0
FLIP_BUTTON_DRIVE_DAMPING = 12.0
FLIP_BUTTON_DRIVE_MAX_FORCE = 80.0

BOX_STANDARD_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Standard_standalone.usd")
BOX_MIDDLE_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "Middle_standalone.usd")
BOX_NARROW_WIDE_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "NarrowWide_standalone.usd")
BOX_LONG_NARROW_USD_PATH = str(HYBRID_FACTORY_ASSET_DIR / "LongNarrow_standalone.usd")

# Use one barcode asset and scale its three axes to a 0.21 m cube.  The box now
# fits comfortably inside the 0.68 m rail opening even at a 45-degree toppling
# angle.  Rail collision remains enabled; only orientation varies.
SINGLE_CUBE_USD_PATH = BOX_MIDDLE_USD_PATH
SINGLE_CUBE_SCALE = (0.420000, 0.5207045, 0.2796645)

ROBOT_STATIONS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("robot_north_right", (-1.75, 0.95, 0.50), (0.7071068, 0.0, 0.0, -0.7071068)),
    ("robot_south_right", (-1.75, -0.95, 0.50), (0.7071068, 0.0, 0.0, 0.7071068)),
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

DYNAMIC_CUBE_ROOT_PATH = "/World/DynamicBeltCubes"
DYNAMIC_CUBE_SPAWN_POS = (0.30, 0.0, 1.25)
DYNAMIC_CUBE_SIZE = (0.25, 0.25, 0.25)
DYNAMIC_CUBE_SPAWN_INTERVAL_S = 7.0
DYNAMIC_CUBE_POOL_SIZE = 25
DYNAMIC_CUBE_STORAGE_POS = (0.0, 0.0, -2.5)
DYNAMIC_CUBE_DELETE_Z_BELOW = 0.55


def _prim_position_along_conveyor_axis(prim: Usd.Prim, axis_sign: float, belt_axis: int) -> float:
    """Return a stable ordering value for conveyor segments along the belt axis."""

    xformable = UsdGeom.Xformable(prim)
    if xformable:
        world_from_prim = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

        if belt_axis==0:
            world_translation = float(world_from_prim.ExtractTranslation()[0])
        elif belt_axis==1:
            world_translation = float(world_from_prim.ExtractTranslation()[1])
        elif belt_axis==2:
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

    belt_material_path = f"{prim_path}/FlipBeltPhysicsMaterial"
    belt_material = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=0.2,
        dynamic_friction=0.2,
        restitution=0.0,
    )
    belt_material.func(belt_material_path, belt_material)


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

        if target_prim.GetName() == "Belt":
            sim_utils.bind_physics_material(target_path, belt_material_path, stage=stage)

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
            print(f"DEBUG : {target_prim}")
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
            if belt_axis==0:
                direction_attr.Set(Gf.Vec3f(belt_direction, 0.0, 0.0))
            elif belt_axis==1:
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
    surface_velocity: tuple[float, float, float] = (-0.15, 0, 0.0)
    surface_velocity_local_space: bool = False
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
                # The standalone box assets already contain a convex collision
                # approximation.  Preserve it instead of replacing it with an
                # expensive SDF collider for every pooled object.
                if not child_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    schemas.define_mesh_collision_properties(
                        child_path,
                        schemas.ConvexHullPropertiesCfg(),
                        stage=stage,
                    )
                if physics_material is not None:
                    sim_utils.bind_physics_material(child_path, material_path, stage=stage)

    return prim


def spawn_flip_button_with_prismatic_joint(
    prim_path: str,
    cfg: "FlipButtonUsdFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """빨간 button을 spawn하고 world-Z 방향 spring travel만 허용한다.

    원본 mesh는 +90° X 회전 뒤 local +Y가 world +Z가 된다. 따라서 joint의
    negative-Y travel이 실제 아래 방향 press이며, 0은 완전 release 상태다.
    """

    prim = spawn_item_as_rigid_object(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    stage = sim_utils.get_current_stage()
    button_paths = sim_utils.find_matching_prim_paths(prim_path, stage=stage) or [
        str(prim.GetPath())
    ]
    for button_path in button_paths:
        parent_path, _ = button_path.rsplit("/", 1)
        frame_path = f"{parent_path}/{cfg.frame_prim_name}"
        joint_path = f"{parent_path}/{cfg.joint_prim_name}"
        frame_prim = stage.GetPrimAtPath(frame_path)
        button_prim = stage.GetPrimAtPath(button_path)
        if not frame_prim.IsValid():
            raise RuntimeError(
                f"Flip button frame must be spawned before the red button: {frame_path}"
            )
        frame_body = next(
            (
                child
                for child in Usd.PrimRange(frame_prim)
                if child.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
            None,
        )
        button_body = next(
            (
                child
                for child in Usd.PrimRange(button_prim)
                if child.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
            None,
        )
        if frame_body is None or button_body is None:
            raise RuntimeError(
                "Flip button frame and red button must each contain one rigid body."
            )

        joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([frame_body.GetPath()])
        joint.CreateBody1Rel().SetTargets([button_body.GetPath()])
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
        print(f"[INFO]: Created FlipBoxes spring button joint at {joint_path}")
    return prim


@configclass
class FlipButtonUsdFileCfg(ItemUsdFileCfg):
    """Movable red button용 USD config와 prismatic-drive parameter."""

    func: Callable = spawn_flip_button_with_prismatic_joint
    frame_prim_name: str = "FlipButtonFrame"
    joint_prim_name: str = "FlipButtonJoint"
    max_travel: float = FLIP_BUTTON_MAX_TRAVEL_M
    drive_stiffness: float = FLIP_BUTTON_DRIVE_STIFFNESS
    drive_damping: float = FLIP_BUTTON_DRIVE_DAMPING
    drive_max_force: float = FLIP_BUTTON_DRIVE_MAX_FORCE


def _flip_button_asset_cfg(*, movable: bool) -> RigidObjectCfg:
    """고정 frame 또는 spring-loaded red button scene asset을 만든다."""

    usd_path = FLIP_BUTTON_RED_USD_PATH if movable else FLIP_BUTTON_FRAME_USD_PATH
    prim_name = "FlipButtonRed" if movable else "FlipButtonFrame"
    spawn_cfg_type = FlipButtonUsdFileCfg if movable else ItemUsdFileCfg
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=FLIP_BUTTON_ROOT_POS,
            rot=FLIP_BUTTON_ROOT_ROT,
        ),
        spawn=spawn_cfg_type(
            func=(
                spawn_flip_button_with_prismatic_joint
                if movable
                else spawn_item_as_rigid_object
            ),
            usd_path=usd_path,
            scale=(FLIP_BUTTON_ASSET_SCALE,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=not movable,
                disable_gravity=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                # 고정 frame은 prismatic joint의 body0/시각적 housing 역할이다.
                # 실제 press contact는 movable red cap만 담당해야, 가까운 frame이
                # 양팔의 box DESCEND 경로와 충돌하지 않는다.
                collision_enabled=movable,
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


def _flip_button_joint_paths(env) -> list[str]:
    cached = getattr(env, "_flip_button_joint_paths", None)
    if cached is not None:
        return cached
    stage = env.sim.get_initial_stage()
    button_paths = sim_utils.find_matching_prim_paths(
        env.scene["flip_button_red"].cfg.prim_path,
        stage=stage,
    )
    paths = [
        f"{button_path.rsplit('/', 1)[0]}/FlipButtonJoint"
        for button_path in button_paths
    ]
    env._flip_button_joint_paths = paths
    return paths


def reset_flip_button_state(env, env_ids) -> None:
    """Episode 시작마다 button을 release 위치로 돌리고 기준 높이를 고정한다."""

    del env_ids
    env._flip_button_joint_paths = None
    button = env.scene["flip_button_red"]
    env._flip_button_origin_z = float(button.data.default_root_state[0, 2])
    stage = env.sim.get_initial_stage()
    for joint_path in _flip_button_joint_paths(env):
        joint_prim = stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            raise RuntimeError(f"Flip button joint was not found: {joint_path}")
        drive = UsdPhysics.DriveAPI(joint_prim, "linear")
        drive.GetTargetPositionAttr().Set(0.0)
        drive.GetTargetVelocityAttr().Set(0.0)
    print(
        "[INFO]: FlipBoxes south completion button reset: "
        f"required_depth={FLIP_BUTTON_PUSH_DEPTH_M:.3f} m"
    )


def flip_button_press_depth(env) -> torch.Tensor:
    """각 env의 빨간 button 실제 downward travel을 양수 metre로 반환한다."""

    button = env.scene["flip_button_red"]
    origin_z_w = button.data.default_root_state[:, 2:3] + env.scene.env_origins[:, 2:3]
    return origin_z_w - button.data.root_pos_w[:, 2:3]


def _apply_surface_velocity_to_belt(stage: Usd.Stage, belt_root_path: str, cfg: "MovingBeltSurfaceCfg") -> None:
    """Attach PhysX surface velocity to the actual collision mesh under the belt root."""

    belt_prim = stage.GetPrimAtPath(belt_root_path)
    if not belt_prim.IsValid():
        print(f"[WARN]: Moving belt root not found: {belt_root_path}")
        return

    target_prims = [
        child_prim
        for child_prim in Usd.PrimRange(belt_prim)
        if child_prim != belt_prim and (child_prim.HasAPI(UsdPhysics.CollisionAPI) or child_prim.IsA(UsdGeom.Mesh))
    ]
    if not target_prims:
        target_prims = [belt_prim]

    for target_prim in target_prims:
        if target_prim.HasAPI(UsdPhysics.CollisionAPI) and target_prim.GetTypeName() == "Mesh":
            UsdPhysics.MeshCollisionAPI.Apply(target_prim)

        # ``spawn_cuboid`` authors RigidBodyAPI on the root Xform and collision
        # on ``geometry/mesh``. Applying another RigidBodyAPI to that child makes
        # an invalid nested rigid body; PhysX then ignores the contact surface and
        # parcels fall straight through it. Reuse the nearest authored rigid
        # ancestor, and only create one on the root if the asset has none.
        rigid_prim = target_prim
        while rigid_prim.IsValid() and not rigid_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if rigid_prim == belt_prim:
                break
            rigid_prim = rigid_prim.GetParent()
        if not rigid_prim.IsValid() or not rigid_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_prim = belt_prim
        rigid_api = UsdPhysics.RigidBodyAPI.Apply(rigid_prim)
        rigid_api.CreateKinematicEnabledAttr(True).Set(True)

        surface_api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(target_prim)
        surface_api.CreateSurfaceVelocityEnabledAttr(True).Set(True)
        surface_api.CreateSurfaceVelocityLocalSpaceAttr(True).Set(cfg.surface_velocity_local_space)
        surface_api.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(*cfg.surface_velocity))
        print(
            f"[INFO]: Applied belt surface velocity {cfg.surface_velocity} to "
            f"{target_prim.GetPath()} (rigid_body={rigid_prim.GetPath()})"
        )


def spawn_moving_belt_surface(
    prim_path: str,
    cfg: "MovingBeltSurfaceCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a kinematic cuboid whose contact surface moves like a conveyor belt."""

    prim = spawn_cuboid(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    _apply_surface_velocity_to_belt(sim_utils.get_current_stage(), prim_path, cfg)
    print(f"[INFO]: Spawned moving belt surface {prim_path} velocity={cfg.surface_velocity}")
    return prim


def apply_moving_belt_surface_velocity(
    env,
    env_ids,
    moving_belt_cfg: "MovingBeltSurfaceCfg",
    belt_root_path: str = "/World/HybridFactoryMovingBeltSurface",
) -> None:
    """Re-apply conveyor surface velocity after physics starts.

    ManagerBased environments can author USD APIs during spawn, but PhysX contact
    pairs are created when the simulation starts.  Applying the same API once in
    startup mirrors the direct conveyor smoke environment and makes the moving
    contact surface deterministic.
    """

    _apply_surface_velocity_to_belt(env.sim.get_initial_stage(), belt_root_path, moving_belt_cfg)


def disable_visual_conveyor_collisions(env, env_ids, visual_root_path: str) -> None:
    """Disable physics collision on the decorative conveyor USD.

    The downloaded conveyor is useful visually, but its authored belt collider
    can sit on top of the procedural moving surface.  If both collide, the cube
    contacts the static visual mesh instead of the moving PhysX surface.
    """

    stage = env.sim.get_initial_stage()
    visual_root = stage.GetPrimAtPath(visual_root_path)
    if not visual_root.IsValid():
        print(f"[WARN]: Visual conveyor root not found: {visual_root_path}")
        return

    disabled_count = 0
    for prim in Usd.PrimRange(visual_root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False).Set(False)
            disabled_count += 1
    print(f"[INFO]: Disabled {disabled_count} visual conveyor collider(s) under {visual_root_path}")


def _dynamic_cube_name(cube_index: int) -> str:
    return f"cube_{cube_index:06d}"


def _dynamic_cube_path(cube_index: int) -> str:
    return f"{DYNAMIC_CUBE_ROOT_PATH}/Cube_{cube_index:06d}"


def _dynamic_cube_storage_pos(cube_index: int) -> tuple[float, float, float]:
    """Return a separated off-cell pose for an inactive pooled object.

    Visibility does not disable rigid-body collision.  Giving every pooled box
    a distinct storage pose avoids starting 24 colliders at the same location.
    """

    column = (cube_index - 1) % 5
    row = (cube_index - 1) // 5
    return (4.0 + 0.8 * column, -3.0 + 0.8 * row, DYNAMIC_CUBE_STORAGE_POS[2])

# [Test] Original
'''
def _dynamic_cube_cfg(cube_path : str) -> sim_utils.CuboidCfg:
    return sim_utils.CuboidCfg(
        size=DYNAMIC_CUBE_SIZE,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.22, 0.12)),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.5,
            dynamic_friction=1.5,
            restitution=0.0,
        ),
    )
'''

def _dynamic_cube_cfg(cube_path : str) -> sim_utils.CuboidCfg:
    return sim_utils.CuboidCfg(
        size=DYNAMIC_CUBE_SIZE,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.22, 0.12)),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.5,
            dynamic_friction=1.5,
            restitution=0.0,
        ),
    )



def _dynamic_cube_asset_cfg(cube_index: int) -> RigidObjectCfg:
    # box_rotation
    max_deg = 360
    max_rad = max_deg * (3.141592 / 180.0) # convert degree -> radian
    rpy_noise = torch.rand(3) * max_rad
    noisy_rot = quat_from_euler_xyz(rpy_noise[0], rpy_noise[1], rpy_noise[2])

    print(f"Noise Radian : {rpy_noise}")
    print(f"Niose Quat : {noisy_rot}")


    init_pos = DYNAMIC_CUBE_SPAWN_POS if cube_index == 0 else _dynamic_cube_storage_pos(cube_index)
    return RigidObjectCfg(
        prim_path=_dynamic_cube_path(cube_index),
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=init_pos,
            rot=tuple(noisy_rot.tolist()),
        ),
        spawn=ItemUsdFileCfg(
                func=spawn_item_as_rigid_object,
                usd_path=SINGLE_CUBE_USD_PATH,
                scale=SINGLE_CUBE_SCALE,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=0.25,
                    disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
                # A light 0.12 kg parcel suitable for stock-finger
                # non-prehensile toppling.
                mass_props=sim_utils.MassPropertiesCfg(mass=0.12),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                    static_friction=0.8,
                    dynamic_friction=0.6,
                    restitution=0.0,
                ),
         ),
    )


def _pusht_pusher_asset_cfg(
    name: str, color: tuple[float, float, float], storage_y: float
) -> RigidObjectCfg:
    """Configured PushT-style circular pusher used by the scripted runner."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, storage_y, -2.5)),
        spawn=sim_utils.CylinderCfg(
            radius=0.040,
            height=0.040,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
                max_linear_velocity=100.0,
                max_angular_velocity=1000.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.005,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                metallic=0.25,
                roughness=0.32,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.2,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )


def _yellow_pad_asset_cfg(
    name: str, color: tuple[float, float, float], storage_y: float
) -> RigidObjectCfg:
    """Small detached rectangular pad driven from the panda-hand frame."""

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        collision_group=-1,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, storage_y, -2.5)),
        spawn=sim_utils.CuboidCfg(
            size=(0.075, 0.050, 0.025),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=True,
                max_linear_velocity=100.0,
                max_angular_velocity=1000.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=0.003,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=color,
                metallic=0.05,
                roughness=0.55,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=2.0,
                dynamic_friction=1.5,
                restitution=0.0,
            ),
        ),
    )


def _set_dynamic_cube_visible(stage: Usd.Stage, cube_path: str, visible: bool) -> None:
    cube_prim = stage.GetPrimAtPath(cube_path)
    if not cube_prim.IsValid():
        return
    imageable = UsdGeom.Imageable(cube_prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def _set_dynamic_cube_authored_pose(stage: Usd.Stage, cube_path: str, position: tuple[float, float, float]) -> None:
    cube_prim = stage.GetPrimAtPath(cube_path)
    if not cube_prim.IsValid():
        return
    xformable = UsdGeom.Xformable(cube_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*position))


def _write_dynamic_cube_state(env, cube_name: str, position: tuple[float, float, float], *, visible: bool) -> None:

    # Random Rotation
    max_deg = 360
    max_rad = max_deg * (3.141592 / 180.0)
    rad_rot = torch.rand(3) * max_rad
    rad_rot = quat_from_euler_xyz(rad_rot[0], rad_rot[1], rad_rot[2])

    stage = env.sim.get_initial_stage()
    cube = env.scene[cube_name]
    root_pose = torch.tensor([[*position, rad_rot[0], rad_rot[1], rad_rot[2], rad_rot[3]]], device=cube.device)
    root_velocity = torch.zeros((1, 6), device=cube.device)
    cube.write_root_pose_to_sim(root_pose)
    cube.write_root_velocity_to_sim(root_velocity)

    _set_dynamic_cube_visible(stage, str(cube.cfg.prim_path), visible)


def _activate_dynamic_belt_cube(env, cube_name: str) -> None:
    _write_dynamic_cube_state(env, cube_name, DYNAMIC_CUBE_SPAWN_POS, visible=True)
    env._dynamic_belt_cube_active_names.append(cube_name)
    print(f"[INFO]: Activated dynamic cube {cube_name} at {DYNAMIC_CUBE_SPAWN_POS}")


def _deactivate_dynamic_belt_cube(env, cube_name: str, world_pos: tuple[float, float, float]) -> None:
    cube_index = int(cube_name.rsplit("_", 1)[1])
    _write_dynamic_cube_state(env, cube_name, _dynamic_cube_storage_pos(cube_index), visible=False)
    env._dynamic_belt_cube_available_names.append(cube_name)
    print(f"[INFO]: Deactivated dynamic cube {cube_name} at pos={world_pos}")


def setup_dynamic_belt_cubes(env, env_ids) -> None:
    stage = env.sim.get_initial_stage()
    current_time_s = float(env.common_step_counter) * float(env.step_dt)
    env._dynamic_belt_cube_active_names = [_dynamic_cube_name(0)]
    env._dynamic_belt_cube_available_names = [_dynamic_cube_name(i) for i in range(1, DYNAMIC_CUBE_POOL_SIZE)]
    env._dynamic_belt_cube_next_spawn_time = current_time_s + DYNAMIC_CUBE_SPAWN_INTERVAL_S

    for cube_index in range(DYNAMIC_CUBE_POOL_SIZE):
        _set_dynamic_cube_visible(stage, _dynamic_cube_path(cube_index), cube_index == 0)
    print(f"[INFO]: Dynamic cube pool ready: pool_size={DYNAMIC_CUBE_POOL_SIZE}")


def reset_dynamic_belt_cubes(env, env_ids) -> None:
    current_time_s = float(env.common_step_counter) * float(env.step_dt)
    env._dynamic_belt_cube_active_names = []
    env._dynamic_belt_cube_available_names = []
    env._dynamic_belt_cube_next_spawn_time = current_time_s + DYNAMIC_CUBE_SPAWN_INTERVAL_S

    for cube_index in range(DYNAMIC_CUBE_POOL_SIZE):
        cube_name = _dynamic_cube_name(cube_index)
        if cube_index == 0:
            _activate_dynamic_belt_cube(env, cube_name)
        else:
            _deactivate_dynamic_belt_cube(env, cube_name, DYNAMIC_CUBE_STORAGE_POS)
    print("[INFO]: Dynamic cube pool reset.")


def update_dynamic_belt_cubes(env, env_ids) -> None:
    current_time_s = float(env.common_step_counter) * float(env.step_dt)

    if current_time_s >= getattr(env, "_dynamic_belt_cube_next_spawn_time", 0.0):
        if env._dynamic_belt_cube_available_names:
            cube_name = env._dynamic_belt_cube_available_names.pop(0)
            _activate_dynamic_belt_cube(env, cube_name)
        else:
            print("[WARN]: Dynamic cube pool exhausted; skipping spawn.")
        env._dynamic_belt_cube_next_spawn_time = current_time_s + DYNAMIC_CUBE_SPAWN_INTERVAL_S

    live_cube_names = []
    for cube_name in getattr(env, "_dynamic_belt_cube_active_names", []):
        cube = env.scene[cube_name]
        world_pos_tensor = cube.data.root_pos_w[0]
        world_pos = tuple(float(v) for v in world_pos_tensor.detach().cpu())
        should_delete = world_pos[2] < DYNAMIC_CUBE_DELETE_Z_BELOW
        if should_delete:
            _deactivate_dynamic_belt_cube(env, cube_name, world_pos)
        else:
            live_cube_names.append(cube_name)
    env._dynamic_belt_cube_active_names = live_cube_names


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
        if key.upper() == "R" and "PRESS" in event_type.upper():
            now = time.monotonic()
            last_request_time = getattr(env, "_hybrid_keyboard_reset_last_request_time", -1.0)
            if now - last_request_time < 0.5:
                return True
            env._hybrid_keyboard_reset_last_request_time = now
            env._hybrid_keyboard_reset_requested = True
            return True
        return True

    env._hybrid_keyboard_reset_requested = False
    env._hybrid_keyboard_reset_last_request_time = -1.0
    env._hybrid_keyboard_reset_subscription = input_interface.subscribe_to_keyboard_events(keyboard, _on_keyboard_event)
    print("[INFO]: Keyboard reset enabled. Press R to reset the hybrid factory cube environment.")


def process_keyboard_reset(env, env_ids) -> None:
    if not getattr(env, "_hybrid_keyboard_reset_requested", False):
        return
    env._hybrid_keyboard_reset_requested = False
    print("[INFO]: R pressed. Resetting environment.")
    env.reset()


def configure_franka_fingertip_material(env, env_ids) -> None:
    """Bind a rubber-like material to the stock Franka finger colliders."""

    if getattr(env, "_flip_fingertip_material_configured", False):
        return
    stage = sim_utils.get_current_stage()
    material_path = "/World/FlipFingertipMaterial"
    if not stage.GetPrimAtPath(material_path).IsValid():
        material_cfg = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=2.5,
            dynamic_friction=2.0,
            restitution=0.0,
        )
        material_cfg.func(material_path, material_cfg)
    bound_count = 0
    for env_id in range(env.scene.cfg.num_envs):
        for robot_prim_name in ("RobotNorthRight", "RobotSouthRight"):
            for finger_name in ("panda_leftfinger", "panda_rightfinger"):
                finger_path = f"/World/envs/env_{env_id}/{robot_prim_name}/{finger_name}"
                if not stage.GetPrimAtPath(finger_path).IsValid():
                    continue
                sim_utils.bind_physics_material(
                    finger_path,
                    material_path,
                    stage=stage,
                    stronger_than_descendants=True,
                )
                bound_count += 1
    env._flip_fingertip_material_configured = True
    print(f"[INFO]: Bound rubber material to {bound_count} stock Franka finger links.")


@configclass
class MovingBeltSurfaceCfg(sim_utils.CuboidCfg):
    """Cuboid config with PhysX surface velocity attached after spawning."""

    func: Callable = spawn_moving_belt_surface
    surface_velocity: tuple[float, float, float] = (-0.15, 0.0, 0.0)
    surface_velocity_local_space: bool = False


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
    """Downloaded hybrid-factory layout with a procedural cube on the belt."""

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
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.7, 0.0, 0.0)),
        spawn=ConveyorUsdFileCfg(
            usd_path=HYBRID_CONVEYOR_USD_PATH,
            scale=(0.85, 0.5, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
    )

    # Spawn 순서가 중요하다. Movable red button은 먼저 생성된 frame rigid body를
    # body0으로 참조해 prismatic joint를 author한다.
    flip_button_frame = _flip_button_asset_cfg(movable=False)
    flip_button_red = _flip_button_asset_cfg(movable=True)

    flip_button_pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FlipButtonPedestal",
        # Post-flip south wrist가 임의의 도달 가능한 quaternion을 유지한 채
        # yellow pad의 실제 최저점을 cap에 놓을 수 있는 위치다. x=-1.30에서는
        # side flip 자세의 hand target이 약 4.7 cm 작업공간 안쪽에 남아 cap에
        # 닿지 못했으므로, TakingBalls button/pedestal 쌍을 south 쪽으로 5 cm
        # 평행 이동한다.
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.25000, -0.30000, 0.391)),
        spawn=sim_utils.CuboidCfg(
            size=(0.20, 0.20, 0.782),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.075, 0.09, 0.105)),
        ),
    )

    # 다운로드한 conveyor USD의 rail/body collision은 그대로 사용한다. 다만
    # authored ``Belt`` Xform은 이 Isaac Sim/PhysX 조합에서 동적 parcel의 지지
    # contact를 만들지 못하는 경우가 있으므로, 같은 높이에 얇은 kinematic
    # cuboid를 겹쳐 실제 belt 지지면과 surface velocity만 담당시킨다.
    # rail 전체 collision을 끄지 않기 때문에 over-rail motion의 충돌 조건은
    # 기존과 동일하다.
    moving_belt_surface = AssetBaseCfg(
        prim_path="/World/HybridFactoryMovingBeltSurface",
        collision_group=-1,
        # The top face is z=0.89 m, matching the visible belt top for the
        # downloaded conveyor placement.  The cuboid is hidden visually but
        # appears in physics debug views.
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.85, 0.0, 0.87)),
        spawn=MovingBeltSurfaceCfg(
            size=(5.0, 0.72, 0.04),
            surface_velocity=(-0.15, 0.0, 0.0),
            surface_velocity_local_space=False,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.75, 0.05), opacity=0.08),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )

    pedestal_north_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalNorthRight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.75, 0.95, 0.25)),
        spawn=_static_cuboid((0.65, 0.65, 0.50), (0.075, 0.09, 0.105)),
    )

    pedestal_south_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PedestalSouthRight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.75, -0.95, 0.25)),
        spawn=_static_cuboid((0.65, 0.65, 0.50), (0.075, 0.09, 0.105)),
    )

    robot_north_right: ArticulationCfg = MISSING
    robot_south_right: ArticulationCfg = MISSING

    # PushT-style circular contact tools.  The state-machine runner drives
    # these kinematic rigid objects from the measured panda_hand poses.
    pusher_north: RigidObjectCfg = _pusht_pusher_asset_cfg(
        "PushTNorthPusher", (0.93, 0.24, 0.06), 0.70
    )
    pusher_south: RigidObjectCfg = _pusht_pusher_asset_cfg(
        "PushTSouthPusher", (0.06, 0.35, 0.92), -0.70
    )
    # Historical floating yellow plates.  The runner drives these detached
    # contact bodies from the measured panda-hand frames in pad mode only.
    pad_north: RigidObjectCfg = _yellow_pad_asset_cfg(
        "YellowPadNorth", (1.0, 0.78, 0.02), 0.70
    )
    pad_south: RigidObjectCfg = _yellow_pad_asset_cfg(
        "YellowPadSouth", (1.0, 0.78, 0.02), -0.70
    )
    # Contact is measured directly on the two stock Franka finger links.  No
    # auxiliary collision geometry or welded tool is added to either hand.
    north_finger_box_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RobotNorthRight/panda_.*finger",
        update_period=0.0,
        history_length=4,
        track_pose=True,
        track_contact_points=True,
        track_friction_forces=True,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=[f"{DYNAMIC_CUBE_ROOT_PATH}/Cube_000000"],
    )
    south_finger_box_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RobotSouthRight/panda_.*finger",
        update_period=0.0,
        history_length=4,
        track_pose=True,
        track_contact_points=True,
        track_friction_forces=True,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=[f"{DYNAMIC_CUBE_ROOT_PATH}/Cube_000000"],
    )
    # The historical yellow plate is a collision child of panda_hand, placed
    # well in front of the stock fingers.  Measuring the hand rigid body picks
    # up the force applied through that visible child collider while the stock
    # finger colliders are disabled by the pad runner.
    north_pad_box_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RobotNorthRight/panda_hand",
        update_period=0.0,
        history_length=4,
        track_pose=True,
        track_contact_points=True,
        track_friction_forces=True,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=[f"{DYNAMIC_CUBE_ROOT_PATH}/Cube_000000"],
    )
    south_pad_box_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RobotSouthRight/panda_hand",
        update_period=0.0,
        history_length=4,
        track_pose=True,
        track_contact_points=True,
        track_friction_forces=True,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=[f"{DYNAMIC_CUBE_ROOT_PATH}/Cube_000000"],
    )

    light = AssetBaseCfg(
        prim_path="/World/HybridFactoryLight",
        spawn=sim_utils.DomeLightCfg(color=(0.80, 0.86, 0.95), intensity=2200.0),
    )


def _ik_action(asset_name: str) -> DifferentialInverseKinematicsActionCfg:
    return DifferentialInverseKinematicsActionCfg(
        class_type=PadCartesianAction,
        asset_name=asset_name,
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
        # Use the panda_hand origin as the IK control frame.  The runner
        # converts desired stock-fingertip contact points to this frame.
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.0]),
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
    north_right_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_north_right")
    north_right_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_north_right")
    south_right_arm: DifferentialInverseKinematicsActionCfg = _ik_action("robot_south_right")
    south_right_gripper: BinaryJointPositionActionCfg = _gripper_action("robot_south_right")


@configclass
class HybridFactoryCubeObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        north_right_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_north_right")}
        )
        south_right_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_south_right")}
        )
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
    pass


@configclass
class HybridFactoryCubeEventsCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    setup_flip_button = EventTerm(func=reset_flip_button_state, mode="startup")
    reset_flip_button = EventTerm(func=reset_flip_button_state, mode="reset")
    configure_fingertip_material = EventTerm(
        func=configure_franka_fingertip_material,
        mode="startup",
    )

    apply_belt_surface_velocity = EventTerm(
        func=apply_moving_belt_surface_velocity,
        mode="startup",
        params={
            "moving_belt_cfg": MovingBeltSurfaceCfg(
                size=(5.0, 0.72, 0.04),
                surface_velocity=(-0.15, 0.0, 0.0),
                surface_velocity_local_space=False,
            ),
        },
    )

    setup_dynamic_belt_cubes = EventTerm(func=setup_dynamic_belt_cubes, mode="startup")
    reset_dynamic_belt_cubes = EventTerm(func=reset_dynamic_belt_cubes, mode="reset")
    update_dynamic_belt_cubes = EventTerm(
        func=update_dynamic_belt_cubes,
        mode="interval",
        interval_range_s=(0.05, 0.05),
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
    events: HybridFactoryCubeEventsCfg = HybridFactoryCubeEventsCfg()
    commands: object | None = None
    curriculum: object | None = None

    def __post_init__(self):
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
            robot_cfg.spawn.activate_contact_sensors = True
            setattr(self.scene, asset_name, robot_cfg)

        for cube_index in range(DYNAMIC_CUBE_POOL_SIZE):
            setattr(self.scene, _dynamic_cube_name(cube_index), _dynamic_cube_asset_cfg(cube_index))


class FlipBoxesHybridFactoryEnvCfg(HybridFactoryCubeEnvCfg):
    """Compatibility entry point used by the FlipBoxes package registration."""

    pass
