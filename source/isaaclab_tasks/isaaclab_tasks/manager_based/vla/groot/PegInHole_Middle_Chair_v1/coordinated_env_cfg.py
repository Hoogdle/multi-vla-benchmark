"""Chair collection overlay with scattered unmarked legs and native EE control."""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from pxr import Gf, PhysxSchema, Usd, UsdPhysics
from isaaclab_tasks.manager_based.manipulation.PegInHole_Middle_Chair_v1 import (
    hybrid_factory_env_cfg as base,
)

from .task_contract import AGENTS


BELT_TOP_Z = 0.65
# Hold the chair upside down with its upper face resting at rail height. The
# local-Y thickness is 1.0 asset unit; a -90 degree X rotation maps that
# thickness downward onto the rail instead of suspending the chair in space.
FRAME_HEIGHT = BELT_TOP_Z + base.CHAIR_GROUP_ASSET_SCALE
# 180 degrees about the world (0, -Y, +Z) diagonal: local +Y faces down,
# local -Z still faces the north robot, and local X is mirrored. The latter
# is handled by swapping the two south socket mesh indices in the planner.
FRAME_ASSEMBLY_ROT = (0.0, 0.0, -0.7071068, 0.7071068)
OUTFEED_MIN_TRAVEL_M = 0.30
OUTFEED_DRIVE_SPEED_M_S = 0.12


def spawn_uninstanced_franka(
    prim_path,
    cfg,
    translation=None,
    orientation=None,
    **kwargs,
):
    """Spawn a Franka with editable finger collision prims before simulation."""

    prim = sim_utils.spawn_from_usd(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    sim_utils.make_uninstanceable(prim.GetPath(), stage=sim_utils.get_current_stage())
    return prim


def configure_chair_fingertip_material(env, env_ids) -> None:
    """Apply the same rubber fingertip treatment used by FlipBoxes."""

    del env_ids
    if getattr(env, "_chair_fingertip_material_configured", False):
        return
    stage = sim_utils.get_current_stage()
    material_path = "/World/ChairFingertipMaterial"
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
    collider_count = 0
    for env_id in range(env.scene.cfg.num_envs):
        for agent in AGENTS:
            robot_name = "".join(part.title() for part in f"robot_{agent}".split("_"))
            for finger_name in ("panda_leftfinger", "panda_rightfinger"):
                finger_path = (
                    f"/World/envs/env_{env_id}/{robot_name}/{finger_name}"
                )
                if not stage.GetPrimAtPath(finger_path).IsValid():
                    continue
                sim_utils.bind_physics_material(
                    finger_path,
                    material_path,
                    stage=stage,
                    stronger_than_descendants=True,
                )
                bound_count += 1
                finger_prim = stage.GetPrimAtPath(finger_path)
                for prim in Usd.PrimRange(finger_prim, Usd.TraverseInstanceProxies()):
                    if not prim.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collision.CreateTorsionalPatchRadiusAttr(0.015).Set(0.015)
                    collision.CreateMinTorsionalPatchRadiusAttr(0.010).Set(0.010)
                    collider_count += 1
    if bound_count != 2 * len(AGENTS) * env.scene.cfg.num_envs:
        raise RuntimeError(
            f"Expected {2 * len(AGENTS) * env.scene.cfg.num_envs} finger bindings, "
            f"created {bound_count}"
        )
    if collider_count == 0:
        raise RuntimeError("No Franka fingertip colliders received torsional friction")
    print(
        f"[INFO]: Chair rubber grip configured: links={bound_count}, "
        f"colliders={collider_count}, torsional_patch=(0.015, 0.010)m"
    )
    env._chair_fingertip_material_configured = True
    print(f"[INFO]: Bound Chair rubber material to {bound_count} Franka fingers.")


def position_cameras(env) -> None:
    views = {
        "overhead": (
            (base.CHAIR_STOP_X, 0.0, 2.55),
            (base.CHAIR_STOP_X, 0.0, 0.65),
        ),
        "external_north": (
            (base.CHAIR_STOP_X, 1.65, 2.05),
            (base.CHAIR_STOP_X, 0.0, 0.86),
        ),
        "external_south": (
            (base.CHAIR_STOP_X, -1.65, 2.05),
            (base.CHAIR_STOP_X, 0.0, 0.86),
        ),
        "assembly_closeup": (
            (base.CHAIR_STOP_X + 0.85, -0.80, 1.75),
            (base.CHAIR_STOP_X, 0.0, FRAME_HEIGHT),
        ),
    }
    for name, (eye, target) in views.items():
        env.scene[name].set_world_poses_from_view(
            torch.tensor([eye], device=env.device),
            torch.tensor([target], device=env.device),
        )


# Reuse the four existing fixed 448 px sensors for an opt-in VLM visibility
# audit. This mapping is deliberately separate from position_cameras(): the
# production/dataset camera contract must not change until replay evidence has
# been reviewed and a new VLM dataset is explicitly approved.
VLM_DIAGONAL_CAMERA_SOURCES = {
    "vlm_northeast": "overhead",
    "vlm_northwest": "external_north",
    "vlm_southeast": "external_south",
    "vlm_southwest": "assembly_closeup",
}
VLM_DIAGONAL_OFFSETS = {
    "vlm_northeast": (+0.82, +0.92, 1.78),
    "vlm_northwest": (-0.82, +0.92, 1.78),
    "vlm_southeast": (+0.82, -0.92, 1.78),
    "vlm_southwest": (-0.82, -0.92, 1.78),
}


def position_vlm_diagonal_audit_cameras(env) -> dict[str, dict[str, object]]:
    """Position four fixed sensors at the candidate VLM diagonals.

    This is a rendering-only diagnostic: it does not change object state,
    controller gains, actuator stiffness, or damping.
    """

    center = (float(base.CHAIR_STOP_X), 0.0, float(FRAME_HEIGHT))
    target = (center[0], center[1], center[2] + 0.02)
    report = {}
    for alias, sensor_name in VLM_DIAGONAL_CAMERA_SOURCES.items():
        dx, dy, z = VLM_DIAGONAL_OFFSETS[alias]
        eye = (center[0] + dx, center[1] + dy, z)
        env.scene[sensor_name].set_world_poses_from_view(
            torch.tensor([eye], dtype=torch.float32, device=env.device),
            torch.tensor([target], dtype=torch.float32, device=env.device),
        )
        report[alias] = {
            "sensor": sensor_name,
            "eye": eye,
            "target": target,
        }
    return report


def _set_scatter_plate_collision(env, *, enabled: bool) -> None:
    """Enable the assembly plate, or expose the live belt for outfeed."""

    stage = env.sim.get_initial_stage()
    plate_paths = [
        f"/World/envs/env_{env_id}/ChairLegScatterPlate"
        for env_id in range(env.scene.cfg.num_envs)
    ]
    for plate_path in plate_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(plate_path)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)


def _set_frame_fixture_state(env, *, fixed: bool) -> None:
    """Latch the upside-down frame for assembly or release it onto the rail."""

    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    stage = env.sim.get_initial_stage()
    body_prim = stage.GetPrimAtPath(base._dynamic_item_rigid_body_path(frame))
    rigid_api = UsdPhysics.RigidBodyAPI(body_prim)
    if not rigid_api:
        raise RuntimeError(f"Chair frame has no rigid body API: {body_prim.GetPath()}")
    rigid_api.GetKinematicEnabledAttr().Set(fixed)
    PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim).CreateDisableGravityAttr(fixed).Set(fixed)
    if not fixed:
        frame.write_root_velocity_to_sim(torch.zeros_like(frame.data.root_com_vel_w))


def release_frame_for_outfeed(env) -> None:
    """Arm the rail fixture that continues to hold the completed chair."""

    if getattr(env, "_chair_outfeed_released", False):
        return
    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    env._chair_outfeed_start_x = float(frame.data.root_pos_w[0, 0])
    env._chair_outfeed_target_pose = torch.cat(
        (frame.data.root_pos_w.clone(), frame.data.root_quat_w.clone()), dim=-1
    )
    env._chair_outfeed_released = True
    print(
        "[INFO]: Chair rail fixture armed for kinematic outfeed: "
        f"start_x={env._chair_outfeed_start_x:.5f}",
        flush=True,
    )


def release_frame_to_prismatic_rail(env) -> None:
    """Release the frame onto a world-X prismatic rail without a drive spring.

    The joint supplies the physical rail guide (fixed Y/Z and orientation).
    The conveyor actuator is represented by the continuously commanded body
    velocity; no drive stiffness or damping is created or modified.
    """

    if getattr(env, "_chair_dynamic_outfeed_released", False):
        return
    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    stage = env.sim.get_initial_stage()
    body_prim = stage.GetPrimAtPath(base._dynamic_item_rigid_body_path(frame))
    if not body_prim.IsValid():
        raise RuntimeError("Chair frame rigid body is unavailable for rail release")
    joint_path = "/World/envs/env_0/ChairOutfeedRailJoint"
    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    joint.CreateBody1Rel().SetTargets([body_prim.GetPath()])
    joint.CreateAxisAttr(UsdPhysics.Tokens.x)
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateJointEnabledAttr(True)
    position = frame.data.root_pos_w[0].detach().cpu().tolist()
    quaternion = frame.data.root_quat_w[0].detach().cpu().tolist()
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*position))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
    joint.CreateLocalRot1Attr().Set(
        Gf.Quatf(
            float(quaternion[0]),
            Gf.Vec3f(
                -float(quaternion[1]),
                -float(quaternion[2]),
                -float(quaternion[3]),
            ),
        )
    )
    _set_scatter_plate_collision(env, enabled=False)
    _set_frame_fixture_state(env, fixed=False)
    # The prismatic guide carries the vertical load. Keeping gravity disabled
    # on the guided carriage avoids numerically loading its locked axes.
    PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim).CreateDisableGravityAttr(True).Set(True)
    env._chair_outfeed_start_x = float(frame.data.root_pos_w[0, 0])
    env._chair_dynamic_outfeed_released = True
    print(
        "[INFO]: Chair frame released onto stiffness-free prismatic rail: "
        f"start_x={env._chair_outfeed_start_x:.5f}",
        flush=True,
    )


def drive_dynamic_frame_outfeed(env) -> None:
    """Apply the conveyor velocity to the prismatic-guided chair frame."""

    if not getattr(env, "_chair_dynamic_outfeed_released", False):
        return
    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    velocity = torch.zeros_like(frame.data.root_com_vel_w)
    velocity[:, 0] = -OUTFEED_DRIVE_SPEED_M_S
    frame.write_root_velocity_to_sim(velocity)


def drive_frame_outfeed(env) -> None:
    """Advance the frame with a PhysX kinematic target on its rail guide."""

    if not getattr(env, "_chair_outfeed_released", False):
        return
    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    target_pose = env._chair_outfeed_target_pose.clone()
    target_pose[:, 0] -= OUTFEED_DRIVE_SPEED_M_S * float(env.step_dt)
    env._chair_outfeed_target_pose = target_pose
    # IsaacLab stores WXYZ quaternions; the PhysX tensor API expects XYZW.
    transform_xyzw = torch.cat(
        (target_pose[:, :3], target_pose[:, [4, 5, 6, 3]]), dim=-1
    )
    indices = torch.arange(
        frame.root_physx_view.count,
        dtype=torch.int32,
        device=env.device,
    )
    if getattr(env, "_chair_outfeed_transform_fallback", False):
        frame.write_root_pose_to_sim(target_pose)
        return
    try:
        frame.root_physx_view.set_kinematic_targets(transform_xyzw, indices)
    except Exception as exc:
        # PhysX 5.1 does not implement kinematic targets in its GPU rigid-body
        # tensor backend.  A small per-control-tick transform is the supported
        # GPU equivalent for a powered kinematic rail fixture.  Only the chair
        # fixture is commanded; the three legs remain free dynamic bodies and
        # must be carried by socket contact in the retention audit.
        if "kinematic target" not in str(exc).lower():
            raise
        env._chair_outfeed_transform_fallback = True
        print(
            "[INFO]: GPU PhysX kinematic-target fallback enabled for chair rail fixture",
            flush=True,
        )
        frame.write_root_pose_to_sim(target_pose)


def update_button(env, env_ids) -> None:
    depth = float(base.rail_button_press_depth(env)[0, 0])
    if depth >= base.RAIL_BUTTON_PUSH_DEPTH:
        if not getattr(env, "_chair_button_authorized", False):
            env._chair_early_button = True
            return
        else:
            env._chair_button_pressed = True
            # The physical conveyor restarts now, but the chair remains held
            # by its assembly fixture until the button robot reaches home.
            # The teacher then releases it onto the prismatic outfeed rail.
    base.update_rail_button_state(env, env_ids)


def place_frame_fixture_pose(env) -> None:
    frame = env.scene[base._dynamic_group_member_name(0, 0)]
    position_tuple = (base.CHAIR_STOP_X, 0.0, FRAME_HEIGHT)
    position = torch.tensor([position_tuple], device=env.device)
    quaternion = torch.tensor([FRAME_ASSEMBLY_ROT], device=env.device)
    rigid_body_path = base._dynamic_item_rigid_body_path(frame)
    base._sync_dynamic_item_usd_pose(
        sim_utils.get_current_stage(),
        rigid_body_path,
        position_tuple,
        FRAME_ASSEMBLY_ROT,
    )
    frame.write_root_pose_to_sim(torch.cat((position, quaternion), dim=1))


def reset_collection_group(env, env_ids) -> None:
    """Spawn one broad random floor layout at the stopped assembly station."""

    base.reset_dynamic_belt_groups(env, env_ids)
    base._set_conveyor_running(env, running=False)
    _set_scatter_plate_collision(env, enabled=True)
    _set_frame_fixture_state(env, fixed=True)
    place_frame_fixture_pose(env)
    env._dynamic_group_center_stop_completed = True
    env._chair_outfeed_released = False
    env._chair_outfeed_start_x = None
    env._chair_outfeed_target_pose = None
    env._chair_dynamic_outfeed_released = False
    stage = env.sim.get_initial_stage()
    rail_joint = UsdPhysics.Joint.Get(stage, "/World/envs/env_0/ChairOutfeedRailJoint")
    if rail_joint:
        rail_joint.CreateJointEnabledAttr(False).Set(False)
    env._chair_outfeed_transform_fallback = False


def reset_collection_button(env, env_ids) -> None:
    base.reset_rail_button_state(env, env_ids)
    base._set_conveyor_running(env, running=False)
    env._chair_button_authorized = False
    env._chair_early_button = False
    env._chair_button_pressed = False


def make_env_cfg(
    seed: int,
    *,
    cameras: bool = True,
    episode_seconds: float = 240.0,
):
    """Build the one-environment native-EE collection configuration."""

    # The frame is placed on its assembly fixture by the reset event. Loose
    # legs are sampled around this same center and settle on the station plate.
    # Only the frame uses this Z value. CHAIR_LEG_LYING_SPAWN_Z was derived
    # from the conveyor top at module import and remains on the floor plate.
    base.DYNAMIC_GROUP_SPAWN_CENTER = (base.CHAIR_STOP_X, 0.0, FRAME_HEIGHT)
    cfg = base.PegInHoleMediumChairHybridFactoryEnvCfg()
    cfg.seed = cfg.random_seed = int(seed)
    cfg.scatter_chair_legs = True
    cfg.scene.num_envs = 1
    # The rail-mounted upside-down frame uses the default positive joint-7
    # branch for the southeast Panda. Its grasp quaternion is mirrored in the
    # teacher, avoiding the wrist limit without changing the physical grasp.
    cfg.episode_length_s = float(episode_seconds)
    cfg.terminations.rail_terminal_delay_elapsed = None
    cfg.terminations.time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    cfg.events.setup_keyboard_reset = None
    cfg.events.process_keyboard_reset = None
    cfg.events.update_rail_button_state.func = update_button
    cfg.events.setup_dynamic_belt_groups.func = reset_collection_group
    cfg.events.reset_dynamic_belt_groups.func = reset_collection_group
    cfg.events.setup_rail_button_state.func = reset_collection_button
    cfg.events.reset_rail_button_state.func = reset_collection_button
    cfg.events.configure_chair_fingertip_material = EventTermCfg(
        func=configure_chair_fingertip_material,
        mode="startup",
    )
    cfg.events.update_dynamic_belt_groups = None
    for agent in AGENTS:
        getattr(cfg.scene, f"robot_{agent}").spawn.func = spawn_uninstanced_franka

    # A broad fixed plate supplies real contact underneath all sampled legs.
    # Its top is exactly the conveyor top and it never enters the elevated
    # chair socket region.
    cfg.scene.chair_leg_scatter_plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ChairLegScatterPlate",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(base.CHAIR_STOP_X, 0.0, 0.63)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(1.05, 0.92, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.002
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.12, 0.14, 0.17), roughness=0.58
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.6, dynamic_friction=1.3
            ),
        ),
    )
    # The frame is a fixture; loose legs remain dynamic. This is initial scene
    # configuration, not object-pose replay during a demonstration.
    frame_cfg = getattr(cfg.scene, base._dynamic_group_member_name(0, 0))
    frame_cfg.spawn.rigid_props.kinematic_enabled = True
    frame_cfg.spawn.rigid_props.disable_gravity = True
    for member_index in range(1, 1 + base.CHAIR_LEG_COUNT):
        leg_cfg = getattr(cfg.scene, base._dynamic_group_member_name(0, member_index))
        leg_cfg.spawn.rigid_props.kinematic_enabled = False
        leg_cfg.spawn.rigid_props.disable_gravity = False
        leg_cfg.spawn.mass_props.mass = 0.20

    for agent in AGENTS:
        robot = getattr(cfg.scene, f"robot_{agent}")
        robot.spawn.activate_contact_sensors = True
        setattr(
            cfg.scene,
            f"{agent}_contacts",
            ContactSensorCfg(
                prim_path=robot.prim_path + "/panda_.*",
                update_period=0.0,
                history_length=5,
            ),
        )
        if cameras:
            setattr(
                cfg.scene,
                f"{agent}_wrist",
                CameraCfg(
                    prim_path=robot.prim_path + "/panda_hand/ChairWristCamera",
                    update_period=0.1,
                    height=224,
                    width=224,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=14.0, clipping_range=(0.02, 10.0)
                    ),
                    offset=CameraCfg.OffsetCfg(
                        pos=(0.05, 0.0, 0.02),
                        rot=(1.0, 0.0, 0.0, 0.0),
                        convention="ros",
                    ),
                ),
            )
    if cameras:
        # CUDA PhysX does not author every articulation link transform back to
        # USD each step.  Without Fabric, tensor state can therefore show the
        # Panda moving while RTX cameras keep rendering it at the reset pose
        # (the loose leg then appears to float by itself).  Fabric is the
        # authoritative GPU-physics-to-render synchronization path.  This is
        # a rendering/data-integrity setting; it does not alter any actuator
        # stiffness, damping, or controller gain.
        cfg.sim.use_fabric = True
        for name in (
            "overhead",
            "external_north",
            "external_south",
            "assembly_closeup",
        ):
            setattr(
                cfg.scene,
                name,
                CameraCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{name}",
                    update_period=0.1,
                    height=448,
                    width=448,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=14.0, clipping_range=(0.03, 15.0)
                    ),
                ),
            )
        cfg.sim.render_interval = 10
    return cfg
