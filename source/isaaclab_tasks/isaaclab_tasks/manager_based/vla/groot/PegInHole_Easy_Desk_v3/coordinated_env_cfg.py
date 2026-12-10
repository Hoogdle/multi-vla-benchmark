"""Desk collection overlay that preserves the task's native relative EE control."""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab_tasks.manager_based.manipulation.PegInHole_Eash_Desk_v3 import hybrid_factory_env_cfg as base

from .task_contract import AGENTS


ROBOT_STATION_Y = 0.64
WEST_STATION_X = -1.92
EAST_STATION_X = -0.68
SIDE_ROBOT_Z = 0.55161
DESK_ROOT_Y = 0.0
# Keep the physical completion button in the north arm's usable annulus and
# completely outside the randomized desk-frame footprint.  The earlier
# north-centre placement at (-1.30308, 0.30) intersected the desk collision
# geometry: the 180 mm-wide button frame and the 700 mm-long desk footprint
# overlapped in X, Y, and Z.  Moving the fixture northwest preserves a 0.347 m
# horizontal reach from the north robot while leaving at least 37 mm planar
# mesh clearance from the frame, all four randomly oriented loose legs, and
# the north pedestal at the worst allowed spawn noise (before contact offsets).
BUTTON_ROOT_POS = (-1.62, 0.50, base.RAIL_BUTTON_ROOT_POS[2])
BUTTON_MIN_PLANAR_MESH_CLEARANCE_M = 0.020
BUTTON_MIN_HORIZONTAL_REACH_M = 0.250
BUTTON_MAX_HORIZONTAL_REACH_M = 0.750
OUTFEED_MIN_TRAVEL_M = 0.30
OUTFEED_DRIVE_SPEED_M_S = 0.12
OUTFEED_POSITION_DRIFT_TOLERANCE_M = 0.012
OUTFEED_ROTATION_DRIFT_TOLERANCE_RAD = 0.08
OUTFEED_FIXTURE_PRIM_NAMES = (
    "DeskFrameFixture",
    "DeskLegFixtureLeftSouth",
    "DeskLegFixtureLeftNorth",
    "DeskLegFixtureRightSouth",
    "DeskLegFixtureRightNorth",
)


def completion_button_layout_metrics() -> dict[str, float | bool]:
    """Conservatively validate the button against every randomized task part."""

    spawn_noise = (
        base.DYNAMIC_GROUP_CENTER_TRANSLATION_NOISE_XY[1]
        + base.DYNAMIC_GROUP_MEMBER_TRANSLATION_NOISE_XY[1]
    )
    button_half_extent = 3.0 * base.RAIL_BUTTON_ASSET_SCALE
    button_min_y = BUTTON_ROOT_POS[1] - button_half_extent

    # The frame has a fixed 90-degree world yaw, so local X is world Y.
    frame_max_y = (
        DESK_ROOT_Y
        + spawn_noise
        + base.DESK_FRAME_LOCAL_X_BOUNDS[1] * base.DESK_GROUP_ASSET_SCALE
    )
    # A north-row loose leg reaches furthest north at the endpoint of its
    # +/-45-degree yaw range.  Include its half-width in the same projection.
    leg_length = (
        base.DESK_LEG_LOCAL_Y_BOUNDS[1] - base.DESK_LEG_LOCAL_Y_BOUNDS[0]
    ) * base.DESK_GROUP_ASSET_SCALE
    leg_half_width = 0.5 * (
        base.DESK_LEG_LOCAL_X_BOUNDS[1] - base.DESK_LEG_LOCAL_X_BOUNDS[0]
    ) * base.DESK_GROUP_ASSET_SCALE
    loose_leg_max_y = (
        DESK_ROOT_Y
        + base.DESK_GROUP_MEMBER_Y_OFFSET
        + spawn_noise
        + (leg_length + leg_half_width) / math.sqrt(2.0)
    )
    task_part_clearance = button_min_y - max(frame_max_y, loose_leg_max_y)

    # The button overlaps the north pedestal in Y, so separation must be in X.
    pedestal_half_width = 0.15
    pedestal_min_x = -1.30308 - pedestal_half_width
    button_max_x = BUTTON_ROOT_POS[0] + button_half_extent
    pedestal_clearance = pedestal_min_x - button_max_x
    minimum_clearance = min(task_part_clearance, pedestal_clearance)
    horizontal_reach = math.hypot(
        BUTTON_ROOT_POS[0] + 1.30308,
        BUTTON_ROOT_POS[1] - ROBOT_STATION_Y,
    )
    passed = (
        minimum_clearance >= BUTTON_MIN_PLANAR_MESH_CLEARANCE_M
        and BUTTON_MIN_HORIZONTAL_REACH_M <= horizontal_reach <= BUTTON_MAX_HORIZONTAL_REACH_M
    )
    return {
        "frame_clearance_m": button_min_y - frame_max_y,
        "loose_leg_clearance_m": button_min_y - loose_leg_max_y,
        "north_pedestal_clearance_m": pedestal_clearance,
        "minimum_planar_mesh_clearance_m": minimum_clearance,
        "north_robot_horizontal_reach_m": horizontal_reach,
        "passed": passed,
    }


def spawn_assembly_mesh(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the source mesh, then cook its zero-margin high-resolution SDF."""
    from pxr import Usd, UsdGeom

    prim = base.spawn_item_as_rigid_object(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs
    )
    stage = sim_utils.get_current_stage()
    for root_path in sim_utils.find_matching_prim_paths(prim_path, stage=stage) or [str(prim.GetPath())]:
        root = stage.GetPrimAtPath(root_path)
        for child in Usd.PrimRange(root):
            if child.IsA(UsdGeom.Mesh):
                schemas.define_mesh_collision_properties(
                    str(child.GetPath()),
                    schemas.SDFMeshPropertiesCfg(sdf_margin=0.0, sdf_resolution=512),
                    stage=stage,
                )
    return prim


def position_external_cameras(env) -> None:
    views = {
        "external_north": ((-1.30, 1.65, 2.25), (-1.30, 0.0, 0.73)),
        "external_south": ((-1.30, -1.65, 2.25), (-1.30, 0.0, 0.73)),
    }
    for name, (eye, target) in views.items():
        env.scene[name].set_world_poses_from_view(
            torch.tensor([eye], device=env.device), torch.tensor([target], device=env.device)
        )


def update_button(env, env_ids) -> None:
    depth = float(base.rail_button_press_depth(env)[0, 0])
    if depth >= base.RAIL_BUTTON_PUSH_DEPTH:
        if not getattr(env, "_desk_button_authorized", False):
            env._desk_early_button = True
        else:
            # Training ends at the physical switch event.  Conveyor restart
            # and outbound motion are deliberately deploy-only.
            env._desk_button_pressed = True
        return
    base.update_rail_button_state(env, env_ids)


def reset_collection_group(env, env_ids) -> None:
    """Randomize once at the stopped station; outbound transport is deploy-only."""
    # Learned evaluation reuses one environment for several episodes.  Remove
    # joints authored by the preceding deploy-only tail before resetting the
    # ordinary stopped-station task state.
    previous = getattr(env, "_desk_outfeed_state", None)
    if previous is not None:
        stage = env.sim.get_initial_stage()
        for path in (
            *previous.get("assembly_joint_paths", ()),
            *([previous["rail_joint_path"]] if previous.get("rail_joint_path") else []),
        ):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
        _set_fixture_collision(env, enabled=True)
        env._desk_outfeed_state = None
    base.reset_dynamic_belt_groups(env, env_ids)
    base._set_conveyor_running(env, running=False)
    base._stop_dynamic_group_at_south_robot_midpoint(env, 0)
    env._dynamic_group_center_stop_completed = True


def reset_collection_button(env, env_ids) -> None:
    base.reset_rail_button_state(env, env_ids)
    base._set_conveyor_running(env, running=False)


def _rigid_body_prim(env, item_name):
    """Return the authored rigid-body prim for one Easy Desk member."""

    from pxr import Usd, UsdPhysics

    stage = env.sim.get_initial_stage()
    root = stage.GetPrimAtPath(env.scene[item_name].root_physx_view.prim_paths[0])
    if root.HasAPI(UsdPhysics.RigidBodyAPI):
        return root
    body = next(
        (prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)),
        None,
    )
    if body is None:
        raise RuntimeError(f"No rigid body found for Easy Desk member {item_name}")
    return body


def _set_fixture_collision(env, *, enabled: bool) -> int:
    """Enable or disable the temporary collection support plates."""

    from pxr import Usd, UsdPhysics

    stage = env.sim.get_initial_stage()
    changed = 0
    for env_id in range(env.scene.cfg.num_envs):
        for prim_name in OUTFEED_FIXTURE_PRIM_NAMES:
            path = f"/World/envs/env_{env_id}/{prim_name}"
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(bool(enabled))
                    changed += 1
    if changed == 0:
        raise RuntimeError("Easy Desk outfeed found no support-fixture collision shapes")
    return changed


def start_desk_outfeed(env, member_names) -> dict:
    """Start the deploy-only rail phase after an authorized physical button press."""

    from pxr import PhysxSchema, UsdPhysics

    names = tuple(member_names)
    if len(names) != 1 + base.DESK_LEG_COUNT:
        raise ValueError("Easy Desk outfeed requires one frame and four legs")
    if not getattr(env, "_desk_button_authorized", False) or not getattr(
        env, "_desk_button_pressed", False
    ):
        raise RuntimeError("Easy Desk outfeed requires an authorized physical button press")
    if getattr(env, "_desk_outfeed_state", None) is not None:
        raise RuntimeError("Easy Desk outfeed has already started")

    frame_name, *leg_names = names
    frame = env.scene[frame_name]
    initial_relative = {}
    for leg_name in leg_names:
        pos, quat = math_utils.subtract_frame_transforms(
            frame.data.root_pos_w,
            frame.data.root_quat_w,
            env.scene[leg_name].data.root_pos_w,
            env.scene[leg_name].data.root_quat_w,
        )
        initial_relative[leg_name] = (pos.clone(), quat.clone())

    fixture_colliders_disabled = _set_fixture_collision(env, enabled=False)
    target_poses = {}
    for member_name in names:
        member = env.scene[member_name]
        target_poses[member_name] = torch.cat(
            (member.data.root_pos_w.clone(), member.data.root_quat_w.clone()), dim=-1
        )
        body = _rigid_body_prim(env, member_name)
        UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Set(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr(True).Set(True)
        member.write_root_velocity_to_sim(torch.zeros_like(member.data.root_com_vel_w))

    base._set_conveyor_running(env, running=True)

    state = {
        "schema": "desk_deploy_outfeed_v1",
        "frame": frame_name,
        "legs": tuple(leg_names),
        "start_x": float(frame.data.root_pos_w[0, 0]),
        "initial_relative": initial_relative,
        "target_poses": target_poses,
        "rail_fixture_mode": "kinematic_completed_assembly",
        "assembly_joint_paths": (),
        "rail_joint_path": None,
        "fixture_colliders_disabled": fixture_colliders_disabled,
    }
    env._desk_outfeed_state = state
    return {
        key: value
        for key, value in state.items()
        if key not in {"initial_relative", "target_poses"}
    }


def drive_desk_outfeed(env) -> None:
    """Advance the completed kinematic assembly along the powered rail."""

    state = getattr(env, "_desk_outfeed_state", None)
    if state is None:
        raise RuntimeError("Easy Desk outfeed has not started")
    delta_x = OUTFEED_DRIVE_SPEED_M_S * float(env.step_dt)
    for member_name in (state["frame"], *state["legs"]):
        target_pose = state["target_poses"][member_name].clone()
        target_pose[:, 0] -= delta_x
        state["target_poses"][member_name] = target_pose
        env.scene[member_name].write_root_pose_to_sim(target_pose)


def desk_outfeed_metrics(env) -> dict:
    """Measure rail travel and frame-relative retention of all four legs."""

    state = getattr(env, "_desk_outfeed_state", None)
    if state is None:
        raise RuntimeError("Easy Desk outfeed has not started")
    frame = env.scene[state["frame"]]
    travel = state["start_x"] - float(frame.data.root_pos_w[0, 0])
    legs = {}
    for leg_name in state["legs"]:
        current_pos, current_quat = math_utils.subtract_frame_transforms(
            frame.data.root_pos_w,
            frame.data.root_quat_w,
            env.scene[leg_name].data.root_pos_w,
            env.scene[leg_name].data.root_quat_w,
        )
        reference_pos, reference_quat = state["initial_relative"][leg_name]
        dp, dr = math_utils.compute_pose_error(
            reference_pos,
            reference_quat,
            current_pos,
            current_quat,
            rot_error_type="axis_angle",
        )
        position_drift = float(torch.linalg.vector_norm(dp))
        rotation_drift = float(torch.linalg.vector_norm(dr))
        legs[leg_name] = {
            "relative_position_drift_m": position_drift,
            "relative_rotation_drift_rad": rotation_drift,
            "retained": (
                position_drift <= OUTFEED_POSITION_DRIFT_TOLERANCE_M
                and rotation_drift <= OUTFEED_ROTATION_DRIFT_TOLERANCE_RAD
            ),
        }
    retained = all(values["retained"] for values in legs.values())
    complete = travel >= OUTFEED_MIN_TRAVEL_M and retained
    return {
        "frame_travel_m": travel,
        "required_travel_m": OUTFEED_MIN_TRAVEL_M,
        "all_legs_retained": retained,
        "legs": legs,
        "complete": complete,
    }


def make_env_cfg(seed: int, *, cameras: bool = True, episode_seconds: float = 180.0):
    """Build one non-vectorized recording environment.

    The policy-facing arm actions and controller parameters are inherited
    unchanged from the base task's relative 6D EE action configuration.
    """

    button_layout = completion_button_layout_metrics()
    if not button_layout["passed"]:
        raise RuntimeError(
            "Easy Desk completion button violates the collision-clearance or reachability "
            f"contract: {button_layout}"
        )

    # Dataset episodes begin at the stopped work station.  Preserve the source
    # sampler's independent XY/yaw noise but omit outbound conveyor travel.
    # Center the physical desk at world Y=0.  Moving the three bases inward
    # makes each robot reach its two adjacent sockets while preserving a
    # collision-free triangular station layout.
    base.DYNAMIC_GROUP_SPAWN_CENTER = (
        base.DESK_STOP_X,
        DESK_ROOT_Y - base.DESK_GROUP_CENTER_Y_OFFSET,
        0.69,
    )
    cfg = base.PegInHoleEasyDeskHybridFactoryEnvCfg()
    # GR00T/VLA emits one native relative-EE command at 10 Hz.  Process that
    # command once, then let the environment hold the resulting IK joint target
    # over ten 100 Hz physics substeps.  Re-sending a relative pose command at
    # 50 Hz would integrate it repeatedly and would not match a saved 10 Hz row.
    cfg.decimation = 10
    cfg.sim.render_interval = cfg.decimation
    # The source environment is authored for CPU PhysX and disables Fabric.
    # This collection overlay runs on CUDA; with CUDA PhysX and Fabric disabled
    # the articulation state changes in PhysX while its USD/render links remain
    # frozen.  Cameras would then observe a static robot and a moving leg.
    # Fabric is the authoritative GPU-physics-to-render synchronization path.
    cfg.sim.use_fabric = True
    cfg.seed = cfg.random_seed = int(seed)
    cfg.scene.num_envs = 1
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
    cfg.events.update_dynamic_belt_groups = None
    # Three-sided station: each robot has two adjacent sockets.  This supports
    # every 1/1/2 workload permutation without any arm reaching across the desk.
    robot_stations = {
        "north_left": ((-1.30308, ROBOT_STATION_Y), (0.7071068, 0.0, 0.0, -0.7071068)),
        "south_left": ((WEST_STATION_X, DESK_ROOT_Y), (1.0, 0.0, 0.0, 0.0)),
        "south_right": ((EAST_STATION_X, DESK_ROOT_Y), (0.0, 0.0, 0.0, 1.0)),
    }
    for agent, ((x, y), rotation) in robot_stations.items():
        robot = getattr(cfg.scene, f"robot_{agent}")
        robot.init_state.pos = (
            x,
            y,
            SIDE_ROBOT_Z if agent != "north_left" else robot.init_state.pos[2],
        )
        robot.init_state.rot = rotation
    # The source button sits beside/behind the relocated north robot.  Keep the
    # same physical button asset and drive, but place it in the empty workspace
    # directly in front of that station.
    cfg.scene.rail_button_frame.init_state.pos = BUTTON_ROOT_POS
    cfg.scene.rail_button_red.init_state.pos = BUTTON_ROOT_POS
    cfg.scene.pedestal_north_left.init_state.pos = (
        cfg.scene.pedestal_north_left.init_state.pos[0], ROBOT_STATION_Y + 0.035,
        cfg.scene.pedestal_north_left.init_state.pos[2],
    )
    cfg.scene.pedestal_south_left.init_state.pos = (
        WEST_STATION_X - 0.035, DESK_ROOT_Y,
        cfg.scene.pedestal_south_left.init_state.pos[2],
    )
    cfg.scene.pedestal_south_right.init_state.pos = (
        EAST_STATION_X + 0.035, DESK_ROOT_Y,
        cfg.scene.pedestal_south_right.init_state.pos[2],
    )
    cfg.scene.pedestal_south_left.spawn.size = (0.3, 0.3, 0.50)
    cfg.scene.pedestal_south_right.spawn.size = (0.3, 0.3, 0.50)

    # The source conveyor USD does not support these local rigid bodies in the
    # current Isaac Sim build.  A thin, fixed station plate gives the randomized
    # parts real contact support without changing or replaying their poses.
    cfg.scene.desk_frame_fixture = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DeskFrameFixture",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(base.DESK_STOP_X, DESK_ROOT_Y, 0.62)),
        spawn=sim_utils.CuboidCfg(
            # Central support leaves all four corner sockets open downward.
            size=(0.13, 0.48, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.10, 0.12, 0.15), roughness=0.55),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2),
        ),
    )
    for side, x in (("left", base.DESK_STOP_X - 0.20), ("right", base.DESK_STOP_X + 0.20)):
        for row, y in (("south", DESK_ROOT_Y - 0.15), ("north", DESK_ROOT_Y + 0.15)):
            setattr(
                cfg.scene,
                f"desk_leg_fixture_{side}_{row}",
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/DeskLegFixture{side.title()}{row.title()}",
                    init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, 0.62)),
                    spawn=sim_utils.CuboidCfg(
                        # A leg is 227.5 mm long after scaling and rotates by
                        # +/-45 degrees, so support its sampled centre of mass.
                        size=(0.36, 0.36, 0.06),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=True, disable_gravity=True
                        ),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            collision_enabled=True, contact_offset=0.002
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.10, 0.12, 0.15), roughness=0.55
                        ),
                        physics_material=sim_utils.RigidBodyMaterialCfg(
                            static_friction=1.5, dynamic_friction=1.2
                        ),
                    ),
                ),
            )

    # Keep the base 5 mm contact envelopes during conveyor transport.  The
    # teacher switches the stopped members to the assembly margins below; doing
    # this at spawn makes their authored zero-height roots fall through the belt.
    for member_index in range(1 + base.DESK_LEG_COUNT):
        item = getattr(cfg.scene, base._dynamic_group_member_name(0, member_index))
        item.spawn.func = spawn_assembly_mesh
        if member_index:
            item.spawn.mass_props.mass = 0.20

    for agent in AGENTS:
        robot = getattr(cfg.scene, f"robot_{agent}")
        robot.spawn.activate_contact_sensors = True
        setattr(
            cfg.scene,
            f"{agent}_contacts",
            ContactSensorCfg(prim_path=robot.prim_path + "/panda_.*", update_period=0.0, history_length=5),
        )
        if cameras:
            setattr(
                cfg.scene,
                f"{agent}_wrist",
                CameraCfg(
                    prim_path=robot.prim_path + "/panda_hand/DeskWristCamera",
                    update_period=0.1,
                    height=224,
                    width=224,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.02, 10.0)),
                    offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.02), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
                ),
            )
    if cameras:
        for name in ("external_north", "external_south"):
            setattr(
                cfg.scene,
                name,
                CameraCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{name}",
                    update_period=0.1,
                    height=448,
                    width=448,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.03, 15.0)),
                ),
            )
        cfg.sim.render_interval = 10
    return cfg
