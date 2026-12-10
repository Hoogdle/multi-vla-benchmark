"""Server runtime overlay: four direct joint policies and six RGB sensors.

The original physical assets remain in manipulation/CoverObjects_FourAgents_v2.
No alternate copies of the factory or robot assets are authored here.
"""
import torch
from isaaclab.envs import mdp
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import TerminationTermCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
import isaaclab.sim as sim_utils
from isaaclab_tasks.manager_based.manipulation.CoverObjects_FourAgents_v2 import hybrid_factory_env_cfg as base

from .task_contract import AGENTS, SHAPES
from .asset_conversion import standalone_mesh

FEED_SPEED = .25
FEED_START_Z = .695  # measured supply belt surface is 0.69026493 m

def position_external_cameras(env, *, overhead=False):
    """Keep the north viewpoint inside the overhead conveyor's occluding frame."""
    views = {"external_north": ((-1.8,1.6,2.5),(-1.8,0.,.9)),
             "external_south": ((-1.8,-1.6,2.5),(-1.8,0.,.9))}
    if overhead:
        views = {"external_north": ((-1.8,.9,2.4),(-1.8,0.,.85)),
                 "external_south": ((-1.8,-.9,2.4),(-1.8,0.,.85))}
    if getattr(env.cfg,"object_inspection",False):
        eye_y = -.35 if getattr(env.cfg,"object_inspection_view","supply") == "front" else -1.
        views["object_inspection"] = ((-1.8,eye_y,1.7),(-1.8,-.75,.85))
    if getattr(env.cfg,"cover_inspection",False):
        eye_y = .35 if getattr(env.cfg,"cover_inspection_view","supply") == "front" else 1.
        views["cover_inspection"] = ((-1.8,eye_y,1.7),(-1.8,.75,.85))
    if getattr(env.cfg,"assembly_inspection",False):
        views["assembly_inspection"] = ((-1.725,.35,1.85),(-1.725,0.,1.04))
    for name,(eye,target) in views.items():
        env.scene[name].set_world_poses_from_view(
            torch.tensor([eye],device=env.device),torch.tensor([target],device=env.device))


def reset_scene(env, env_ids):
    """Reset dynamic bodies and arms without writing velocity to the kinematic frame."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    for name, item in env.scene.rigid_objects.items():
        state = item.data.default_root_state[env_ids].clone()
        state[:, :3] += env.scene.env_origins[env_ids]
        item.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
        if name != "rail_button_frame":
            item.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)
    for robot in env.scene.articulations.values():
        state = robot.data.default_root_state[env_ids].clone()
        state[:, :3] += env.scene.env_origins[env_ids]
        robot.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
        robot.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)
        q = robot.data.default_joint_pos[env_ids].clone()
        dq = robot.data.default_joint_vel[env_ids].clone()
        robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
        robot.set_joint_position_target(q, env_ids=env_ids)
        robot.set_joint_velocity_target(dq, env_ids=env_ids)


def reset_cargo(env, env_ids):
    env._cover_episode_index = getattr(env, "_cover_episode_index", -1) + 1
    seed = int(env.cfg.seed) + env._cover_episode_index
    for name in ("object", "cover"):
        item = env.scene[name]
        position, orientation = base._seeded_spawn_transform(seed, name)
        velocity = torch.zeros((1,6),device=env.device)
        if env.cfg.stable_feed:
            position = (*position[:2],FEED_START_Z)
            velocity[:,1] = FEED_SPEED if name=="object" else -FEED_SPEED
        pose = torch.tensor([*position, *orientation], device=env.device).unsqueeze(0)
        pose[:, :3] += env.scene.env_origins[:1]
        item.write_root_pose_to_sim(pose)
        item.write_root_velocity_to_sim(velocity)
    env._cover_spawn_seed = seed
    env._coverobjects_button_authorized = False
    env._coverobjects_early_button = False


def update_button(env, env_ids):
    if float(base.rail_button_press_depth(env)[0, 0]) >= base.RAIL_BUTTON_PUSH_DEPTH:
        if not getattr(env, "_coverobjects_button_authorized", False):
            env._coverobjects_early_button = True
            return
    base.update_rail_button_state(env, env_ids)


def make_env_cfg(shape="rectangle", seed=104729, *, cameras=True, episode_seconds=180, stable_feed=False,
                 north_arm_stiffness=400., object_inspection=False, cover_inspection=False,
                 cover_inspection_view="supply", object_scale=1., assembly_inspection=False,
                 object_inspection_view="supply"):
    if shape not in SHAPES:
        raise ValueError("Unsupported shape")
    if object_scale not in (1., .95) or (object_scale != 1. and shape != "rectangle"):
        raise ValueError("Object size comparison supports only a 5 percent smaller rectangle")
    if north_arm_stiffness not in (400.,1000.,2000.):
        raise ValueError("Unsupported north arm stiffness")
    if (object_inspection or cover_inspection or assembly_inspection) and not cameras:
        raise ValueError("Closeup inspection requires camera rendering")
    if cover_inspection_view not in ("supply","front") or (cover_inspection_view=="front" and not cover_inspection):
        raise ValueError("A front cover view requires the cover inspection camera")
    if object_inspection_view not in ("supply","front") or (object_inspection_view=="front" and not object_inspection):
        raise ValueError("A front object view requires the object inspection camera")
    cfg = base.CoverObjectsFourApplyButtonHybridFactoryEnvCfg()
    cfg.shape, cfg.seed, cfg.random_seed = shape, int(seed), int(seed)
    cfg.stable_feed = bool(stable_feed)
    cfg.object_scale = float(object_scale)
    cfg.object_inspection = bool(object_inspection)
    cfg.object_inspection_view = object_inspection_view
    cfg.cover_inspection = bool(cover_inspection)
    cfg.assembly_inspection = bool(assembly_inspection)
    cfg.cover_inspection_view = cover_inspection_view
    cfg.scene.num_envs = 1  # global conveyor/button paths are not vectorized
    cfg.episode_length_s = episode_seconds
    cfg.scene.object = base._cargo_asset_cfg("object", shape, seed)
    cfg.scene.object.spawn.scale = tuple(value*object_scale for value in cfg.scene.object.spawn.scale)
    cfg.scene.cover = base._cargo_asset_cfg("cover", shape, seed)
    if stable_feed:
        for name,speed in (("object",FEED_SPEED),("cover",-FEED_SPEED)):
            item = getattr(cfg.scene,name)
            item.init_state.pos = (*item.init_state.pos[:2],FEED_START_Z)
            item.init_state.lin_vel = (0.,speed,0.)
        cfg.scene.north_cross_conveyor.spawn.surface_velocity = (0.,-FEED_SPEED,0.)
        cfg.scene.south_cross_conveyor.spawn.surface_velocity = (0.,FEED_SPEED,0.)
    for name in ("object", "cover", "rail_button_frame", "rail_button_red"):
        spawn = getattr(cfg.scene, name).spawn
        clearance = .002 if name == "cover" and shape == "triangle" else 0.
        spawn.usd_path = standalone_mesh(spawn.usd_path.rsplit(".", 1)[0] + ".obj", triangle_clearance_m=clearance)
        if name in ("object","cover"):
            spawn.collision_props.contact_offset = .0005
    cfg.events.reset_object_and_cover.func = reset_cargo
    cfg.events.reset_all.func = reset_scene
    cfg.events.update_rail_button_state.func = update_button
    cfg.terminations.rail_terminal_delay_elapsed = None
    cfg.terminations.time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    for agent in AGENTS:
        # Separate the four idle hands; the legacy q1=0 rests overlap pairwise.
        robot = getattr(cfg.scene, f"robot_{agent}")
        if agent.startswith("north"):
            robot.actuators = {name:actuator.copy() for name,actuator in robot.actuators.items()}
            for name in ("panda_shoulder","panda_forearm"):
                robot.actuators[name].stiffness = float(north_arm_stiffness)
        robot.spawn.activate_contact_sensors = True
        setattr(cfg.scene, f"{agent}_contacts", ContactSensorCfg(
            prim_path=robot.prim_path+"/panda_.*", update_period=0., history_length=5))
        robot.init_state.joint_pos = dict(robot.init_state.joint_pos)
        robot.init_state.joint_pos["panda_joint1"] = {
            "north_left": .65, "north_right": -.65,
            "south_left": -.65, "south_right": .65}[agent]
        setattr(cfg.actions, f"{agent}_arm", JointPositionActionCfg(
            asset_name=f"robot_{agent}", joint_names=[f"panda_joint{i}" for i in range(1, 8)],
            preserve_order=True, scale=1.0, use_default_offset=False))
        if cameras:
            robot = getattr(cfg.scene, f"robot_{agent}")
            setattr(cfg.scene, f"{agent}_wrist", CameraCfg(
                prim_path=robot.prim_path + "/panda_hand/CoverObjectsWristCamera", update_period=0.1,
                height=224, width=224, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.02, 10.0)),
                offset=CameraCfg.OffsetCfg(pos=(0.05, 0, 0.02), rot=(1, 0, 0, 0), convention="ros")))
    if cameras:
        for name in ("external_north", "external_south"):
            setattr(cfg.scene, name, CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", update_period=0.1,
                height=448, width=448, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.03, 15.0))))
        for role,enabled in (("object",object_inspection),("cover",cover_inspection),("assembly",assembly_inspection)):
            if enabled:
                setattr(cfg.scene,f"{role}_inspection",CameraCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{role}_inspection",update_period=.1,
                    height=448,width=448,data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=35.,clipping_range=(.03,15.))))
    return cfg
