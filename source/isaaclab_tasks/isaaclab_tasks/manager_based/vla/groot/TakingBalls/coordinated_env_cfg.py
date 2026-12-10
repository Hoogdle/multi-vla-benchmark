"""Coordination and measurement overlay for the unmodified CenterStop environment.

The supplied environment retains ownership of conveyor motion, center stopping,
button restart and the three-second terminal delay.
"""
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab_tasks.manager_based.manipulation.TakingBalls import hybrid_factory_env_cfg as base
from .tcp_jacobian_action import TCPJacobianAction


def reset_basket_groups(env, env_ids):
    env._basket_episode_index = getattr(env, "_basket_episode_index", -1) + 1
    original_seed = env.cfg.seed
    env.cfg.seed = int(original_seed if original_seed is not None else base.DEFAULT_BALL_SPAWN_SEED) + env._basket_episode_index
    try:
        base.reset_basket_groups(env, env_ids)
    finally:
        env.cfg.seed = original_seed


def setup_basket_groups(env, env_ids):
    base.setup_basket_groups(env, env_ids)
    env._basket_episode_index = -1


def reset_button(env, env_ids):
    base.reset_rail_button_state(env, env_ids)
    env._takingballs_button_authorized = False
    env._takingballs_button_pressed = False
    env._takingballs_early_button = False


def update_button(env, env_ids):
    depth = float(base.rail_button_press_depth(env)[0, 0])
    if depth >= base.RAIL_BUTTON_PUSH_DEPTH:
        if not getattr(env, "_takingballs_button_authorized", False):
            env._takingballs_early_button = True
            return
    base.update_rail_button_state(env, env_ids)
    if getattr(env, "_rail_terminal_deadline_s", None) is not None:
        env._takingballs_button_pressed = True


@configclass
class TakingBallsCoordinatedEnvCfg(base.TakingBallsHybridFactoryEnvCfg):
    coordinated_task: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.events.setup_basket_groups.func = setup_basket_groups
        self.events.reset_basket_groups.func = reset_basket_groups
        self.events.reset_rail_button_state.func = reset_button
        self.events.update_rail_button_state.func = update_button
        for agent in ("north", "south"):
            # PhysX Jacobians are COM-based. Match both the actual 0.107 m TCP
            # point and the root frame used by the relative pose commands.
            getattr(self.actions, f"{agent}_arm").class_type = TCPJacobianAction
            robot = getattr(self.scene, f"robot_{agent}")
            robot.actuators["panda_hand"].effort_limit_sim = 20.0
            for arm in ("panda_shoulder", "panda_forearm"):
                robot.actuators[arm].stiffness = 800.0
            robot.spawn.articulation_props.solver_position_iteration_count = 16
            robot.spawn.articulation_props.solver_velocity_iteration_count = 4
            robot.spawn.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)
            robot.spawn.activate_contact_sensors = True
            setattr(self.events, f"{agent}_finger_material", EventTermCfg(
                func=base.base_mdp.randomize_rigid_body_material, mode="startup", params={
                    "asset_cfg": SceneEntityCfg(f"robot_{agent}", body_names=["panda_leftfinger", "panda_rightfinger"]),
                    "static_friction_range": (1.2, 1.2), "dynamic_friction_range": (1.0, 1.0),
                    "restitution_range": (0.0, 0.0), "num_buckets": 1,
                }))
        # One reporting body per sensor, with every opposing rigid link as a
        # separate filter. Multiple source-body regexes lose filtered contacts.
        links = [f"panda_link{i}" for i in range(8)] + ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
        for link in links:
            setattr(self.scene, f"interarm_{link}", ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/RobotNorth/{link}",
                update_period=0.0, history_length=2,
                filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/RobotSouth/{other}" for other in links],
            ))
        for agent in ("north", "south"):
            setattr(self.scene, f"{agent}_hand_ball_contact", ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot{agent.title()}/panda_hand",
                update_period=0.0, history_length=2,
                filter_prim_paths_expr=[base._basket_group_member_path(0, i) for i in range(1, 11)],
            ))
            for finger in ("left", "right"):
                setattr(self.scene, f"{agent}_{finger}_ball_contact", ContactSensorCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot{agent.title()}/panda_{finger}finger",
                    update_period=0.0, history_length=2,
                    filter_prim_paths_expr=[base._basket_group_member_path(0, i) for i in range(1, 11)],
                ))
