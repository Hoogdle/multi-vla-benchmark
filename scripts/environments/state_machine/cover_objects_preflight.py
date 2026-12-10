"""Initialize the real four-agent CoverObjects overlay on the server, with hold commands.

This checks environment/action/camera wiring. It is not a task-success evaluation,
does not collect demonstrations, and does not load policy checkpoints.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
GROOT = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
sys.path.insert(0, str(GROOT))
from CoverObjects_FourAgents_v2.paths import require_server, artifact_path
require_server()  # before importing Isaac, model libraries, or creating caches

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--shape", choices=("rectangle", "cylinder", "triangle"), default="rectangle")
parser.add_argument("--seed", type=int, default=104729)
parser.add_argument("--clear-inspection-home",action="store_true",help="Diagnostic outward idle-hand placement")
parser.add_argument("--overhead-cameras",action="store_true",help="Diagnostic steeper external views")
parser.add_argument("--object-closeup",action="store_true",help="Diagnostic fixed close view of the south supply object")
parser.add_argument("--cover-closeup",action="store_true",help="Diagnostic fixed close view of the north supply cover")
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--stable-feed",action="store_true",help="Initialize cargo near the supply belt at matching feed velocity")
parser.add_argument("--report", type=Path, help="Optional server-only geometry diagnostics directory")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if sum((args.object_closeup,args.cover_closeup,args.overhead_cameras)) > 1:
    parser.error("Choose only one diagnostic camera view")
if (args.object_closeup or args.cover_closeup) and not args.enable_cameras:
    parser.error("Closeup inspection requires cameras")
if args.report is not None:
    args.report = artifact_path(args.report)
    if args.report.exists():
        parser.error("Use a fresh geometry report directory")
if not 1 <= args.steps <= 500:
    parser.error("Preflight steps must be 1..500")
launcher = AppLauncher(args)
import carb
carb.settings.get_settings().set_bool("/physics/updateToUsd", True)


def main():
    import json
    import torch
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
    from CoverObjects_FourAgents_v2.coordinated_env_cfg import make_env_cfg, position_external_cameras
    from CoverObjects_FourAgents_v2.task_contract import AGENTS, TASK_ID
    from pxr import Usd, UsdGeom, UsdPhysics
    cfg = make_env_cfg(args.shape, args.seed, cameras=args.enable_cameras,stable_feed=args.stable_feed)
    cfg.sim.device = args.device
    if args.clear_inspection_home:
        for agent in AGENTS:
            joints = getattr(cfg.scene,f"robot_{agent}").init_state.joint_pos
            joints["panda_joint1"] = 1.1 if joints["panda_joint1"] > 0 else -1.1
    if args.enable_cameras and args.overhead_cameras:
        for name in ("external_north","external_south"):
            getattr(cfg.scene,name).spawn.focal_length = 20.
    if args.object_closeup or args.cover_closeup:
        cfg.scene.external_north.spawn.focal_length = 35.
    camera_profile = ("cover_closeup_v1" if args.cover_closeup else "object_closeup_v1" if args.object_closeup
                      else "steep_under_frame_v1" if args.overhead_cameras else "standard")
    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    try:
        env.reset()
        mesh_counts = {}
        stage = env.sim.get_initial_stage()
        for name, root_name in (("object", "Object"), ("cover", "Cover"),
                                ("rail_button_frame", "RailButtonFrame"), ("rail_button_red", "RailButtonRed")):
            prim = stage.GetPrimAtPath(f"/World/envs/env_0/{root_name}")
            meshes = [UsdGeom.Mesh(p) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
            if not meshes or any(not m.GetPointsAttr().Get() or not m.GetFaceVertexIndicesAttr().Get()
                                 or not m.GetPrim().HasAPI(UsdPhysics.CollisionAPI) for m in meshes):
                raise RuntimeError(f"Missing loaded collision mesh: {name}")
            mesh_counts[name] = sum(len(m.GetPointsAttr().Get()) for m in meshes)
        expected = [f"{a}_{p}" for a in AGENTS for p in ("arm", "gripper")]
        if list(env.action_manager.active_terms) != expected or env.action_manager.total_action_dim != 32:
            raise RuntimeError("Four-agent action term order/dimension mismatch")
        for name in expected:
            cls = JointPositionAction if name.endswith("_arm") else BinaryJointPositionAction
            if type(env.action_manager.get_term(name)) is not cls:
                raise RuntimeError(f"Unexpected action implementation: {name}")
        if args.enable_cameras:
            position_external_cameras(env,overhead=args.overhead_cameras)
            if args.object_closeup or args.cover_closeup:
                side = 1. if args.cover_closeup else -1.
                env.scene["external_north"].set_world_poses_from_view(
                    torch.tensor([[-1.8,side,1.7]],device=env.device),
                    torch.tensor([[-1.8,.75*side,.85]],device=env.device))
        command = torch.zeros((1, 32), device=env.device)
        for i, agent in enumerate(AGENTS):
            robot = env.scene[f"robot_{agent}"]
            term = env.action_manager.get_term(f"{agent}_arm")
            command[:, 8*i:8*i+7] = robot.data.joint_pos[:, term._joint_ids]
            command[:, 8*i+7] = 1.  # retain initially open fingers
        for _ in range(args.steps):
            env.step(command)
        camera_shapes = {}
        if args.enable_cameras:
            for name in [*(f"{a}_wrist" for a in AGENTS), "external_north", "external_south"]:
                rgb = env.scene[name].data.output["rgb"]
                camera_shapes[name] = list(rgb.shape)
                if rgb.numel() == 0:
                    raise RuntimeError(f"Camera has no image: {name}")
        cargo_on_equipment = all(float(env.scene[name].data.root_pos_w[0,2])>.4 for name in ("object","cover"))
        print("COVEROBJECTS_PREFLIGHT " + json.dumps({"passed": cargo_on_equipment, "task_success_measured": False,
            "cargo_on_equipment":cargo_on_equipment,"stable_feed":args.stable_feed,"overhead_cameras":args.overhead_cameras,"clear_inspection_home":args.clear_inspection_home,"camera_profile":camera_profile,
            "shape": args.shape, "steps": args.steps, "action_dim": 32, "runtime_ik": False,
            "cameras": camera_shapes, "mesh_vertices": mesh_counts,
            "spawn_seed": env._cover_spawn_seed}), flush=True)
        if args.report is not None:
            from isaaclab.utils.math import quat_apply
            from pxr import Gf
            report = {"shape": args.shape, "seed": args.seed, "steps": args.steps,
                      "cargo_on_equipment":cargo_on_equipment,"stable_feed":args.stable_feed,"overhead_cameras":args.overhead_cameras,"clear_inspection_home":args.clear_inspection_home,"camera_profile":camera_profile,
                      "robots": {}, "cargo": {}, "task_success_measured": False}
            for agent in AGENTS:
                robot = env.scene[f"robot_{agent}"]
                hand = robot.body_names.index("panda_hand")
                offset = torch.tensor([[0., 0., .107]], device=env.device)
                tcp = robot.data.body_pos_w[:, hand] + quat_apply(robot.data.body_quat_w[:, hand], offset)
                report["robots"][agent] = {"tcp": tcp[0].tolist(),
                    "hand_quaternion": robot.data.body_quat_w[0, hand].tolist(),
                    "joints": robot.data.joint_pos[0].tolist(),
                    "body_positions": dict(zip(robot.body_names, robot.data.body_pos_w[0].tolist()))}
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            from isaaclab_tasks.manager_based.manipulation.CoverObjects_FourAgents_v2 import hybrid_factory_env_cfg as base
            report["conveyor_belts"] = {}
            for root_name in ("HybridFactoryConveyorVisual", "HybridFactoryNorthCrossConveyor", "HybridFactorySouthCrossConveyor"):
                rows = []
                for prim in base._physical_belt_prims(stage.GetPrimAtPath("/World/"+root_name)):
                    bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    rows.append({"path":str(prim.GetPath()), "min":list(bound.GetMin()), "max":list(bound.GetMax())})
                report["conveyor_belts"][root_name] = rows
            for name in ("object", "cover", "rail_button_red"):
                item = env.scene[name]
                prim = stage.GetPrimAtPath(item.cfg.prim_path.replace("env_.*", "env_0"))
                bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                report["cargo"][name] = {"position": item.data.root_pos_w[0].tolist(),
                    "quaternion": item.data.root_quat_w[0].tolist(),
                    "velocity": item.data.root_com_vel_w[0].tolist(),
                    "bounds_min": list(bound.GetMin()), "bounds_max": list(bound.GetMax())}
            args.report.mkdir(parents=True)
            (args.report / "geometry.json").write_text(json.dumps(report, indent=2))
            if args.enable_cameras:
                from PIL import Image
                for name in camera_shapes:
                    pixels = env.scene[name].data.output["rgb"][0].cpu().numpy()
                    Image.fromarray(pixels).save(args.report / f"{name}.png")
        if not cargo_on_equipment:
            raise RuntimeError("Cargo left the equipment during initialization; see the preflight report")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        launcher.app.close()
