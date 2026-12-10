"""TakingBalls physical expert, shared access, exact inventory and button audit.

Run in the remote Isaac environment. No grasp attachments or object teleporting
are used during manipulation. Diagnostic JSON and videos are written on server.
"""
from __future__ import annotations

import argparse
import inspect
import base64
import io
import hashlib
import json
import math
import secrets
import sys
import traceback
from pathlib import Path
from urllib.request import Request, urlopen

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, help="Reproduce a spawn; omission draws a fresh seed and records it")
parser.add_argument("--red_keep", type=int, default=4)
parser.add_argument("--blue_keep", type=int, default=4)
parser.add_argument("--red_agent", choices=("north", "south"), default="north")
parser.add_argument("--plan_json", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--max_steps", type=int, default=15000)
parser.add_argument("--record", action="store_true")
parser.add_argument("--teacher_terminal_hold_steps", type=int, default=25,
                    help="Teacher data only: record a short hold after verified physical button success")
parser.add_argument("--smoke_steps", type=int, default=0)
parser.add_argument("--vlm_endpoint")
parser.add_argument("--completion_vlm_endpoint", help="Optional separate visual completion VLM; defaults to the instruction endpoint")
parser.add_argument("--coordinator_backend", choices=("qwen_vlm", "deterministic_oracle", "external_endpoint"),
                    default="external_endpoint",
                    help="Provenance label for the endpoint used for task planning and completion")
parser.add_argument("--instruction", default="")
parser.add_argument("--expert_completion", action="store_true", help="Diagnostic-only scripted completion; never VLM evidence")
parser.add_argument("--collision_probe", action="store_true", help="Negative-control simulation: deliberately test interarm contact detection")
parser.add_argument("--early_button_probe", action="store_true", help="Negative control: physically press without VLM authorization")
parser.add_argument("--controller", choices=("expert", "groot"), default="expert")
parser.add_argument("--policy_backend_label", choices=("groot", "pi05"), default="groot",
                    help="Learned policy implementation used behind the shared learned controller")
parser.add_argument("--policy_done_source_label",
                    choices=("learned_pi05_binary_head", "legacy_pi05_diffusion_action_channel",
                             "learned_groot_discrete_control_head"),
                    help="Audited source of the learned DONE request")
parser.add_argument("--require_groot_causal_controls_head", action="store_true",
                    help="Require both GR00T servers to attest the causal gripper/access/DONE head")
parser.add_argument("--north_policy_checkpoint", type=Path)
parser.add_argument("--south_policy_checkpoint", type=Path)
parser.add_argument("--north_port", type=int, default=5560)
parser.add_argument("--south_port", type=int, default=5561)
parser.add_argument("--action_horizon", type=int, default=4)
parser.add_argument("--action_execution_mode", choices=("open_loop", "temporal_ensemble"),
                    default="open_loop",
                    help="Execute the latest chunk directly or ensemble overlapping 6D motion chunks")
parser.add_argument("--done_threshold", type=float, default=0.5,
                    help="Learned DONE probability threshold; physical completion gates remain mandatory")
parser.add_argument("--policy_representation", choices=("cartesian", "absolute_joint_10hz"), default="cartesian")
parser.add_argument("--memory_bank_off", action="store_true",
                    help="Ablation: hide shared memory from learned policies while retaining physical arbitration")
parser.add_argument("--paper_instrumentation", action="store_true",
                    help="Record read-only action provenance and physical dependency events")
parser.add_argument("--paper_episode_id", default="")
parser.add_argument("--paper_backbone", choices=("groot", "pi05", "preflight_teacher"))
parser.add_argument("--paper_condition", default="")
parser.add_argument("--diagnostic_bounded_ik", action="store_true",
                    help="Expert-only bounded joint-limit IK experiment; not current training/evaluation dynamics")
parser.add_argument("--diagnostic_corrected_tcp_ik", action="store_true",
                    help="Expert-only test of a COM/point/frame-corrected TCP Jacobian")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.teacher_terminal_hold_steps < 0:
    parser.error("teacher terminal hold must be nonnegative")
if not 0.0 < args.done_threshold < 1.0:
    parser.error("done threshold must be strictly between zero and one")
if args.policy_representation != "cartesian" and args.controller != "groot":
    parser.error("absolute joint targets are a learned-policy mode")
if args.memory_bank_off and args.controller != "groot":
    parser.error("memory-bank ablation is defined only for learned-policy evaluation")
if args.controller != "groot" and args.policy_backend_label != "groot":
    parser.error("policy backend labels apply only to learned-policy evaluation")
if args.require_groot_causal_controls_head and (
        args.controller != "groot" or args.policy_backend_label != "groot"):
    parser.error("causal GR00T head attestation applies only to GR00T learned evaluation")
if (args.north_policy_checkpoint is None) != (args.south_policy_checkpoint is None):
    parser.error("both policy checkpoint paths must be supplied together")
if args.require_groot_causal_controls_head and args.north_policy_checkpoint is None:
    parser.error("causal GR00T evaluation requires exact policy checkpoint attestation")
if args.north_policy_checkpoint is not None and (
        args.controller != "groot" or args.policy_backend_label != "groot"):
    parser.error("GR00T policy checkpoint attestation applies only to GR00T evaluation")
requested_seed = args.seed
if args.seed is None:
    args.seed = secrets.randbits(31)
if args.record:
    args.enable_cameras = True
if args.vlm_endpoint:
    args.enable_cameras = True
if args.controller == "groot":
    args.enable_cameras = True
    if not args.vlm_endpoint or args.collision_probe or args.early_button_probe or args.smoke_steps or args.diagnostic_bounded_ik or args.diagnostic_corrected_tcp_ik:
        parser.error("GR00T evaluation requires a VLM endpoint and no diagnostic probe flags")
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, subtract_frame_transforms, quat_mul, quat_apply
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.TakingBalls.hybrid_factory_env_cfg import (
    _basket_group_member_name,
)
from isaaclab_tasks.manager_based.vla.groot.TakingBalls.coordinated_env_cfg import TakingBallsCoordinatedEnvCfg
from isaaclab_tasks.manager_based.vla.groot.TakingBalls.task_contract import TaskPlan, SharedMemory, AGENTS


def call_vlm(env, event, **context):
    from PIL import Image
    images = {}
    names = ["external_north", "external_south"]
    if event == "plan_completion" and args.completion_vlm_endpoint:
        names += ["destination_north", "destination_south"]
    for name in names:
        pixels = env.scene[name].data.output["rgb"][0, :, :, :3].cpu().numpy()
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG")
        (args.output / f"vlm_{event}_{env.common_step_counter:06d}_{name}.jpg").write_bytes(buffer.getvalue())
        images[name] = base64.b64encode(buffer.getvalue()).decode("ascii")
    endpoint = (args.completion_vlm_endpoint or args.vlm_endpoint) if event == "plan_completion" else args.vlm_endpoint
    request = Request(endpoint, data=json.dumps({"event": event, "images": images, **context}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def choose_grasp_yaw(target, neighbors, basket_center=None):
    """Maximize clearance from neighboring spheres to both finger sweeps.

    Local hand Y is the finger closing axis. Approximate both fingers by swept
    XY rectangles from fully open to closed, enlarged by neighboring ball radii.
    Returns a world yaw; physics still decides whether a grasp succeeds.
    """
    best = (-float("inf"), 0.0)
    for yaw in np.linspace(0, math.pi, 36, endpoint=False):
        axis = np.array([-math.sin(yaw), math.cos(yaw)])
        tangent = np.array([math.cos(yaw), math.sin(yaw)])
        clearance = 1.0
        for other in neighbors:
            delta = np.asarray(other[:2]) - np.asarray(target[:2])
            # Each finger sweeps closing-axis distances 0.03..0.065 m;
            # its length perpendicular to that axis is about 0.022 m.
            for side in (-1, 1):
                d_axis = abs(float(delta @ axis) - side * 0.0475) - 0.0175
                d_tangent = abs(float(delta @ tangent)) - 0.012
                distance = math.hypot(max(0, d_axis), max(0, d_tangent)) - 0.0375
                clearance = min(clearance, distance)
        if basket_center is not None:
            # The hand housing also descends below the 20 cm basket rim. Its
            # broad closing-axis footprint must fit, not only the fingertips.
            for x in (-0.045, 0.045):
                for y in (-0.105, 0.105):
                    corner = np.asarray(target[:2]) + tangent * x + axis * y
                    wall_clearance = 0.240 - float(np.max(np.abs(corner - np.asarray(basket_center[:2]))))
                    clearance = min(clearance, wall_clearance)
        if clearance > best[0]:
            best = (clearance, float(yaw))
    return best[1], best[0]


def configure_cameras(cfg):
    for name in ("external_north", "external_south"):
        setattr(cfg.scene, name, CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}", update_period=0.1,
            height=448, width=448, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.03, 10.0)),
        ))
    if args.completion_vlm_endpoint:
        for agent in AGENTS:
            setattr(cfg.scene, f"destination_{agent}", CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/destination_{agent}", update_period=0.1,
                height=448, width=448, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.03, 10.0)),
            ))
    for agent in AGENTS:
        setattr(cfg.scene, f"{agent}_wrist", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot{agent.title()}/panda_hand/WristCamera",
            update_period=0.1, height=224, width=224, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, clipping_range=(0.02, 4.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.05, 0, 0.02), rot=(1, 0, 0, 0), convention="ros"),
        ))


class Expert:
    def __init__(self, env, plan, output):
        self.env, self.plan, self.output = env, plan, output
        self.memory = SharedMemory()
        self.step = 0
        self.failure = None
        self.max_interarm_force = 0.0
        self.max_peer_hold_motion = 0.0
        self.max_button_depth = 0.0
        self.stable_steps = 0
        self.invalid_completion_steps = 0
        self.completion_decision = None
        self.peer_hold_joints = None
        self.states = {}
        self.trace = (output / "trace.jsonl").open("w")
        for agent in AGENTS:
            sign = 1 if agent == "north" else -1
            robot = env.scene[f"robot_{agent}"]
            hand = robot.find_bodies("panda_hand")[0][0]
            self.states[agent] = dict(phase="home", age=0, target=np.array([-1.49, sign * 0.44, 1.04]),
                                      yaw=0.0, commanded_yaw=0.0, tilt=0.0, transport_tilt=0.0, parked_steps=0, closed=False, hand=hand,
                                      selected=None, placed=[], retry=0, failed_grasps={})
        self.log("start", plan=plan.to_dict(), instructions={a: plan.instruction(a) for a in AGENTS})
        from pxr import Usd, UsdGeom
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        stage = env.sim.get_initial_stage()
        for body in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
            bound = cache.ComputeUntransformedBound(stage.GetPrimAtPath(f"/World/envs/env_0/RobotSouth/{body}")).ComputeAlignedRange()
            self.log("body_local_bounds", body=body, minimum=list(bound.GetMin()), maximum=list(bound.GetMax()))

    def log(self, event, **data):
        value = {"step": self.step, "event": event, "memory": self.memory.observation(), **data}
        self.trace.write(json.dumps(value) + "\n")
        self.trace.flush()
        print("[takingballs] " + json.dumps(value), flush=True)

    def tcp(self, agent):
        robot = self.env.scene[f"robot_{agent}"]
        hand = self.states[agent]["hand"]
        pos = robot.data.body_pos_w[:, hand]
        quat = robot.data.body_quat_w[:, hand]
        offset = torch.tensor([[0., 0., 0.107]], device=self.env.device)
        return combine_frame_transforms(pos, quat, offset)

    def balls(self):
        result = {}
        for i in range(1, 11):
            name = _basket_group_member_name(0, i)
            obj = self.env.scene[name]
            result[name] = dict(color="red" if i <= 5 else "blue",
                                pos=obj.data.root_pos_w[0].cpu().numpy().copy(),
                                speed=float(obj.data.root_lin_vel_w[0].norm()))
        return result

    def inventory(self, balls):
        containers = {"source": (self.env.scene[_basket_group_member_name(0, 0)], 0.10),
                      **{a: (self.env.scene[f"basket_{a}"], 0.09) for a in AGENTS}}
        inventory = {key: {"red": [], "blue": []} for key in containers}
        unknown = []
        for name, ball in balls.items():
            location = None
            for key, (basket, scale) in containers.items():
                # Asset-local Y is the basket's vertical axis. Require the whole
                # sphere inside the cavity, including walls, floor and rim.
                point = torch.tensor(ball["pos"], device=self.env.device).reshape(1, 3)
                local, _ = subtract_frame_transforms(basket.data.root_pos_w, basket.data.root_quat_w, point)
                x, height, z = local[0].tolist()
                radius = 0.0375
                # PhysX resting contacts can penetrate the wall by sub-mm amounts.
                # Measured settled bin contact: 0.143 mm beyond the ideal plane.
                # Keep whole-sphere containment with a 1 mm solver tolerance.
                if abs(x) <= 2.4 * scale - radius + 0.001 and abs(z) <= 2.4 * scale - radius + 0.001 \
                        and 0.1 * scale + radius - 0.004 <= height <= 2.0 * scale - radius:
                    location = key
                    break
            if location is None:
                unknown.append(name)
            else:
                inventory[location][ball["color"]].append(name)
        return inventory, unknown

    def clear(self, agent):
        sign = 1 if agent == "north" else -1
        robot = self.env.scene[f"robot_{agent}"]
        # Conservative side separation for all articulated link origins, plus
        # 0.12 m allowance for link collision extents around those origins.
        return bool(torch.all(sign * robot.data.body_pos_w[0, :, 1] > 0.30).item())

    def counts_match(self, inventory, unknown):
        return not unknown and all(len(inventory["source"][c]) == self.plan.keep(c)
            and len(inventory[self.plan.agent(c)][c]) == self.plan.remove(c)
            and len(inventory[AGENTS[1-AGENTS.index(self.plan.agent(c))]][c]) == 0 for c in ("red", "blue"))

    def transition(self, agent, phase, target=None, closed=None):
        state = self.states[agent]
        state["phase"], state["age"] = phase, 0
        state["parked_steps"] = 0
        if target is not None:
            state["target"] = np.asarray(target, dtype=float).copy()
        if closed is not None:
            state["closed"] = closed
        self.log("phase", agent=agent, phase=phase, target=state["target"].tolist(), selected=state["selected"])

    def fail(self, reason):
        if self.failure is None:
            self.failure = reason
            self.log("failure", reason=reason, balls={n: b["pos"].tolist() for n, b in self.balls().items()},
                     basket=self.env.scene[_basket_group_member_name(0, 0)].data.root_pos_w[0].cpu().tolist(),
                     robots={a:{"tcp":self.tcp(a)[0][0].cpu().tolist(),
                                "joints":self.env.scene[f"robot_{a}"].data.joint_pos[0].cpu().tolist(),
                                "phase":self.states[a]["phase"],"target":self.states[a]["target"].tolist(),
                                "yaw":self.states[a]["yaw"],"commanded_yaw":self.states[a]["commanded_yaw"],
                                "tilt":self.states[a]["tilt"]} for a in AGENTS})

    def observe_physics(self):
        depth = self.env._rail_button_origin_z - float(self.env.scene["rail_button_red"].data.root_pos_w[0, 2])
        self.max_button_depth = max(self.max_button_depth, depth)
        if self.peer_hold_joints is not None:
            delta = float((self.env.scene["robot_south"].data.joint_pos[0] - self.peer_hold_joints).abs().max())
            self.max_peer_hold_motion = max(self.max_peer_hold_motion, delta)
            if delta > 0.02:
                self.fail(f"south_moved_during_button:{delta:.6f}rad")
        for name, sensor in self.env.scene.sensors.items():
            if name.startswith("interarm_"):
                forces = sensor.data.force_matrix_w_history
                if forces is None or not torch.isfinite(forces).all():
                    self.fail("invalid_collision_sensor")
                    continue
                peak = float(forces.norm(dim=-1).max())
                self.max_interarm_force = max(self.max_interarm_force, peak)
                if peak > 1e-6:
                    self.fail(f"interarm_contact:{name}:{peak:.6f}N")
        if getattr(self.env, "_takingballs_early_button", False):
            self.fail("early_button_press")

    def act(self):
        self.observed_memory = self.memory.observation()
        owner_at_start = self.memory.owner
        balls = self.balls()
        inventory, unknown = self.inventory(balls)
        if any(b["pos"][2] < 0.50 for b in balls.values()):
            self.fail("ball_fell")
        requests = [a for a, s in self.states.items() if s["phase"] == "request"]
        old_owner = self.memory.owner
        self.memory.arbitrate(requests)
        if old_owner != self.memory.owner:
            self.log("grant", owner=self.memory.owner)
        for agent, state in self.states.items():
            state["age"] += 1
            phase = state["phase"]
            tcp, _ = self.tcp(agent)
            pos = tcp[0].cpu().numpy()
            if phase == "descend":
                # Basket/neighbor contacts can move the sphere after approach.
                # Follow its measured center instead of closing at a stale pose.
                state["target"] = balls[state["selected"]]["pos"].copy()
                state["target"][2] -= 0.002
            if phase == "descend":
                # The desired TCP is 2 mm below the sphere center. A 3 mm
                # spherical tolerance could stop ABOVE it, pinching its top.
                reached = (np.linalg.norm(pos[:2]-state["target"][:2]) < 0.0015
                           and abs(pos[2]-state["target"][2]) < 0.0007)
            else:
                reached = np.linalg.norm(pos - state["target"]) < 0.012
            color = self.plan.color(agent)
            quota = self.plan.remove(color)
            sign = 1 if agent == "north" else -1
            home = [-1.49, sign * 0.44, 1.04]
            parked = (reached and self.clear(agent) and abs(state["commanded_yaw"]-state["yaw"]) < 0.03
                      and float(self.env.scene[f"robot_{agent}"].data.joint_vel[0].abs().max()) < 0.03)
            state["parked_steps"] = state["parked_steps"] + 1 if parked else 0
            basket_shift = (float(np.linalg.norm(self.env.scene[_basket_group_member_name(0,0)].data.root_pos_w[0].cpu().numpy()
                            - state["basket_center_at_approach"])) if phase == "descend" else 0.0)
            if (phase in {"drop_above", "drop_lower"}
                    and state["selected"] in inventory[agent][color]
                    and balls[state["selected"]]["speed"] < 0.08):
                # A sphere can settle in the correct bin before the nominal
                # release waypoint. Verify placement and withdraw the empty hand.
                self.log("placement_before_release_waypoint", agent=agent, ball=state["selected"])
                state["placed"].append(state["selected"])
                target = pos.copy()
                target[2] = max(float(pos[2]), 1.04)
                self.transition(agent, "drop_retreat", target, False)
                continue
            if (phase in {"above", "descend"} and (state["age"] > 600 or basket_shift > 0.025) and not state["closed"]
                    and state["selected"] in inventory["source"][color] and state["retry"] < 8):
                state["retry"] += 1
                name = state["selected"]
                state["failed_grasps"][name] = state["failed_grasps"].get(name, 0) + 1
                self.log("grasp_retry", agent=agent, ball=name, retry=state["retry"],
                         reason="basket_displaced" if basket_shift > 0.025 else "approach_not_reached")
                # Escape vertically before crossing the rim with an open hand.
                target = pos.copy()
                target[2] = max(float(pos[2]), 0.86)
                state["lift_start_z"] = float(pos[2])
                state["tilt"] = 0.0
                self.transition(agent, "retry_lift", target, False)
                continue
            if state["age"] > 1500 and phase not in {"request", "done"}:
                self.fail(f"phase_timeout:{agent}:{phase}:tcp={pos.tolist()}")
            if phase == "home" and state["parked_steps"] >= 15:
                if len(inventory[agent][color]) == quota:
                    self.memory.complete(agent, quota_verified=True, safely_parked=True)
                    self.transition(agent, "done")
                else:
                    self.transition(agent, "request")
            elif phase == "request" and owner_at_start == agent:
                candidates = inventory["source"][color]
                if not candidates:
                    self.fail(f"no_source_ball:{agent}")
                    continue
                # Prefer an accessible ball and choose wrist yaw using ALL colors.
                scored = []
                for name in candidates:
                    yaw, clearance = choose_grasp_yaw(balls[name]["pos"],
                        [b["pos"] for other, b in balls.items() if other != name],
                        self.env.scene[_basket_group_member_name(0, 0)].data.root_pos_w[0].cpu().numpy())
                    # A slip does not count as a transfer. Prefer another ball
                    # on retry while retaining failed candidates if needed later.
                    clearance -= 0.20 * state["failed_grasps"].get(name, 0)
                    scored.append((clearance, -np.linalg.norm(balls[name]["pos"] - pos), name, yaw))
                _, _, selected, yaw = max(scored)
                # The two jaws are symmetric under 180 degrees. A short world
                # rotation can still push joint 7 into its stop, especially for
                # the south robot whose base is rotated in the opposite direction.
                wrist = float(self.env.scene[f"robot_{agent}"].data.joint_pos[0, 6])
                previous_yaw = state["yaw"]
                yaw = min((yaw-math.pi, yaw, yaw+math.pi), key=lambda candidate:
                    abs(wrist - (candidate-previous_yaw) - math.pi/4)
                    + 0.1*abs(candidate-previous_yaw))
                state["selected"], state["yaw"] = selected, yaw
                state["basket_center_at_approach"] = self.env.scene[_basket_group_member_name(0,0)].data.root_pos_w[0].cpu().numpy().copy()
                robot_xy = self.env.scene[f"robot_{agent}"].data.root_pos_w[0, :2].cpu().numpy()
                state["transport_tilt"] = (-sign * math.radians(45)
                                           if np.linalg.norm(balls[selected]["pos"][:2]-robot_xy) > 0.73 else 0.0)
                state["tilt"] = state["transport_tilt"]
                target = balls[selected]["pos"].copy()
                target[2] = 0.92
                self.log("grasp_plan", agent=agent, ball=selected, yaw=yaw, tilt=state["tilt"], clearance=max(scored)[0])
                self.transition(agent, "above", target, False)
            elif (phase == "above" and reached and state["age"] > 30
                  and abs(state["commanded_yaw"]-state["yaw"]) < 0.03):
                # At ball height the straight-down grasp is reachable. Tilt is
                # needed only for the far-side clearance waypoint, not pinching.
                state["tilt"] = 0.0
                target = balls[state["selected"]]["pos"].copy()
                # The hand housing extends to hand-local Z=0.066. With the
                # 0.107 TCP offset, lowering below ball-center by >4 mm drives
                # the palm into this 75 mm sphere and squirts it out of the jaws.
                target[2] -= 0.002
                self.transition(agent, "descend", target)
            elif phase == "descend" and reached and balls[state["selected"]]["speed"] < 0.05:
                self.log("grasp_geometry", agent=agent, tcp=pos.tolist(),
                    joints=self.env.scene[f"robot_{agent}"].data.joint_pos[0].cpu().tolist(),
                    bodies={name: self.env.scene[f"robot_{agent}"].data.body_pos_w[0, i].cpu().tolist()
                            for i, name in enumerate(self.env.scene[f"robot_{agent}"].body_names) if "finger" in name or "hand" in name},
                    target_ball=balls[state["selected"]]["pos"].tolist(),
                    contacts={finger: self.env.scene[f"{agent}_{finger}_ball_contact"].data.force_matrix_w[0].cpu().tolist()
                              for finger in ("left", "right")})
                self.transition(agent, "grasp", pos, closed=True)
            elif phase == "grasp" and state["age"] >= 40:
                self.log("grasp_closed", agent=agent,
                    tcp=pos.tolist(), target_ball=balls[state["selected"]]["pos"].tolist(),
                    finger_joints=self.env.scene[f"robot_{agent}"].data.joint_pos[0, -2:].cpu().tolist(),
                    contacts={finger: self.env.scene[f"{agent}_{finger}_ball_contact"].data.force_matrix_w[0].cpu().tolist()
                              for finger in ("left", "right")})
                target = state["target"].copy()
                target[2] = 0.92
                state["lift_start_z"] = float(pos[2])
                state["tilt"] = 0.0
                self.transition(agent, "lift", target)
            elif phase == "lift" and reached:
                ball = balls[state["selected"]]
                if ball["pos"][2] < 0.87 or np.linalg.norm(ball["pos"] - pos) > 0.09:
                    if state["selected"] in inventory["source"][color] and state["retry"] < 8:
                        state["retry"] += 1
                        name = state["selected"]
                        state["failed_grasps"][name] = state["failed_grasps"].get(name, 0) + 1
                        self.log("grasp_retry", agent=agent, ball=name, retry=state["retry"])
                        self.transition(agent, "retry_withdraw", home, False)
                    else:
                        self.fail(f"grasp_failed:{agent}:{state['selected']}")
                else:
                    self.transition(agent, "withdraw", home)
            elif phase == "retry_lift" and (reached or pos[2] >= state["target"][2] - 0.006):
                self.transition(agent, "retry_withdraw", home, False)
            elif phase == "retry_withdraw" and reached and self.clear(agent):
                # The failed ball was verified back in source; the hand is empty.
                self.memory.release(agent, whole_arm_clear=True, carried_ball_clear=True)
                state["yaw"], state["tilt"] = 0.0, 0.0
                self.transition(agent, "home", home, False)
            elif phase == "withdraw" and reached and self.clear(agent):
                ball = balls[state["selected"]]
                if sign * ball["pos"][1] < 0.30:
                    # A friction grasp can slip after the lift check. Retry only
                    # after the ball has settled back in source and the empty
                    # arm is completely clear; this is never a counted transfer.
                    if (state["selected"] in inventory["source"][color] and ball["speed"] < 0.08
                            and np.linalg.norm(ball["pos"] - pos) > 0.12 and state["retry"] < 8):
                        state["retry"] += 1
                        name = state["selected"]
                        state["failed_grasps"][name] = state["failed_grasps"].get(name, 0) + 1
                        self.log("grasp_retry", agent=agent, ball=name, retry=state["retry"], reason="slipped_during_withdraw")
                        self.memory.release(agent, whole_arm_clear=True, carried_ball_clear=True)
                        state["yaw"], state["tilt"] = 0.0, 0.0
                        self.transition(agent, "home", home, False)
                    else:
                        self.fail(f"carried_ball_not_clear:{agent}")
                    continue
                self.memory.release(agent, whole_arm_clear=True, carried_ball_clear=True)
                # The mirrored south arm cannot reach the zero-yaw drop pose
                # without driving joints 2 and 7 into their limits.  A pi yaw
                # gives the same spherical grasp geometry while keeping its
                # wrist in the reachable branch.  North uses the zero-yaw
                # branch, which is reachable from its mirrored station.
                state["yaw"] = math.pi if agent == "south" else 0.0
                target = self.env.scene[f"basket_{agent}"].data.root_pos_w[0].cpu().numpy().copy()
                # Four separated drop slots, avoiding already deposited balls.
                slot = len(inventory[agent][color])
                target[:2] += np.array([(-0.065, -0.065), (0.065, 0.065), (-0.065, 0.065), (0.065, -0.065)][slot])
                target[2] = 1.02
                self.transition(agent, "drop_above", target)
            elif phase == "drop_above" and reached:
                target = state["target"].copy()
                target[2] = 0.95
                self.transition(agent, "drop_lower", target)
            elif phase == "drop_lower":
                ball = balls[state["selected"]]
                bin_pos = self.env.scene[f"basket_{agent}"].data.root_pos_w[0].cpu().numpy()
                # Exact IK alignment is unnecessary over the interior of a bin.
                # Release a securely carried ball from an alternative pose only
                # when its whole XY projection has an extra 15 mm wall margin.
                safe_projection = (np.max(np.abs(ball["pos"][:2] - bin_pos[:2])) < 0.216 - 0.0375 - 0.015
                                   and bin_pos[2] + 0.18 + 0.0375 + 0.02 < ball["pos"][2] < 1.0
                                   and np.linalg.norm(ball["pos"] - pos) < 0.09)
                if reached or state["age"] > 120 and safe_projection:
                    if not reached:
                        self.log("release_from_verified_bin_projection", agent=agent, ball=state["selected"])
                    self.transition(agent, "release", pos, closed=False)
            elif phase == "release" and state["age"] > 55:
                if state["selected"] not in inventory[agent][color] or balls[state["selected"]]["speed"] > 0.08:
                    if state["age"] > 180:
                        self.fail(f"placement_failed:{agent}:{state['selected']}")
                else:
                    state["placed"].append(state["selected"])
                    target = state["target"].copy()
                    target[2] = 1.04
                    self.transition(agent, "drop_retreat", target)
            elif phase == "drop_retreat" and reached:
                state["yaw"] = 0.0
                state["tilt"] = 0.0
                self.transition(agent, "home", home)
            elif phase == "button_above" and reached:
                self.transition(agent, "button_press", [-1.82533, 0.66314, 0.582], True)

        exact = self.counts_match(inventory, unknown)
        settled = all(b["speed"] < 0.08 for b in balls.values())
        self.stable_steps = self.stable_steps + 1 if exact and settled else 0
        both_done = self.observed_memory[2:] == [1, 1]
        self.invalid_completion_steps = self.invalid_completion_steps + 1 if both_done and not exact else 0
        if self.invalid_completion_steps >= 250:
            self.fail("both_done_but_inventory_invalid")
        if both_done and self.stable_steps >= 25 and self.memory.owner is None and not self.failure:
            if all(s["phase"] == "done" for s in self.states.values()) and all(self.clear(a) for a in AGENTS):
                if self.completion_decision is None or self.step % 100 == 0:
                    if args.vlm_endpoint:
                        self.completion_decision = call_vlm(self.env, "plan_completion", plan=self.plan.to_dict(),
                                                           memory=self.memory.observation())
                    elif args.expert_completion:
                        self.completion_decision = {"decision": "press_button", "button_agent": "north",
                                                    "other_agent_action": "hold"}
                    else:
                        self.fail("VLM completion endpoint is required")
                    self.log("completion_decision", source="vlm" if args.vlm_endpoint else "diagnostic_oracle",
                             decision=self.completion_decision)
                if self.completion_decision == {"decision": "press_button", "button_agent": "north", "other_agent_action": "hold"}:
                    self.env._takingballs_button_authorized = True
                    self.peer_hold_joints = self.env.scene["robot_south"].data.joint_pos[0].clone()
                    self.states["north"]["yaw"] = 0.0
                    self.transition("north", "button_above", [-1.82533, 0.66314, 0.85], True)
        if not exact or (not settled and not getattr(self, "verified_terminal_hold", False)) or self.failure:
            self.env._takingballs_button_authorized = False

        action = torch.zeros((1, 14), device=self.env.device)
        for index, agent in enumerate(AGENTS):
            state = self.states[agent]
            robot = self.env.scene[f"robot_{agent}"]
            pos, quat = self.tcp(agent)
            if state["phase"] in {"lift", "retry_lift"}:
                # Tilt only as the grasp rises. Rotating immediately at floor
                # height can drive the hand into the neighboring balls or rim.
                fraction = np.clip((float(pos[0, 2]) - state["lift_start_z"]) /
                                   max(float(state["target"][2]) - state["lift_start_z"], 0.01), 0.0, 1.0)
                # Far grasps need the tilt to make upward motion reachable.
                # Do not deadlock orientation progress on stalled TCP height.
                fraction = max(float(fraction), float(np.clip((state["age"]-15)/90.0, 0.0, 1.0)))
                state["tilt"] = float(fraction) * state["transport_tilt"]
            elif state["phase"] in {"withdraw", "retry_withdraw"}:
                # Keep the hand pitched while the arm is extended. Straightening
                # it over the far rim can drive the elbow into its extension stop.
                reach = float((pos[0, :2]-robot.data.root_pos_w[0, :2]).norm())
                state["tilt"] = state["transport_tilt"] * float(np.clip((reach-0.60)/0.13, 0.0, 1.0))
            target_pos = torch.tensor(state["target"], dtype=torch.float32, device=self.env.device)[None]
            # Downward local Z; rotate local X/Y around world vertical.
            # Resolve the 180-degree quaternion ambiguity through small yaw
            # increments. A single pi jump can turn joint 7 the opposite way
            # into its hard stop despite an equivalent final jaw orientation.
            state["commanded_yaw"] += float(np.clip(state["yaw"]-state["commanded_yaw"], -0.03, 0.03))
            yaw = state["commanded_yaw"]
            target_quat = torch.tensor([[0., math.cos(yaw/2), math.sin(yaw/2), 0.]], device=self.env.device)
            tilt = state["tilt"]
            tilt_quat = torch.tensor([[math.cos(tilt/2), math.sin(tilt/2), 0., 0.]], device=self.env.device)
            target_quat = quat_mul(tilt_quat, target_quat)
            current_b, quat_b = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, pos, quat)
            target_b, target_qb = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w,
                                                          target_pos, target_quat)
            dp, dr = compute_pose_error(current_b, quat_b, target_b, target_qb, rot_error_type="axis_angle")
            max_translation = 0.004 if state["phase"] == "button_press" else 0.012
            dp *= min(1., max_translation / max(float(dp.norm()), 1e-8))
            dr *= min(1., 0.08 / max(float(dr.norm()), 1e-8))
            action[:, index*7:index*7+6] = torch.cat((dp, dr), dim=-1) / 0.5
            action[:, index*7+6] = -1. if state["closed"] else 1.
            if state["phase"] == "done":
                # Hold the settled measured pose, rather than continuing to
                # converge on an old waypoint while the partner presses.
                action[:, index*7:index*7+6] = 0.
        return action, inventory

    def post_step(self):
        pass


class LearnedSupervisor(Expert):
    """Execute learned arm/gripper and communication predictions, with explicit safety supervision.

    This class never calls Expert.act, chooses a ball, or generates a grasp or
    button trajectory. World object states are used only for verification.
    """
    def __init__(self, env, plan, output):
        super().__init__(env, plan, output)
        groot_root = Path(__file__).resolve().parents[3] / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
        sys.path.insert(0, str(groot_root))
        from TakingBalls.dual_policy import DualTakingBallsPolicy
        expected_checkpoints = None
        if args.north_policy_checkpoint is not None:
            expected_checkpoints = {
                "north": str(args.north_policy_checkpoint.resolve()),
                "south": str(args.south_policy_checkpoint.resolve()),
            }
        self.policy = DualTakingBallsPolicy(args.north_port, args.south_port, horizon=args.action_horizon, seed=args.seed,
                                           representation=args.policy_representation,
                                           action_execution_mode=args.action_execution_mode,
                                           require_causal_controls_head=args.require_groot_causal_controls_head,
                                           expected_checkpoints=expected_checkpoints)
        self.access_index, self.done_index = self.policy.action_dim-2, self.policy.action_dim-1
        self.interventions = {"access_motion_blocks": 0, "done_motion_blocks": 0, "invalid_release": 0,
                              "invalid_done": 0, "pending_done_motion_blocks": 0,
                              "invalid_done_motion_ignored": 0,
                              "button_peer_hold": 0}
        self.predictions = None
        self.last_gripper_commands = {a: 1.0 for a in AGENTS}
        self.last_decoded_commands = {}
        self.last_supervisor_commands = {}
        self.last_reason_codes = {a: [] for a in AGENTS}
        self.last_policy_memory = []
        self.last_instruction_sha256 = {}

    def _prepare_prediction(self):
        self.observed_memory = self.memory.observation()
        balls = self.balls()
        inventory, unknown = self.inventory(balls)
        if any(b["pos"][2] < 0.50 for b in balls.values()):
            self.fail("ball_fell")
        exact = self.counts_match(inventory, unknown)
        settled = all(b["speed"] < 0.08 for b in balls.values())
        self.stable_steps = self.stable_steps + 1 if exact and settled else 0
        ready = (self.observed_memory == [0, 0, 1, 1] and self.stable_steps >= 25
                 and all(self.clear(a) for a in AGENTS) and not self.failure)
        if ready and self.peer_hold_joints is None and (self.completion_decision is None or self.step % 100 == 0):
            self.completion_decision = call_vlm(self.env, "plan_completion", plan=self.plan.to_dict(), memory=self.observed_memory)
            self.log("completion_decision", source="vlm", decision=self.completion_decision)
            if self.completion_decision == {"decision": "press_button", "button_agent": "north", "other_agent_action": "hold"}:
                self.env._takingballs_button_authorized = True
                self.peer_hold_joints = self.env.scene["robot_south"].data.joint_pos[0].clone()
        if not exact or not settled or self.failure:
            self.env._takingballs_button_authorized = False
        instructions = {a: self.plan.instruction(a, button_authorized=self.peer_hold_joints is not None) for a in AGENTS}
        images = {name: self.env.scene[name].data.output["rgb"][0, :, :, :3].cpu().numpy()
                  for name in ("north_wrist", "south_wrist", "external_north", "external_south")}
        joints = {a: self.env.scene[f"robot_{a}"].data.joint_pos[0].cpu().tolist() for a in AGENTS}
        policy_memory = [0, 0, 0, 0] if args.memory_bank_off else self.observed_memory
        self.last_policy_memory = list(policy_memory)
        self.last_instruction_sha256 = {
            a: hashlib.sha256(instructions[a].encode()).hexdigest() for a in AGENTS
        }
        self.predictions = self.policy.select_action(joints, images, policy_memory, instructions)
        self.last_vla_raw_proposals = {
            a: np.asarray(v, dtype=np.float32).copy() for a, v in
            getattr(self.policy, "last_vla_raw_proposal", self.predictions).items()
        }
        return inventory

    def act(self):
        inventory = self._prepare_prediction()
        balls = self.balls()
        action = torch.zeros((1, 14), device=self.env.device)
        self.last_decoded_commands = {}
        self.last_supervisor_commands = {}
        self.last_reason_codes = {a: [] for a in AGENTS}
        for index, agent in enumerate(AGENTS):
            prediction = self.predictions[agent]
            command = prediction[:7].copy()
            for sl, limit in ((slice(0, 3), 0.024), (slice(3, 6), 0.16)):
                norm = float(np.linalg.norm(command[sl]))
                scale = min(1.0, limit/max(norm, 1e-8))
                command[sl] *= scale
                if scale < 1.0:
                    label = "translation" if sl.start == 0 else "rotation"
                    self.last_reason_codes[agent].append(f"decoder:{label}_norm_limit")
            command[6] = 1.0 if command[6] >= 0 else -1.0
            decoded = prediction.copy()
            decoded[:7] = command
            self.last_decoded_commands[agent] = decoded
            sign = 1 if agent == "north" else -1
            robot = self.env.scene[f"robot_{agent}"]
            tcp = self.tcp(agent)[0]
            delta = torch.tensor(command[:3], device=self.env.device)[None] * 0.5
            world_delta = quat_apply(robot.data.root_quat_w, delta)
            current_y = sign * float(tcp[0, 1])
            next_y = current_y + sign * float(world_delta[0, 1])
            if self.memory.owner != agent and ((current_y >= 0.30 and next_y < 0.30)
                                              or (current_y < 0.30 and next_y < current_y)):
                command[:6] = 0.
                self.interventions["access_motion_blocks"] += 1
                self.last_reason_codes[agent].append("supervisor:access_entry_blocked")
            button_active = self.peer_hold_joints is not None
            done_requested = self.predictions[agent][self.done_index] >= args.done_threshold and not self.memory.done[agent]
            color = self.plan.color(agent)
            other = "blue" if color == "red" else "red"
            valid_done_request = (len(inventory[agent][color]) == self.plan.remove(color)
                and not inventory[agent][other]
                and all(balls[name]["speed"] < 0.08 for name in inventory[agent][color])
                and self.clear(agent) and self.memory.owner != agent)
            pending_done = done_requested and valid_done_request
            if done_requested and not valid_done_request:
                # Reject a premature learned DONE signal without freezing the
                # arm that still needs to finish its learned pick/place motion.
                self.interventions["invalid_done_motion_ignored"] += 1
                self.last_reason_codes[agent].append("supervisor:premature_done_signal_rejected")
            if pending_done:
                # A done prediction is a request to validate a stationary,
                # safely parked robot.  Do not execute later motion from the
                # same action chunk before the 15-step physical gate latches.
                # Once memory changes, DualTakingBallsPolicy invalidates the
                # old chunk and obtains a new VLM-authorized button chunk.
                if float(np.linalg.norm(command[:6])) > 1e-5:
                    self.interventions["pending_done_motion_blocks"] += 1
                command[:6] = 0.
                command[6] = self.last_gripper_commands[agent]
                self.last_reason_codes[agent].append("supervisor:pending_done_motor_hold")
            if self.memory.done[agent] and not (button_active and agent == "north"):
                if float(np.linalg.norm(command[:6])) > 1e-5:
                    self.interventions["done_motion_blocks"] += 1
                command[:6] = 0.
                command[6] = self.last_gripper_commands[agent]
                self.last_reason_codes[agent].append("supervisor:post_done_motor_hold")
            if button_active and agent == "south":
                command[:6] = 0.
                command[6] = self.last_gripper_commands[agent]
                self.interventions["button_peer_hold"] += 1
                self.last_reason_codes[agent].append("supervisor:button_peer_forced_hold")
            self.last_gripper_commands[agent] = float(command[6])
            self.states[agent]["phase"] = ("groot_button" if button_active and agent == "north"
                                           else "groot_wait" if self.memory.done[agent] or pending_done
                                           else "groot_transfer")
            action[0, 7*index:7*index+7] = torch.tensor(command, device=self.env.device)
            self.last_supervisor_commands[agent] = command.copy()
        return action, inventory

    def post_step(self):
        balls = self.balls()
        inventory, _ = self.inventory(balls)
        owner = self.memory.owner
        if owner is not None and self.predictions[owner][self.access_index] < 0.5:
            pos = self.tcp(owner)[0][0].cpu().numpy()
            sign = 1 if owner == "north" else -1
            held_clear = all(sign*b["pos"][1] > 0.30 for b in balls.values()
                             if np.linalg.norm(b["pos"]-pos) < 0.12)
            if self.clear(owner) and held_clear:
                self.memory.release(owner, whole_arm_clear=True, carried_ball_clear=True)
                self.log("release", agent=owner)
            else:
                self.interventions["invalid_release"] += 1
                self.last_reason_codes[owner].append("supervisor:invalid_release_signal_rejected")
        for agent in AGENTS:
            if (self.predictions[agent][self.done_index] >= args.done_threshold or agent in getattr(self, "pending_done", set())) and not self.memory.done[agent]:
                color = self.plan.color(agent)
                other = "blue" if color == "red" else "red"
                quota = len(inventory[agent][color]) == self.plan.remove(color) and not inventory[agent][other]
                settled = all(balls[name]["speed"] < 0.08 for name in inventory[agent][color])
                slow = float(self.env.scene[f"robot_{agent}"].data.joint_vel[0].abs().max()) < 0.03
                valid = quota and settled and slow and self.clear(agent) and self.memory.owner != agent
                self.states[agent]["parked_steps"] = self.states[agent]["parked_steps"]+1 if valid else 0
                if self.states[agent]["parked_steps"] >= 15:
                    self.memory.complete(agent, quota_verified=True, safely_parked=True)
                    self.log("done", agent=agent)
                elif not valid:
                    self.interventions["invalid_done"] += 1
                    self.last_reason_codes[agent].append("supervisor:done_physical_gate_rejected")
            elif not self.memory.done[agent]:
                self.states[agent]["parked_steps"] = 0
        requests = [a for a in AGENTS if self.predictions[a][self.access_index] >= 0.5 and self.clear(a)]
        if args.policy_representation == "absolute_joint_10hz" and self.memory.owner is None and not all(self.clear(a) for a in AGENTS):
            requests = []
        old_owner = self.memory.owner
        self.memory.arbitrate(requests)
        if self.memory.owner != old_owner:
            self.log(
                "grant",
                owner=self.memory.owner,
                request_agents=requests,
                access_probabilities={
                    agent: float(self.predictions[agent][self.access_index])
                    for agent in AGENTS
                },
            )


class JointLearnedSupervisor(LearnedSupervisor):
    """Learned absolute joint targets; communication and task verification are shared."""
    def __init__(self, env, plan, output):
        super().__init__(env, plan, output)
        self.joint_hold_targets = {}
        self.pending_done = set()
        self.interventions["peer_wait_holds"] = 0

    def hold_for_peer(self, agent):
        return self.memory.owner is not None and self.memory.owner != agent

    def act(self):
        from isaaclab_tasks.manager_based.vla.groot.TakingBalls.jacobian_utils import link_jacobians_world
        from isaaclab_tasks.manager_based.vla.groot.TakingBalls.joint_control_utils import limit_joint_delta
        inventory = self._prepare_prediction()
        balls = self.balls()
        action = torch.zeros((1, 16), device=self.env.device)
        for index, agent in enumerate(AGENTS):
            robot = self.env.scene[f"robot_{agent}"]
            current = robot.data.joint_pos[0, :7]
            prediction = self.predictions[agent]
            target = torch.as_tensor(prediction[:7], device=self.env.device)
            limits = robot.data.joint_pos_limits[0, :7]
            target = torch.maximum(torch.minimum(target, limits[:, 1]-0.002), limits[:, 0]+0.002)
            delta = limit_joint_delta(target-current)
            target = current+delta
            grip = 1.0 if prediction[7] >= 0 else -1.0
            sign = 1 if agent == "north" else -1
            peer_wait = self.hold_for_peer(agent)
            blocked = False
            if self.memory.owner != agent:
                raw = link_jacobians_world(robot)
                offset = 1 if robot.is_fixed_base else 0
                hand = self.states[agent]["hand"]
                j = raw[hand-offset]
                r = quat_apply(robot.data.body_quat_w[:, hand],
                    torch.tensor([[0., 0., 0.107]], device=self.env.device))[0]
                tcp_j = j[:3]+torch.cross(j[3:].T, r.expand(7, 3), dim=-1).T
                y = sign*float(self.tcp(agent)[0][0, 1])
                next_y = y+sign*float((tcp_j@delta)[1])
                blocked = (y >= 0.30 and next_y < 0.30) or (y < 0.30 and next_y < y-1e-5)
                if self.memory.owner is not None:
                    positions = robot.data.body_pos_w[0, offset:]
                    signed = sign*positions[:, 1]
                    predicted = signed+sign*torch.einsum("bij,j->bi", raw[:, :3], delta)[:, 1]
                    blocked = blocked or bool(torch.any(((signed >= .30)&(predicted < .30)) |
                                                         ((signed < .30)&(predicted < signed-1e-5))))
                if blocked:
                    self.interventions["access_motion_blocks"] += 1
            if peer_wait:
                # Both arms were verified clear before the grant. Preserve the
                # waiting arm and its grip until the peer releases the region.
                # A carried ball can wait outside while the peer withdraws.
                blocked = True
                grip = self.last_gripper_commands[agent]
                self.interventions["peer_wait_holds"] += 1
            color = self.plan.color(agent)
            other = "blue" if color == "red" else "red"
            valid_done_request = (len(inventory[agent][color]) == self.plan.remove(color)
                and not inventory[agent][other] and all(balls[n]["speed"] < .08 for n in inventory[agent][color])
                and self.clear(agent) and self.memory.owner != agent)
            if valid_done_request and prediction[self.done_index] >= args.done_threshold:
                self.pending_done.add(agent)
            if not valid_done_request:
                self.pending_done.discard(agent)
            button_active = self.peer_hold_joints is not None
            done_hold = (self.memory.done[agent] or agent in self.pending_done) and not (button_active and agent == "north")
            if blocked or done_hold:
                target = self.joint_hold_targets.setdefault(agent, current.clone())
                if done_hold:
                    grip = self.last_gripper_commands[agent]
                    self.interventions["done_motion_blocks"] += 1
            else:
                self.joint_hold_targets.pop(agent, None)
            if button_active and agent == "south":
                target = self.peer_hold_joints[:7]
                grip = self.last_gripper_commands[agent]
                self.interventions["button_peer_hold"] += 1
            self.last_gripper_commands[agent] = grip
            self.states[agent]["phase"] = "groot_button" if button_active and agent == "north" else "groot_wait" if done_hold else "groot_transfer"
            action[0, index*8:index*8+7] = target
            action[0, index*8+7] = grip
        return action, inventory


def main():
    args.output.mkdir(parents=True, exist_ok=False)
    task_package = Path(sys.modules[TakingBallsCoordinatedEnvCfg.__module__].__file__).parent
    source_paths = [Path(__file__), *(task_package/name for name in (
        "coordinated_env_cfg.py", "tcp_jacobian_action.py", "jacobian_utils.py", "joint_control_utils.py",
        "task_contract.py", "dual_policy.py"))]
    runtime_sources = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    plan = TaskPlan.from_dict(json.loads(args.plan_json.read_text())) if args.plan_json else TaskPlan(
        args.red_keep, args.blue_keep, args.red_agent)
    cfg = TakingBallsCoordinatedEnvCfg()
    cfg.seed, cfg.coordinated_task, cfg.sim.device = args.seed, True, args.device
    if args.diagnostic_corrected_tcp_ik:
        from isaaclab_tasks.manager_based.vla.groot.TakingBalls.tcp_jacobian_action import TCPJacobianAction
        for agent in AGENTS:
            getattr(cfg.actions, f"{agent}_arm").class_type = TCPJacobianAction
    if args.policy_representation == "absolute_joint_10hz":
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
        for agent in AGENTS:
            setattr(cfg.actions, f"{agent}_arm", JointPositionActionCfg(asset_name=f"robot_{agent}",
                joint_names=[f"panda_joint{i}" for i in range(1, 8)], preserve_order=True,
                scale=1.0, use_default_offset=False))
    if args.enable_cameras:
        cfg.sim.use_fabric = True
        configure_cameras(cfg)
    env = gym.make("TakingBalls-Hybrid-Factory-v0", cfg=cfg).unwrapped
    env.reset()
    if args.diagnostic_bounded_ik:
        from isaaclab_tasks.manager_based.vla.groot.TakingBalls.joint_limit_ik import install
        install(env)
    if args.enable_cameras:
        for name, eye in (("external_north", (-1.85, 0.75, 2.4)), ("external_south", (-1.15, -0.75, 2.4))):
            env.scene[name].set_world_poses_from_view(torch.tensor([eye], device=env.device),
                torch.tensor([[-1.5, 0., 0.65]], device=env.device))
        if args.completion_vlm_endpoint:
            for agent, center, offset in (("north", (-1.08853,.76458,.72), (.40,.29,.93)),
                                           ("south", (-1.93706,-.78760,.72), (-.40,-.29,.93))):
                target = torch.tensor([center], device=env.device)
                eye = target + torch.tensor([offset], device=env.device)
                env.scene[f"destination_{agent}"].set_world_poses_from_view(eye, target)
        for _ in range(5):
            env.sim.render()
            env.scene.update(env.step_dt)
    # The CenterStop scene first conveys the basket into the workspace.
    # Hold both robots, monitor contacts, and ask the VLM only after settling.
    if args.policy_representation == "absolute_joint_10hz":
        hold = torch.zeros((1, 16), device=env.device)
        for index, agent in enumerate(AGENTS):
            hold[:, index*8:index*8+7] = env.scene[f"robot_{agent}"].data.joint_pos[:, :7]
            hold[:, index*8+7] = 1.0
    else:
        hold = torch.zeros((1, 14), device=env.device)
        hold[:, 6] = hold[:, 13] = 1.0
    rail_trace = []
    stable = 0
    for arrival_step in range(1500):
        env.step(hold)
        for name, sensor in env.scene.sensors.items():
            if name.startswith("interarm_"):
                forces = sensor.data.force_matrix_w_history
                if forces is None or not torch.isfinite(forces).all():
                    raise RuntimeError("Invalid interarm sensor during rail arrival")
                if float(forces.norm(dim=-1).max()) > 1e-6:
                    raise RuntimeError("Interarm contact during rail arrival")
        basket = env.scene[_basket_group_member_name(0, 0)]
        stopped = getattr(env, "_basket_center_stop_completed", False) and env._rail_mode == "rail_off"
        settled = all(float(env.scene[_basket_group_member_name(0, i)].data.root_lin_vel_w[0].norm()) < 0.03 for i in range(11))
        stable = stable + 1 if stopped and settled else 0
        rail_trace.append({"step": arrival_step, "x": float(basket.data.root_pos_w[0, 0]),
                           "rail_mode": env._rail_mode, "center_stop": stopped})
        if stable >= 25:
            break
    (args.output / "rail_arrival.json").write_text(json.dumps(rail_trace))
    if stable < 25:
        raise RuntimeError("CenterStop basket failed to arrive and settle within 30 seconds")
    print(f"[takingballs] CenterStop ready after {len(rail_trace)} steps", flush=True)
    if args.vlm_endpoint:
        if not args.instruction:
            raise ValueError("--instruction is required with --vlm_endpoint")
        response = call_vlm(env, "plan_task", instruction=args.instruction)
        (args.output / "vlm_plan.json").write_text(json.dumps(response, indent=2))
        plan = TaskPlan.from_dict(response)
    controller = (JointLearnedSupervisor if args.policy_representation == "absolute_joint_10hz"
                  else LearnedSupervisor if args.controller == "groot" else Expert)
    expert = controller(env, plan, args.output)
    if args.controller == "groot":
        policy_source = Path(inspect.getsourcefile(type(expert.policy))).resolve()
        runtime_sources[str(policy_source)] = hashlib.sha256(policy_source.read_bytes()).hexdigest()
    if args.collision_probe:
        for agent in AGENTS:
            expert.transition(agent, "collision_probe", [-1.49, 0.0, 1.05], True)
    if args.early_button_probe:
        expert.transition("north", "button_above", [-1.82533, 0.66314, 0.85], True)
        expert.transition("south", "probe_hold", expert.tcp("south")[0][0].cpu().numpy(), False)
    writers = {}
    samples = []
    paper_recorder = None
    if args.paper_instrumentation:
        if not args.paper_episode_id or not args.paper_backbone or not args.paper_condition:
            raise ValueError("paper instrumentation requires complete episode metadata")
        if args.controller != "groot" and args.paper_backbone != "preflight_teacher":
            raise ValueError("non-learned instrumentation is reserved for detector preflight")
        tools_path = Path(__file__).resolve().parents[2] / "tools"
        sys.path.insert(0, str(tools_path))
        from takingballs_paper_instrumentation import TakingBallsPaperRecorder
        paper_recorder = TakingBallsPaperRecorder(
            expert, args.output, episode_id=args.paper_episode_id,
            backbone=args.paper_backbone, condition=args.paper_condition,
        )
    if args.record:
        import imageio.v2 as imageio
        for name in ("external_north", "external_south", "north_wrist", "south_wrist"):
            writers[name] = imageio.get_writer(str(args.output / f"{name}.mp4"), fps=50)
    success = False
    inventory = {}
    terminal_success_step = None
    try:
        for step in range(args.smoke_steps or args.max_steps):
            expert.step = step
            if (args.output / "STOP").exists():
                expert.fail("operator_stopped")
                break
            with torch.inference_mode():
                action, inventory = expert.act()
                if paper_recorder is not None:
                    paper_recorder.before_step(action)
                if args.smoke_steps:
                    action.zero_()
                    action[:, 6] = action[:, 13] = 1.
                if args.record:
                    samples.append({"step": step, "memory": expert.observed_memory,
                        "memory_next": expert.memory.observation(),
                        "joints": {a: env.scene[f"robot_{a}"].data.joint_pos[0].cpu().tolist() for a in AGENTS},
                        "action": action[0].cpu().tolist(), "phase": {a: expert.states[a]["phase"] for a in AGENTS},
                        "language": {a: plan.instruction(a, button_authorized=expert.peer_hold_joints is not None) for a in AGENTS},
                        "balls": {name: {"position": ball["pos"].tolist(), "speed": ball["speed"]}
                                  for name, ball in expert.balls().items()},
                        "tcp": {a: expert.tcp(a)[0][0].cpu().tolist() for a in AGENTS}})
                    # Match video to observation_t, before executing action_t.
                    for name, writer in writers.items():
                        writer.append_data(env.scene[name].data.output["rgb"][0, :, :, :3].cpu().numpy())
                env.step(action)
                expert.observe_physics()
                expert.post_step()
                if paper_recorder is not None:
                    paper_recorder.after_step()
                if samples:
                    samples[-1]["memory_next"] = expert.memory.observation()
                    # Preserve the actuator command actually issued by the
                    # teacher (last physics substep), separately from measured q.
                    samples[-1]["joint_position_targets"] = {
                        a: env.scene[f"robot_{a}"].data.joint_pos_target[0].cpu().tolist() for a in AGENTS}
                if expert.failure:
                    break
                if getattr(env, "_takingballs_button_pressed", False):
                    final_balls = expert.balls()
                    inventory, unknown = expert.inventory(final_balls)
                    completed_and_clear = (all(expert.memory.done.values())
                               and expert.counts_match(inventory, unknown)
                               and all(expert.clear(a) for a in AGENTS) and expert.memory.owner is None)
                    # First physical success still requires a settled inventory.
                    # During the teacher-only tail the restarted rail is allowed
                    # to move; conservation, clearance and contact checks remain.
                    success = (completed_and_clear and (terminal_success_step is not None or
                               (expert.stable_steps >= 25 and all(b["speed"] < 0.08 for b in final_balls.values()))))
                    if not success:
                        expert.fail("invalid_state_at_button_press")
                    if not success or args.controller != "expert" or args.teacher_terminal_hold_steps == 0:
                        break
                    if terminal_success_step is None:
                        terminal_success_step = step
                        expert.verified_terminal_hold = True
                        expert.log("teacher_terminal_hold_started", requested_steps=args.teacher_terminal_hold_steps)
                    if step-terminal_success_step >= args.teacher_terminal_hold_steps:
                        break
                if step % 250 == 0:
                    expert.log("progress", phases={a: s["phase"] for a, s in expert.states.items()},
                        inventory=expert.inventory(expert.balls()), stable_steps=expert.stable_steps,
                        ball_speeds={n: b["speed"] for n, b in expert.balls().items()},
                        tcp={a: expert.tcp(a)[0][0].cpu().tolist() for a in AGENTS},
                        policy_predictions=({a: expert.predictions[a].tolist() for a in AGENTS}
                                            if args.controller == "groot" else None),
                        interventions=getattr(expert, "interventions", {}),
                        finger_ball_forces={a: {f: float(env.scene[f"{a}_{f}_ball_contact"].data.force_matrix_w.norm(dim=-1).max())
                            for f in ("left", "right")} for a in AGENTS})
        if expert.failure:
            success = False
        if (success and args.controller == "expert" and args.teacher_terminal_hold_steps > 0
                and (terminal_success_step is None or expert.step-terminal_success_step < args.teacher_terminal_hold_steps)):
            success = False
            expert.fail("teacher_terminal_hold_incomplete")
    except Exception as exc:
        expert.fail(f"runtime_error:{type(exc).__name__}:{exc}")
        (args.output/"exception.txt").write_text(traceback.format_exc())
        raise
    finally:
        for writer in writers.values():
            writer.close()
        if samples:
            (args.output / "samples.json").write_text(json.dumps(samples))
        inventory, unknown = expert.inventory(expert.balls())
        result = {"success": success, "failure": expert.failure or (None if success else "smoke_only" if args.smoke_steps else "timeout"),
                  "steps": expert.step+1, "plan": plan.to_dict(), "seed_argument": requested_seed,
                  "resolved_seed": args.seed,
                  "spawn_seed": env._basket_group_seed_by_index.get(0),
                  "environment": "TakingBalls_CenterStop", "rail_arrival_steps": len(rail_trace),
                  "rail_mode_at_result": env._rail_mode, "center_stop_completed": env._basket_center_stop_completed,
                  "max_interarm_force_n": expert.max_interarm_force, "inventory": inventory,
                  "max_south_joint_motion_during_button_rad": expert.max_peer_hold_motion,
                  "max_button_depth_m": expert.max_button_depth, "unclassified_balls": unknown,
                  "memory": expert.memory.observation(), "button_pressed": getattr(env, "_takingballs_button_pressed", False),
                  "controller": (args.policy_backend_label if args.controller == "groot" else "physical_ik_expert"),
                  "policy_backend": (args.policy_backend_label if args.controller == "groot" else "physical_ik_expert"),
                  "policy_done_source": (args.policy_done_source_label if args.controller == "groot" else None),
                  "shared_learned_controller_mode": ("groot" if args.controller == "groot" else None),
                  "grasp_attachment": False,
                  "diagnostic_bounded_ik": args.diagnostic_bounded_ik}
        result["diagnostic_corrected_tcp_ik"] = args.diagnostic_corrected_tcp_ik
        result["policy_representation"] = args.policy_representation
        result["action_execution_mode"] = args.action_execution_mode if args.controller == "groot" else None
        result["done_probability_threshold"] = args.done_threshold if args.controller == "groot" else None
        result["gripper_policy_output"] = (
            "closed_probability_0_open_1_closed" if args.controller == "groot"
            and args.policy_backend_label == "pi05" else None)
        result["gripper_actuator_conversion"] = (
            "probability_to_signed_command_with_0.45_0.55_hysteresis"
            if args.controller == "groot" and args.policy_backend_label == "pi05" else None)
        result["groot_causal_controls_head"] = (
            bool(getattr(getattr(expert, "policy", None), "causal_controls_verified", False))
            if args.controller == "groot" and args.policy_backend_label == "groot" else None)
        result["policy_checkpoints"] = (
            getattr(getattr(expert, "policy", None), "verified_checkpoints", None)
            if args.controller == "groot" else None)
        result["memory_bank_ablation"] = ("policy_observation_hidden_safety_arbiter_retained"
                                                  if args.memory_bank_off else "enabled")
        result["low_level_arm_controller"] = type(env.action_manager.get_term("north_arm")).__name__
        result["runtime_high_level_ik"] = False if args.controller == "groot" else True
        result["low_level_differential_controller"] = (
            "TCPJacobianAction_DLS" if args.controller == "groot" and args.policy_representation == "cartesian" else None
        )
        result["runtime_source_sha256"] = runtime_sources
        result["supervisor_interventions"] = getattr(expert, "interventions", {})
        # The last recorded sample is observation BEFORE action. Preserve the
        # actual terminal observation so future-joint labels do not stop short.
        result["final_joints"] = {a: env.scene[f"robot_{a}"].data.joint_pos[0].cpu().tolist() for a in AGENTS}
        result["recorded_joint_position_targets"] = bool(samples) and all("joint_position_targets" in row for row in samples)
        result["teacher_terminal_hold_requested_steps"] = args.teacher_terminal_hold_steps if args.controller == "expert" else 0
        result["teacher_terminal_hold_completed_steps"] = expert.step-terminal_success_step if terminal_success_step is not None else 0
        result["verified_task_success_step"] = terminal_success_step if terminal_success_step is not None else expert.step if success else None
        result["completion_source"] = "vlm" if args.vlm_endpoint else "diagnostic_oracle"
        result["coordinator_backend"] = args.coordinator_backend if args.vlm_endpoint else "diagnostic_oracle"
        result["vlm_endpoint"] = args.vlm_endpoint
        result["completion_vlm_endpoint"] = args.completion_vlm_endpoint or args.vlm_endpoint
        result["completion_decision"] = expert.completion_decision
        result["collision_probe"] = args.collision_probe
        result["early_button_probe"] = args.early_button_probe
        if paper_recorder is not None:
            result["paper_instrumentation"] = paper_recorder.finalize(result)
        (args.output / "result.json").write_text(json.dumps(result, indent=2))
        expert.log("result", **result)
        expert.trace.close()
        if args.controller == "groot":
            expert.policy.close()
        env.close()
    return 0 if success or args.smoke_steps and not expert.failure else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        if args.output.exists():
            (args.output/"startup_or_runtime_error.json").write_text(json.dumps({"error":repr(exc),
                "traceback":traceback.format_exc()}, indent=2))
        raise
    finally:
        app.close()
    raise SystemExit(code)
