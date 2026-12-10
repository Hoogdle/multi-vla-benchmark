"""Run a closed-loop rollout with three or four learned motor policies."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
GROOT = ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot"
sys.path.insert(0, str(GROOT))
from CoverObjects_FourAgents_v2.paths import artifact_path, require_server
from CoverObjects_FourAgents_v2.task_contract import (
    DONE_CANDIDATE_WINDOW_STEPS,
    DONE_CONFIRMATION_REPLANS,
    DONE_RUNTIME_REPLAN_INTERVAL_STEPS,
)

require_server()
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True)
parser.add_argument("--north-left-checkpoint", required=True)
parser.add_argument("--north-right-checkpoint", required=True)
parser.add_argument("--south-left-checkpoint", required=True)
parser.add_argument("--south-right-checkpoint")
parser.add_argument("--north-left-port", type=int, default=19601)
parser.add_argument("--north-right-port", type=int, default=19602)
parser.add_argument("--south-left-port", type=int, default=19603)
parser.add_argument("--south-right-port", type=int, default=19604)
parser.add_argument("--policy-host", default="127.0.0.1")
parser.add_argument("--remote-checkpoint-manifest",
                    help="Server-local manifest for checkpoints hosted on another machine")
parser.add_argument("--shape", choices=("rectangle", "cylinder"), default="cylinder")
parser.add_argument("--backend", choices=("groot", "pi05"), default="groot")
parser.add_argument("--vlm-mode", choices=("on", "off"), default="off")
parser.add_argument("--qwen-endpoint", default="http://127.0.0.1:18932/v1/chat/completions")
parser.add_argument("--qwen-model", default="Qwen/Qwen3-VL-8B-Instruct")
parser.add_argument("--memory-bank-mode", choices=("on", "off"), default="on")
parser.add_argument("--causal-done-head", action="store_true",
                    help="Require causal DONE supervision and three consecutive terminal replans")
parser.add_argument("--joint-motion-done", action="store_true",
                    help="Bind DONE to the same full checkpoint as the learned motion policy")
parser.add_argument("--disable-safety-abort", action="store_true",
                    help="Diagnostic only: record through nonfinger-contact and inactive-team limits")
parser.add_argument("--seed", type=int, default=38701059)
parser.add_argument("--max-policy-frames", type=int, default=6000)
parser.add_argument("--no-video", action="store_true", help="Run physics and write the report without encoding MP4")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.device != "cpu" or not args.enable_cameras:
    parser.error("Hybrid rollout requires CPU physics and --enable_cameras")
if args.max_policy_frames < 10:
    parser.error("At least ten 10 Hz frames are required")
if args.backend == "pi05" and args.causal_done_head and not args.joint_motion_done:
    parser.error("PI0.5 causal DONE must come from its joint motion-and-DONE checkpoint")
output = artifact_path(args.output)
if output.exists():
    parser.error("Use a fresh server output directory")
checkpoint_arguments = {
    "north_left": args.north_left_checkpoint,
    "north_right": args.north_right_checkpoint,
    "south_left": args.south_left_checkpoint,
}
if args.south_right_checkpoint:
    checkpoint_arguments["south_right"] = args.south_right_checkpoint
remote_manifest = None
if args.remote_checkpoint_manifest:
    remote_manifest_path = artifact_path(args.remote_checkpoint_manifest)
    remote_manifest = json.loads(remote_manifest_path.read_text())
    if (remote_manifest.get("schema") != "coverobjects_remote_policy_manifest_v1"
            or remote_manifest.get("backend") != args.backend
            or bool(remote_manifest.get("joint_motion_done", False)) != args.joint_motion_done
            or set(remote_manifest.get("agents", {})) != set(checkpoint_arguments)):
        parser.error("Remote checkpoint manifest does not match backend/agents")
    for agent, value in checkpoint_arguments.items():
        row = remote_manifest["agents"][agent]
        digest = row.get("sha256", "")
        if row.get("checkpoint") != value or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            parser.error(f"Invalid remote checkpoint provenance for {agent}")
        if args.causal_done_head and row.get("causal_done_head") is not True:
            parser.error(f"Remote checkpoint lacks causal DONE provenance for {agent}")
    checkpoints = {agent: Path(value) for agent, value in checkpoint_arguments.items()}
else:
    checkpoints = {agent: artifact_path(value) for agent, value in checkpoint_arguments.items()}
for agent, checkpoint in checkpoints.items():
    if args.backend == "groot":
        valid_owner = checkpoint.parent.name == agent
    else:
        # OpenPI checkpoints are nested as
        # <agent>/checkpoints/<run>/four_agents/<step>.
        parts = checkpoint.parts
        valid_owner = any(
            parts[index] == agent and parts[index + 1] == "checkpoints"
            for index in range(len(parts) - 1)
        )
    valid_payload = bool(remote_manifest) or (
        (checkpoint / "config.json").is_file() if args.backend == "groot" else
        (checkpoint / "params").is_dir() and (checkpoint / "assets").is_dir())
    if not valid_owner or not valid_payload:
        parser.error(f"Invalid {agent} checkpoint: {checkpoint}")
ports = {"north_left": args.north_left_port, "north_right": args.north_right_port,
         "south_left": args.south_left_port}
if "south_right" in checkpoints:
    ports["south_right"] = args.south_right_port
if len(set(ports.values())) != len(ports):
    parser.error("Distinct policy ports are required")

launcher = AppLauncher(args)
import carb
carb.settings.get_settings().set_bool("/physics/updateToUsd", True)


class RolloutLimit(RuntimeError):
    pass


class LearnedPolicy:
    def __init__(self):
        if args.backend == "groot":
            from CoverObjects_FourAgents_v2.four_agent_policy import groot_client_factory
            factory = groot_client_factory
        else:
            client_path = (ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05/"
                           "pi05_inference_client.py")
            spec = importlib.util.spec_from_file_location("coverobjects_pi_rollout_wire", client_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            factory = module.Pi05WebsocketClient
        self.agents = tuple(ports)
        self.executors = {agent: ThreadPoolExecutor(max_workers=1) for agent in self.agents}
        self.clients = {agent: self.executors[agent].submit(
            factory, host=args.policy_host, port=ports[agent]).result()
                        for agent in self.agents}
        for index, agent in enumerate(self.agents):
            if args.backend == "groot":
                if not self.executors[agent].submit(self.clients[agent].ping).result():
                    raise ConnectionError(f"{agent} GR00T server is unavailable")
                self.executors[agent].submit(self.clients[agent].set_policy_seed, 4200 + index).result()
            else:
                expected = {"task": "CoverObjects_FourAgents_v2", "agent": agent,
                            "action_dim": 10, "state_dim": 26,
                            "action_space": "relative_ee_cartesian_axis_angle_10hz", "runtime_ik": True}
                if any(self.clients[agent].metadata.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Wrong {agent} PI0.5 server metadata")
        # This adapter is called once per 10 Hz dataset frame.  The training
        # delta indices are [-1, 0], so retain exactly the previous and current
        # frame.  FourAgentPolicy runs at 50 Hz and therefore uses six samples
        # to span the same 0.1 s; copying that buffer length here would send
        # [t-5, t] at 10 Hz and create a 0.5 s train/runtime mismatch.
        self.history = {agent: deque(maxlen=2) for agent in self.agents}
        self.chunks = None
        self.context = None
        self.offset = 0
        self.call_index = 0
        self.replanned_agents = set()
        self.instruction_context = {}
        self.executed_action_stats = {
            agent: {"count": 0, "sum": np.zeros(10, dtype=np.float64),
                    "sum_sq": np.zeros(10, dtype=np.float64),
                    "minimum": np.full(10, np.inf, dtype=np.float64),
                    "maximum": np.full(10, -np.inf, dtype=np.float64),
                    "first_actions": []}
            for agent in self.agents
        }

    def select(self, env, memory):
        from CoverObjects_FourAgents_v2.task_contract import ACTION_HORIZON
        active_agents = tuple(agent for agent in self.agents if agent in memory.active_agents)
        if not active_agents:
            self.chunks, self.context, self.offset = None, None, 0
            self.replanned_agents = set()
            return {}
        context = (memory.episode_id, memory.stage_id, *memory.observation(),
                   *(memory.instructions()[agent] for agent in active_agents))
        if self.context is not None and context[:2] != self.context[:2]:
            self.history = {agent: deque(maxlen=2) for agent in self.agents}
        instructions = memory.instructions()
        images = {name: env.scene[name].data.output["rgb"][0].cpu().numpy()
                  for name in ("external_north", "external_south")}
        for agent in active_agents:
            robot = env.scene[f"robot_{agent}"]
            joints = robot.data.joint_pos[0].cpu().numpy().astype(np.float32)
            state = np.asarray([*joints, *memory.observation()], dtype=np.float32)
            if state.shape != (26,) or not np.isfinite(state).all():
                raise ValueError(f"Invalid policy state for {agent}")
            self.history[agent].append(state)
        replanned = (self.chunks is None
                     or self.offset >= DONE_RUNTIME_REPLAN_INTERVAL_STEPS
                     or context != self.context)
        self.replanned_agents = set(active_agents) if replanned else set()
        if replanned:
            chunks = {}
            requests = {}
            for agent in active_agents:
                self.instruction_context[agent] = {
                    "episode_id": memory.episode_id, "stage_id": memory.stage_id,
                    "phase": memory.phase,
                    "instruction_id": f"{memory.episode_id}:{memory.stage_id}:{memory.phase}:{agent}",
                    "text_sha256": hashlib.sha256(instructions[agent].encode()).hexdigest(),
                }
                states = np.stack((self.history[agent][0], self.history[agent][-1]))
                if args.backend == "groot":
                    request = {
                        "state.arm_joints": states[:, :7],
                        "state.gripper_joints": states[:, 7:9],
                        "state.shared_memory": states[:, 9:],
                        "annotation.human.action.task_description": [instructions[agent]],
                    }
                else:
                    request = {"observation/state": states[-1], "prompt": instructions[agent],
                               "__policy_seed__": np.int64(4200 + self.agents.index(agent)),
                               "__policy_call_index__": np.int64(self.call_index)}
                sources = {"own_wrist": f"{agent}_wrist", "external_north": "external_north",
                           "external_south": "external_south"}
                for key, source in sources.items():
                    pixels = (env.scene[source].data.output["rgb"][0].cpu().numpy()
                              if source.endswith("_wrist") else images[source])
                    resized = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))
                    request[("video." if args.backend == "groot" else "observation/") + key] = (
                        resized[None] if args.backend == "groot" else resized)
                requests[agent] = request
            futures = {agent: self.executors[agent].submit(
                self.clients[agent].get_action if args.backend == "groot" else self.clients[agent].infer,
                requests[agent]) for agent in active_agents}
            for agent in active_agents:
                if args.backend == "groot":
                    response = futures[agent].result()
                    parts = [("cartesian_translation", 3), ("cartesian_rotation", 3),
                             ("gripper", 1), ("ready", 1),
                             ("clear", 1), ("done", 1)]
                    values = [np.asarray(response[f"action.{key}"], dtype=np.float32)
                              for key, _ in parts]
                    if any(value.shape != (ACTION_HORIZON, width)
                           for value, (_, width) in zip(values, parts)):
                        raise ValueError(f"Invalid GR00T response for {agent}")
                    chunk = np.concatenate(values, axis=-1)
                else:
                    chunk = np.asarray(futures[agent].result()["actions"], dtype=np.float32)
                    if chunk.shape != (ACTION_HORIZON, 10):
                        raise ValueError(f"Invalid PI0.5 response for {agent}: {chunk.shape}")
                if not np.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite GR00T action for {agent}")
                chunks[agent] = chunk
            self.chunks, self.context, self.offset = chunks, context, 0
            self.call_index += 1
        result = {agent: self.chunks[agent][self.offset].copy() for agent in active_agents}
        for agent, action in result.items():
            stats = self.executed_action_stats[agent]
            value = np.asarray(action, dtype=np.float64)
            stats["count"] += 1
            stats["sum"] += value
            stats["sum_sq"] += value * value
            stats["minimum"] = np.minimum(stats["minimum"], value)
            stats["maximum"] = np.maximum(stats["maximum"], value)
            if len(stats["first_actions"]) < 16:
                stats["first_actions"].append(value.tolist())
        self.offset += 1
        return result

    def diagnostics(self):
        result = {}
        for agent, stats in self.executed_action_stats.items():
            count = stats["count"]
            if not count:
                result[agent] = {"executed_count": 0, "first_actions": []}
                continue
            mean = stats["sum"] / count
            variance = np.maximum(stats["sum_sq"] / count - mean * mean, 0.)
            result[agent] = {
                "executed_count": count,
                "mean": mean.tolist(),
                "std": np.sqrt(variance).tolist(),
                "minimum": stats["minimum"].tolist(),
                "maximum": stats["maximum"].tolist(),
                "first_actions": stats["first_actions"],
                "raw_translation_norm_max": float(max(
                    np.linalg.norm(row[:3]) for row in stats["first_actions"])),
                "raw_rotation_norm_max": float(max(
                    np.linalg.norm(row[3:6]) for row in stats["first_actions"])),
            }
        return result

    def close(self):
        try:
            for agent, client in self.clients.items():
                self.executors[agent].submit(client.close).result()
        finally:
            for executor in self.executors.values():
                executor.shutdown(wait=True, cancel_futures=True)


class DeterministicBoundary:
    """VLM-off boundary for this motor-policy diagnostic only."""
    last_audit = None

    def decide(self, images, memory, **kwargs):
        evidence = {key: "unknown" for key in
                    ("matching_shapes", "object_centered", "object_stable", "south_clear",
                     "cover_seated", "all_clear")}
        if memory.phase == "inspect":
            evidence["matching_shapes"] = True
            shapes = {"object_shape": args.shape, "cover_shape": args.shape}
        else:
            shapes = {"object_shape": "unknown", "cover_shape": "unknown"}
            if memory.phase == "verify_object":
                evidence.update(object_centered=True, object_stable=True, south_clear=True)
            elif memory.phase == "verify_cover":
                evidence.update(cover_seated=True, all_clear=True)
        return {"schema": "coverobjects_four_v1", "stage_id": memory.stage_id,
                **shapes, "evidence": evidence, "decision": "approve",
                "reason": "VLM-off deterministic boundary for hybrid motor rollout"}


def main():
    import av
    import gymnasium as gym
    import torch
    from PIL import ImageDraw, ImageFont
    import isaaclab_tasks
    from CoverObjects_FourAgents_v2.coordinated_env_cfg import make_env_cfg, position_external_cameras
    from CoverObjects_FourAgents_v2.physical_teacher import JointTeacher
    from CoverObjects_FourAgents_v2.task_contract import AGENTS

    episode_seconds = max(660., args.max_policy_frames / 10. + 30.)
    cfg = make_env_cfg(args.shape, args.seed, cameras=True, episode_seconds=episode_seconds,
                       stable_feed=True, north_arm_stiffness=1000.)
    cfg.sim.device, cfg.sim.render_interval = "cpu", 10
    cfg.scene.external_south.width = cfg.scene.external_south.height = 896
    env = gym.make("CoverObjectsFour-Hybrid-Factory-v0", cfg=cfg).unwrapped
    output.mkdir(parents=True)
    video_path = output / "hybrid_closed_loop.mp4"
    report = {
        "schema": "coverobjects_hybrid_closed_loop_v2",
        "shape": args.shape, "seed": args.seed, "frames": 0, "fps": 10,
        "backend": args.backend, "learned_agents": list(checkpoints),
        "expert_agents": [agent for agent in AGENTS if agent not in checkpoints],
        "vlm": args.vlm_mode == "on", "memory_bank": args.memory_bank_mode == "on",
        "ablation_cell": f"vlm_{args.vlm_mode}__memory_{args.memory_bank_mode}",
        "teacher_forced": False,
        "policy_actions_drive_physics": True, "checkpoints": {k: str(v) for k, v in checkpoints.items()},
        "policy_host": args.policy_host, "remote_policy_servers": bool(remote_manifest),
        "ee_runtime_controller": "direct_tcp_dls_damping_0.025_without_teacher_gain",
        "checkpoint_sha256": ({agent: remote_manifest["agents"][agent]["sha256"] for agent in checkpoints}
                              if remote_manifest else {
            agent: (hashlib.sha256((path / "model.safetensors.index.json").read_bytes()).hexdigest()
                    if (path / "model.safetensors.index.json").is_file() else None)
            for agent, path in checkpoints.items()}),
        "completed": False, "task_success": False, "command_clamps": 0,
        "memory_gated_inactive_steps": 0,
        "supervisory_active_team_schedule": "fixed_phase_schedule_in_all_ablation_cells",
        "memory_ablation_definition": (
            "shared 17D coordination-state input plus READY/CLEAR/DONE publication and barriers"
            if args.memory_bank_mode == "on" else
            "shared 17D coordination-state input zeroed and READY/CLEAR/DONE publication/barriers disabled; fixed phase active-team schedule retained"),
        "safety_abort_disabled": args.disable_safety_abort,
        "learned_done_required": True,
        "causal_done_head": args.causal_done_head,
        "joint_motion_done": args.joint_motion_done,
        "done_threshold": 0.5,
        "done_required_consecutive_replans": (
            DONE_CONFIRMATION_REPLANS if args.causal_done_head else 1),
        "done_replan_interval_steps": DONE_RUNTIME_REPLAN_INTERVAL_STEPS,
        "done_candidate_window_steps": DONE_CANDIDATE_WINDOW_STEPS,
        "forced_learned_done_publications": 0,
        "premature_done_ignored": {agent: 0 for agent in checkpoints},
        "done_replan_streak_max": {agent: 0 for agent in checkpoints},
        "terminal_max_joint_drift_rad": {agent: 0.0 for agent in checkpoints},
        "ready_message_wait_frames": {"object_transfer": 0, "cover_assembly": 0},
        "terminal_message_wait_frames": {"object_transfer": 0, "cover_assembly": 0},
        "inactive_hold_checks": {agent: 0 for agent in AGENTS},
        "inactive_hold_violation_frames": {agent: 0 for agent in AGENTS},
        "peer_workspace_intrusion_frames": {agent: 0 for agent in AGENTS},
        "shared_workspace_aabb_m": {"x": [-2.20, -1.25], "y": [-0.45, 0.45],
                                    "z": [0.75, 1.65]},
    }
    teacher = policy = container = stream = None
    last_actions = {}
    try:
        env.reset()
        position_external_cameras(env)
        teacher = JointTeacher(env, output)
        teacher.disable_safety_abort = args.disable_safety_abort
        teacher.memory_bank_enabled = args.memory_bank_mode == "on"
        teacher.cylinder_left_wrist_margin = True
        teacher.cylinder_right_shoulder_margin = True
        teacher.cylinder_pose_feedback = True
        teacher.cylinder_right_carry_pitch = 15.
        teacher.cylinder_cover_left_reachability = True
        policy = LearnedPolicy()
        # Enrich evaluator telemetry only.  The teacher/controller path and
        # every action remain unchanged.
        original_log = teacher.log

        def diagnostic_log(event, **values):
            memory = teacher.memory
            supervisor_phase = memory.phase if memory is not None else "scene_initialization"
            active = list(memory.active_agents) if memory is not None else []
            values.setdefault("supervisor_phase", supervisor_phase)
            values.setdefault("instruction_phase", supervisor_phase)
            values.setdefault("spawned_shape", args.shape)
            values.setdefault("instruction_ids", {
                agent: f"{memory.episode_id}:{memory.stage_id}:{supervisor_phase}:{agent}"
                for agent in active} if memory is not None else {})
            values.setdefault("actual_policy_instruction_context",
                              dict(policy.instruction_context) if policy is not None else {})
            values.setdefault("memory_state", ({
                "enabled": memory.enabled, "stage_id": memory.stage_id,
                "ready": memory.ready.copy(), "clear": memory.clear.copy(),
                "done": memory.done.copy(), "object_approved": memory.object_approved,
                "dispatch_approved": memory.dispatch_approved,
            } if memory is not None else {}))
            return original_log(event, **values)

        teacher.log = diagnostic_log
        if not args.no_video:
            font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
            regular = ImageFont.truetype(font_path, 18)
            small = ImageFont.truetype(font_path, 15)
            bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
            container = av.open(str(video_path), "w", options={"movflags": "+faststart"})
            stream = container.add_stream("libx264", rate=10)
            stream.width, stream.height, stream.pix_fmt = 1280, 896, "yuv420p"
            stream.options = {"crf": "19", "preset": "fast"}
        original_tick = teacher.tick
        original_signal_ready = teacher.signal_ready
        original_finish_team = teacher.finish_team
        learned_done_gate_open = False
        done_replan_streak = {agent: 0 for agent in checkpoints}
        last_memory_bits = None
        last_contact_state = {}
        last_workspace_state = dict.fromkeys(AGENTS, False)

        def render_frame():
            if args.no_video:
                report["frames"] += 1
                if report["frames"] % 50 == 0:
                    phase = teacher.memory.phase if teacher.memory is not None else "warmup"
                    print(json.dumps({"frame": report["frames"], "phase": phase}), flush=True)
                if report["frames"] >= args.max_policy_frames:
                    raise RolloutLimit("Configured diagnostic frame limit reached")
                return
            pixels = env.scene["external_south"].data.output["rgb"][0].cpu().numpy()
            canvas = Image.new("RGB", (1280, 896), (17, 21, 28))
            canvas.paste(Image.fromarray(pixels), (0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, 896, 66), fill=(10, 14, 20))
            phase = teacher.memory.phase if teacher.memory is not None else "warmup"
            policy_name = "GR00T" if args.backend == "groot" else "PI0.5"
            assignment = (f"{len(checkpoints)}× {policy_name} policy"
                          if len(checkpoints) == len(AGENTS) else
                          f"{len(checkpoints)}× {policy_name} + {len(AGENTS)-len(checkpoints)}× expert")
            draw.text((16, 8), f"CLOSED LOOP | {assignment}",
                      font=bold, fill=(245, 247, 250))
            draw.text((16, 39), f"{report['frames']/10:.1f}s  phase: {phase}  VLM: {args.vlm_mode.upper()}  memory: {args.memory_bank_mode.upper()}",
                      font=small, fill=(145, 225, 195))
            draw.text((916, 20), "Controller assignment", font=bold, fill=(245, 247, 250))
            y = 62
            for agent in AGENTS:
                learned = agent in checkpoints
                draw.text((916, y), f"{agent}: {'GR00T policy' if learned else 'IK expert'}",
                          font=regular, fill=(105, 205, 250) if learned else (255, 190, 105))
                y += 31
            draw.text((916, y + 14), "Latest policy outputs", font=bold, fill=(245, 247, 250))
            y += 54
            for agent in checkpoints:
                action = last_actions.get(agent)
                if action is None:
                    text = f"{agent}: waiting"
                else:
                    text = (f"{agent}: grip {action[6]:+.2f}  "
                            f"R/C/D {int(action[7]>.5)}/{int(action[8]>.5)}/{int(action[9]>.5)}")
                draw.text((916, y), text, font=small, fill=(195, 203, 215))
                y += 28
            draw.text((916, 760), "Learned commands directly drive", font=small, fill=(255, 190, 105))
            draw.text((916, 782), f"{len(checkpoints)} policy-controlled robots.", font=small, fill=(255, 190, 105))
            draw.text((916, 826), f"VLM {args.vlm_mode} | memory {args.memory_bank_mode}",
                      font=small, fill=(170, 178, 190))
            frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
            frame.pts = report["frames"]
            for packet in stream.encode(frame):
                container.mux(packet)
            report["frames"] += 1
            if report["frames"] % 50 == 0:
                print(json.dumps({"frame": report["frames"], "phase": phase}), flush=True)
            if report["frames"] >= args.max_policy_frames:
                raise RolloutLimit("Configured diagnostic frame limit reached")

        def hybrid_tick(targets=None, *, steps=5):
            nonlocal last_memory_bits, last_contact_state, last_workspace_state
            if steps % 5:
                raise ValueError("Hybrid steps must align to 10 Hz")
            targets = targets or {}
            for _ in range(steps // 5):
                if teacher.memory is not None and not teacher.cover_policy_warmup_active:
                    actions = policy.select(env, teacher.memory)
                    last_actions.clear()
                    last_actions.update(actions)
                    for agent in checkpoints:
                        if agent not in teacher.memory.active_agents:
                            index = AGENTS.index(agent)
                            robot = env.scene[f"robot_{agent}"]
                            joint_ids = teacher.joints[agent]
                            teacher.command[0, 8 * index:8 * index + 7] = robot.data.joint_pos[0, joint_ids]
                            report["memory_gated_inactive_steps"] += 1
                    for agent, action in actions.items():
                        index = AGENTS.index(agent)
                        robot = env.scene[f"robot_{agent}"]
                        joint_ids = teacher.joints[agent]
                        current = robot.data.joint_pos[0, joint_ids]
                        limits = robot.data.soft_joint_pos_limits[0, joint_ids]
                        from CoverObjects_FourAgents_v2.ee_delta import apply_ee_delta_world
                        tcp_position, tcp_quaternion = teacher.tcp(agent)
                        target_position, target_quaternion = apply_ee_delta_world(
                            tcp_position[0].cpu().numpy(), tcp_quaternion[0].cpu().numpy(),
                            robot.data.root_quat_w[0].cpu().numpy(), action[:6])
                        desired = teacher.solve_relative_ee_action(
                            agent, target_position, target_quaternion, max_joint_step=.04)
                        bounded = torch.maximum(torch.minimum(desired, limits[:, 1] - .025), limits[:, 0] + .025)
                        report["command_clamps"] += int(not torch.equal(desired, bounded))
                        teacher.command[0, 8 * index:8 * index + 7] = bounded
                        teacher.command[0, 8 * index + 7] = float(np.clip(action[6], -1., 1.))
                        if teacher.memory.enabled:
                            ready, clear, done = tuple(bool(value > .5) for value in action[7:10])
                            if done and not learned_done_gate_open:
                                report["premature_done_ignored"][agent] += 1
                                done = False
                            if args.causal_done_head:
                                if agent in policy.replanned_agents:
                                    done_replan_streak[agent] = (
                                        done_replan_streak[agent] + 1 if done else 0)
                                    report["done_replan_streak_max"][agent] = max(
                                        report["done_replan_streak_max"][agent],
                                        done_replan_streak[agent])
                                done = done_replan_streak[agent] >= DONE_CONFIRMATION_REPLANS
                            teacher.candidates[agent] = (ready, clear, done)
                elif teacher.memory is not None:
                    # The expert demonstrations contain a 2 s physics-settle
                    # interval here, but it is intentionally absent from the
                    # policy dataset.  Hold learned robots and do not advance
                    # policy history/chunks during that interval.
                    last_actions.clear()
                    for agent in checkpoints:
                        index = AGENTS.index(agent)
                        robot = env.scene[f"robot_{agent}"]
                        teacher.command[0, 8 * index:8 * index + 7] = robot.data.joint_pos[0, teacher.joints[agent]]
                        report["memory_gated_inactive_steps"] += 1
                expert_targets = {agent: target for agent, target in targets.items()
                                  if agent not in checkpoints}
                original_tick(expert_targets, steps=5)
                if teacher.memory is not None:
                    current_bits = {
                        agent: {"ready": bool(teacher.memory.ready[agent]),
                                "clear": bool(teacher.memory.clear[agent]),
                                "done": bool(teacher.memory.done[agent])}
                        for agent in AGENTS}
                    if last_memory_bits is None:
                        last_memory_bits = current_bits
                    else:
                        for agent in AGENTS:
                            if current_bits[agent] != last_memory_bits[agent]:
                                teacher.log("communication_candidate_changed", agent=agent,
                                            previous=last_memory_bits[agent],
                                            current=current_bits[agent])
                        last_memory_bits = current_bits
                    active = set(teacher.memory.active_agents)
                    for agent in AGENTS:
                        if agent in active:
                            continue
                        robot = env.scene[f"robot_{agent}"]
                        joints = robot.data.joint_pos[0, teacher.joints[agent]]
                        command = teacher.command[0, 8 * AGENTS.index(agent):8 * AGENTS.index(agent) + 7]
                        hold_error = float((joints - command).abs().max())
                        report["inactive_hold_checks"][agent] += 1
                        report["inactive_hold_violation_frames"][agent] += int(hold_error > .04)
                        tcp = teacher.tcp(agent)[0][0].cpu().numpy()
                        intrusion = bool(-2.20 <= tcp[0] <= -1.25 and abs(tcp[1]) <= .45
                                         and .75 <= tcp[2] <= 1.65)
                        report["peer_workspace_intrusion_frames"][agent] += int(intrusion)
                        if intrusion != last_workspace_state[agent]:
                            teacher.log("peer_workspace_intrusion_started" if intrusion
                                        else "peer_workspace_intrusion_ended",
                                        agent=agent, tcp_m=tcp.tolist(),
                                        workspace_aabb_m=report["shared_workspace_aabb_m"],
                                        hold_error_rad=hold_error)
                        last_workspace_state[agent] = intrusion
                    cargo_name = ("object" if teacher.memory.phase == "object_transfer" else
                                  "cover" if teacher.memory.phase == "cover_assembly" else None)
                    if cargo_name:
                        cargo_path = f"/{cargo_name.capitalize()}"
                        cargo_position = env.scene[cargo_name].data.root_pos_w[0].cpu().numpy()
                        for agent in active:
                            token = "/Robot" + "".join(part.capitalize() for part in agent.split("_")) + "/"
                            matching = [value for value in teacher.current_contact_pairs.values()
                                        if value["step"] >= teacher.step - 5
                                        and value["force_n"] > .2
                                        and any(token in actor for actor in value["actors"])
                                        and any(actor.endswith(cargo_path) for actor in value["actors"])]
                            force = max((float(value["force_n"]) for value in matching), default=0.)
                            present = bool(matching)
                            key = (teacher.memory.stage_id, agent, cargo_name)
                            previous = last_contact_state.get(key)
                            if previous is not None and present != previous["present"]:
                                if cargo_name == "object":
                                    physical_phase = ("object_transport" if abs(cargo_position[1]) < .25
                                                      else "object_lift" if cargo_position[2] > .85
                                                      else "object_grasp")
                                else:
                                    physical_phase = ("cover_alignment" if abs(cargo_position[1]) < .25
                                                      else "cover_lift" if cargo_position[2] > .85
                                                      else "cover_grasp")
                                teacher.log("physical_contact_established" if present
                                            else "physical_contact_lost", agent=agent,
                                            physical_phase=physical_phase,
                                            target_object=cargo_name, contact_force_n=force,
                                            previous_contact_force_n=previous["force_n"],
                                            cargo_position_m=cargo_position.tolist())
                            last_contact_state[key] = {"present": present, "force_n": force}
                render_frame()

        def learned_signal_ready(team, targets):
            """Wait for learned READY instead of judging it after one 10 Hz frame."""
            if teacher.memory is None or not teacher.memory.enabled:
                return original_signal_ready(team, targets)
            learned = tuple(agent for agent in team if agent in checkpoints)
            if not learned:
                return original_signal_ready(team, targets)
            for agent in team:
                if agent not in checkpoints:
                    teacher.candidates[agent] = (True, False, False)
            phase = teacher.memory.phase
            # READY is asynchronous communication.  Give the policies the same
            # bounded 20 s window used for terminal DONE rather than requiring
            # it in the first frame after the scripted approach endpoint.
            for waited in range(200):
                teacher.tick(targets)
                report["ready_message_wait_frames"][phase] = waited + 1
                if all(teacher.memory.ready[agent] for agent in team):
                    teacher.log("ready_barrier", team=list(team),
                                stage_id=teacher.memory.stage_id,
                                waited_frames=waited + 1)
                    return
            missing = {agent: bool(teacher.memory.ready[agent]) for agent in team}
            raise RuntimeError(f"learned READY communication timeout: {missing}")

        def learned_finish_team(team):
            """Require learned communication after the physical phase endpoint."""
            nonlocal learned_done_gate_open
            if teacher.memory is None or not teacher.memory.enabled:
                phase = teacher.memory.phase if teacher.memory is not None else None
                result = original_finish_team(team)
                teacher.log("terminal_barrier_complete", team=list(team),
                            supervisor_phase=phase, instruction_phase=phase,
                            memory_bank_disabled=True,
                            waited_frames=0)
                return result
            learned = tuple(agent for agent in team if agent in checkpoints)
            if not learned:
                phase = teacher.memory.phase
                result = original_finish_team(team)
                teacher.log("terminal_barrier_complete", team=list(team),
                            supervisor_phase=phase, instruction_phase=phase,
                            expert_team=True,
                            waited_frames=0)
                return result
            experts = tuple(agent for agent in team if agent not in checkpoints)
            for agent in experts:
                teacher.candidates[agent] = (True, True, True)
            phase = teacher.memory.phase
            for agent in learned:
                done_replan_streak[agent] = 0
            terminal_joints = {
                agent: env.scene[f"robot_{agent}"].data.joint_pos[
                    0, teacher.joints[agent]].clone() for agent in learned}
            terminal_object_position = env.scene["object"].data.root_pos_w[0].clone()
            terminal_cover_position = env.scene["cover"].data.root_pos_w[0].clone()
            learned_done_gate_open = True
            try:
                # The phase-specific physical teacher has already verified its
                # placement/seating and retreat endpoint before calling this
                # function. Give the policy 20 seconds to publish its own
                # terminal communication in that causal state.
                for waited in range(200):
                    teacher.tick()
                    report["terminal_message_wait_frames"][phase] = waited + 1
                    for agent in learned:
                        current = env.scene[f"robot_{agent}"].data.joint_pos[
                            0, teacher.joints[agent]]
                        drift = float((current - terminal_joints[agent]).abs().max())
                        report["terminal_max_joint_drift_rad"][agent] = max(
                            report["terminal_max_joint_drift_rad"][agent], drift)
                        if drift > 0.04:
                            raise RuntimeError(
                                f"learned terminal motion left the verified clear pose: "
                                f"{agent} drift={drift:.6f} rad")
                    object_drift = float((env.scene["object"].data.root_pos_w[0]
                                          - terminal_object_position).norm())
                    cover_drift = float((env.scene["cover"].data.root_pos_w[0]
                                         - terminal_cover_position).norm())
                    if object_drift > 0.02 or cover_drift > 0.02:
                        raise RuntimeError(
                            "cargo moved after the physical endpoint while awaiting learned DONE: "
                            f"object={object_drift:.6f}m cover={cover_drift:.6f}m")
                    if all(teacher.memory.ready[a] and teacher.memory.clear[a]
                           and teacher.memory.done[a] for a in team):
                        teacher.log("terminal_barrier_complete", team=list(team),
                                    waited_frames=waited + 1,
                                    stage_id=teacher.memory.stage_id)
                        if not teacher.memory.request_verification():
                            raise RuntimeError("complete learned messages failed verification")
                        teacher.candidates = {
                            agent: (False, teacher.memory.clear[agent], False) for agent in AGENTS}
                        return
                missing = {
                    agent: {"ready": teacher.memory.ready[agent],
                            "clear": teacher.memory.clear[agent],
                            "done": teacher.memory.done[agent]}
                    for agent in team
                }
                raise RuntimeError(f"learned terminal communication timeout: {missing}")
            finally:
                learned_done_gate_open = False

        teacher.tick = hybrid_tick
        teacher.signal_ready = learned_signal_ready
        teacher.finish_team = learned_finish_team
        if args.vlm_mode == "on":
            from CoverObjects_FourAgents_v2.qwen_coordinator import QwenCoordinator
            coordinator = QwenCoordinator(args.qwen_endpoint, args.qwen_model)
        else:
            coordinator = DeterministicBoundary()
        result = teacher.full_task(coordinator, episode_id=99000001)
        report.update(completed=True, task_success=bool(result.get("success")), result=result)
    except RolloutLimit as error:
        report.update(stopped_at_frame_limit=True, stop_reason=str(error))
    except Exception as error:
        import traceback
        report.update(failure=str(error), traceback=traceback.format_exc())
    finally:
        if container is not None:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        if teacher is not None:
            try:
                report["final_state"] = teacher.observation()
            finally:
                teacher.close()
        if policy is not None:
            report["policy_action_diagnostics"] = policy.diagnostics()
            policy.close()
        report["supervisor_held_inactive_steps"] = report["memory_gated_inactive_steps"]
        report["video_sha256"] = hashlib.sha256(video_path.read_bytes()).hexdigest() if video_path.is_file() else None
        report_path = output / "hybrid_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        try:
            from CoverObjects_FourAgents_v2.phase_diagnostics import diagnose_episode
            diagnosis = diagnose_episode(output, report)
            report["diagnostic_artifacts"] = {
                "events": str(output / "events.jsonl"),
                "episode_diagnosis": str(output / "episode_diagnosis.json"),
                "phase_contract": str(output / "phase_contract.json"),
            }
            report["diagnostic_full_task_success"] = diagnosis["full_task_success"]
        except Exception as error:
            import traceback
            report["diagnostics_failure"] = str(error)
            report["diagnostics_traceback"] = traceback.format_exc()
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        env.close()
    print(json.dumps({k: v for k, v in report.items() if k not in ("final_state", "traceback")}), flush=True)
    return (report["frames"] > 0 and "failure" not in report
            and "diagnostics_failure" not in report
            and (args.no_video or video_path.is_file()))


if __name__ == "__main__":
    try:
        rendered = main()
    finally:
        launcher.app.close()
    raise SystemExit(0 if rendered else 2)
