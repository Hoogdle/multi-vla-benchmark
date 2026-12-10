"""Immutable 10 Hz recorder for native EE desk demonstrations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .task_contract import ACTION_DIM_PER_AGENT, AGENTS, FPS, HOLES, PHASES, SCHEMA


class DeskEpisodeRecorder:
    def __init__(self, output: str | Path, *, spawn_seed: int, episode_id: str, oracle_plan: dict):
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.stream = (self.output / "frames.jsonl").open("x")
        self.videos = {}
        self.frames = 0
        self.previous_control_step = None
        self.phases = set()
        self.closed = False
        self.metadata = {
            "schema": SCHEMA,
            "episode_id": episode_id,
            "spawn_seed": int(spawn_seed),
            "fps": FPS,
            "control_fps": 10,
            "physics_fps": 100,
            "physics_steps_per_action": 10,
            "action_repeat": 1,
            "action_execution": "one_relative_ee_command_per_environment_step",
            "native_ee_execution": True,
            "joint_label_source": None,
            "action_label_source": "executed_relative_ee_command",
            "action_representation": "robot_base_relative_xyz_axis_angle_plus_gripper_READY_10hz",
            "ready_action_semantics": "one_positive_pulse_per_job_before_memory_update_and_insert_grant",
            "ee_controller": "base_task_default_relative_ee_controller",
            "manipulation_control_point": "measured_leg_tip_frame_after_center_grasp",
            "instruction_label_source": "simulator_oracle_plan_compiler",
            "oracle_instruction_timing": "assignment_visible_from_first_inspect_frame",
            "oracle_plan": oracle_plan,
            "vlm_output_in_vla_dataset": False,
            "outbound_in_training": False,
            "success_boundary": "four_insertions_all_robots_clear_then_authorized_physical_button_press",
            "clear_definition": "released_safe_retreat_then_native_ee_return_to_initial_tcp_pose",
            "object_attachment": False,
            "object_pose_replay": False,
            "post_insert_retention": "measured_pose_kinematic_press_fit_latch_after_gripper_release",
            "post_insert_internal_collision": "frame_to_seated_leg_pair_filtered_after_verification",
            "success": False,
        }

    def capture(self, env, motor_command, memory, *, control_step: int, ready_labels: dict[str, bool]) -> None:
        """Capture the command immediately before its 10 Hz environment step."""
        import av

        if self.previous_control_step is not None and control_step - self.previous_control_step != 1:
            raise ValueError("Desk demonstration has a non-10-Hz sample gap")
        self.previous_control_step = int(control_step)
        command = motor_command[0].detach().cpu().numpy()
        if command.shape != (21,) or not np.isfinite(command).all():
            raise ValueError("Expected the base task's 21D native EE command")
        if set(ready_labels) != set(AGENTS) or any(type(value) is not bool for value in ready_labels.values()):
            raise ValueError("READY labels must contain three decoded booleans")

        memory_observation = memory.observation()
        instructions = memory.instructions()
        row = {
            "frame": self.frames,
            "control_step": int(control_step),
            "timestamp": self.frames / FPS,
            "phase": memory.phase,
            "stage_id": memory.stage_id,
            "memory": memory_observation,
            "agents": {},
            "objects": {},
        }
        for index, agent in enumerate(AGENTS):
            robot = env.scene[f"robot_{agent}"]
            offset = index * 7
            policy_action = np.r_[command[offset : offset + 7], float(ready_labels[agent])].astype(np.float32)
            if policy_action.shape != (ACTION_DIM_PER_AGENT,):
                raise AssertionError("Per-agent EE action contract changed")
            row["agents"][agent] = {
                "state": [*map(float, robot.data.joint_pos[0].cpu().numpy()), *memory_observation],
                "joint_velocity_audit_only": robot.data.joint_vel[0].cpu().tolist(),
                "action": policy_action.tolist(),
                "instruction": instructions[agent],
            }
        for member_index in range(5):
            name = f"assembly_000000_member_{member_index:02d}"
            row["objects"]["frame" if member_index == 0 else f"leg_{member_index - 1:02d}"] = (
                env.scene[name].data.root_state_w[0].cpu().tolist()
            )
        row["objects"]["button_press_depth_m"] = float(
            env.scene["rail_button_red"].data.default_root_state[0, 2]
            - env.scene["rail_button_red"].data.root_pos_w[0, 2]
        )

        for name in [*(f"{agent}_wrist" for agent in AGENTS), "external_north", "external_south"]:
            pixels = env.scene[name].data.output["rgb"][0].cpu().numpy()
            if name not in self.videos:
                container = av.open(str(self.output / f"{name}.mp4"), mode="w")
                stream = container.add_stream("libx264", rate=FPS)
                stream.width, stream.height = pixels.shape[1], pixels.shape[0]
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "18", "preset": "fast"}
                self.videos[name] = (container, stream)
            container, stream = self.videos[name]
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = self.frames
            for packet in stream.encode(frame):
                container.mux(packet)

        self.stream.write(json.dumps(row) + "\n")
        self.stream.flush()
        self.frames += 1
        self.phases.add(memory.phase)

    def close(self, result: dict) -> None:
        if self.closed:
            return
        self.closed = True
        self.stream.close()
        for container, stream in self.videos.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        complete = (
            result.get("success") is True
            and set(result.get("inserted_holes", ())) == set(HOLES)
            and result.get("all_robots_clear") is True
            and result.get("button_pressed") is True
            and result.get("outbound_executed") is False
            and all(phase in self.phases for phase in PHASES[:-1])
        )
        hashes = {}
        for path in sorted(self.output.iterdir()):
            if path.is_file():
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.metadata.update(
            frames=self.frames,
            phases=sorted(self.phases),
            result=result,
            success=complete,
            files_sha256=hashes,
        )
        (self.output / "episode.json").write_text(json.dumps(self.metadata, indent=2))
