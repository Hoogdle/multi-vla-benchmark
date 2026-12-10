"""50 Hz native-EE chair recorder with zero-order-held 10 Hz RGB.

VLA frame labels and VLM SFT events are written to separate files. The caller
must provide simulator-oracle plans/decisions; this recorder never invokes a
VLM and therefore cannot contaminate VLA instructions with learned output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .task_contract import (
    ACTION_DIM_PER_AGENT,
    AGENTS,
    CONTROL_FPS,
    FPS,
    LEGS,
    MEMORY_DIM,
    MOTOR_ACTION_DIM_PER_AGENT,
    PLAN_SCHEMA,
    SOCKETS,
    MemoryBank,
    TaskPlan,
)
from .vlm_contract import (
    ASSIGNMENT_CAMERAS,
    COMPLETION_CAMERAS,
    validate_assignment,
    validate_completion,
)


POLICY_CAMERAS = (
    "north_left_wrist",
    "south_left_wrist",
    "south_right_wrist",
    "overhead",
)
COORDINATOR_CAMERAS = (
    "external_north",
    "external_south",
    "assembly_closeup",
)
ALL_CAMERAS = POLICY_CAMERAS + COORDINATOR_CAMERAS
SCHEMA = "chair_native_ee_demonstration_v3"
CAMERA_STRIDE_CONTROL_STEPS = CONTROL_FPS // FPS


class ChairEpisodeRecorder:
    """Write synchronized state/action/language JSONL and RGB streams."""

    def __init__(
        self,
        output: str | Path,
        *,
        spawn_seed: int,
        episode_id: str,
        oracle_plan: TaskPlan,
        video_cameras: tuple[str, ...] = ALL_CAMERAS,
    ) -> None:
        if not video_cameras or not set(video_cameras).issubset(ALL_CAMERAS):
            raise ValueError(f"video_cameras must be a non-empty subset of {ALL_CAMERAS}")
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.stream = (self.output / "frames.jsonl").open("x")
        self.vlm_stream = (self.output / "vlm_sft.jsonl").open("x")
        self.videos = {}
        self.video_cameras = video_cameras
        self.frames = 0
        self.camera_frames = 0
        self.latest_camera_frame = -1
        self.previous_control_step: int | None = None
        self.communication_counts = {
            agent: {"REQUEST": 0, "READY": 0, "DONE": 0} for agent in AGENTS
        }
        self.recorded_vlm_events: set[str] = set()
        self.closed = False
        self.metadata = {
            "schema": SCHEMA,
            "plan_schema": PLAN_SCHEMA,
            "episode_id": str(episode_id),
            "spawn_seed": int(spawn_seed),
            "fps": CONTROL_FPS,
            "dataset_fps": CONTROL_FPS,
            "control_fps": CONTROL_FPS,
            "camera_fps": FPS,
            "camera_stride_control_steps": CAMERA_STRIDE_CONTROL_STEPS,
            "camera_alignment": "latest_frame_zero_order_hold",
            "native_ee_execution": True,
            "motor_action_dim_per_agent": MOTOR_ACTION_DIM_PER_AGENT,
            "policy_action_dim_per_agent": ACTION_DIM_PER_AGENT,
            "action_label_source": "executed_relative_ee_command",
            "action_representation": (
                "robot_base_relative_xyz_axis_angle_plus_gripper_"
                "REQUEST_READY_DONE_50hz"
            ),
            "instruction_label_source": "simulator_oracle_plan_compiler",
            "vlm_training_label_source": "simulator_oracle_scene_state",
            "vlm_output_in_vla_dataset": False,
            "learned_vlm_called_during_collection": False,
            "object_reference_scheme": "unmarked_robot_relative_spatial",
            "visual_leg_markers": False,
            "video_cameras": list(video_cameras),
            "object_attachment": False,
            "object_pose_replay": False,
            "oracle_plan": oracle_plan.to_dict(),
            "success": False,
        }

    @staticmethod
    def _rgb(env, camera: str) -> np.ndarray:
        pixels = env.scene[camera].data.output["rgb"][0, :, :, :3].cpu().numpy()
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"Camera {camera} must provide uint8 HxWx3 RGB")
        return pixels

    def _record_video(self, camera: str, pixels: np.ndarray) -> None:
        import av

        if camera not in self.videos:
            container = av.open(str(self.output / f"{camera}.mp4"), mode="w")
            stream = container.add_stream("libx264", rate=FPS)
            stream.width, stream.height = pixels.shape[1], pixels.shape[0]
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "fast"}
            self.videos[camera] = (container, stream)
        container, stream = self.videos[camera]
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts = self.camera_frames
        for packet in stream.encode(frame):
            container.mux(packet)

    def capture(
        self,
        env,
        motor_command,
        memory: MemoryBank,
        *,
        control_step: int,
        communication_labels: dict[str, tuple[bool, bool, bool]],
        controller_phase: str,
    ) -> None:
        """Store every control command and reference the latest 10 Hz image."""

        if self.previous_control_step is not None and control_step - self.previous_control_step != 1:
            raise ValueError("Chair demonstration has a non-50-Hz control sample gap")
        self.previous_control_step = int(control_step)
        command = motor_command[0].detach().cpu().numpy()
        expected_motor_dim = len(AGENTS) * MOTOR_ACTION_DIM_PER_AGENT
        if command.shape != (expected_motor_dim,) or not np.isfinite(command).all():
            raise ValueError(f"Expected the task's {expected_motor_dim}D native EE motor command")
        if set(communication_labels) != set(AGENTS):
            raise ValueError("Communication labels must contain exactly the three agents")
        for values in communication_labels.values():
            if not isinstance(values, tuple) or len(values) != 3 or any(type(value) is not bool for value in values):
                raise ValueError("Each communication label must be a boolean REQUEST/READY/DONE tuple")

        camera_is_new = self.frames % CAMERA_STRIDE_CONTROL_STEPS == 0
        if camera_is_new:
            self.latest_camera_frame = self.camera_frames
            for camera in self.video_cameras:
                self._record_video(camera, self._rgb(env, camera))
            self.camera_frames += 1
        if self.latest_camera_frame < 0:
            raise AssertionError("The first dataset row must capture an RGB frame")

        memory_observation = memory.observation()
        if len(memory_observation) != MEMORY_DIM:
            raise AssertionError("Memory observation does not match the chair dataset contract")
        instructions = memory.instructions()
        row = {
            "frame": self.frames,
            "control_step": int(control_step),
            "timestamp": self.frames / CONTROL_FPS,
            "camera_frame": self.latest_camera_frame,
            "camera_timestamp": self.latest_camera_frame / FPS,
            "camera_is_new": camera_is_new,
            "controller_phase": str(controller_phase),
            "phase": memory.phase,
            "stage_id": memory.stage_id,
            "memory": memory_observation,
            "memory_snapshot": memory.snapshot(),
            "agents": {},
            "objects": {},
        }
        for index, agent in enumerate(AGENTS):
            robot = env.scene[f"robot_{agent}"]
            start = index * MOTOR_ACTION_DIM_PER_AGENT
            motor = command[start : start + MOTOR_ACTION_DIM_PER_AGENT]
            policy_action = np.r_[motor, np.asarray(communication_labels[agent], dtype=np.float32)]
            if policy_action.shape != (ACTION_DIM_PER_AGENT,):
                raise AssertionError("Per-agent chair action contract changed")
            row["agents"][agent] = {
                "state": [
                    *map(float, robot.data.joint_pos[0].cpu().numpy()),
                    *memory_observation,
                ],
                "joint_velocity_audit_only": robot.data.joint_vel[0].cpu().tolist(),
                "action": policy_action.astype(np.float32).tolist(),
                "instruction": instructions[agent],
                "instruction_source": "simulator_oracle_plan_compiler",
            }
            for label, value in zip(("REQUEST", "READY", "DONE"), communication_labels[agent]):
                self.communication_counts[agent][label] += int(value)
        for member_index in range(4):
            name = f"assembly_000000_member_{member_index:02d}"
            key = "frame" if member_index == 0 else LEGS[member_index - 1]
            row["objects"][key] = env.scene[name].data.root_state_w[0].cpu().tolist()

        self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.stream.flush()
        self.frames += 1

    def record_vlm_event(
        self,
        env,
        *,
        event: str,
        image_frame: int,
        camera_names: tuple[str, ...],
        oracle_target: dict,
    ) -> None:
        """Write one immutable oracle-labelled VLM SFT example."""

        if event not in {"plan_leg_assignments", "plan_completion"}:
            raise ValueError(f"Unknown chair VLM event: {event}")
        if event in self.recorded_vlm_events:
            raise ValueError(f"Chair VLM event {event!r} was already recorded")
        if type(image_frame) is not int or image_frame < 0:
            raise ValueError("VLM event frame must be a nonnegative integer")
        if event == "plan_leg_assignments":
            validate_assignment(oracle_target)
            expected_cameras = ASSIGNMENT_CAMERAS
        else:
            validate_completion(oracle_target)
            expected_cameras = COMPLETION_CAMERAS
        if camera_names != expected_cameras:
            raise ValueError(
                f"{event} requires cameras {expected_cameras}, got {camera_names}"
            )

        from PIL import Image

        event_dir = self.output / "vlm_images" / event
        event_dir.mkdir(parents=True, exist_ok=False)
        image_paths = {}
        for camera in camera_names:
            pixels = self._rgb(env, camera)
            path = event_dir / f"{camera}.png"
            Image.fromarray(pixels).save(path)
            image_paths[camera] = str(path.relative_to(self.output))
        record = {
            "event": event,
            "image_frame": image_frame,
            "images": image_paths,
            "target_source": "simulator_oracle_scene_state",
            "target": oracle_target,
        }
        self.vlm_stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.vlm_stream.flush()
        self.recorded_vlm_events.add(event)

    def close(self, result: dict) -> None:
        if self.closed:
            return
        self.closed = True
        self.stream.close()
        self.vlm_stream.close()
        for container, stream in self.videos.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        complete = (
            result.get("success") is True
            and set(result.get("inserted_sockets", ())) == set(SOCKETS)
            and result.get("all_robots_clear") is True
            and result.get("all_robots_home") is True
            and result.get("button_pressed") is True
            and result.get("outfeed_verified") is True
            and result.get("object_attachment") is False
            and result.get("object_pose_replay") is False
            and self.recorded_vlm_events == {"plan_leg_assignments", "plan_completion"}
            and all(
                self.communication_counts[agent][label] >= CAMERA_STRIDE_CONTROL_STEPS
                for agent in AGENTS
                for label in ("READY", "DONE")
            )
        )
        hashes = {}
        for path in sorted(self.output.rglob("*")):
            if path.is_file() and path.name != "episode.json":
                hashes[str(path.relative_to(self.output))] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.metadata.update(
            frames=self.frames,
            camera_frames=self.camera_frames,
            communication_counts=self.communication_counts,
            recorded_vlm_events=sorted(self.recorded_vlm_events),
            result=result,
            success=bool(complete),
            files_sha256=hashes,
        )
        (self.output / "episode.json").write_text(json.dumps(self.metadata, indent=2))
