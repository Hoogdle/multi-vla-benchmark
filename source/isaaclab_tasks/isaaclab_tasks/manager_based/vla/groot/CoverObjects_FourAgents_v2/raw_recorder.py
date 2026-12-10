"""Synchronized server-only demonstrations at the policy's actual 10 Hz."""
import hashlib
import json
from pathlib import Path
import numpy as np

from .paths import artifact_path
from .task_contract import AGENTS, FPS, SCHEMA, PHASES


class JointEpisodeRecorder:
    def __init__(self, output, *, shape, spawn_seed, episode_id, native_ee=False):
        self.output = artifact_path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.native_ee = bool(native_ee)
        self.metadata = dict(schema=SCHEMA, shape=shape, spawn_seed=int(spawn_seed), episode_id=episode_id,
                             fps=FPS,
                             joint_label_source=(None if self.native_ee else "executed_joint_position_target"),
                             action_label_source=("executed_relative_ee_command" if self.native_ee
                                                  else "executed_joint_position_target"),
                             action_representation=("relative_ee_cartesian_axis_angle_10hz" if self.native_ee
                                                    else "absolute_joint_target_10hz"),
                             instruction_label_source="recorded_simulator_oracle_phase_instruction",
                             replay_auxiliary_state="per_frame_joint_velocity_not_used_by_vla",
                             object_attachment=False, success=False, dispatch_verified=False,
                             teacher_motor_controller="physical_ik",inactive_teacher_behavior="held_joint_targets",
                             teacher_contact_controller="measured_finger_force_and_cargo_pose",
                             teacher_geometry_source="simulation_collision_meshes_and_body_poses")
        self.stream = (self.output / "frames.jsonl").open("x")
        self.videos = {}
        self.frames = 0
        self.previous_step = None
        self.phases = set()
        self.closed = False

    def capture(self, env, command, memory, candidates, *, control_step, policy_actions=None):
        """Record BEFORE executing this command for the next five control steps."""
        import av
        from pxr import UsdGeom, Usd
        if self.previous_step is not None and control_step-self.previous_step != 5:
            raise ValueError("Demonstration has a non-10-Hz gap")
        self.previous_step = control_step
        if self.frames == 0:
            self.metadata["episode_seconds"] = env.cfg.episode_length_s
            self.metadata["initialization"] = "belt_matched_feed" if env.cfg.stable_feed else "legacy_drop"
            self.metadata["control_configuration"] = dict(physics_dt=env.cfg.sim.dt,
                decimation=env.cfg.decimation,actuators={a:{name:dict(stiffness=actuator.stiffness,
                    damping=actuator.damping,effort_limit_sim=actuator.effort_limit_sim)
                    for name,actuator in env.scene[f"robot_{a}"].cfg.actuators.items()} for a in AGENTS})
            self.metadata["geometry"] = {}
            for name in ("object", "cover"):
                path = Path(env.scene[name].cfg.spawn.usd_path)
                self.metadata["geometry"][name] = {"path":str(path),
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                    "provenance":json.loads(path.with_suffix(".provenance.json").read_text()),
                    "contact_offset_m":env.scene[name].cfg.spawn.collision_props.contact_offset,
                    "scale":list(env.scene[name].cfg.spawn.scale)}
        observation = memory.observation()
        instructions = memory.instructions()
        row = dict(frame=self.frames, control_step=control_step, timestamp=self.frames/FPS,
                   stage_id=memory.stage_id, phase=memory.phase, memory=observation, agents={})
        for i, agent in enumerate(AGENTS):
            robot = env.scene[f"robot_{agent}"]
            q = robot.data.joint_pos[0].cpu().numpy()
            dq = robot.data.joint_vel[0].cpu().numpy()
            message = candidates.get(agent, (False, False, False))
            if any(type(bit) is not bool for bit in message) or len(message) != 3:
                raise ValueError("Teacher communication labels require three booleans")
            action = (np.asarray(policy_actions[agent],dtype=np.float32) if policy_actions is not None
                      else command[0, 8*i:8*i+8].detach().cpu().numpy())
            expected = 7 if self.native_ee else 8
            if action.shape != (expected,) or not np.isfinite(action).all():
                raise ValueError("Invalid recorded motor action")
            row["agents"][agent] = dict(state=[*map(float,q), *observation],
                joint_velocity=[*map(float,dq)],
                action=[*map(float, action), *map(float,message)], instruction=instructions[agent])
        # CPU physics must synchronize current poses to USD before camera recording.
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        row["cargo"] = {}
        for name in ("object", "cover"):
            item = env.scene[name]
            path = item.cfg.prim_path.replace("env_.*", "env_0")
            prim = env.sim.get_initial_stage().GetPrimAtPath(path)
            visible = np.asarray(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
            actual = item.data.root_pos_w[0].cpu().numpy()
            if np.linalg.norm(visible-actual) > .003:
                raise ValueError("Rendered cargo transform is stale relative to physics")
            row["cargo"][name] = item.data.root_state_w[0].cpu().tolist()
        for name in [*(f"{a}_wrist" for a in AGENTS), "external_north", "external_south"]:
            pixels = env.scene[name].data.output["rgb"][0].cpu().numpy()
            if name not in self.videos:
                container = av.open(str(self.output/f"{name}.mp4"), mode="w")
                stream = container.add_stream("libx264", rate=FPS)
                stream.width, stream.height = pixels.shape[1], pixels.shape[0]
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf":"18", "preset":"fast"}
                self.videos[name] = container, stream
            container, stream = self.videos[name]
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = self.frames
            for packet in stream.encode(frame):
                container.mux(packet)
        self.stream.write(json.dumps(row)+"\n")
        self.frames += 1
        self.phases.add(memory.phase)

    def close(self, result):
        if self.closed:
            return
        self.closed = True
        self.stream.close()
        for container, stream in self.videos.values():
            for packet in stream.encode():
                container.mux(packet)
            container.close()
        complete = (result.get("success") is True and result.get("dispatch_verified") is True
                    and all(phase in self.phases for phase in PHASES[:-1]))
        hashes = {}
        for path in sorted(self.output.iterdir()):
            if path.is_file():
                with path.open("rb") as stream:
                    hashes[path.name] = hashlib.file_digest(stream,"sha256").hexdigest()
        self.metadata.update(frames=self.frames, phases=sorted(self.phases), result=result,
                             success=complete, dispatch_verified=complete, files_sha256=hashes)
        self.metadata["source_sha256"] = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        (self.output/"episode.json").write_text(json.dumps(self.metadata,indent=2))
