"""Measured differential-IK teacher utilities; never attach or teleport task objects."""
import json
import math
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, compute_pose_error, quat_from_matrix, matrix_from_quat

from .task_contract import AGENTS, MemoryBank
from .asset_conversion import read_obj, triangle_clearance_vertices


class TeacherFailure(RuntimeError):
    pass


class JointTeacher:
    def __init__(self, env, output):
        self.env = env
        self.output = output
        self.step = 0
        self.command = torch.zeros((1, 32), device=env.device)
        self.loaded_ik_diagnostics = {}
        self.hands = {}
        self.joints = {}
        self.home = {}
        self.trace = (output / "teacher_trace.jsonl").open("x")
        self.memory = None
        self.recorder = None
        self.candidates = dict.fromkeys(AGENTS,(False,True,False))
        self.visual_decisions = []
        self.max_nonfinger_contact_n = 0.
        self.peak_contact = None
        self.contact_pairs = {}
        self.current_contact_pairs = {}
        self.cargo_actor_paths = {env.scene[name].root_physx_view.prim_paths[0] for name in ("object","cover")}
        from pxr import PhysxSchema
        for path in self.cargo_actor_paths:
            prim = env.sim.get_initial_stage().GetPrimAtPath(path)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        from omni.physx import get_physx_simulation_interface
        self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.observe_contacts)
        self.max_inactive_joint_error_rad = 0.
        self.cover_force_balance = {}
        self.cover_force_feedback = False
        self.cover_pose_control = False
        self.cover_policy_warmup_active = False
        self.native_ee_control = False
        self.native_home_posture_agents = set()
        self.last_cover_targets = {}
        for i, agent in enumerate(AGENTS):
            robot = env.scene[f"robot_{agent}"]
            self.hands[agent] = robot.body_names.index("panda_hand")
            self.joints[agent] = env.action_manager.get_term(f"{agent}_arm")._joint_ids
            self.home[agent] = robot.data.default_joint_pos[0, self.joints[agent]].clone()
            self.command[0, 8*i:8*i+7] = robot.data.joint_pos[0, self.joints[agent]]
            self.command[0, 8*i+7] = 1.

    def close(self):
        self.contact_subscription = None
        self.trace.close()

    def observe_contacts(self, headers, data):
        """Identify unintended contacts without changing collisions or body states."""
        from pxr import PhysicsSchemaTools
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(value)) for value in (header.actor0,header.actor1)]
            if not (any(path in self.cargo_actor_paths for path in actors)
                    or any("panda_" in path and "finger" not in path and not path.endswith("panda_link0") for path in actors)):
                continue
            begin = header.contact_data_offset
            impulse = sum((np.asarray(list(data[i].impulse)) for i in range(begin,begin+header.num_contact_data)),start=np.zeros(3))
            force = float(np.linalg.norm(impulse)/self.env.cfg.sim.dt)
            key = " | ".join(sorted(actors))
            self.current_contact_pairs[key] = dict(step=self.step,force_n=force,actors=actors,
                points=[dict(position=list(data[i].position),normal=list(data[i].normal),impulse=list(data[i].impulse),
                             separation=float(data[i].separation)) for i in range(begin,begin+header.num_contact_data)])
            if force > max(1.,self.contact_pairs.get(key,{}).get("force_n",0.)):
                self.contact_pairs[key] = dict(step=self.step,force_n=force,actors=actors)

    def tcp(self, agent):
        robot = self.env.scene[f"robot_{agent}"]
        hand = self.hands[agent]
        q = robot.data.body_quat_w[:, hand]
        offset = torch.tensor([[0., 0., .107]], device=self.env.device)
        return robot.data.body_pos_w[:, hand] + quat_apply(q, offset), q

    def local_vertices(self, item_name):
        stem = {"rectangle": "Rectangle", "cylinder": "Cylinder", "triangle": "Triangle"}[self.env.cfg.shape]
        source = Path(__file__).resolve().parents[3] / "manipulation/CoverObjects_FourAgents_v2/assets"
        vertices = read_obj(source / (stem + ("Object" if item_name == "object" else "Case") + ".obj"))[0]
        if stem == "Triangle" and item_name == "cover":
            vertices = triangle_clearance_vertices(vertices,read_obj(source/"TriangleObject.obj")[0])
        return np.asarray(vertices)*np.asarray(getattr(self.env.cfg.scene,item_name).spawn.scale)

    def world_vertices(self, item_name):
        item = self.env.scene[item_name]
        points = torch.tensor(self.local_vertices(item_name), dtype=torch.float32, device=self.env.device)
        q = item.data.root_quat_w.expand(len(points), -1)
        return (quat_apply(q, points) + item.data.root_pos_w).cpu().numpy()

    def finger_collision_vertices(self, agent):
        """Read finger collision geometry in the measured TCP frame, with jaws open."""
        return self.body_collision_vertices(agent,("panda_leftfinger","panda_rightfinger"))

    def body_collision_vertices(self, agent, body_names):
        """Read selected authored collision bodies in the current TCP frame."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        robot = self.env.scene[f"robot_{agent}"]
        root = self.env.sim.get_initial_stage().GetPrimAtPath(robot.root_physx_view.prim_paths[0])
        cache = UsdGeom.XformCache()
        tcp,quaternion = self.tcp(agent)
        rotation = matrix_from_quat(quaternion)[0].cpu().numpy()
        result = []
        for name in body_names:
            body = next(p for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies())
                        if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI))
            points = []
            for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                    continue
                relative,reset = cache.ComputeRelativeTransform(prim,body)
                if reset:
                    raise TeacherFailure("Unexpected finger collision transform")
                points.extend(list(relative.Transform(Gf.Vec3d(point)))
                              for point in UsdGeom.Mesh(prim).GetPointsAttr().Get())
            if not points:
                raise TeacherFailure("Missing authored finger collision geometry")
            index = robot.body_names.index(name)
            body_r = matrix_from_quat(robot.data.body_quat_w[:,index])[0].cpu().numpy()
            world = np.asarray(points) @ body_r.T + robot.data.body_pos_w[0,index].cpu().numpy()
            result.append((world-tcp[0].cpu().numpy())@rotation)
        return result

    def observation(self):
        return {"step": self.step,
                "loaded_ik_diagnostics": self.loaded_ik_diagnostics.copy(),
                "max_nonfinger_contact_n":self.max_nonfinger_contact_n,
                "peak_contact": self.peak_contact,
                "contact_pairs": self.contact_pairs.copy(),
                "current_contacts": [value for value in self.current_contact_pairs.values()
                                     if value["step"] >= self.step-5 and value["force_n"]>.2],
                "grip_balance": {a:balance.report for a,balance in self.cover_force_balance.items()},
                "cover_command_targets": self.last_cover_targets.copy(),
                "max_inactive_joint_error_rad":self.max_inactive_joint_error_rad,
                "contact_forces": {a: {name: round(float(force.norm()), 3)
                     for name,force in zip(self.env.scene[f"{a}_contacts"].body_names,
                                          self.env.scene[f"{a}_contacts"].data.net_forces_w[0])
                     if float(force.norm()) > .2} for a in AGENTS},
                "cargo": {name: {"pose": self.env.scene[name].data.root_state_w[0, :7].tolist(),
                                 "com_position": self.env.scene[name].data.root_com_pos_w[0].tolist(),
                                 "velocity": self.env.scene[name].data.root_com_vel_w[0].tolist()}
                          for name in ("object", "cover")},
                "robots": {a: {"tcp": self.tcp(a)[0][0].tolist(),
                               "quaternion": self.tcp(a)[1][0].tolist(),
                               "joints": self.env.scene[f"robot_{a}"].data.joint_pos[0].tolist(),
                               "joint_velocities": self.env.scene[f"robot_{a}"].data.joint_vel[0].tolist(),
                               "applied_torque": self.env.scene[f"robot_{a}"].data.applied_torque[0].tolist(),
                               "joint_command": self.command[0,AGENTS.index(a)*8:AGENTS.index(a)*8+7].tolist()}
                           for a in AGENTS}}

    def log(self, event, **values):
        row = {"event": event, **self.observation(), **values}
        self.trace.write(json.dumps(row, default=lambda x: x.tolist()) + "\n")
        self.trace.flush()
        print("COVEROBJECTS_TEACHER " + json.dumps({"event": event, "step": self.step, **values},
                                                default=lambda x: x.tolist()), flush=True)

    def set_gripper(self, agents, opening):
        for agent in agents:
            self.command[0, AGENTS.index(agent)*8+7] = 1. if opening else -1.

    def solve(self, agent, position, quaternion, *, max_joint_step=.04):
        robot = self.env.scene[f"robot_{agent}"]
        hand = self.hands[agent]
        ids = self.joints[agent]
        p, q = self.tcp(agent)
        target_p = torch.as_tensor(position, dtype=torch.float32, device=self.env.device).reshape(1, 3)
        target_q = torch.as_tensor(quaternion, dtype=torch.float32, device=self.env.device).reshape(1, 4)
        dp, dr = compute_pose_error(p, q, target_p, target_q)
        jac = robot.root_physx_view.get_jacobians()[0, hand-int(robot.is_fixed_base), :, :][:, ids].clone()
        offset = p[0] - robot.data.body_com_pos_w[0, hand]
        jac[:3] += torch.cross(jac[3:].T, offset.expand(7, 3), dim=-1).T
        # Match translation/rotation at the real TCP, in world coordinates.
        dp = dp[0] * min(1., .025/max(float(dp.norm()), 1e-9))
        dr = dr[0] * min(1., .12/max(float(dr.norm()), 1e-9))
        # The original incremental target is too compliant under the measured
        # cargo controller's contact load. Increase the teacher correction, retaining the
        # same actuator properties and bounded absolute joint targets.
        gain = 1.3 if agent.startswith("south") and (getattr(self,"triangle_loaded_grasp",False)
                   or getattr(self,"opposed_loaded_grasp",False)) else .65
        error = torch.cat((dp, dr)) * gain
        if agent.startswith("south") and getattr(self,"rectangle_regrasp_loaded",False):
            from .teacher_kinematics import bounded_pose_step
            current = robot.data.joint_pos[0,ids]
            limits = robot.data.soft_joint_pos_limits[0,ids].cpu().numpy()
            lower,upper = limits[:,0]+.025,limits[:,1]-.025
            upper[5] = min(upper[5],3.3)
            if agent == "south_left":
                upper[4] = min(upper[4],2.65)
            else:
                lower[4] = max(lower[4],-2.65)
            delta = bounded_pose_step(jac.cpu().numpy(),error.cpu().numpy(),current.cpu().numpy(),
                                      lower,upper,max_step=max_joint_step)
            return current+torch.as_tensor(delta,dtype=current.dtype,device=current.device)
        if (agent == "south_left" and getattr(self,"triangle_left_bounded_lift",False)
                and getattr(self,"triangle_loaded_grasp",False)
                and getattr(self,"triangle_source_lifting",False)
                and getattr(self,"triangle_applied_left_pitch",0.)):
            # The pitched left grasp can saturate both wrist commands. Solve
            # their bounds together with the TCP task instead of clipping a
            # coupled unconstrained step. Keep the original command reserve.
            from .teacher_kinematics import bounded_pose_step
            current = robot.data.joint_pos[0,ids]
            limits = robot.data.soft_joint_pos_limits[0,ids].cpu().numpy()
            delta = bounded_pose_step(jac.cpu().numpy(),error.cpu().numpy(),current.cpu().numpy(),
                                      limits[:,0]+.025,limits[:,1]-.025,max_step=max_joint_step)
            if self.step-getattr(self,"last_triangle_bounded_log_step",-1000)>=250:
                self.log("triangle_bounded_lift_step",agent=agent,jacobian=jac.cpu().numpy(),
                         task_error=error.cpu().numpy(),delta=delta,
                         command_lower=limits[:,0]+.025,command_upper=limits[:,1]-.025,
                         target_position=position,target_quaternion=quaternion)
                self.last_triangle_bounded_log_step = self.step
            return current+torch.as_tensor(delta,dtype=current.dtype,device=current.device)
        damped = jac.T @ torch.linalg.solve(jac @ jac.T + .025**2 * torch.eye(6, device=self.env.device), error)
        post_yaw_bounded = bool(getattr(self,"triangle_yaw_bounded_transfer",False)
                                and getattr(self,"triangle_carry_yaw_completed",False))
        record_loaded_ik = bool(agent.startswith("south") and
                                (getattr(self,"triangle_early_left_wrist_turn",False) or post_yaw_bounded)
                                and getattr(self,"triangle_loaded_grasp",False))
        if record_loaded_ik:
            dls_step = damped.clone()
        current = robot.data.joint_pos[0, ids]
        face_grasp = self.env.cfg.shape == "rectangle" and getattr(self,"rectangle_face_grasp",False)
        left_posture = agent == "south_left" and ((self.env.cfg.shape != "triangle" and not face_grasp) or float(target_p[0,1]) > -.4)
        right_posture = (agent == "south_right" and float(target_p[0,1]) > -.4 and (
            (self.env.cfg.shape == "triangle" and getattr(self,"triangle_right_shoulder_margin",False)
             and getattr(self,"triangle_loaded_grasp",False)) or
            (self.env.cfg.shape == "cylinder" and getattr(self,"cylinder_right_shoulder_margin",False))))
        north_posture = (agent == "north_left" and self.env.cfg.shape == "cylinder"
            and getattr(self,"cylinder_cover_left_reachability",False)
            and self.cover_pose_control and float(target_p[0,1])<.4)
        rectangle_posture = (agent == "south_left" and self.env.cfg.shape == "rectangle"
            and getattr(self,"rectangle_left_base_margin",False) and getattr(self,"opposed_loaded_grasp",False))
        right_source_posture = (agent == "south_right" and getattr(self,"triangle_loaded_grasp",False)
            and getattr(self,"triangle_applied_right_pitch",0.) and getattr(self,"triangle_source_lifting",False))
        if left_posture or right_posture or north_posture or rectangle_posture or right_source_posture:
            # Preserve the TCP task while raising the redundant elbow. The old
            # shoulder approached -1.74 rad and put link3 into the conveyor.
            nullspace = torch.eye(7,device=self.env.device)-torch.linalg.pinv(jac,rtol=1e-4)@jac
            posture = torch.zeros(7,device=self.env.device)
            # The left cover insertion target has a verified IK solution
            # above -1.4 rad; without redundancy control it reached -1.737.
            shoulder_target = -1.40 if north_posture else -1.20
            if left_posture or right_posture or north_posture:
                posture[1] = torch.clamp(.2*(shoulder_target-current[1]),min=0.,max=.025)
            if rectangle_posture:
                posture[0] = torch.clamp(.2*(-2.40-current[0]),min=0.,max=.025)
            if right_source_posture:
                # The pitched right-vertex grasp clears the supply frame,
                # but trial034 used up base-joint travel before lift finished.
                posture[0] = torch.clamp(.2*(2.35-current[0]),min=-.025,max=0.)
            if right_posture and getattr(self,"triangle_release_clearance",False):
                # Once the object is placed, raising the withdrawn right hand
                # drives joint6 into its upper stop on the carry branch. The
                # reachable clearance pose needs a lower wrist angle and may
                # lower joint2 again, so release the carry-only shoulder bias.
                posture[1] = 0.
                posture[5] = torch.clamp(.2*(2.8-current[5]),min=-.025,max=0.)
            damped += nullspace@posture
        if record_loaded_ik:
            nullspace_step = damped-dls_step
        damped *= min(1., max_joint_step / max(float(damped.abs().max()), 1e-9))
        limits = robot.data.soft_joint_pos_limits[0, ids]
        command = torch.clamp(current + damped, limits[:, 0] + .025, limits[:, 1] - .025)
        bounded_transfer = bool(agent == "south_left" and self.env.cfg.shape == "triangle"
            and ((getattr(self,"triangle_left_bounded_transfer",False)
                  and getattr(self,"triangle_early_left_wrist_turn",False)
                  and getattr(self,"triangle_applied_left_pitch",0.) == 30.) or post_yaw_bounded)
            and getattr(self,"triangle_loaded_grasp",False)
            and not getattr(self,"triangle_source_lifting",True))
        if bounded_transfer:
            # Apply after the original early-turn lift, or after the optional
            # cargo yaw has completed. Keep the source and yaw prefix intact.
            # Solve wrist bounds jointly with TCP tracking, retaining the
            # existing projected shoulder preference and all command limits.
            from .teacher_kinematics import bounded_pose_step
            transfer_posture = nullspace_step.clone()
            if getattr(self,"triangle_left_transfer_wrist_margin",False):
                # Start before the wrist reaches its stop. The recorded 002/004
                # Jacobians admit a wrist-reducing nullspace direction during
                # the initial carry, while the original shoulder bias is zero.
                # Preserve that shoulder preference and all task/joint bounds.
                projector = torch.eye(7,device=self.env.device)-torch.linalg.pinv(jac,rtol=1e-4)@jac
                wrist_preference = torch.zeros(7,device=self.env.device)
                wrist_preference[4] = torch.clamp(.2*(2.6-current[4]),min=-.025,max=0.)
                wrist_preference[5] = torch.clamp(.2*(3.25-current[5]),min=-.025,max=0.)
                transfer_posture += projector@wrist_preference
            delta = bounded_pose_step(jac.cpu().numpy(),error.cpu().numpy(),current.cpu().numpy(),
                (limits[:,0]+.025).cpu().numpy(),(limits[:,1]-.025).cpu().numpy(),
                max_step=max_joint_step,damping=.025,posture=transfer_posture.cpu().numpy())
            command = current+torch.as_tensor(delta,dtype=current.dtype,device=current.device)
        if record_loaded_ik:
            self.loaded_ik_diagnostics[agent] = dict(step=self.step,jacobian=jac.tolist(),
                task_error=error.tolist(),dls_step=dls_step.tolist(),
                nullspace_step=nullspace_step.tolist(),bounded_step=damped.tolist(),
                solver="bounded_transfer" if bounded_transfer else "dls_clamp",
                executed_delta=(command-current).tolist(),
                current=current.tolist(),command=command.tolist(),
                lower=(limits[:,0]+.025).tolist(),upper=(limits[:,1]-.025).tolist(),
                target_position=np.asarray(position).tolist(),target_quaternion=np.asarray(quaternion).tolist())
        if bounded_transfer and self.step-getattr(self,"last_triangle_bounded_transfer_log_step",-1000)>=250:
            self.log("triangle_bounded_transfer_step",agent=agent,
                     source_lifting=False,command=command.tolist(),
                     post_yaw=post_yaw_bounded,
                     wrist_margin=bool(getattr(self,"triangle_left_transfer_wrist_margin",False)),
                     transfer_posture=transfer_posture.tolist())
            self.last_triangle_bounded_transfer_log_step = self.step
        return command

    def solve_relative_ee_action(self, agent, position, quaternion, *, max_joint_step=.04):
        """Decode one learned Cartesian target without teacher trajectory gains.

        ``solve()`` generates demonstrations and intentionally applies phase and
        contact dependent gains/posture terms.  A learned relative EE action has
        already encoded the executed teacher step, so applying those gains again
        would shrink or amplify the model command a second time.
        """
        robot = self.env.scene[f"robot_{agent}"]
        hand = self.hands[agent]
        ids = self.joints[agent]
        current_position, current_quaternion = self.tcp(agent)
        target_position = torch.as_tensor(
            position, dtype=torch.float32, device=self.env.device).reshape(1, 3)
        target_quaternion = torch.as_tensor(
            quaternion, dtype=torch.float32, device=self.env.device).reshape(1, 4)
        dp, dr = compute_pose_error(
            current_position, current_quaternion, target_position,
            target_quaternion, rot_error_type="axis_angle")
        dp_norm = max(float(dp.norm()), 1e-9)
        dr_norm = max(float(dr.norm()), 1e-9)
        dp = dp[0] * min(1., .025 / dp_norm)
        dr = dr[0] * min(1., .12 / dr_norm)
        jacobian = robot.root_physx_view.get_jacobians()[
            0, hand-int(robot.is_fixed_base), :, :][:, ids].clone()
        offset = current_position[0] - robot.data.body_com_pos_w[0, hand]
        jacobian[:3] += torch.cross(
            jacobian[3:].T, offset.expand(7, 3), dim=-1).T
        error = torch.cat((dp, dr))
        step = jacobian.T @ torch.linalg.solve(
            jacobian @ jacobian.T
            + .025**2 * torch.eye(6, device=self.env.device), error)
        current = robot.data.joint_pos[0, ids]
        # Resolve Panda's seventh-DOF redundancy deterministically.  The same
        # projected shoulder preference is used for every native collection
        # and policy rollout; it changes no element of the learned 6D action.
        # Without it, the south-left cylinder approach reaches a joint-limit
        # branch while leaving about 13 mm of irreducible TCP error.
        posture = torch.zeros(7,device=self.env.device)
        if (agent == "south_left" and self.env.cfg.shape in ("rectangle", "cylinder")
                and not (self.env.cfg.shape == "rectangle"
                         and getattr(self, "rectangle_face_grasp", False))):
            posture[1] = torch.clamp(.2*(-1.20-current[1]),min=0.,max=.025)
        # A high Cartesian retreat is the collision-free parking corridor.
        # Project a home-posture bias while the TCP is above it so the elbow,
        # not only the hand, leaves the shared conveyor footprint.
        if (float(target_position[0,2]) > 1.45
                or agent in self.native_home_posture_agents):
            posture = torch.clamp(.12*(self.home[agent]-current),min=-.025,max=.025)
        if bool(torch.any(posture != 0.)):
            nullspace = torch.eye(7,device=self.env.device)-torch.linalg.pinv(
                jacobian,rtol=1e-4)@jacobian
            step += nullspace@posture
        step *= min(1., max_joint_step / max(float(step.abs().max()), 1e-9))
        limits = robot.data.soft_joint_pos_limits[0, ids]
        return torch.clamp(current + step, limits[:, 0] + .025, limits[:, 1] - .025)

    def tick(self, targets=None, *, steps=5):
        if steps % 5:
            raise ValueError("Teacher steps must be multiples of the 10 Hz action interval")
        targets = targets or {}
        for agent, (position, quaternion) in targets.items():
            i = AGENTS.index(agent)
            if self.cover_force_feedback and agent in self.cover_force_balance:
                sensor = self.env.scene[f"{agent}_contacts"]
                ids = [sensor.body_names.index(name) for name in ("panda_leftfinger","panda_rightfinger")]
                forces = sensor.data.net_forces_w[0,ids].cpu().numpy()
                rotation = matrix_from_quat(torch.tensor(quaternion)).cpu().numpy()
                if self.cover_pose_control:
                    # The common object-pose controller already sets both normal
                    # positions and their shared squeeze. Independent moving normal
                    # references here caused the held object to drift sideways.
                    position = np.asarray(position)
                    rotation = self.cover_force_balance[agent].balance_rotation(rotation,forces)
                    from .teacher_contacts import PrismVertexForceBalance
                    if isinstance(self.cover_force_balance[agent],PrismVertexForceBalance):
                        position = self.cover_force_balance[agent].balance_position(position,rotation,forces)
                    self.cover_force_balance[agent].report.update(target_force_n=10.,shared_squeeze_m=self.cover_squeeze)
                else:
                    position,rotation = self.cover_force_balance[agent].update(position,rotation,forces)
                quaternion = quat_from_matrix(torch.tensor(rotation,dtype=torch.float32)).tolist()
                self.last_cover_targets[agent] = (position.tolist(),quaternion)
            self.command[0, 8*i:8*i+7] = self.solve(agent, position, quaternion)
        # Preserve the high-level teacher's joint-space pose goal for the whole
        # segment.  Native EE decoding overwrites ``self.command`` with the
        # actuator target used for the next five physics steps; it must still
        # derive the following residual from the original segment goal.
        native_planned_command = self.command.clone() if self.native_ee_control else None
        for _ in range(steps//5):
            policy_actions = None
            if self.native_ee_control:
                from .ee_delta import (PandaForwardKinematics, apply_ee_delta_world,
                                       joint_target_to_ee_delta)
                kinematics = getattr(self,"_native_ee_kinematics",None)
                if kinematics is None:
                    kinematics = self._native_ee_kinematics = PandaForwardKinematics()
                policy_actions = {}
                for agent in AGENTS:
                    i = AGENTS.index(agent)
                    robot = self.env.scene[f"robot_{agent}"]
                    ids = self.joints[agent]
                    current = robot.data.joint_pos[0,ids].detach().cpu().numpy()
                    inactive = self.memory is not None and agent not in self.memory.active_agents
                    if inactive:
                        raw_ee = np.zeros(6,dtype=np.float32)
                        self.command[0,8*i:8*i+7] = robot.data.joint_pos[0,ids]
                    else:
                        planned = native_planned_command[0,8*i:8*i+7].detach().cpu().numpy()
                        raw_ee = joint_target_to_ee_delta(current,planned,kinematics=kinematics)
                        tcp_position,tcp_quaternion = self.tcp(agent)
                        target_position,target_quaternion = apply_ee_delta_world(
                            tcp_position[0].detach().cpu().numpy(),
                            tcp_quaternion[0].detach().cpu().numpy(),
                            robot.data.root_quat_w[0].detach().cpu().numpy(),raw_ee)
                        self.command[0,8*i:8*i+7] = self.solve_relative_ee_action(
                            agent,target_position,target_quaternion,max_joint_step=.04)
                    self.command[0,8*i+7] = native_planned_command[0,8*i+7]
                    policy_actions[agent] = np.r_[raw_ee,float(self.command[0,8*i+7])]
            if self.recorder is not None:
                self.recorder.capture(self.env,self.command,self.memory,self.candidates,control_step=self.step,
                                      policy_actions=policy_actions)
            for _ in range(5):
                _, _, terminated, truncated, _ = self.env.step(self.command)
                self.step += 1
                if bool(terminated[0]) or bool(truncated[0]):
                    raise TeacherFailure("Environment terminated before teacher completion")
                if any(float(self.env.scene[k].data.root_pos_w[0, 2]) < .4 for k in ("object", "cover")):
                    raise TeacherFailure("Cargo fell from the equipment")
            if self.memory is not None:
                for agent,(ready,clear,done) in self.candidates.items():
                    self.memory.publish(agent,stage_id=self.memory.stage_id,ready=ready,clear=clear,done=done)
            for agent in AGENTS:
                sensor = self.env.scene[f"{agent}_contacts"]
                body_ids = [i for i,name in enumerate(sensor.body_names) if "finger" not in name and name!="panda_link0"]
                magnitudes = sensor.data.net_forces_w_history[:,:,body_ids,:].norm(dim=-1)
                peak = float(magnitudes.max())
                if peak > self.max_nonfinger_contact_n:
                    body_index = body_ids[int(magnitudes.reshape(-1).argmax()) % len(body_ids)]
                    self.peak_contact = dict(step=self.step,agent=agent,body=sensor.body_names[body_index],force_n=peak)
                self.max_nonfinger_contact_n = max(self.max_nonfinger_contact_n,peak)
                if self.memory is not None and agent not in self.memory.active_agents:
                    robot = self.env.scene[f"robot_{agent}"]
                    error = float((robot.data.joint_pos[0,self.joints[agent]]-self.command[0,AGENTS.index(agent)*8:AGENTS.index(agent)*8+7]).abs().max())
                    self.max_inactive_joint_error_rad = max(self.max_inactive_joint_error_rad,error)
            if (not getattr(self, "disable_safety_abort", False)
                    and (self.memory is not None or getattr(self,"rectangle_corner_grasp",False)
                    or getattr(self,"cover_wall_probe_active",False)) and (
                    self.max_nonfinger_contact_n>20. or self.max_inactive_joint_error_rad>.04)):
                raise TeacherFailure("Unwanted arm contact or inactive-team motion exceeded the recording limit")

    def signal_ready(self, team, targets):
        if self.memory is None:
            return
        for agent in team:
            self.candidates[agent] = (True,False,False)
        self.tick(targets)
        if not self.memory.enabled:
            self.log("ready_barrier_disabled",team=list(team),stage_id=self.memory.stage_id)
            return
        if not all(self.memory.ready[a] for a in team):
            raise TeacherFailure("The cooperative READY barrier did not complete")
        self.log("ready_barrier",team=list(team),stage_id=self.memory.stage_id)

    def finish_team(self, team):
        if self.memory is None:
            return
        for agent in team:
            self.candidates[agent] = (True,True,True)
        self.tick()
        if not self.memory.request_verification():
            raise TeacherFailure("Team did not publish READY/CLEAR/DONE before handoff")
        self.candidates = {a:(False,self.memory.clear[a],False) for a in AGENTS}

    def visual_boundary(self, coordinator):
        for attempt in range(3):
            cameras = ["external_north","external_south"]
            if self.memory.phase == "inspect":
                cameras.extend(f"{role}_inspection" for role in ("object","cover")
                               if getattr(self.env.cfg,f"{role}_inspection",False))
            if self.memory.phase in ("verify_object","verify_cover") and getattr(self.env.cfg,"assembly_inspection",False):
                cameras.append("assembly_inspection")
            before = {name:self.env.scene[name].data.output["rgb"][0].cpu().numpy().copy()
                      for name in cameras}
            self.tick(steps=25)
            images = {name:self.env.scene[name].data.output["rgb"][0].cpu().numpy().copy() for name in before}
            inspection_images = {}
            for role in ("object","cover","assembly"):
                camera = f"{role}_inspection"
                if camera in images:
                    import hashlib
                    from PIL import Image
                    path = self.output/f"{camera}_{self.step:06d}.png"
                    with path.open("xb") as stream:
                        Image.fromarray(images[camera]).save(stream,format="PNG")
                    inspection_images[role] = dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            decision = coordinator.decide(images,self.memory,frame=self.step,previous_images=before,elapsed_seconds=.5)
            entry = dict(frame=self.step,phase=self.memory.phase,decision=decision,
                         coordinator_audit=getattr(coordinator,"last_audit",None))
            if inspection_images:
                entry["inspection_images"] = inspection_images
            self.visual_decisions.append(entry)
            self.log("qwen_decision",decision=decision)
            if decision["decision"] == "wait":
                continue
            if self.memory.phase == "inspect" and decision["decision"] == "approve":
                if any(decision[key] != self.env.cfg.shape for key in ("object_shape","cover_shape")):
                    # Independent collection audit only; this label is never sent to Qwen.
                    raise TeacherFailure("Qwen approved an incorrect visual shape classification")
            self.memory.accept_visual_decision(stage_id=self.memory.stage_id,decision=decision["decision"])
            self.candidates = {a:(False,a not in self.memory.active_agents,False) for a in AGENTS}
            return
        raise TeacherFailure("Qwen could not visually approve this boundary")

    def full_task(self, coordinator, *, raw_output=None, episode_id=0):
        self.tick(steps=300)
        for name in ("object","cover"):
            self.require_upright_feed(name)
        self.memory = MemoryBank(episode_id=episode_id,
                                 enabled=getattr(self, "memory_bank_enabled", True))
        if raw_output is not None:
            from .raw_recorder import JointEpisodeRecorder
            self.recorder = JointEpisodeRecorder(raw_output,shape=self.env.cfg.shape,
                spawn_seed=self.env._cover_spawn_seed,episode_id=episode_id,
                native_ee=self.native_ee_control)
        self.visual_boundary(coordinator)
        self.object_transfer_probe(place=True)
        self.visual_boundary(coordinator)
        self.cover_side_probe(assemble=True)
        self.visual_boundary(coordinator)
        result = self.press_and_dispatch()
        result.update(success=True,task_success_measured=True,dispatch_verified=True,
                      completion_source="qwen_and_physics",qwen_decisions=self.visual_decisions,
                      max_nonfinger_contact_n=self.max_nonfinger_contact_n,
                      max_inactive_joint_error_rad=self.max_inactive_joint_error_rad)
        return result

    def require_upright_feed(self,name):
        rotation = matrix_from_quat(self.env.scene[name].data.root_quat_w)[0]
        if float(rotation[2,1]) < math.cos(math.radians(5.)):
            self.log("invalid_feed_pose",item=name)
            raise TeacherFailure(f"The supplied {name} tipped before its grasp")

    def press_and_dispatch(self):
        if self.memory is None or self.memory.phase != "dispatch" or not self.memory.dispatch_approved:
            raise TeacherFailure("Button press requires the actual Qwen dispatch approval")
        self.env._coverobjects_button_authorized = True
        above,top,max_depth = self.depress_button()
        actor = "north_left"
        for _ in range(100):
            self.tick(above)
            exited = all(float(self.world_vertices(name)[:,0].max()) < -2.72 for name in ("object","cover"))
            retracted = float(self.tcp(actor)[0][0,2]) > top+.045
            measurement = self.assembly_measurement()
            if exited and retracted and measurement["assembly_verified"]:
                self.candidates[actor] = (True,True,True)
                self.memory.complete_dispatch(button_pressed=True,assembly_exited_intact=True)
                self.tick()
                self.log("dispatch_verified",measurement=measurement)
                return dict(button_pressed=True,max_button_depth_m=max_depth,**measurement)
        raise TeacherFailure("The assembly did not leave the stopped module intact")

    def depress_button(self):
        """Physically operate the button after explicit runtime or diagnostic authorization."""
        from isaaclab_tasks.manager_based.manipulation.CoverObjects_FourAgents_v2 import hybrid_factory_env_cfg as base
        if not getattr(self.env,"_coverobjects_button_authorized",False):
            raise TeacherFailure("Button motion requires authorization")
        actor = "north_left"
        button = self.env.scene["rail_button_red"]
        position = button.data.root_pos_w[0].cpu().numpy()
        # Source button geometry top is 0.105 m above the modeled root.
        top = float(position[2])+.105
        orientation = [0.,1.,0.,0.]
        self.set_gripper((actor,),False)
        above = {actor:([float(position[0]),float(position[1]),top+.12],orientation)}
        self.joint_waypoint(above,label="button_preapproach")
        pressed = False
        max_depth = 0.
        for index in range(100):
            z = top+.08-.11*min((index+1)/70,1.)
            self.tick({actor:([float(position[0]),float(position[1]),z],orientation)})
            depth = float(base.rail_button_press_depth(self.env)[0,0])
            max_depth = max(depth,max_depth)
            if depth >= base.RAIL_BUTTON_PUSH_DEPTH and getattr(self.env,"_rail_mode",None)=="rail_on":
                pressed = True
                self.log("physical_button_pressed",depth_m=depth)
                break
        if not pressed:
            raise TeacherFailure("The authorized robot did not physically depress the button")
        return above,top,max_depth

    def button_probe(self):
        """Isolate actuator motion; this does not assert assembly or Qwen approval."""
        self.tick(steps=300)
        self.env._coverobjects_button_authorized = True
        self.log("diagnostic_button_authorization",task_success_measured=False)
        above,top,max_depth = self.depress_button()
        for _ in range(60):
            self.tick(above)
        retracted = float(self.tcp("north_left")[0][0,2]) > top+.045
        if not retracted:
            raise TeacherFailure("The button arm did not retract")
        return dict(button_pressed=True,max_button_depth_m=max_depth,button_arm_retracted=True,
                    diagnostic_button_authorization=True,task_success_measured=False)

    def move(self, targets, *, label, max_steps=700, position_tolerance=.008, rotation_tolerance=.10):
        self.log("move_start", label=label, targets={a:{"position":list(p),"quaternion":list(q)} for a,(p,q) in targets.items()})
        reached_streak = 0
        for index in range(max_steps//5):
            self.tick(targets)
            errors = {}
            for agent, (position, quaternion) in targets.items():
                p, q = self.tcp(agent)
                dp, dr = compute_pose_error(p, q, torch.tensor([position], device=self.env.device),
                                            torch.tensor([quaternion], device=self.env.device))
                errors[agent] = [float(dp.norm()), float(dr.norm())]
            reached = all(e[0] < position_tolerance and e[1] < rotation_tolerance for e in errors.values())
            reached_streak = reached_streak + 1 if reached else 0
            if index % 20 == 0:
                self.log("tracking", label=label, errors=errors)
            if reached_streak >= 3:
                self.log("move_reached", label=label, errors=errors)
                return
        self.log("move_timeout", label=label, errors=errors)
        if getattr(self, "disable_safety_abort", False):
            # Closed-loop policy evaluation must retain the opportunity to
            # recover later in the episode.  Record the missed waypoint, then
            # continue; final task success is still decided from measured
            # assembly and dispatch state.
            self.log("move_timeout_continued", label=label, errors=errors)
            return
        raise TeacherFailure("Unreached teacher target: " + label)

    def rectangle_source_frame_filter(self, kinematics, agent, origin, base):
        """Use the live central frame bounds for the pitched right source grasp."""
        if agent != "south_right" or not getattr(self,"rectangle_right_source_pitch",0.):
            return
        import sys
        import omni.usd
        from pxr import Usd, UsdGeom
        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
        if not hasattr(self,"rectangle_source_frame_boxes"):
            stage = omni.usd.get_context().get_stage()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy"])
            boxes = []
            for segment in ("ConveyorTrack","ConveyorTrack_01","ConveyorTrack_02"):
                path = f"/World/HybridFactoryConveyorVisual/{segment}/SM_ConveyorBelt_A06_02"
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    raise TeacherFailure("Missing central frame geometry for the pitched source approach")
                bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                boxes.append([list(bounds.GetMin()),list(bounds.GetMax())])
            self.rectangle_source_frame_boxes = boxes
            self.log("rectangle_source_frame_boxes",boxes=boxes,links=[6])
        kinematics.filter_obstacle_boxes(descriptor,self.rectangle_source_frame_boxes,origin,base)
        kinematics.filter_shoulder_wrist_collision(descriptor)

    def joint_waypoint(self, targets, *, label, outside_elbows=False):
        """Reach a free-space waypoint using bounded IK, then verify live TCPs."""
        from .teacher_kinematics import PandaKinematics
        kinematics = PandaKinematics()
        original_limits = kinematics.limits.copy()
        desired = {}
        for agent, (position, quaternion) in targets.items():
            robot = self.env.scene[f"robot_{agent}"]
            current = robot.data.joint_pos[0, self.joints[agent]].cpu().numpy()
            base = matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
            origin = robot.data.root_pos_w[0].cpu().numpy()
            measured = self.tcp(agent)[0][0].cpu().numpy()
            predicted = base @ kinematics.forward(current)[:3, 3] + origin
            if np.linalg.norm(predicted-measured) > .003:
                raise TeacherFailure("Teacher URDF does not match the simulated robot TCP")
            orientation = matrix_from_quat(torch.tensor(quaternion)).cpu().numpy()
            kinematics.limits = original_limits.copy()
            kinematics.self_collision_spheres = None
            kinematics.obstacle_spheres = None
            filtered = agent == "south_left" and (self.env.cfg.shape == "triangle" or
                (self.env.cfg.shape == "rectangle" and getattr(self,"rectangle_face_grasp",False)))
            if filtered:
                import sys
                descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
                    "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
                kinematics.filter_shoulder_wrist_collision(descriptor)
                if self.env.cfg.shape == "rectangle":
                    # The tracked low grasp has a valid solution above this
                    # shoulder bound. Its more folded solution put link5 into
                    # the supply conveyor frame in full_rectangle_face_008.
                    kinematics.limits[1,0] = -1.35
            elif agent == "south_left":
                kinematics.limits[1,0] = -1.35
                if self.env.cfg.shape == "rectangle":
                    # Leave wrist travel for the subsequent lift. Seed105778
                    # previously selected a pregrasp already at joint6=3.71,
                    # then lost contact as the lift hit the joint stop.
                    kinematics.limits[5,1] = min(kinematics.limits[5,1],3.3)
                elif self.env.cfg.shape == "cylinder" and getattr(self,"cylinder_left_wrist_margin",False):
                    # A negative joint5 pregrasp branch hit joint6's upper
                    # stop during lift at seed1104732. The same waypoint has
                    # a positive joint5 solution with wrist travel remaining.
                    kinematics.limits[4,0] = .1
                    kinematics.limits[5,1] = min(kinematics.limits[5,1],3.3)
            if (agent == "south_right" and self.env.cfg.shape == "triangle"
                    and getattr(self,"triangle_right_shoulder_margin",False)
                    and getattr(self,"triangle_vertex_agent",None) == "south_right"
                    and not getattr(self,"triangle_right_vertex_roll",False)):
                # Keep the original finger orientation, but avoid selecting
                # the low-grasp branch that later reaches joint7's lower stop.
                # Bounded IK admits pregrasp, ready and center poses above -.5.
                kinematics.limits[6,0] = -.5
            if outside_elbows and agent != "north_right":
                positive = agent in ("north_left","south_right")
                kinematics.limits[0,0 if positive else 1] = .1 if positive else -.1
            if label.startswith("object_"):
                self.rectangle_source_frame_filter(kinematics,agent,origin,base)
                if (agent == "south_right" and self.env.cfg.shape == "rectangle"
                        and getattr(self,"rectangle_aligned_regrasp_active",False)):
                    import sys
                    descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
                        "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
                    kinematics.filter_shoulder_wrist_collision(descriptor,pairs=((1,5),(2,5)))
            if (outside_elbows and agent == "north_left" and self.env.cfg.shape == "cylinder"
                    and getattr(self,"cylinder_cover_left_reachability",False)):
                kinematics.limits[3,0] = max(kinematics.limits[3,0],-2.95)
            triangle_cover_filter = (agent == "north_left" and self.env.cfg.shape == "triangle"
                and getattr(self,"triangle_cover_reachability",False) and label.startswith("cover_side_"))
            if triangle_cover_filter:
                import sys
                descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
                    "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
                kinematics.filter_shoulder_wrist_collision(descriptor)
                kinematics.limits[3,0] = max(kinematics.limits[3,0],-2.95)
                kinematics.limits[5,1] = min(kinematics.limits[5,1],3.3)
            seed = current
            if outside_elbows and agent.startswith("north") and not triangle_cover_filter:
                # Keep the cover approach on the experimentally verified outward-elbow branch.
                seed = np.array([1.6,-1.,0.,-2.8,-1.5,1.6,-.5] if agent.endswith("left")
                                else [.313,-1.328,-1.242,-3.017,-.439,3.419,.029])
            desired[agent] = kinematics.solve(base.T @ (np.asarray(position)-origin), base.T @ orientation, seed,
                                             attempts=24 if filtered or triangle_cover_filter else 12)
        self.log("joint_waypoint", label=label, desired=desired)
        # The aligned regrasp can change the wrist branch by about four
        # radians. Its 12 Nm motor had 1.18 rad left after the old 18 s wait
        # in trial002; switching to Cartesian IK then drove joint6 to a stop.
        regrasp = bool(getattr(self,"rectangle_aligned_regrasp_active",False))
        return self.execute_joint_targets(targets,desired,label=label,max_iterations=600 if regrasp else 180,
                                          require_reached=regrasp)

    def execute_joint_targets(self, targets, desired, *, label, max_iterations=600, require_reached=True):
        """Execute a previously screened free-space joint waypoint and verify TCPs."""
        if self.native_ee_control:
            # Native control is judged and finished in Cartesian space below;
            # The cylinder's verified native-EE demonstration needs the full
            # 180 iterations here.  Ending at 120 changes the two-sided
            # preload state and later makes the held cylinder miss the
            # 0.02-rad physical tracking gate.  Rectangle converges with 120
            # and keeps the shorter non-task prefix.
            native_limit = 180 if self.env.cfg.shape == "cylinder" else 120
            max_iterations = min(max_iterations, native_limit)
        for index in range(max_iterations):
            errors = []
            for agent, q in desired.items():
                i = AGENTS.index(agent)
                robot = self.env.scene[f"robot_{agent}"]
                current = robot.data.joint_pos[0, self.joints[agent]]
                delta = torch.as_tensor(q, device=self.env.device, dtype=torch.float32)-current
                errors.append(float(delta.abs().max()))
                self.command[0,8*i:8*i+7] = current + delta.clamp(-.04,.04)
            self.tick()
            if self.native_ee_control:
                # A 6D EE command cannot prescribe the redundant seventh
                # joint.  Gate native execution by the Cartesian waypoint it
                # actually represents; the following move() applies the
                # strict final TCP check.
                pose_errors = []
                for agent, (position, quaternion) in targets.items():
                    p, q = self.tcp(agent)
                    dp, dr = compute_pose_error(
                        p, q, torch.tensor([position], device=self.env.device),
                        torch.tensor([quaternion], device=self.env.device),
                        rot_error_type="axis_angle")
                    pose_errors.append((float(dp.norm()), float(dr.norm())))
                if all(p < .01 and r < .06 for p, r in pose_errors):
                    break
            elif max(errors) < .01:
                break
        if require_reached and not self.native_ee_control and max(errors)>=.01:
            self.log("rectangle_regrasp_joint_timeout",label=label,joint_error_rad=max(errors))
            raise TeacherFailure("Rectangle regrasp joints did not reach their planned configuration")
        self.move(targets, label=label+"_verify", max_steps=300)

    def synchronized_tick(self, targets):
        for _ in range(30):
            self.tick(targets)
            errors = []
            for agent,(position,quaternion) in targets.items():
                if self.cover_force_feedback:
                    position,quaternion = self.last_cover_targets.get(agent,(position,quaternion))
                p,q = self.tcp(agent)
                dp,dr = compute_pose_error(p,q,torch.tensor([position],device=self.env.device),
                                           torch.tensor([quaternion],device=self.env.device))
                if hasattr(self,"cover_compliance") and agent in self.cover_compliance:
                    # Loaded contact deliberately stops short of the penetration command.
                    rotation = matrix_from_quat(torch.tensor(quaternion,device=self.env.device))
                    dp -= (rotation @ self.cover_compliance[agent]).reshape(1,3)
                errors.append([float(dp.norm()),float(dr.norm())])
            if all(p<.018 and r<.10 for p,r in errors):
                return
        self.log("synchronized_motion_failed",errors=errors)
        raise TeacherFailure("A cooperating arm could not track the shared cover waypoint")

    def cover_pose_tick(self, position, rotation, *, precise=False):
        """Servo the actual held cover through both hands; never constrain the cargo body."""
        from scipy.spatial.transform import Rotation
        position = np.asarray(position)
        # Once insertion begins, contacts with the object take longer to
        # settle than free-space carrying. Keep the same pose tolerances.
        inserting = position[2] < float(self.world_vertices("object")[:,2].max())
        native_rectangle = self.native_ee_control and self.env.cfg.shape == "rectangle"
        # Preserve the controller envelope used by the completed cylinder
        # native-EE demonstration.  Rectangle needs a slightly larger
        # translational allowance, but increasing both limits and the settle
        # horizon made its cooperative hold oscillate instead of converge.
        position_correction_limit = .04 if native_rectangle else .025
        rotation_correction_limit = .18 if native_rectangle else .12
        # Native relative-EE commands are decoded through an additional DLS
        # step.  The verified cylinder run needed 151 iterations at the
        # sub-millimetre above-object alignment, so retain the full 200-step
        # horizon for precise poses while keeping ordinary native waypoints at
        # 120.  Physical pose tolerances remain unchanged.
        iterations = (200 if precise else 120) if self.native_ee_control else (200 if precise or inserting else 60)
        for _ in range(iterations):
            cover = self.env.scene["cover"]
            center = cover.data.root_pos_w[0].cpu().numpy()
            current_rotation = matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy()
            translation = position-center
            rotvec = Rotation.from_matrix(rotation @ current_rotation.T).as_rotvec()
            self.cover_integral_p = np.clip(
                self.cover_integral_p + .02 * translation,
                -position_correction_limit,
                position_correction_limit,
            )
            self.cover_integral_r = np.clip(
                self.cover_integral_r + .02 * rotvec,
                -rotation_correction_limit,
                rotation_correction_limit,
            )
            correction_p = .5*translation+self.cover_integral_p
            correction_p *= min(
                1., position_correction_limit/max(float(np.linalg.norm(correction_p)),1e-9)
            )
            correction_r = .5*rotvec+self.cover_integral_r
            correction_r *= min(
                1., rotation_correction_limit/max(float(np.linalg.norm(correction_r)),1e-9)
            )
            corrected_rotation = Rotation.from_rotvec(correction_r).as_matrix() @ rotation
            forces = {}
            for agent in ("north_left","north_right"):
                sensor = self.env.scene[f"{agent}_contacts"]
                ids = [sensor.body_names.index(name) for name in ("panda_leftfinger","panda_rightfinger")]
                normal = corrected_rotation @ self.cover_grasp_reference[agent][1] @ self.cover_force_balance[agent].local_normal
                forces[agent] = np.abs(sensor.data.net_forces_w[0,ids].cpu().numpy() @ normal)
            # Change the internal squeeze symmetrically; translation comes from
            # the shared world-frame pose target, not opposing force setpoints.
            mean_force = float(np.mean([value.sum() for value in forces.values()]))
            self.cover_squeeze = float(np.clip(self.cover_squeeze+
                np.clip(.00003*(10.-mean_force),-.00015,.00015),-.010,.020))
            targets = {}
            for agent in ("north_left","north_right"):
                relative_p,relative_r = self.cover_grasp_reference[agent]
                desired_r = corrected_rotation @ relative_r
                desired_p = position+correction_p+corrected_rotation@relative_p
                normal = desired_r @ self.cover_force_balance[agent].local_normal
                desired_p += normal*self.cover_squeeze
                self.cover_force_balance[agent].report = dict(normal_forces_n=forces[agent].tolist(),
                    target_force_n=10.,shared_squeeze_m=self.cover_squeeze)
                targets[agent] = (desired_p.tolist(),quat_from_matrix(torch.tensor(desired_r,dtype=torch.float32)).tolist())
            self.tick(targets)
            actual = cover.data.root_pos_w[0].cpu().numpy()
            actual_r = matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy()
            error = [float(np.linalg.norm(position-actual)),
                     float(np.linalg.norm(Rotation.from_matrix(rotation @ actual_r.T).as_rotvec()))]
            # Two audited native-rectangle trials carried the cover safely to
            # the requested waypoint but stopped at 6.7/26.6 and 14.0/53.7
            # mm/mrad.  Use the same intermediate gate as its corner-held
            # object.  The precise insertion poses below retain their strict
            # 1 mm / 3 mrad gate, and final containment, stationarity and
            # dispatch checks are unchanged.
            position_tolerance = .001 if precise else (.018 if native_rectangle else .006)
            rotation_tolerance = .003 if precise else (.075 if native_rectangle else .02)
            if error[0] < position_tolerance and error[1] < rotation_tolerance:
                return
        self.log("cover_pose_tracking_failed",target_position=position,target_rotation=rotation,error=error,
                 integral_position=self.cover_integral_p,integral_rotation=self.cover_integral_r,
                 position_correction_limit_m=position_correction_limit,
                 rotation_correction_limit_rad=rotation_correction_limit)
        raise TeacherFailure("The measured cover did not follow the cooperative pose command")

    def park(self, agents):
        self.log("park_start",agents=list(agents))
        if self.native_ee_control:
            # A 6D controller cannot be required to reproduce one arbitrary
            # value of Panda's redundant seventh joint.  Clear the shared work
            # area with explicit Cartesian waypoints and hold the reached pose.
            # Reach the fixed clearance height first: a diagonal retreat lets
            # the elbow/link3 sweep through the central conveyor frame even
            # while the TCP itself is clear.  A wrist that already withdrew
            # above 1.55 m must descend to this reachable lateral-transfer
            # height instead of preserving an overextended endpoint.
            lifted = {}
            for agent in agents:
                position,quaternion = self.tcp(agent)
                position = position[0].cpu().numpy()
                # The mirrored north-right base reaches the assembly with a
                # different redundant branch.  Its old (z=1.55, y=0.72)
                # corner is 0.93 m from the base and the relative-EE DLS
                # decoder loses that branch after y≈0.30.  The measured
                # release is already clear of the cover; use a still-clear,
                # reachable outer corner before descending to authored home.
                clearance_z = 1.45 if agent == "north_right" else 1.55
                lifted[agent] = ([float(position[0]),float(position[1]),clearance_z],
                                 quaternion[0].cpu().tolist())
            self.move(lifted,label="native_cartesian_park_lift",max_steps=700,
                      position_tolerance=.008,rotation_tolerance=.03)
            targets = {agent:([pose[0][0],
                               (-.72 if agent.startswith("south") else
                                .64 if agent == "north_right" else .72),
                               pose[0][2]],pose[1]) for agent,pose in lifted.items()}
            self.move(targets,label="native_cartesian_park_lateral",max_steps=1100,
                      position_tolerance=.008,rotation_tolerance=.03)
            # The hand-only lateral pose still leaves Panda's redundant elbow
            # extended beside the assembly belt.  Qwen therefore correctly
            # sees a robot that has not fully cleared, even though the TCP is
            # 72 cm from the belt centre.  Finish at the Cartesian pose of the
            # authored idle joint configuration.  The joint values are used
            # only as the deterministic null-space preference; the recorded
            # and executed policy command remains the 6D relative TCP delta.
            from .ee_delta import PandaForwardKinematics
            kinematics = getattr(self,"_native_ee_kinematics",None)
            if kinematics is None:
                kinematics = self._native_ee_kinematics = PandaForwardKinematics()
            home_targets = {}
            for agent in agents:
                robot = self.env.scene[f"robot_{agent}"]
                base_r = matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
                transform = kinematics.forward(self.home[agent].cpu().numpy())
                position = (robot.data.root_pos_w[0].cpu().numpy()
                            + base_r @ transform[:3,3])
                rotation = base_r @ transform[:3,:3]
                home_targets[agent] = (position.tolist(),quat_from_matrix(
                    torch.tensor(rotation,dtype=torch.float32)).tolist())
            self.native_home_posture_agents.update(agents)
            try:
                high_home_orientation = {
                    agent:(targets[agent][0],home_targets[agent][1]) for agent in agents}
                self.move(high_home_orientation,label="native_cartesian_park_orient",
                          max_steps=1200,position_tolerance=.010,rotation_tolerance=.04)
                self.move(home_targets,label="native_cartesian_park_home",
                          max_steps=1200,position_tolerance=.010,rotation_tolerance=.04)
                streak = 0
                joint_error = math.inf
                for _ in range(400):
                    self.tick(home_targets)
                    joint_error = max(float((self.env.scene[f"robot_{agent}"].data.joint_pos[
                        0,self.joints[agent]]-self.home[agent]).abs().max()) for agent in agents)
                    streak = streak+1 if joint_error < .04 else 0
                    if streak >= 3:
                        break
                if streak < 3:
                    self.log("native_cartesian_park_home_timeout",agents=list(agents),
                             joint_error=joint_error)
                    raise TeacherFailure("Native Cartesian park did not reach the deterministic idle branch")
            finally:
                self.native_home_posture_agents.difference_update(agents)
            self.log("park_reached",agents=list(agents),controller="relative_ee_cartesian",
                     joint_error=joint_error)
            return
        for agent in agents:
            self.command[0,AGENTS.index(agent)*8:AGENTS.index(agent)*8+7] = self.env.scene[f"robot_{agent}"].data.joint_pos[0,self.joints[agent]]
        streak = 0
        for _ in range(220):
            errors = []
            for agent in agents:
                robot = self.env.scene[f"robot_{agent}"]
                current = robot.data.joint_pos[0,self.joints[agent]]
                delta = self.home[agent]-current
                command = self.command[0,AGENTS.index(agent)*8:AGENTS.index(agent)*8+7]
                command += (self.home[agent]-command).clamp(-.035,.035)
                errors.append(float(delta.abs().max()))
            self.tick()
            streak = streak+1 if max(errors)<.006 else 0
            if streak >= 3:
                self.log("park_reached",agents=list(agents),joint_error=max(errors))
                return
        self.log("park_failed",agents=list(agents),joint_error=max(errors))
        raise TeacherFailure("Robots did not reach their inactive home pose")

    def clear_object_before_park(self, team):
        # The direct joint-space home path swept the right hand through
        # the released object. Clear its top before changing wrist
        # orientation. A horizontal sweep at this height hit the frame.
        retracted = {a:(self.tcp(a)[0][0].cpu().numpy(),self.tcp(a)[1][0].tolist()) for a in team}
        retreat_z = max(1.44,float(self.world_vertices("object")[:,2].max())+.24)
        if self.env.cfg.shape == "triangle" and getattr(self,"triangle_right_shoulder_margin",False):
            # After both hands have withdrawn from the placed object, select
            # a reachable free-space branch for the raised clearance pose.
            # Incremental IK from the loaded right grasp hits joint6's upper
            # limit even though a bounded pose solution exists on another branch.
            above = {a:([p[0],p[1],retreat_z],q) for a,(p,q) in retracted.items()}
            self.joint_waypoint(above,label="object_release_clear_top")
            return
        for index in range(100):
            fraction = .5-.5*math.cos(math.pi*(index+1)/100)
            self.tick({a:([p[0],p[1],p[2]+fraction*(retreat_z-p[2])],q)
                       for a,(p,q) in retracted.items()})
        above = {a:([p[0],p[1],retreat_z],q) for a,(p,q) in retracted.items()}
        self.move(above,label="object_release_clear_top")

    def opposed_pose_transfer(self, team, *, place, grasp_targets, grasp_axis, right_pitch=0., target_force=10., closed_grasp=False, finger_pinch=False):
        """Diagnostic physical transport with cargo feedback; no kinematic attachment.

        The open-loop hand path can end at the commanded location while the
        cargo tips between the fingers. Calibrate the loaded contact and
        close the loop on the measured body pose throughout the carry.
        """
        from scipy.spatial.transform import Rotation
        from .teacher_contacts import FingerForceBalance
        obj = self.env.scene["object"]
        shape = self.env.cfg.shape
        axis = np.asarray(grasp_axis,dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-6:
            raise ValueError("Opposing grasp requires a finite nonzero 3D axis")
        axis = axis / np.linalg.norm(axis)
        if target_force!=10.:
            # The higher-force preload hit the positional correction ceiling
            # at the approach gain (0.65), producing only about 12 N. Use the
            # same bounded motor correction as the loaded pose controller.
            self.opposed_loaded_grasp = True
        balances, sensors, indices = {}, {}, {}
        for agent,sign in zip(team,(1.,-1.)):
            _,q = grasp_targets[agent]
            rotation = matrix_from_quat(torch.tensor(q)).cpu().numpy()
            balances[agent] = FingerForceBalance(self.finger_collision_vertices(agent),rotation,axis*sign,
                                                 yaw_balance=not (closed_grasp or finger_pinch))
            if closed_grasp:
                balances[agent].compression_lower = -.010
            balances[agent].target_force = target_force
            sensors[agent] = self.env.scene[f"{agent}_contacts"]
            indices[agent] = [sensors[agent].body_names.index(n) for n in ("panda_leftfinger","panda_rightfinger")]
        settled = 0
        track_preload = shape == "rectangle" and (bool(getattr(self,"rectangle_right_source_pitch",0.))
            or bool(getattr(self,"rectangle_aligned_regrasp_active",False)))
        preload_origin = obj.data.root_pos_w[0].cpu().numpy().copy()
        preload_rotation = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy().copy()
        for _ in range(0 if finger_pinch else 160):
            targets = {}
            delta = np.eye(3)
            position_shift = np.zeros(3)
            if track_preload:
                # The pitched-source trial turned the object by 5.3 degrees
                # during preload. Follow its material faces so the fingertip
                # balancer need not counter that drift against stale targets.
                measured_delta = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()@preload_rotation.T
                yaw = math.atan2(measured_delta[1,0],measured_delta[0,0])
                delta = Rotation.from_euler("z",yaw).as_matrix()
                # Full pose following in trial021 chased the cargo 31 cm
                # along the supply belt and amplified its tip. Keep the
                # initial grasp centre and upright contact plane fixed.
            for agent,(p,q) in grasp_targets.items():
                rotation = matrix_from_quat(torch.tensor(q)).cpu().numpy()
                forces = sensors[agent].data.net_forces_w[0,indices[agent]].cpu().numpy()
                position = np.asarray(p)
                if track_preload:
                    rotation = delta@rotation
                    position = preload_origin+position_shift+delta@(position-preload_origin)
                point,frame = balances[agent].update(position,rotation,forces)
                targets[agent] = (point.tolist(),quat_from_matrix(torch.tensor(frame,dtype=torch.float32)).tolist())
            self.tick(targets)
            stable = True
            preload_axis = delta@axis if track_preload else axis
            for agent,sign in zip(team,(1.,-1.)):
                forces = np.abs(sensors[agent].data.net_forces_w[0,indices[agent]].cpu().numpy()@(preload_axis*sign))
                # Closed flat-wall tips use the original paired-pusher grasp;
                # they do not form the widely separated open-finger contacts.
                if not closed_grasp:
                    stable &= forces.min()>2. and abs(forces[0]-forces[1])<3.
                if target_force!=10. or closed_grasp:
                    stable &= abs(forces.sum()-target_force)<.2*target_force
            settled = settled+1 if stable else 0
            if settled>=5:
                break
        if finger_pinch:
            # The corner routine verified both jaws gripping the cargo. Arm
            # squeezing would push the corner back out of the closing jaws.
            settled = getattr(self,"corner_pinch_streak",0)
        self.log(f"{shape}_preload",stable_contact=settled>=5,force_balance={a:b.report for a,b in balances.items()},
                 cargo_tracking=track_preload,
                 contact_mode="corner_pinch" if finger_pinch else "closed_flat" if closed_grasp else "open_paired")
        if settled<5:
            raise TeacherFailure(f"The {shape} did not maintain the required contact load on each side")
        self.require_upright_feed("object")
        if track_preload:
            measured_delta = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()@preload_rotation.T
            axis = Rotation.from_euler("z",math.atan2(measured_delta[1,0],measured_delta[0,0])).as_matrix()@axis
        self.opposed_loaded_grasp = True
        # The rectangle trial retained balanced fingertip forces but reached
        # the 25 mm common-position correction cap during carry. Allow more
        # teacher compensation while keeping the same physical tracking gates
        # and the same bounded per-step motor commands.
        position_correction_limit = .04 if shape == "rectangle" else .025
        # The rectangle's base-margin trial kept all joints off their stops,
        # but its recorded rotation integral exceeded the 0.12 rad correction
        # ceiling. Increase compensation, not the measured success tolerance.
        rotation_correction_limit = .18 if shape == "rectangle" else .12
        # Rectangle trial 016 was still converging (7.76 -> 6.56 mm) when
        # the previous 60-iteration dwell ended. Keep the 6 mm gate and
        # permit more settling for this optional face-grasp controller.
        # Native EE commands pass through a second measured differential-IK
        # solve and converge more slowly than the legacy joint target.  The
        # cylinder's rotational phase is symmetric; use an 8 mm / 0.035 rad
        # intermediate tracking gate, while final centering, containment and
        # upright physics checks remain unchanged.
        native_cylinder = shape == "cylinder" and self.native_ee_control
        native_rectangle = shape == "rectangle" and self.native_ee_control
        # A success-box rectangle remained held at the correct lift height but
        # the second DLS stage still had 25.9 mm / 0.124 rad of common cargo
        # error when the 120-iteration intermediate servo expired.  Give the
        # native rectangle the same 200-iteration settling budget used by the
        # low lift waypoint.  Keep the measured gates and final task checks.
        carry_settling_iterations = (200 if native_rectangle else
                                     120 if (shape == "rectangle" or self.native_ee_control) else 60)
        # The corner pinch can retain the rectangle while the two redundant
        # Panda branches settle with a small common cargo-pose offset.  Six
        # audited failures were inspected frame-by-frame: two were still
        # converging at 12--15 mm and 0.064--0.066 rad when the old waypoint
        # gate stopped them.  Let those physically safe carries continue.
        # The post-release checks below remain stricter than the task contract:
        # centered within 45 mm, stationary, and upright within five degrees.
        position_tracking_tolerance = (.018 if native_rectangle else
                                       .008 if native_cylinder else .006)
        rotation_tracking_tolerance = (.075 if native_rectangle else
                                       .035 if native_cylinder else .02)
        self.log(f"{shape}_pose_controller",position_correction_limit_m=position_correction_limit,
                 rotation_correction_limit_rad=rotation_correction_limit,
                 carry_settling_iterations=carry_settling_iterations,
                 position_tracking_tolerance_m=position_tracking_tolerance,
                 rotation_tracking_tolerance_rad=rotation_tracking_tolerance,
                 target_force_per_hand_n=None if finger_pinch else target_force)
        origin = obj.data.root_pos_w[0].cpu().numpy().copy()
        initial_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy().copy()
        desired_r = initial_r.copy()
        references = {}
        for agent,sign in zip(team,(1.,-1.)):
            p,q = self.tcp(agent)
            r = matrix_from_quat(q)[0].cpu().numpy()
            references[agent] = (initial_r.T@(p[0].cpu().numpy()-origin),initial_r.T@r)
            balances[agent] = FingerForceBalance(self.finger_collision_vertices(agent),r,axis*sign,
                                                 yaw_balance=not (closed_grasp or finger_pinch))
        integral_p,integral_r = np.zeros(3),np.zeros(3)
        squeeze = 0.
        last_targets = {}
        def servo(position):
            nonlocal integral_p,integral_r,squeeze,last_targets
            for _ in range(200 if position[2]<origin[2]+.05 else carry_settling_iterations):
                actual = obj.data.root_pos_w[0].cpu().numpy()
                actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
                dp = position-actual
                dr = Rotation.from_matrix(desired_r@actual_r.T).as_rotvec()
                integral_p = np.clip(integral_p+.02*dp,-.03,.03)
                integral_r = np.clip(integral_r+.02*dr,-.12,.12)
                cp,cr = .5*dp+integral_p,.5*dr+integral_r
                cp *= min(1.,position_correction_limit/max(float(np.linalg.norm(cp)),1e-9))
                cr *= min(1.,rotation_correction_limit/max(float(np.linalg.norm(cr)),1e-9))
                corrected_r = Rotation.from_rotvec(cr).as_matrix()@desired_r
                forces = {a:sensors[a].data.net_forces_w[0,indices[a]].cpu().numpy() for a in team}
                normals = {a:corrected_r@references[a][1]@balances[a].local_normal for a in team}
                mean_force = np.mean([np.abs(forces[a]@normals[a]).sum() for a in team])
                squeeze = (0. if finger_pinch else
                    float(np.clip(squeeze+np.clip(.00003*(target_force-mean_force),-.00015,.00015),-.010,.020)))
                targets = {}
                for agent in team:
                    p,r = references[agent]
                    hand_r = balances[agent].balance_rotation(corrected_r@r,forces[agent])
                    hand_p = position+cp+corrected_r@p+normals[agent]*squeeze
                    targets[agent] = (hand_p.tolist(),quat_from_matrix(torch.tensor(hand_r,dtype=torch.float32)).tolist())
                self.tick(targets)
                last_targets = targets
                actual = obj.data.root_pos_w[0].cpu().numpy()
                actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
                error = [float(np.linalg.norm(position-actual)),float(np.linalg.norm(Rotation.from_matrix(desired_r@actual_r.T).as_rotvec()))]
                if (error[0] < position_tracking_tolerance
                        and error[1] < rotation_tracking_tolerance):
                    return
            self.log(f"{shape}_pose_tracking_failed",target_position=position,target_rotation=desired_r,error=error,
                     hand_targets=targets,squeeze_m=squeeze,force_balance={a:b.report for a,b in balances.items()},
                     integral_position=integral_p,integral_rotation=integral_r,
                     position_correction_limit_m=position_correction_limit,
                     rotation_correction_limit_rad=rotation_correction_limit)
            raise TeacherFailure(f"The {shape} did not follow the cooperative pose command")
        if shape == "rectangle" and (getattr(self,"rectangle_source_alignment_probe",False)
                or getattr(self,"rectangle_source_align_regrasp",False)):
            # Keep the randomized source pose. Rotate by motor contact while
            # the supply belt supports the cargo, before attempting a regrasp.
            yaw = math.atan2(initial_r[1,0],initial_r[0,0])
            angle = (math.pi/4-yaw)%(math.pi/2)-math.pi/4
            self.log("rectangle_source_alignment_start",yaw_change_deg=math.degrees(angle))
            for index in range(120):
                desired_r = Rotation.from_euler("z",angle*(index+1)/120).as_matrix()@initial_r
                servo(origin)
                if index%20 == 19:
                    self.log("rectangle_source_alignment_waypoint",waypoint=index+1)
            self.require_upright_feed("object")
            actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
            actual_yaw = math.atan2(actual_r[1,0],actual_r[0,0])
            error = abs((actual_yaw+math.pi/4)%(math.pi/2)-math.pi/4)
            self.log("rectangle_source_alignment_measurement",yaw_error_rad=error)
            if error>.02:
                raise TeacherFailure("Supported rectangle did not reach the world-axis alignment")
            if (not getattr(self, "disable_safety_abort", False)
                    and self.max_nonfinger_contact_n>20.):
                raise TeacherFailure("Supported rectangle alignment exceeded the nonfinger contact limit")
            if getattr(self,"rectangle_source_alignment_probe",False):
                return dict(source_alignment_verified=True,source_alignment_yaw_error_rad=error,
                            task_success_measured=False)
            # The original source X is too close to the left base for the
            # closed-jaw grasp, forcing the rolled wrist branch that stopped
            # during trial004 carry. Slide the supported cargo between the
            # bases before releasing it; this is physical motor contact.
            source_center_x = -.5*(2.19496+1.25517)
            source_center = origin.copy()
            source_center[0] = source_center_x
            for index in range(120):
                servo(origin+(source_center-origin)*(index+1)/120)
            self.log("rectangle_supported_source_centered",target_position=source_center)
            self.opposed_loaded_grasp = False
            axis = desired_r@initial_r.T@axis
            self.set_gripper(team,True)
            for agent in team:
                robot = self.env.scene[f"robot_{agent}"]
                i = AGENTS.index(agent)
                self.command[0,8*i:8*i+7] = robot.data.joint_pos[0,self.joints[agent]]
            self.tick(steps=5)
            release = {a:(self.tcp(a)[0][0].cpu().numpy(),self.tcp(a)[1][0].tolist()) for a in team}
            for index in range(60):
                self.tick({a:((p-axis*sign*.04*(index+1)/60).tolist(),q)
                           for (a,(p,q)),sign in zip(release.items(),(1.,-1.))})
            release = {a:(self.tcp(a)[0][0].cpu().numpy(),self.tcp(a)[1][0].tolist()) for a in team}
            for index in range(100):
                self.tick({a:((p+np.array([0.,0.,.25])*(index+1)/100).tolist(),q)
                           for a,(p,q) in release.items()})
            for agent in team:
                self.park((agent,))
            self.tick(steps=100)
            self.require_upright_feed("object")
            actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
            actual_yaw = math.atan2(actual_r[1,0],actual_r[0,0])
            error = abs((actual_yaw+math.pi/4)%(math.pi/2)-math.pi/4)
            speed = float(obj.data.root_com_vel_w[0,:3].norm())
            center_error = abs(float(obj.data.root_pos_w[0,0])-source_center_x)
            self.log("rectangle_source_regrasp_ready",yaw_error_rad=error,linear_speed_m_s=speed,
                     source_center_error_m=center_error)
            if error>.035 or speed>.02 or center_error>.035:
                raise TeacherFailure("Rectangle moved out of alignment during source release")
            # At the centered source, the original closed-jaw orientation
            # has a bounded approach/carry/lowering path for both arms.
            # Publish CLEAR/DONE only after central placement completes.
            open_regrasp = bool(getattr(self,"rectangle_open_regrasp",False))
            overrides = dict(rectangle_source_align_regrasp=False,rectangle_face_grasp=open_regrasp,
                             rectangle_face_pose_feedback=open_regrasp,rectangle_right_source_pitch=0.,
                             rectangle_grasp_force=10.,
                             rectangle_aligned_regrasp_active=True,
                             rectangle_grasp_height=.25,rectangle_left_base_margin=False,
                             rectangle_carry_roll=0.,rectangle_carry_align=0.)
            previous = {name:getattr(self,name,None) for name in overrides}
            self.log("rectangle_regrasp_mode",open_fingertips=open_regrasp,target_force_per_hand_n=10.)
            try:
                for name,value in overrides.items():
                    setattr(self,name,value)
                result = self.object_transfer_probe(place=place)
                result.update(source_alignment_verified=True,source_alignment_yaw_error_rad=error)
                return result
            finally:
                for name,value in previous.items():
                    setattr(self,name,value)
        staged_lift = place and shape == "rectangle" and bool(getattr(self,"rectangle_right_source_pitch",0.))
        # The pitched right grasp hit joint7 at 0.507 m lift in trial023.
        # Open wrist travel at 0.45 m, then complete the same 0.54 m lift.
        high = origin+np.array([0.,0.,(.45 if staged_lift else .54) if place else .20])
        count = 208 if staged_lift else (250 if place else 100)
        for index in range(count):
            servo(origin+(high-origin)*(index+1)/count)
        lift = float(obj.data.root_pos_w[0,2])-float(origin[2])
        self.log(f"{shape}_source_lift" if staged_lift else f"{shape}_pose_lift",object_lift_m=lift)
        if lift < (.42 if staged_lift else (.50 if place else .16)):
            raise TeacherFailure(f"{shape.capitalize()} pose control did not maintain its grasp")
        if not place:
            self.opposed_loaded_grasp = False
            return dict(object_lift_m=lift,task_success_measured=False)
        pitch = right_pitch
        if pitch:
            # The horizontal right grasp reaches joint7's lower stop and
            # sweeps link4 into the belt while lowering. Rotate the wrist
            # about the physical fingertip contact while maintaining cargo pose.
            from .teacher_contacts import paired_finger_plane
            agent = "south_right"
            relative_p,relative_r = references[agent]
            balance = balances[agent]
            world_p,world_r = high+initial_r@relative_p,initial_r@relative_r
            normal = world_r@balance.local_normal
            leading = []
            for finger in balance.fingers:
                points = finger@world_r.T
                distances = points@normal
                leading.append(points[distances>distances.max()-2e-5].mean(0))
            contact = world_p+np.mean(leading,axis=0)
            if staged_lift:
                from .teacher_contacts import calibrated_finger_plane_motion
                _,_,calibration = calibrated_finger_plane_motion(
                    balance.fingers,world_p,world_r,normal,contact,world_r)
                calibrated_normal = np.asarray(calibration["normal"])
                axis = -calibrated_normal
                balances["south_left"].local_normal = (initial_r@references["south_left"][1]).T@axis
                self.log("rectangle_wrist_calibration",**calibration)
            for index in range(60):
                candidate = world_r@Rotation.from_euler("y",pitch*(index+1)/60,degrees=True).as_matrix()
                if staged_lift:
                    hand_p,hand_r,_ = calibrated_finger_plane_motion(
                        balance.fingers,world_p,world_r,normal,contact,candidate)
                else:
                    hand_p,hand_r,_ = paired_finger_plane(balance.fingers,candidate,normal,contact)
                references[agent] = (initial_r.T@(hand_p-high),initial_r.T@hand_r)
                balance.local_normal = hand_r.T@(calibrated_normal if staged_lift else normal)
                servo(high)
            self.log(f"{shape}_carry_wrist_reoriented",agent=agent,local_y_change_deg=pitch)
        if staged_lift:
            start = high.copy()
            high = origin+np.array([0.,0.,.54])
            for index in range(42):
                servo(start+(high-start)*(index+1)/42)
            lift = float(obj.data.root_pos_w[0,2])-float(origin[2])
            self.log("rectangle_pose_lift",object_lift_m=lift)
            if lift < .50:
                raise TeacherFailure("The rectangle did not complete the lift after opening wrist travel")
        if shape == "rectangle":
            roll = getattr(self,"rectangle_carry_roll",0.)
            align = getattr(self,"rectangle_carry_align",0.)
            if roll:
                from .teacher_contacts import paired_finger_plane
                for agent in team:
                    relative_p,relative_r = references[agent]
                    balance = balances[agent]
                    world_p,world_r = high+initial_r@relative_p,initial_r@relative_r
                    normal = world_r@balance.local_normal
                    leading = []
                    for finger in balance.fingers:
                        points = finger@world_r.T
                        distance = points@normal
                        leading.append(points[distance>distance.max()-2e-5].mean(0))
                    contact = world_p+np.mean(leading,axis=0)
                    for index in range(60):
                        candidate = Rotation.from_rotvec(normal*math.radians(roll)*(index+1)/60).as_matrix()@world_r
                        hand_p,hand_r,_ = paired_finger_plane(balance.fingers,candidate,normal,contact)
                        references[agent] = (initial_r.T@(hand_p-high),initial_r.T@hand_r)
                        balance.local_normal = hand_r.T@normal
                        servo(high)
                    self.log("rectangle_carry_wrist_reoriented",agent=agent,inward_axis_roll_deg=roll)
            if align:
                # Rotate the grasped cargo physically toward a less oblique
                # transport axis. The same body-pose and contact controller
                # executes every intermediate orientation; no pose is written.
                angle = float(np.clip(-math.atan2(axis[1],axis[0]),-math.radians(align),math.radians(align)))
                for index in range(120):
                    desired_r = Rotation.from_euler("z",angle*(index+1)/120).as_matrix()@initial_r
                    servo(high)
                axis = desired_r@initial_r.T@axis
                self.log("rectangle_cargo_yaw_aligned",yaw_change_deg=math.degrees(angle),grasp_axis=axis)
        if float(self.world_vertices("object")[:,2].min())<1.17:
            raise TeacherFailure(f"The carried {shape} did not clear the main conveyor frame")
        center_x = -.5*(2.19496+1.25517)
        centered = np.array([center_x,high[1],high[2]])
        destination = np.array([center_x,0.,high[2]])
        for start,end,count in ((high,centered,70),(centered,destination,200)):
            for index in range(count):
                fraction = .5-.5*math.cos(math.pi*(index+1)/count)
                servo(start+(end-start)*fraction)
        self.log(f"{shape}_pose_above_center")
        bottom = float(self.world_vertices("object")[:,2].min())
        placed = destination-np.array([0.,0.,max(0.,bottom-.90)])
        for index in range(120):
            servo(destination+(placed-destination)*(index+1)/120)
        self.log(f"{shape}_pose_placed")
        self.opposed_loaded_grasp = False
        if closed_grasp:
            self.rectangle_regrasp_loaded = False
        if finger_pinch:
            self.set_gripper(team,True)
            for agent in team:
                robot = self.env.scene[f"robot_{agent}"]
                self.command[0,8*AGENTS.index(agent):8*AGENTS.index(agent)+7] = robot.data.joint_pos[0,self.joints[agent]]
            self.tick(steps=10)
            last_targets = {a:(self.tcp(a)[0][0].cpu().numpy(),self.tcp(a)[1][0].cpu().tolist()) for a in team}
        # A long sideways withdrawal hit right link3 against the conveyor.
        # Separate the tips before clearing the object's top and parking.
        for index in range(50):
            self.tick({a:((np.asarray(p)-axis*sign*.025*(index+1)/50).tolist(),q)
                       for (a,(p,q)),sign in zip(last_targets.items(),(1.,-1.))})
        self.clear_object_before_park(team)
        # On the raised release poses, simultaneous joint-space parking made
        # the two hands cross over the south conveyor. Keep the other hand at
        # its cleared pose while each robot returns home, then publish CLEAR.
        self.log(f"{shape}_sequential_park",order=list(team))
        for agent in team:
            self.park((agent,))
        self.tick(steps=100)
        position = obj.data.root_pos_w[0].cpu().numpy()
        velocity = obj.data.root_com_vel_w[0].cpu().numpy()
        if float(matrix_from_quat(obj.data.root_quat_w)[0,2,1])<math.cos(math.radians(5.)):
            raise TeacherFailure(f"The released {shape} tipped during arm retreat")
        if np.linalg.norm(position[:2]-[center_x,0.])>.045 or abs(position[2]-.890265)>.025 or np.linalg.norm(velocity[:3])>.02:
            raise TeacherFailure(f"The {shape} was not released stably at the central assembly site")
        self.finish_team(team)
        return dict(object_lift_m=lift,object_transfer_verified=True,task_success_measured=False)

    def triangle_pose_transfer(self, team, *, place, grasp_targets):
        """Carry the triangular object using measured pose and fingertip forces."""
        from scipy.spatial.transform import Rotation
        from .teacher_contacts import FingerForceBalance
        obj = self.env.scene["object"]
        # The flat face initially touches only one of its open fingers. Balance
        # that contact while the object is still supported by the supply belt,
        # then calibrate the loaded grasp reference used by the pose controller.
        face_agent = next(a for a in team if a != self.triangle_vertex_agent)
        sign = 1. if face_agent == team[0] else -1.
        face_p,face_q = grasp_targets[face_agent]
        face_r = matrix_from_quat(torch.tensor(face_q)).cpu().numpy()
        face_balance = FingerForceBalance(self.finger_collision_vertices(face_agent),face_r,
                                         self.triangle_grasp_axis*sign)
        sensor = self.env.scene[f"{face_agent}_contacts"]
        ids = [sensor.body_names.index(n) for n in ("panda_leftfinger","panda_rightfinger")]
        settled = 0
        for _ in range(160):
            forces = sensor.data.net_forces_w[0,ids].cpu().numpy()
            corrected_p,corrected_r = face_balance.update(np.asarray(face_p),face_r,forces)
            targets = dict(grasp_targets)
            targets[face_agent] = (corrected_p.tolist(),quat_from_matrix(torch.tensor(corrected_r,dtype=torch.float32)).tolist())
            self.tick(targets)
            forces = np.abs(sensor.data.net_forces_w[0,ids].cpu().numpy()@(face_r@face_balance.local_normal))
            settled = settled+1 if forces.min()>2. and abs(forces[0]-forces[1])<3. else 0
            if settled>=5:
                break
        self.log("triangle_face_preload",agent=face_agent,force_balance=face_balance.report,stable_contact=settled>=5)
        if settled<5:
            raise TeacherFailure("The triangular object's flat face did not maintain two fingertip contacts")
        self.triangle_loaded_grasp = True
        self.triangle_source_lifting = True
        origin = obj.data.root_pos_w[0].cpu().numpy().copy()
        initial_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
        references,balances = {},{}
        # Calibrate to the physical grasp, including compliance at contact.
        axis = self.triangle_grasp_axis
        for agent,sign in zip(team,(1.,-1.)):
            p,q = self.tcp(agent)
            r = matrix_from_quat(q)[0].cpu().numpy()
            references[agent] = (initial_r.T@(p[0].cpu().numpy()-origin),initial_r.T@r)
            balances[agent] = FingerForceBalance(self.finger_collision_vertices(agent),r,axis*sign)
        integral_p,integral_r = np.zeros(3),np.zeros(3)
        squeeze = 0.
        last_targets = {}
        # The pitched-source trial retained contact during the wrist turn,
        # but reached the 25 mm common-position correction ceiling. Reserve
        # additional compensation only for that experimental grasp.
        pitched_source = bool(getattr(self,"triangle_applied_left_pitch",0.)
                              or getattr(self,"triangle_applied_right_pitch",0.))
        position_correction_limit = .04 if pitched_source else .025
        lift_settling = getattr(self,"triangle_lift_settling",60) if pitched_source else 60
        position_integral_limit = .03
        rotation_correction_limit = .12
        rotation_integral_limit = .12
        self.log("triangle_pose_controller",position_correction_limit_m=position_correction_limit,
                 pitched_lift_settling_iterations=lift_settling,
                 left_bounded_lift=bool(getattr(self,"triangle_left_bounded_lift",False)
                                       and getattr(self,"triangle_applied_left_pitch",0.)))
        if pitched_source:
            self.log("triangle_grasp_calibration",object_origin=origin,object_rotation=initial_r,
                     grasp_references={a:dict(position=p,rotation=r) for a,(p,r) in references.items()},
                     finger_geometry={a:b.fingers for a,b in balances.items()},
                     local_normals={a:b.local_normal for a,b in balances.items()})
        def servo(position,rotation, *, settling_iterations=None):
            nonlocal integral_p,integral_r,squeeze,last_targets
            # During lift-off, belt contact and the fingertip force controller
            # must settle together. Keep the same pose tolerances throughout.
            iterations = 200 if position[2]<origin[2]+.05 else (
                lift_settling if self.triangle_source_lifting else 60)
            if (getattr(self,"triangle_left_bounded_transfer",False)
                    and getattr(self,"triangle_early_left_wrist_turn",False)
                    and getattr(self,"triangle_applied_left_pitch",0.) == 30.
                    and getattr(self,"triangle_loaded_grasp",False)
                    and not self.triangle_source_lifting):
                iterations = getattr(self,"triangle_transfer_settling",60)
            for _ in range(settling_iterations or iterations):
                actual = obj.data.root_pos_w[0].cpu().numpy()
                actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
                dp = position-actual
                dr = Rotation.from_matrix(rotation@actual_r.T).as_rotvec()
                integral_p = np.clip(integral_p+.02*dp,-position_integral_limit,position_integral_limit)
                integral_r = np.clip(integral_r+.02*dr,-rotation_integral_limit,rotation_integral_limit)
                correction_p,correction_r = .5*dp+integral_p,.5*dr+integral_r
                correction_p *= min(1.,position_correction_limit/max(float(np.linalg.norm(correction_p)),1e-9))
                correction_r *= min(1.,rotation_correction_limit/max(float(np.linalg.norm(correction_r)),1e-9))
                corrected_r = Rotation.from_rotvec(correction_r).as_matrix()@rotation
                forces,normals = {},{}
                for agent in team:
                    sensor = self.env.scene[f"{agent}_contacts"]
                    ids = [sensor.body_names.index(n) for n in ("panda_leftfinger","panda_rightfinger")]
                    normals[agent] = corrected_r@references[agent][1]@balances[agent].local_normal
                    forces[agent] = sensor.data.net_forces_w[0,ids].cpu().numpy()
                mean_force = np.mean([np.abs(forces[a]@normals[a]).sum() for a in team])
                squeeze = float(np.clip(squeeze+np.clip(.00003*(10.-mean_force),-.00015,.00015),-.010,.020))
                targets = {}
                for agent in team:
                    p,r = references[agent]
                    hand_r = corrected_r@r
                    # The open hand on the flat face can balance two contacts.
                    # The closed vertex hand has insufficient finger separation.
                    if agent != self.triangle_vertex_agent:
                        hand_r = balances[agent].balance_rotation(hand_r,forces[agent])
                    hand_p = position+correction_p+corrected_r@p+normals[agent]*squeeze
                    targets[agent] = (hand_p.tolist(),quat_from_matrix(torch.tensor(hand_r,dtype=torch.float32)).tolist())
                self.tick(targets)
                last_targets = targets
                actual = obj.data.root_pos_w[0].cpu().numpy()
                actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
                error = [float(np.linalg.norm(position-actual)),float(np.linalg.norm(Rotation.from_matrix(rotation@actual_r.T).as_rotvec()))]
                if error[0]<.006 and error[1]<.02:
                    return
            self.log("triangle_pose_tracking_failed",target_position=position,target_rotation=rotation,error=error,
                     hand_targets=targets,squeeze_m=squeeze,force_balance={a:b.report for a,b in balances.items()},
                     integral_position=integral_p,integral_rotation=integral_r,
                     position_correction_limit_m=position_correction_limit,
                     rotation_correction_limit_rad=rotation_correction_limit,
                     rotation_integral_limit_rad=rotation_integral_limit)
            raise TeacherFailure("The triangle did not follow the cooperative pose command")
        full_high = origin+np.array([0.,0.,.54 if place else .20])
        early_turn = bool(place and getattr(self,"triangle_early_left_wrist_turn",False)
                          and getattr(self,"triangle_applied_left_pitch",0.)==30.)
        first_lift_steps = 139 if early_turn else (250 if place else 100)
        for index in range(first_lift_steps):
            servo(origin+(full_high-origin)*(index+1)/(250 if place else 100),initial_r)
        high = origin+(full_high-origin)*139/250 if early_turn else full_high.copy()
        lift = float(obj.data.root_pos_w[0,2])-float(origin[2])
        self.log("triangle_pre_turn_lift" if early_turn else "triangle_pose_lift",object_lift_m=lift)
        if lift < (.28 if early_turn else (.50 if place else .16)):
            raise TeacherFailure("Triangle pose control did not maintain its grasp")
        if not early_turn:
            self.triangle_source_lifting = False
        if getattr(self,"triangle_applied_right_pitch",0.):
            self.log("triangle_lift_posture_released")
        if not place:
            self.triangle_loaded_grasp = False
            return dict(object_lift_m=lift,task_success_measured=False)
        if early_turn:
            # Reserve additional feedback rotation for this experimental
            # loaded grasp after its original lift prefix. The measured
            # pose acceptance limits remain 6 mm and 0.02 rad.
            rotation_correction_limit = getattr(self,"triangle_early_turn_rotation_limit",.12)
            rotation_integral_limit = rotation_correction_limit
            self.log("triangle_early_turn_compensation",
                     rotation_correction_limit_rad=rotation_correction_limit,
                     rotation_integral_limit_rad=rotation_integral_limit)
        # The source grasp folds joint6 toward its upper stop. Keeping that
        # exact hand orientation prevents reaching the middle conveyor even
        # though another IK branch exists. Reorient the left grasp
        # gradually while the object-pose controller preserves the actual cargo.
        actor = "south_left"
        relative_p,relative_r = references[actor]
        old_normal = relative_r@balances[actor].local_normal
        requested_left_pitch = getattr(self,"triangle_left_carry_pitch",-20.)
        applied_left_pitch = requested_left_pitch if early_turn or requested_left_pitch>=-20. else -20.
        if requested_left_pitch < -20.:
            self.log("triangle_left_carry_pitch_plan",requested_pitch_deg=requested_left_pitch,
                     applied_pitch_deg=applied_left_pitch,early_left_wrist_turn=early_turn)
        left_change = applied_left_pitch-getattr(self,"triangle_applied_left_pitch",0.)
        if getattr(self,"triangle_applied_left_tool_roll",False):
            # Rz(pi) swaps the fingers without changing the approach axis.
            # Conjugating the original local-Y turn preserves its world pose.
            left_change = -left_change
        pivoted = bool(getattr(self,"triangle_applied_left_pitch",0.))
        measured_pivot = pivoted and getattr(self,"triangle_vertex_contact_pivot",False)
        prism_contact = pivoted and getattr(self,"triangle_vertex_prism_contact",False)
        if prism_contact:
            from .teacher_contacts import prism_fingertip_pose
            prism_vertices = self.local_vertices("object")
            base_contact,report = prism_fingertip_pose(prism_vertices,balances[actor].fingers,
                                                     relative_r,old_normal,relative_p)
            # Preserve the loaded normal indentation, but apply the small
            # transverse correction that balances the two fingertip contacts.
            normal_body = old_normal.copy()
            normal_body[1] = 0.
            normal_body /= np.linalg.norm(normal_body)
            calibration_offset = normal_body*float((relative_p-base_contact)@normal_body)
            self.log("triangle_vertex_prism_plan",calibration_offset=calibration_offset,**report)
        if pivoted:
            from .teacher_contacts import paired_finger_plane
            balance = balances[actor]
            world_p,world_r = high+initial_r@relative_p,initial_r@relative_r
            normal = world_r@balance.local_normal
            leading = []
            for finger in balance.fingers:
                points = finger@world_r.T
                distances = points@normal
                leading.append(points[distances>distances.max()-2e-5].mean(0))
            contact = world_p+np.mean(leading,axis=0)
            if measured_pivot:
                # The pitched closed hand can support the vertex on one loaded
                # fingertip. Measure the center of load instead of assuming
                # either two wall contacts or a flat leading finger plane.
                names = ("panda_leftfinger","panda_rightfinger")
                samples = {name:[] for name in names}
                centers = []
                spread = math.inf
                cargo_path = obj.root_physx_view.prim_paths[0]
                for _ in range(20):
                    servo(high,initial_r,settling_iterations=120)
                    actual_p = obj.data.root_pos_w[0].cpu().numpy()
                    actual_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
                    frame_samples = []
                    for pair in self.current_contact_pairs.values():
                        if (pair["step"] < self.step-5 or cargo_path not in pair["actors"]
                                or pair["force_n"] < 2.):
                            continue
                        for name in names:
                            if not any(path.endswith("/RobotSouthLeft/"+name) for path in pair["actors"]):
                                continue
                            for point in pair["points"]:
                                weight = float(np.linalg.norm(point["impulse"]))
                                if weight > 1e-7:
                                    local = actual_r.T@(np.asarray(point["position"])-actual_p)
                                    samples[name].append((local,weight))
                                    frame_samples.append((local,weight))
                    if not frame_samples:
                        centers.clear()
                        spread = math.inf
                        continue
                    centers.append(np.average([p for p,w in frame_samples],axis=0,
                                              weights=[w for p,w in frame_samples]))
                    if len(centers)>=5:
                        window = np.asarray(centers[-5:])
                        spread = float(np.linalg.norm(window-window.mean(0),axis=1).max())
                    if len(centers)>=5 and spread<.003:
                        break
                if len(centers)<5 or spread>=.003:
                    self.log("triangle_vertex_pivot_unobserved",samples={n:len(v) for n,v in samples.items()},
                             consecutive_observations=len(centers),spread_m=spread if math.isfinite(spread) else None)
                    raise TeacherFailure("The vertex contact load must be stable before wrist rotation")
                measured_contact = high+initial_r@np.mean(centers[-5:],axis=0)
                self.log("triangle_vertex_contact_pivot",flat_plane_pivot=contact,contact_pivot=measured_contact,
                         samples={n:len(v) for n,v in samples.items()},spread_m=spread,
                         consecutive_observations=len(centers))
                contact = measured_contact
                local_pivot = world_r.T@(contact-world_p)
        for index in range(60):
            pitch = Rotation.from_euler("y",left_change*(index+1)/60,degrees=True).as_matrix()
            if index % 10 == 0:
                self.log("triangle_wrist_waypoint",agent=actor,waypoint=index+1,
                         local_y_change_deg=left_change*(index+1)/60)
            if pivoted:
                if prism_contact:
                    new_r = relative_r@pitch
                    new_p,report = prism_fingertip_pose(prism_vertices,balance.fingers,new_r,old_normal,relative_p)
                    hand_r = initial_r@new_r
                    hand_p = high+initial_r@(new_p+calibration_offset)
                elif measured_pivot:
                    hand_r = world_r@pitch
                    hand_p = contact-hand_r@local_pivot
                else:
                    hand_p,hand_r,_ = paired_finger_plane(balance.fingers,world_r@pitch,normal,contact)
                references[actor] = (initial_r.T@(hand_p-high),initial_r.T@hand_r)
                balance.local_normal = hand_r.T@normal
            else:
                new_r = relative_r@pitch
                references[actor] = (relative_p,new_r)
                balances[actor].local_normal = new_r.T@old_normal
            # The pitched-source pivot kept its grasp and converged from
            # 14.1 to 7.1 mm over the original 60 iterations. Give that
            # reorientation time to meet the unchanged 6 mm position gate.
            servo(high,initial_r,settling_iterations=120 if pivoted else None)
        self.log("triangle_carry_wrist_reoriented",agent=actor,local_y_change_deg=left_change,contact_pivot=pivoted)
        if prism_contact:
            self.log("triangle_vertex_prism_reoriented",**report)
        right_source_pitch = getattr(self,"triangle_applied_right_pitch",0.)
        right_pitch = getattr(self,"triangle_right_carry_pitch",0.)-right_source_pitch
        right_roll = getattr(self,"triangle_right_carry_roll",0.)
        if right_pitch or right_roll:
            if right_roll:
                # full_triangle_021 retained all fingertip contacts and wrist
                # travel, but its common correction saturated at 40 mm while
                # position error remained 7.4 mm. Reserve compensation for
                # this loaded roll after the validated left-hand rotation.
                position_correction_limit = .06
                position_integral_limit = .05
                # Trial022 reduced position error to 1.2 mm, then saturated
                # the rotation correction at 0.12 rad with 0.02025 rad error.
                rotation_correction_limit = .18
                rotation_integral_limit = .18
                self.log("triangle_roll_compensation",position_correction_limit_m=position_correction_limit,
                         position_integral_limit_m=position_integral_limit,
                         rotation_correction_limit_rad=rotation_correction_limit,
                         rotation_integral_limit_rad=rotation_integral_limit)
            # The full-camera carry reached right joint2's lower limit at
            # the central destination. Rotate about the leading contact plane
            # to preserve the grip while opening shoulder travel.
            from .teacher_contacts import paired_finger_plane
            actor = "south_right"
            relative_p,relative_r = references[actor]
            balance = balances[actor]
            world_p,world_r = high+initial_r@relative_p,initial_r@relative_r
            normal = world_r@balance.local_normal
            leading = []
            for finger in balance.fingers:
                points = finger@world_r.T
                distance = points@normal
                leading.append(points[distance>distance.max()-2e-5].mean(0))
            contact = world_p+np.mean(leading,axis=0)
            right_prism_pivot = bool(right_source_pitch and actor == self.triangle_vertex_agent)
            if right_prism_pivot:
                from .teacher_contacts import prism_fingertip_pose
                right_prism = self.local_vertices("object")
                right_normal = initial_r.T@normal
                baseline,report = prism_fingertip_pose(
                    right_prism,balance.fingers,relative_r,right_normal,relative_p)
                right_calibration = relative_p-baseline
                self.log("triangle_right_vertex_wrist_geometry",calibration_offset=right_calibration,**report)
            if right_roll:
                from .teacher_contacts import calibrated_finger_plane_motion
                _,_,calibration = calibrated_finger_plane_motion(
                    balance.fingers,world_p,world_r,normal,contact,world_r)
                calibrated_normal = np.asarray(calibration["normal"])
                # Both hands squeeze along the same material normal after
                # anchoring the geometric plan to the loaded grasp.
                axis = -calibrated_normal
                other = "south_left"
                balances[other].local_normal = (initial_r@references[other][1]).T@axis
                self.log("triangle_wrist_calibration",agent=actor,**calibration)
            for index in range(60):
                fraction = (index+1)/60
                if index % 10 == 0:
                    self.log("triangle_wrist_waypoint",agent=actor,waypoint=index+1,
                             local_y_change_deg=right_pitch*fraction,local_z_change_deg=right_roll*fraction)
                candidate = (world_r@Rotation.from_euler("y",right_pitch*fraction,degrees=True).as_matrix()
                             @Rotation.from_euler("z",right_roll*fraction,degrees=True).as_matrix())
                if right_prism_pivot:
                    point,_ = prism_fingertip_pose(right_prism,balance.fingers,
                        initial_r.T@candidate,right_normal,relative_p)
                    hand_p,hand_r = high+initial_r@(point+right_calibration),candidate
                elif right_roll:
                    hand_p,hand_r,_ = calibrated_finger_plane_motion(
                        balance.fingers,world_p,world_r,normal,contact,candidate)
                else:
                    hand_p,hand_r,_ = paired_finger_plane(balance.fingers,candidate,normal,contact)
                references[actor] = (initial_r.T@(hand_p-high),initial_r.T@hand_r)
                balance.local_normal = hand_r.T@(calibrated_normal if right_roll else normal)
                servo(high,initial_r,settling_iterations=120 if right_roll or right_prism_pivot else None)
            self.log("triangle_carry_wrist_reoriented",agent=actor,local_y_change_deg=right_pitch,
                     local_z_change_deg=right_roll)
        if early_turn:
            # Retain the loaded grasp references after reorientation and
            # finish the original 250-point lift path at its original height.
            for index in range(139,250):
                servo(origin+(full_high-origin)*(index+1)/250,initial_r)
            high = full_high.copy()
            lift = float(obj.data.root_pos_w[0,2])-float(origin[2])
            self.log("triangle_pose_lift",object_lift_m=lift,early_left_wrist_turn=True)
            if lift < .50:
                raise TeacherFailure("Triangle pose control did not maintain its grasp")
            self.triangle_source_lifting = False
        if float(self.world_vertices("object")[:,2].min())<1.17:
            raise TeacherFailure("The carried triangle did not clear the main conveyor frame")
        if getattr(self,"triangle_carry_yaw_deg",0.):
            # Rebase the grasp on measured poses after the loaded wrist turn.
            # The measured TCPs already include compliance and force balancing;
            # retaining the accumulated corrections would apply them twice.
            high = obj.data.root_pos_w[0].cpu().numpy().copy()
            yaw_start_r = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
            axis = yaw_start_r@initial_r.T@axis
            for agent,sign in zip(team,(1.,-1.)):
                p,q = self.tcp(agent)
                measured_r = matrix_from_quat(q)[0].cpu().numpy()
                references[agent] = (yaw_start_r.T@(p[0].cpu().numpy()-high),
                                     yaw_start_r.T@measured_r)
                balances[agent] = FingerForceBalance(self.finger_collision_vertices(agent),
                                                     measured_r,axis*sign)
            integral_p,integral_r = np.zeros(3),np.zeros(3)
            squeeze = 0.
            self.log("triangle_carry_yaw_calibration",yaw_change_deg=self.triangle_carry_yaw_deg,
                     object_origin=high,object_rotation=yaw_start_r,grasp_axis=axis,
                     grasp_references={a:dict(position=p,rotation=r) for a,(p,r) in references.items()},
                     local_normals={a:b.local_normal for a,b in balances.items()})
            for index in range(150):
                fraction = .5-.5*math.cos(math.pi*(index+1)/150)
                delta = Rotation.from_euler("z",self.triangle_carry_yaw_deg*fraction,degrees=True).as_matrix()
                servo(high,delta@yaw_start_r)
                if index%30==29:
                    self.log("triangle_carry_yaw_waypoint",waypoint=index+1)
            initial_r = delta@yaw_start_r
            axis = delta@axis
            self.log("triangle_carry_yaw_completed",yaw_change_deg=self.triangle_carry_yaw_deg)
            self.triangle_carry_yaw_completed = True
        if (early_turn and self.env.cfg.shape == "triangle"
                and getattr(self,"triangle_left_bounded_transfer",False)
                and getattr(self,"triangle_loaded_grasp",False)
                and not self.triangle_source_lifting
                and getattr(self,"triangle_applied_left_pitch",0.) == 30.
                and getattr(self,"triangle_transfer_rotation_limit",.18) != .18):
            # Reserve additional common-pose compensation only after the
            # complete source prefix and unchanged frame-clearance gate.
            rotation_correction_limit = self.triangle_transfer_rotation_limit
            rotation_integral_limit = rotation_correction_limit
            self.log("triangle_transfer_compensation",
                     rotation_correction_limit_rad=rotation_correction_limit,
                     rotation_integral_limit_rad=rotation_integral_limit)
        center_x = -.5*(2.19496+1.25517)
        centered = np.array([center_x,high[1],high[2]])
        destination = np.array([center_x,0.,high[2]])
        for start,end,count in ((high,centered,70),(centered,destination,200)):
            for index in range(count):
                fraction = .5-.5*math.cos(math.pi*(index+1)/count)
                servo(start+(end-start)*fraction,initial_r)
        bottom = float(self.world_vertices("object")[:,2].min())
        release_bottom = getattr(self,"triangle_release_bottom_z",.90)
        placed = destination-np.array([0.,0.,max(0.,bottom-release_bottom)])
        for index in range(120):
            servo(destination+(placed-destination)*(index+1)/120,initial_r)
        self.log("triangle_pose_placed" if release_bottom == .90 else "triangle_release_height_reached",
                 target_bottom_z=release_bottom,actual_bottom_z=float(self.world_vertices("object")[:,2].min()))
        if getattr(self,"triangle_align_object_to_cover",False):
            # At this lower pose both South arms can rotate the whole cargo.
            # Matching the supplied cover here avoids a large North rotation
            # while the cover must clear the top of the assembled object.
            cover_r = matrix_from_quat(self.env.scene["cover"].data.root_quat_w)[0].cpu().numpy()
            angle = (math.atan2(cover_r[1,0],cover_r[0,0])-math.atan2(initial_r[1,0],initial_r[0,0])
                     +math.pi/3)%(2*math.pi/3)-math.pi/3
            for index in range(150):
                delta = Rotation.from_euler("z",angle*(index+1)/150).as_matrix()
                servo(placed,delta@initial_r,settling_iterations=120)
                if index%30==29:
                    self.log("triangle_object_cover_alignment",waypoint=index+1,
                             yaw_change_deg=math.degrees(angle)*(index+1)/150)
            axis = delta@axis
            self.log("triangle_object_aligned_to_cover",yaw_change_deg=math.degrees(angle))
        self.triangle_release_clearance = True
        if release_bottom != .90:
            # Trial026 landed upright but moved 12 cm sideways while one
            # contact remained loaded during the slow separation. Remove
            # both arm position errors together, then retract from measured
            # TCPs rather than from the virtual penetration targets.
            self.set_gripper(team,True)
            for agent in team:
                robot = self.env.scene[f"robot_{agent}"]
                offset = 8*AGENTS.index(agent)
                self.command[0,offset:offset+7] = robot.data.joint_pos[0,self.joints[agent]]
            self.tick(steps=5)
            last_targets = {}
            for agent in team:
                p,q = self.tcp(agent)
                last_targets[agent] = (p[0].cpu().tolist(),q[0].cpu().tolist())
            self.log("triangle_release_unloaded")
        for index in range(60):
            self.tick({a:((np.asarray(p)-axis*sign*.08*(index+1)/60).tolist(),q)
                       for (a,(p,q)),sign in zip(last_targets.items(),(1.,-1.))})
        self.clear_object_before_park(team)
        self.park(team)
        self.tick(steps=100)
        position = obj.data.root_pos_w[0].cpu().numpy()
        velocity = obj.data.root_com_vel_w[0].cpu().numpy()
        if float(matrix_from_quat(obj.data.root_quat_w)[0,2,1])<math.cos(math.radians(5.)):
            raise TeacherFailure("The released triangle tipped during arm retreat")
        if np.linalg.norm(position[:2]-[center_x,0.])>.045 or abs(position[2]-.890265)>.025 or np.linalg.norm(velocity[:3])>.02:
            raise TeacherFailure("The triangle was not released stably at the central assembly site")
        if release_bottom != .90:
            self.log("triangle_gravity_settled",position=position,velocity=velocity)
        self.finish_team(team)
        self.triangle_loaded_grasp = False
        self.triangle_release_clearance = False
        self.triangle_carry_yaw_completed = False
        return dict(object_lift_m=lift,object_transfer_verified=True,task_success_measured=False)

    @staticmethod
    def inward_quaternion(sign):
        # Horizontal fingertips clamp opposite sides while preserving wrist travel.
        angle = math.radians(0.)
        matrix = torch.tensor([[-sign*math.sin(angle), 0., sign*math.cos(angle)],
                               [0., sign, 0.], [-math.cos(angle), 0., -math.sin(angle)]])
        if sign > 0:
            matrix[:, :2] *= -1  # symmetric fingers, with wrist joint travel available for the handoff
        return quat_from_matrix(matrix).tolist()

    def cover_lift_probe(self, *, assemble=False):
        """Pinch opposite cover walls, optionally continuing into physical assembly."""
        from scipy.spatial import ConvexHull
        self.cover_wall_probe_active = True
        self.tick(steps=100 if self.memory is not None else 300)
        self.require_upright_feed("cover")
        self.log("cover_settled")
        vertices = self.world_vertices("cover")
        low, high = vertices.min(0), vertices.max(0)
        planar = np.unique(vertices[np.abs(vertices[:,2]-high[2]) < .003,:2],axis=0)
        hull = ConvexHull(planar)
        outer = planar[hull.vertices]
        inner_points = planar[[i for i in range(len(planar)) if i not in hull.vertices]]
        if len(inner_points) < 3:
            raise TeacherFailure("Cover inner wall boundary is missing")
        inner = inner_points[ConvexHull(inner_points).vertices]
        center_y = float((low[1]+high[1])/2)
        def crossings(polygon):
            result = []
            for p,q in zip(polygon,np.roll(polygon,-1,axis=0)):
                if min(p[1],q[1]) <= center_y <= max(p[1],q[1]) and abs(p[1]-q[1]) > 1e-8:
                    x = p[0]+(q[0]-p[0])*(center_y-p[1])/(q[1]-p[1])
                    normal = np.array([q[1]-p[1],p[0]-q[0]])
                    result.append((float(x),normal/np.linalg.norm(normal)))
            return sorted(result,key=lambda value:value[0])
        if self.env.cfg.shape == "triangle":
            # At the bounding-box midpoint these two walls were only 136 mm
            # apart. Choose a wider section while leaving 40 mm to every
            # inner/outer corner for the fingers and palm.
            candidates = []
            for y in np.linspace(float(inner[:,1].min())+.001,float(inner[:,1].max())-.001,81):
                center_y = float(y)
                osites,isites = crossings(outer),crossings(inner)
                if len(osites)!=2 or len(isites)!=2:
                    continue
                margin = min(float(np.linalg.norm(polygon-np.array([site[0],center_y]),axis=1).min())
                             for polygon,sites in ((outer,osites),(inner,isites)) for site in sites)
                if margin>=.04:
                    width = .5*(osites[-1][0]+isites[-1][0]-osites[0][0]-isites[0][0])
                    candidates.append((width,center_y,margin))
            if not candidates:
                raise TeacherFailure("No triangular cover wall section leaves finger corner clearance")
            width,center_y,margin = max(candidates)
            self.log("triangle_wall_section",grasp_y=center_y,wall_spacing_m=width,corner_clearance_m=margin)
        outer_sites, inner_sites = crossings(outer), crossings(inner)
        targets = {}
        for agent,side in (("north_left",0),("north_right",-1)):
            x = .5*(outer_sites[side][0]+inner_sites[side][0])
            normal = outer_sites[side][1]
            y_axis = np.r_[normal,0.]
            z_axis = np.array([0.,0.,-1.])
            rotation = np.column_stack((np.cross(y_axis,z_axis),y_axis,z_axis))
            if self.env.cfg.shape=="triangle" and getattr(self,"triangle_wall_pregrasp_pitch",0.):
                from scipy.spatial.transform import Rotation
                rotation = rotation@Rotation.from_euler("y",self.triangle_wall_pregrasp_pitch,degrees=True).as_matrix()
            orientation = quat_from_matrix(torch.tensor(rotation,dtype=torch.float32)).tolist()
            targets[agent] = ([x,center_y,float(high[2])-getattr(self,"cover_wall_top_depth",.025)],orientation)
        if getattr(self,"triangle_wall_balanced_grasp",False):
            from .triangle_wall_balance import balanced_wall_grasp
            mass_center = self.env.scene["cover"].data.root_com_pos_w[0].cpu().numpy()
            palms = {a:self.body_collision_vertices(a,("panda_hand",))[0] for a in targets}
            selected,reports = balanced_wall_grasp(outer,inner,mass_center,float(low[2]),float(high[2]),palms)
            self.log("triangle_wall_balance_plan",selected=selected,candidates=reports,mass_center=mass_center,
                     cargo_local_vertices=self.local_vertices("cover"),palm_tcp_vertices=palms,
                     finger_tcp_vertices={a:self.finger_collision_vertices(a) for a in targets},
                     finger_joint_positions={a:self.env.scene[f"robot_{a}"].data.joint_pos[0,7:].cpu().numpy()
                                             for a in targets})
            if selected is None:
                raise TeacherFailure("No mass-centered wall grasp clears the cover and both palms")
            targets = {a:(p.tolist(),quat_from_matrix(torch.tensor(r,dtype=torch.float32)).tolist())
                       for a,(p,r) in selected["targets"].items()}
        self.set_gripper(targets,True)
        above = {a: ([p[0],p[1],p[2]+.18],q) for a,(p,q) in targets.items()}
        if self.env.cfg.shape == "triangle":
            # The simultaneous path crossed NorthLeft's finger with NorthRight
            # link7 before either hand reached the above-cover waypoint.
            cargo = self.env.scene["cover"]
            source_p = cargo.data.root_pos_w[0].cpu().numpy().copy()
            source_r = matrix_from_quat(cargo.data.root_quat_w)[0].cpu().numpy().copy()
            relative = {a:(source_r.T@(np.asarray(p)-source_p),
                source_r.T@matrix_from_quat(torch.tensor(q)).cpu().numpy()) for a,(p,q) in targets.items()}
            order = (("north_left","north_right") if getattr(self,"triangle_wall_pregrasp_pitch",0.)
                     else ("north_right","north_left"))
            for a in order:
                self.joint_waypoint({a:above[a]},label=f"cover_preapproach_{a}")
            # The supply belt continues feeding during the free-hand approach.
            self.require_upright_feed("cover")
            current_p = cargo.data.root_pos_w[0].cpu().numpy()
            current_r = matrix_from_quat(cargo.data.root_quat_w)[0].cpu().numpy()
            targets = {a:((current_p+current_r@p).tolist(),
                quat_from_matrix(torch.tensor(current_r@r,dtype=torch.float32)).tolist())
                for a,(p,r) in relative.items()}
            above = {a:([p[0],p[1],p[2]+.18],q) for a,(p,q) in targets.items()}
            self.move(above,label="cover_wall_tracked_preapproach")
        else:
            self.joint_waypoint(above,label="cover_preapproach")
        self.move(targets,label="cover_wall_ready")
        self.signal_ready(tuple(targets),targets)
        self.set_gripper(targets,False)
        for _ in range(20):
            self.tick(targets)
        self.log("cover_walls_grasped")
        initial = float(self.env.scene["cover"].data.root_pos_w[0,2])
        for index in range(150):
            self.tick({a: ([p[0],p[1],p[2]+.32*(index+1)/150],q) for a,(p,q) in targets.items()})
        self.log("cover_lift_probe",cover_lift_m=float(self.env.scene["cover"].data.root_pos_w[0,2])-initial)
        lift = float(self.env.scene["cover"].data.root_pos_w[0,2])-initial
        if lift < .27:
            raise TeacherFailure("Two-arm wall grasp did not lift the cover")
        if assemble or getattr(self,"cover_wall_carry_probe",False):
            from .wall_cover_teacher import wall_cover_carry_probe
            return dict(cover_lift_m=lift,**wall_cover_carry_probe(self,assemble=assemble))
        return dict(cover_lift_m=lift,task_success_measured=False)

    def cover_side_probe(self, *, assemble=False, pose_probe=False):
        """Opposed exterior contact keeps the cover's top unobstructed during assembly."""
        if assemble and getattr(self,"rectangle_cover_wall_grasp",False):
            return self.cover_lift_probe(assemble=True)
        from scipy.spatial import ConvexHull
        from isaaclab.utils.math import quat_mul
        from .teacher_contacts import paired_finger_plane, FingerForceBalance
        if assemble:
            self.cover_policy_warmup_active = True
        try:
            self.tick(steps=100 if assemble else 300)
        finally:
            self.cover_policy_warmup_active = False
        self.require_upright_feed("cover")
        vertices = self.world_vertices("cover")
        low,high = vertices.min(0),vertices.max(0)
        center = (low+high)/2
        # The rectangle's central side contact folds the left elbow to its limit.
        # Shift both contacts along the same wall section, retaining room for both fingers.
        grasp_y = float(center[1]) + (.025 if self.env.cfg.shape == "rectangle" else 0.)
        planar = vertices[np.abs(vertices[:,2]-low[2]) < .003,:2]
        polygon = planar[ConvexHull(planar).vertices]
        sites = []
        grasp_height = (getattr(self,"triangle_cover_grasp_height",.27)
                        if self.env.cfg.shape == "triangle" else .27)
        for p,q in zip(polygon,np.roll(polygon,-1,axis=0)):
            if min(p[1],q[1]) <= grasp_y <= max(p[1],q[1]) and abs(p[1]-q[1]) > 1e-8:
                x = float(p[0]+(q[0]-p[0])*(grasp_y-p[1])/(q[1]-p[1]))
                outward = np.array([q[1]-p[1],p[0]-q[0],0.])
                outward /= np.linalg.norm(outward)
                sites.append((np.array([x,grasp_y,float(low[2])+grasp_height]),-outward))
        sites.sort(key=lambda value:value[0][0])
        team = ("north_left","north_right")
        height = float(low[2])+grasp_height
        # Two separated fingers on each parallel wall resist cover tilt during travel.
        self.set_gripper(team,True)
        vertex_agent = None
        if self.env.cfg.shape == "triangle":
            # Two sloping walls push the cover sideways out of the grasp.
            # Oppose a face midpoint with its vertex, as for the solid prism.
            candidates = []
            for index in range(3):
                first = .5*(polygon[index]+polygon[(index+1)%3])
                second = polygon[(index+2)%3]
                if first[0] > second[0]:
                    first,second = second,first
                axis = (second-first)/np.linalg.norm(second-first)
                candidates.append((float(axis[0]),first,second,axis))
            _,first,second,axis = max(candidates,key=lambda candidate:candidate[0])
            vertex_agent = team[0] if np.linalg.norm(polygon-first,axis=1).min()<1e-5 else team[1]
            sites = [(np.r_[first,height],np.r_[axis,0.]),(np.r_[second,height],np.r_[-axis,0.])]
            self.set_gripper((vertex_agent,),False)
            self.tick(steps=50)
            self.log("triangle_cover_antipodal_plan",vertex_agent=vertex_agent,sites=sites)
        ready,clamp = {},{}
        for agent,site,sign in ((team[0],sites[0],1.),(team[1],sites[-1],-1.)):
            # Tilt the fingertip axis downward so link6 clears the raised supply rails.
            angle = math.radians(50. if agent == "north_left" else 25.)
            if self.env.cfg.shape == "triangle" and agent == "north_right":
                angle = math.radians(getattr(self,"triangle_cover_right_source_pitch",25.))
            if agent == vertex_agent == "north_left":
                # The apex is closer to this base than the old sloping-wall
                # site. A steeper tool avoids the measured elbow joint stop.
                angle = math.radians(75.)
            normal = site[1]
            downward = np.array([0.,0.,-1.])
            triangle_cover_filter = (self.env.cfg.shape == "triangle"
                and getattr(self,"triangle_cover_reachability",False))
            if (agent == "north_left" and (triangle_cover_filter or (self.env.cfg.shape == "cylinder"
                    and getattr(self,"cylinder_cover_left_reachability",False)))):
                # The 50-degree source grasp in seed1104732 reached the elbow
                # stop 12 mm above ready. Search complete source grasp poses,
                # preserving the authored fingertip contact and elbow travel.
                from .teacher_kinematics import PandaKinematics
                robot = self.env.scene[f"robot_{agent}"]
                base = matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
                base_p = robot.data.root_pos_w[0].cpu().numpy()
                fingers = self.finger_collision_vertices(agent)
                reports,selected = [],None
                # The 60-degree triangle probe passed endpoint IK but hit
                # link1/link5 while lifting. The full 75-degree lift passed.
                candidate_angles = (75.,) if triangle_cover_filter else (60.,75.)
                for degrees in candidate_angles:
                    theta = math.radians(degrees)
                    z = normal*math.cos(theta)+downward*math.sin(theta)
                    x = downward*math.cos(theta)-normal*math.sin(theta)
                    r = np.column_stack((x,np.cross(z,x),z))
                    tcp,r,_ = paired_finger_plane(fingers,r,normal,site[0])
                    ready_p = tcp-normal*.012+np.array([0.,0.,.025])
                    clamp_p = tcp+normal*.002
                    model = PandaKinematics()
                    model.limits[0,0] = .1
                    model.limits[3,0] = max(model.limits[3,0],-2.95)
                    seed = np.array([1.6,-1.,0.,-2.8,-1.5,1.6,-.5])
                    if triangle_cover_filter:
                        import sys
                        descriptor = (Path(sys.prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/
                            "site-packages/isaacsim/exts/isaacsim.robot_motion.motion_generation/motion_policy_configs/franka/rmpflow/robot_descriptor.yaml")
                        model.filter_shoulder_wrist_collision(descriptor)
                        model.limits[5,1] = min(model.limits[5,1],3.3)
                        seed = robot.data.joint_pos[0,self.joints[agent]].cpu().numpy().copy()
                    report = dict(angle_deg=degrees,reachable=True)
                    for phase,point in (("pre",ready_p+[0.,0.,.18]),("ready",ready_p),
                                        ("clamp",clamp_p),("lift",clamp_p+[0.,0.,.54])):
                        try:
                            seed = model.solve(base.T@(point-base_p),base.T@r,seed,
                                               attempts=24 if triangle_cover_filter else 12)
                        except ValueError:
                            report.update(reachable=False,failed_phase=phase)
                            break
                    reports.append(report)
                    if report["reachable"]:
                        selected = degrees
                        break
                self.log("triangle_cover_pitch_plan" if triangle_cover_filter else "cylinder_cover_pitch_plan",
                         selected_angle_deg=selected,candidates=reports)
                if selected is None:
                    raise TeacherFailure("No left cover grasp angle preserves the required elbow travel")
                angle = math.radians(selected)
            if agent == "north_left" and self.env.cfg.shape == "cylinder":
                self.cylinder_cover_left_angle = math.degrees(angle)
            inward = normal*math.cos(angle)+downward*math.sin(angle)
            x_axis = sign*(downward*math.cos(angle)-normal*math.sin(angle))
            rotation = np.column_stack((x_axis,np.cross(inward,x_axis),inward))
            contact = site[0]
            fingers = self.finger_collision_vertices(agent)
            center_tcp,rotation,geometry = paired_finger_plane(fingers,rotation,normal,contact)
            if agent == vertex_agent and triangle_cover_filter:
                from .teacher_contacts import prism_fingertip_pose
                cargo = self.env.scene["cover"]
                cargo_p = cargo.data.root_pos_w[0].cpu().numpy()
                cargo_r = matrix_from_quat(cargo.data.root_quat_w)[0].cpu().numpy()
                local_vertices = (vertices-cargo_p)@cargo_r
                local_tcp,geometry_report = prism_fingertip_pose(
                    local_vertices,fingers,cargo_r.T@rotation,cargo_r.T@normal,
                    cargo_r.T@(center_tcp-cargo_p))
                center_tcp = cargo_p+cargo_r@local_tcp
                self.log("triangle_cover_vertex_grasp_geometry",agent=agent,**geometry_report)
            elif agent == vertex_agent:
                # Intersect each closed finger with the two actual sloping
                # sides; the sharp apex is not a planar fingertip support.
                direction = normal[:2]
                tangent = np.array([-direction[1],direction[0]])
                section = np.column_stack((polygon@direction,polygon@tangent))
                transverse = float(center_tcp[:2]@tangent)
                supports = []
                for finger in fingers:
                    candidates_s = []
                    for offset in (finger@rotation.T)[:,:2]:
                        value_t = transverse+float(offset@tangent)
                        hits = []
                        for p,q in zip(section,np.roll(section,-1,axis=0)):
                            if min(p[1],q[1]) <= value_t <= max(p[1],q[1]) and abs(p[1]-q[1])>1e-8:
                                hits.append(p[0]+(q[0]-p[0])*(value_t-p[1])/(q[1]-p[1]))
                        if hits:
                            candidates_s.append(min(hits)-float(offset@direction))
                    if not candidates_s:
                        raise TeacherFailure("Closed finger misses the triangular cover vertex")
                    supports.append(min(candidates_s))
                center_tcp[:2] = direction*float(np.mean(supports))+tangent*transverse
            self.cover_force_balance[agent] = FingerForceBalance(fingers,rotation,normal,yaw_balance=agent!=vertex_agent)
            if agent == vertex_agent and triangle_cover_filter:
                from .teacher_contacts import PrismVertexForceBalance
                self.cover_force_balance[agent] = PrismVertexForceBalance(
                    fingers,rotation,normal,cargo_r@np.asarray(geometry_report["transverse_direction"]),
                    geometry_report["contact_depth_derivative"])
            orientation = quat_from_matrix(torch.tensor(rotation,dtype=torch.float32)).tolist()
            # Approach slightly above the contact, then descend while moving away from the base.
            ready[agent] = ((center_tcp-normal*.012+np.array([0.,0.,.025])).tolist(),orientation)
            clamp[agent] = ((center_tcp+normal*.002).tolist(),orientation)
            self.log("finger_plane_plan",agent=agent,geometry=geometry)
        controlled_cover_source = (self.env.cfg.shape == "triangle"
            and getattr(self,"triangle_cover_reachability",False)
            and getattr(self,"triangle_cover_grasp_height",.27)==.20)
        if controlled_cover_source:
            source_cover = self.env.scene["cover"]
            source_p = source_cover.data.root_pos_w[0].cpu().numpy().copy()
            source_r = matrix_from_quat(source_cover.data.root_quat_w)[0].cpu().numpy().copy()
        pre = {a:([p[0],p[1],p[2]+.18],q) for a,(p,q) in ready.items()}
        self.joint_waypoint(pre,label="cover_side_preapproach",outside_elbows=True)
        if self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_reachability",False):
            # Only the left arm needs the alternate joint path. Sending the
            # right vertex gripper through joint interpolation in trial029
            # swept one fingertip into the cover before the ready waypoint.
            self.joint_waypoint({"north_left":ready["north_left"]},
                                label="cover_side_ready",outside_elbows=True)
            self.move({"north_right":ready["north_right"]},label="cover_side_right_ready")
        else:
            self.move(ready,label="cover_side_ready")
        self.signal_ready(team,ready)
        for index in range(100):
            fraction = .5-.5*math.cos(math.pi*(index+1)/100)
            self.tick({a:((np.asarray(ready[a][0])+(np.asarray(p)-ready[a][0])*fraction).tolist(),q)
                       for a,(p,q) in clamp.items()})
        for _ in range(20):
            self.tick(clamp)
        self.cover_force_feedback = True
        if controlled_cover_source:
            # Following the drifting body in probe010 recovered both contacts
            # but moved the arms into the frame and into self contact. Hold
            # one shared cargo pose while establishing the low source grasp.
            self.cover_grasp_reference = {a:(source_r.T@(np.asarray(p)-source_p),
                source_r.T@matrix_from_quat(torch.tensor(q)).cpu().numpy()) for a,(p,q) in clamp.items()}
            self.cover_integral_p,self.cover_integral_r = np.zeros(3),np.zeros(3)
            self.cover_squeeze = 0.
            self.cover_pose_control = True
            self.log("triangle_cover_source_pose_control",target_position=source_p,target_rotation=source_r)
        preload_ticks = 120 if self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_reachability",False) else 60
        for _ in range(preload_ticks):
            if controlled_cover_source:
                self.cover_pose_tick(source_p,source_r)
            else:
                self.tick(clamp)
        self.log("cover_side_clamped")
        if self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_reachability",False):
            sensor = self.env.scene[f"{vertex_agent}_contacts"]
            ids = [sensor.body_names.index(n) for n in ("panda_leftfinger","panda_rightfinger")]
            rotation = matrix_from_quat(torch.tensor(clamp[vertex_agent][1])).cpu().numpy()
            normal = rotation@self.cover_force_balance[vertex_agent].local_normal
            forces = np.abs(sensor.data.net_forces_w[0,ids].cpu().numpy()@normal)
            self.log("triangle_cover_vertex_preload",agent=vertex_agent,normal_forces_n=forces)
            if forces.min()<2.:
                raise TeacherFailure("Triangle cover vertex needs contact on both fingertips before lift")
        initial = float(self.env.scene["cover"].data.root_pos_w[0,2])
        for index in range(270):
            if controlled_cover_source:
                self.cover_pose_tick(source_p+[0.,0.,.54*(index+1)/270],source_r)
            else:
                self.tick({a:([p[0],p[1],p[2]+.54*(index+1)/270],q) for a,(p,q) in clamp.items()})
        raised = {a:([p[0],p[1],p[2]+.54],q) for a,(p,q) in clamp.items()}
        for _ in range(20):
            if controlled_cover_source:
                self.cover_pose_tick(source_p+[0.,0.,.54],source_r)
            else:
                self.tick(raised)
        lift = float(self.env.scene["cover"].data.root_pos_w[0,2])-initial
        self.log("cover_side_lift",cover_lift_m=lift)
        if lift < .50:
            raise TeacherFailure("Exterior cover grasp did not maintain the required clearance")
        if not assemble and not pose_probe:
            return dict(cover_lift_m=lift,task_success_measured=False)
        cover = self.env.scene["cover"]
        obj = self.env.scene["object"]
        pivot = cover.data.root_pos_w[0].cpu().numpy().copy()
        destination = obj.data.root_pos_w[0].cpu().numpy().copy()
        cr = matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy()
        obr = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
        # Preserve the loaded contact reference while correcting the measured cargo pose.
        self.cover_grasp_reference = {a:(cr.T@(np.asarray(p)-pivot),
            cr.T@matrix_from_quat(torch.tensor(q)).cpu().numpy()) for a,(p,q) in self.last_cover_targets.items()}
        self.cover_integral_p,self.cover_integral_r = np.zeros(3),np.zeros(3)
        self.cover_squeeze = 0.
        for balance in self.cover_force_balance.values():
            # The calibrated grasp already contains the lift's wrist correction.
            balance.yaw = 0.
            if hasattr(balance,"transverse"):
                balance.transverse = 0.
        self.cover_pose_control = True
        if self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_reachability",False):
            # Isolate the loaded controller transition from wrist motion.
            # Holding exactly the lifted pose must work before reorientation.
            self.log("triangle_cover_pose_hold_start")
            for _ in range(20):
                self.cover_pose_tick(pivot,cr)
            self.log("triangle_cover_pose_hold_passed")
        # The source rail needs a downward wrist, but retaining that orientation
        # at the middle conveyor puts the right hand beyond its pose workspace.
        # Once lifted clear, rotate around the finger contact rather than moving
        # the cargo or demanding an unreachable wrist pose.
        from scipy.spatial.transform import Rotation
        wrist_changes = [("north_right",15.)]
        if self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_reachability",False):
            # The lower side grasp needs a steeper source tool to keep link6
            # above the supply frame. Return to the same 10-degree carry tilt.
            wrist_changes = [("north_right",getattr(self,"triangle_cover_right_source_pitch",25.)-10.)]
        if self.env.cfg.shape == "cylinder":
            # The round cover retains its full 30 cm object clearance. A
            # shallower left wrist makes that higher central pose reachable.
            wrist_changes.append(("north_left",25.-self.cylinder_cover_left_angle))
        elif self.env.cfg.shape == "triangle" and getattr(self,"triangle_cover_left_pitch_change",0.):
            wrist_changes.append(("north_left",self.triangle_cover_left_pitch_change))
        elif self.env.cfg.shape == "triangle" and vertex_agent == "north_left":
            # The steep apex grasp clears the source, but its central target
            # exceeds the wrist workspace. Reorient above the frame first.
            wrist_changes.append(("north_left",-35.))
        for actor,pitch_change in wrist_changes:
            balance = self.cover_force_balance[actor]
            old_p,old_r = self.cover_grasp_reference[actor]
            world_p,world_r = pivot+cr@old_p,cr@old_r
            normal = world_r@balance.local_normal
            leading = []
            for finger in balance.fingers:
                points = finger@world_r.T
                distance = points@normal
                leading.append(points[distance>distance.max()-2e-5].mean(0))
            contact = world_p+np.mean(leading,axis=0)
            calibrate_triangle_wrist = (self.env.cfg.shape == "triangle"
                and getattr(self,"triangle_cover_reachability",False))
            if calibrate_triangle_wrist:
                from .teacher_contacts import calibrated_finger_plane_motion
                _,_,calibration = calibrated_finger_plane_motion(
                    balance.fingers,world_p,world_r,normal,contact,world_r)
                self.log("triangle_cover_wrist_calibration",agent=actor,**calibration)
            vertex_pivot = calibrate_triangle_wrist and actor == vertex_agent
            if vertex_pivot:
                # Preserve contact with both actual sloped prism sides as
                # the closed fingers rotate. A single loaded-point pivot in
                # probe002 still lost the cover after three degrees.
                from .teacher_contacts import prism_fingertip_pose
                cargo_p = cover.data.root_pos_w[0].cpu().numpy()
                cargo_r = matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy()
                prism_vertices = (self.world_vertices("cover")-cargo_p)@cargo_r
                local_normal = cr.T@normal
                baseline_p,geometry_report = prism_fingertip_pose(
                    prism_vertices,balance.fingers,old_r,local_normal,old_p)
                calibration_offset = old_p-baseline_p
                self.log("triangle_cover_vertex_wrist_geometry",agent=actor,
                         calibration_offset=calibration_offset,**geometry_report)
            for index in range(50):
                candidate = world_r@Rotation.from_euler("y",pitch_change*(index+1)/50,degrees=True).as_matrix()
                if vertex_pivot:
                    hand_r = candidate
                    local_p,_ = prism_fingertip_pose(
                        prism_vertices,balance.fingers,cr.T@candidate,local_normal,old_p)
                    hand_p = pivot+cr@(local_p+calibration_offset)
                    contact_normal = normal
                elif calibrate_triangle_wrist:
                    hand_p,hand_r,calibration = calibrated_finger_plane_motion(
                        balance.fingers,world_p,world_r,normal,contact,candidate)
                    contact_normal = np.asarray(calibration["normal"])
                else:
                    hand_p,hand_r,_ = paired_finger_plane(balance.fingers,candidate,normal,contact)
                    contact_normal = normal
                self.cover_grasp_reference[actor] = (cr.T@(hand_p-pivot),cr.T@hand_r)
                balance.local_normal = hand_r.T@contact_normal
                self.cover_pose_tick(pivot,cr)
                if calibrate_triangle_wrist and (index==0 or index%10==9):
                    self.log("triangle_cover_wrist_waypoint",agent=actor,waypoint=index+1,
                             local_y_change_deg=pitch_change*(index+1)/50)
            self.log("cover_carry_wrist_reoriented",agent=actor,local_y_change_deg=pitch_change)
        horizontal = cr[:,0].copy()
        horizontal[2] = 0.
        horizontal /= np.linalg.norm(horizontal)
        upright = np.column_stack((horizontal,[0.,0.,1.],np.cross(horizontal,[0.,0.,1.])))
        self.cover_pose_tick(pivot,upright)
        self.log("cover_upright")
        if pose_probe:
            return dict(cover_lift_m=lift,cover_upright_probe=True,task_success_measured=False)
        # Keep a measured 20 mm margin over the object while reducing unnecessary
        # reach. The main frame top is 1.1555 m; the 1.18 m floor clears it too.
        carry_z = max(float(self.world_vertices("object")[:,2].max())+.020,1.18)
        start_z = float(pivot[2])
        for index in range(30):
            target = pivot.copy()
            target[2] = start_z+(carry_z-start_z)*(index+1)/30
            self.cover_pose_tick(target,upright)
        pivot[2] = carry_z
        self.log("cover_carry_height",root_height_m=carry_z)
        period = {"rectangle":math.pi/2,"triangle":2*math.pi/3,"cylinder":2*math.pi}[self.env.cfg.shape]
        yaw = (math.atan2(obr[1,0],obr[0,0])-math.atan2(cr[1,0],cr[0,0])+period/2)%period-period/2
        if self.env.cfg.shape == "cylinder":
            yaw = 0.
        def rotated(fraction):
            angle = yaw*fraction
            rot = np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]])
            return rot @ upright
        for index in range(100):
            self.cover_pose_tick(pivot,rotated((index+1)/100))
            if index%25 == 0:
                self.log("cover_rotation",fraction=(index+1)/100)
        aligned = rotated(1.)
        translation = np.r_[destination[:2]-pivot[:2],0.]
        for index in range(180):
            fraction = .5-.5*math.cos(math.pi*(index+1)/180)
            self.cover_pose_tick(pivot+translation*fraction,aligned)
            if index%30 == 0:
                self.log("cover_carry",fraction=fraction)
        above = pivot+translation
        self.cover_pose_tick(above,aligned,precise=True)
        self.log("cover_above_object")
        if self.world_vertices("cover")[:,2].min() < self.world_vertices("object")[:,2].max()+.005:
            raise TeacherFailure("Cover did not clear the object before seating")
        if self.assembly_measurement()["containment_violation_m"] > 0.:
            raise TeacherFailure("The held cover is not aligned with the object's insertion footprint")
        descent = float(above[2]-obj.data.root_pos_w[0,2])-.008
        for index in range(150):
            self.cover_pose_tick(above-[0.,0.,descent*(index+1)/150],aligned)
        for _ in range(20):
            self.cover_pose_tick(above-[0.,0.,descent],aligned)
        self.log("cover_seated_before_release")
        seated = dict(self.last_cover_targets)
        if self.env.cfg.shape == "rectangle":
            # Begin the empty-hand retreat from measured poses rather than
            # the loaded penetration commands. A further 25 mm lateral
            # move hit right link3 at seed105778; 15 mm clears the wall
            # before the upward segment without that long side sweep.
            seated = {a:(self.tcp(a)[0][0].cpu().numpy().tolist(),self.tcp(a)[1][0].tolist()) for a in team}
        self.cover_force_feedback = False
        self.cover_pose_control = False
        for index in range(60):
            released = {}
            for agent,(p,q) in seated.items():
                rotation = matrix_from_quat(torch.tensor(q)).numpy()
                direction = rotation@self.cover_force_balance[agent].local_normal
                distance = .015 if self.env.cfg.shape == "rectangle" else .025
                released[agent] = ((np.asarray(p)-direction*distance*(index+1)/60).tolist(),q)
            self.tick(released)
        # Long lateral or diagonal retraction overturned assembled cargo.
        # Clear the walls, then lift before the home path.  Opening the fingers
        # can rotate an unloaded wrist away from its loaded grasp orientation.
        # Once the cover is released, preserve that measured free-hand
        # orientation instead of commanding an unnecessary return rotation.
        released = {
            agent: (position, self.tcp(agent)[1][0].cpu().tolist())
            for agent, (position, _quaternion) in released.items()
        }
        self.move(released,label="cover_release_clear_wall")
        start = {a:(self.tcp(a)[0][0].cpu().numpy(),self.tcp(a)[1][0].tolist()) for a in team}
        for index in range(120):
            fraction = .5-.5*math.cos(math.pi*(index+1)/120)
            self.tick({a:([p[0],p[1],p[2]+.30*fraction],q) for a,(p,q) in start.items()})
        self.move({a:([p[0],p[1],p[2]+.30],q) for a,(p,q) in start.items()},label="cover_release_clear_top")
        if self.env.cfg.shape == "cylinder" and getattr(self,"cylinder_cover_left_reachability",False):
            # The reserved left shoulder changes the free-hand home path;
            # simultaneous returns crossed the left fingers and right wrist.
            self.log("cylinder_cover_sequential_park",order=list(team))
            for agent in team:
                self.park((agent,))
        else:
            self.park(team)
        self.tick(steps=100)
        result = self.assembly_measurement()
        self.log("assembly_measurement",measurement=result)
        if not result["assembly_verified"]:
            raise TeacherFailure("Released cover is not fully seated around the object")
        self.finish_team(team)
        return dict(cover_lift_m=lift,**result,task_success_measured=False)

    def assembly_measurement(self):
        from scipy.spatial import ConvexHull
        obj,cover = self.env.scene["object"],self.env.scene["cover"]
        cr = matrix_from_quat(cover.data.root_quat_w)[0].cpu().numpy()
        ob = matrix_from_quat(obj.data.root_quat_w)[0].cpu().numpy()
        center = cover.data.root_pos_w[0].cpu().numpy()
        case = self.local_vertices("cover")
        object_points = (self.world_vertices("object")-center)@cr
        points = np.unique(case[:,[0,2]],axis=0)
        outer = ConvexHull(points)
        inner = points[[i for i in range(len(points)) if i not in outer.vertices]]
        if len(inner)<3:
            return {"assembly_verified":False,"reason":"missing inner boundary"}
        hull = ConvexHull(inner)
        violation = float((object_points[:,[0,2]]@hull.equations[:,:2].T+hull.equations[:,2]).max())
        height_error = float(abs(cover.data.root_pos_w[0,2]-obj.data.root_pos_w[0,2]))
        upright = float(min(cr[2,1],ob[2,1]))
        return dict(assembly_verified=violation<.00025 and height_error<.018 and upright>math.cos(math.radians(5)),
                    containment_violation_m=violation,height_error_m=height_error,upright_alignment=upright)

    def object_transfer_probe(self, *, place=False):
        """Development-only actual grasp/lift attempt, never a complete-task success."""
        if getattr(self,"rectangle_corner_grasp",False):
            from .corner_teacher import rectangle_corner_transfer
            return rectangle_corner_transfer(self,place=place)
        if self.memory is None:
            self.tick(steps=300)
        self.require_upright_feed("object")
        self.log("settled")
        plan_position = self.env.scene["object"].data.root_pos_w[0].cpu().numpy().copy()
        plan_rotation = matrix_from_quat(self.env.scene["object"].data.root_quat_w)[0].cpu().numpy().copy()
        vertices = self.world_vertices("object")
        low, high = vertices.min(0), vertices.max(0)
        center = (low + high)/2
        grasp_height = getattr(self,"rectangle_grasp_height",.25) if self.env.cfg.shape == "rectangle" else .25
        grasp_height *= getattr(self.env.cfg,"object_scale",1.)
        height = low[2] + grasp_height
        # Use the actual polygon's centerline intersections rather than AABB corners.
        points = vertices[np.abs(vertices[:, 2]-low[2]) < .005, :2]
        from scipy.spatial import ConvexHull
        polygon = points[ConvexHull(points).vertices]
        intersections = []
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            if min(p[1],q[1]) <= center[1] <= max(p[1],q[1]) and abs(p[1]-q[1]) > 1e-8:
                intersections.append(float(p[0]+(q[0]-p[0])*(center[1]-p[1])/(q[1]-p[1])))
        left, right = min(intersections), max(intersections)
        team = ("south_left", "south_right")
        frames = {team[0]: self.inward_quaternion(1.), team[1]: self.inward_quaternion(-1.)}
        rectangle_faces = self.env.cfg.shape == "rectangle" and getattr(self,"rectangle_face_grasp",False)
        triangle_tracking = self.env.cfg.shape == "triangle" and getattr(self,"triangle_tracked_approach",False)
        if self.env.cfg.shape == "triangle" or rectangle_faces:
            # Roll the left hand by pi about its approach axis. The two open
            # fingertips still straddle the vertex; the wrist now has travel
            # to reach the low grasp without folding link5 into link1.
            # For the rotated rectangle, try the opposite wrist branch after
            # the unrolled wrist hit the supply frame during closure.
            rotation = matrix_from_quat(torch.tensor(frames[team[0]]))@torch.diag(torch.tensor([-1.,-1.,1.]))
            frames[team[0]] = quat_from_matrix(rotation).tolist()
        source_pitch = getattr(self,"rectangle_right_source_pitch",0.) if rectangle_faces else 0.
        if source_pitch:
            from scipy.spatial.transform import Rotation
            rotation = (matrix_from_quat(torch.tensor(frames[team[1]])).cpu().numpy()
                        @Rotation.from_euler("y",source_pitch,degrees=True).as_matrix())
            frames[team[1]] = quat_from_matrix(torch.tensor(rotation,dtype=torch.float32)).tolist()
            self.log("rectangle_source_pitch_plan",agent=team[1],local_y_change_deg=source_pitch)
        self.set_gripper(team,self.env.cfg.shape in ("triangle","cylinder") or rectangle_faces)
        if rectangle_faces:
            # Read collision geometry only after the commanded jaws have opened.
            self.tick(steps=50)
        shaped_sites = None
        if self.env.cfg.shape in ("triangle","cylinder") or rectangle_faces:
            # Squeezing two sloped sides at a shared world-Y ejects the triangle
            # along the wedge. Use a face midpoint and its opposite vertex so
            # the grasp line lies inside both opposing contact friction cones.
            if self.env.cfg.shape == "triangle":
                candidates = []
                for index in range(3):
                    first = .5*(polygon[index]+polygon[(index+1)%3])
                    second = polygon[(index+2)%3]
                    if first[0] > second[0]:
                        first,second = second,first
                    axis = (second-first)/np.linalg.norm(second-first)
                    candidates.append((float(axis[0]),first,second,axis))
                _,first,second,axis = max(candidates,key=lambda candidate:candidate[0])
                # Wide fingers let the sharp vertex enter the palm before
                # both tips meet its sloping faces. Narrow only that hand;
                # preserve wide contacts on the opposite flat face. This
                # remains the same binary gripper action used by the policy.
                vertex_agent = team[0] if np.linalg.norm(polygon-first,axis=1).min()<1e-5 else team[1]
                self.triangle_applied_left_pitch = 0.
                self.triangle_applied_right_pitch = 0.
                self.triangle_applied_left_tool_roll = False
                source_pitch = getattr(self,"triangle_left_source_pitch",0.)
                if vertex_agent == team[0] and source_pitch:
                    # The horizontal vertex grasp places the palm over the
                    # supply rail. Pitch the fingertips down so the palm sits
                    # higher; the grasp section is recomputed below from meshes.
                    theta = math.radians(source_pitch)
                    c,s = math.cos(theta),math.sin(theta)
                    pitch = torch.tensor([[c,0.,s],[0.,1.,0.],[-s,0.,c]],dtype=torch.float32)
                    frames[team[0]] = quat_from_matrix(matrix_from_quat(torch.tensor(frames[team[0]]))@pitch).tolist()
                    self.triangle_applied_left_pitch = source_pitch
                    self.log("triangle_source_pitch_plan",agent=team[0],local_y_change_deg=source_pitch)
                right_source_pitch = getattr(self,"triangle_right_source_pitch",0.)
                if vertex_agent == team[1] and right_source_pitch:
                    from scipy.spatial.transform import Rotation
                    rotation = (matrix_from_quat(torch.tensor(frames[team[1]])).cpu().numpy()
                                @Rotation.from_euler("y",right_source_pitch,degrees=True).as_matrix())
                    frames[team[1]] = quat_from_matrix(torch.tensor(rotation,dtype=torch.float32)).tolist()
                    self.triangle_applied_right_pitch = right_source_pitch
                    self.log("triangle_source_pitch_plan",agent=team[1],local_y_change_deg=right_source_pitch)
                if getattr(self,"triangle_left_tool_roll",False):
                    rotation = matrix_from_quat(torch.tensor(frames[team[0]])) @ torch.diag(torch.tensor([-1.,-1.,1.]))
                    frames[team[0]] = quat_from_matrix(rotation).tolist()
                    self.triangle_applied_left_tool_roll = True
                    self.log("triangle_left_tool_roll_plan",agent=team[0],local_z_change_deg=180.,
                             vertex_grasp=vertex_agent==team[0])
                if vertex_agent == team[1] and getattr(self,"triangle_right_vertex_roll",False):
                    # With the vertex on the right, the old grasp reached
                    # joint7's lower stop during carry (seed2106833). Try the
                    # symmetric closed-finger orientation on another wrist branch.
                    rotation = matrix_from_quat(torch.tensor(frames[team[1]])) @ torch.diag(torch.tensor([-1.,-1.,1.]))
                    frames[team[1]] = quat_from_matrix(rotation).tolist()
                self.set_gripper((vertex_agent,),False)
                self.tick(steps=50)
                self.triangle_vertex_agent = vertex_agent
                self.triangle_grasp_axis = np.r_[axis,0.]
            elif rectangle_faces:
                # World-X squeezing of a rotated rectangle drove the object
                # 7--9 cm along Y in seeds107876/108925. Opposing face centers
                # align the applied force with both surface normals.
                if len(polygon) != 4:
                    raise TeacherFailure("The rectangular grasp requires four hull corners")
                midpoints = .5*(polygon+np.roll(polygon,-1,axis=0))
                candidates = []
                for index in range(2):
                    first,second = midpoints[index],midpoints[index+2]
                    if first[0] > second[0]:
                        first,second = second,first
                    axis = (second-first)/np.linalg.norm(second-first)
                    candidates.append((float(axis[0]),first,second,axis))
                # A face near world X can put the left ready pose beyond the
                # elbow limit. Check both opposite-face pairs through approach,
                # low grasp, and lift before committing either robot.
                from .teacher_kinematics import PandaKinematics
                reports = []
                selected = None
                for candidate in sorted(candidates,key=lambda value:value[0],reverse=True):
                    _,first,second,axis = candidate
                    yaw = np.array([[axis[0],-axis[1],0.],[axis[1],axis[0],0.],[0.,0.,1.]])
                    report = dict(axis=axis.tolist(),reachable=True)
                    for agent,site,sign in ((team[0],first,1.),(team[1],second,-1.)):
                        robot = self.env.scene[f"robot_{agent}"]
                        base = matrix_from_quat(robot.data.root_quat_w)[0].cpu().numpy()
                        origin = robot.data.root_pos_w[0].cpu().numpy()
                        orientation = yaw@matrix_from_quat(torch.tensor(frames[agent])).cpu().numpy()
                        seed = robot.data.joint_pos[0,self.joints[agent]].cpu().numpy()
                        kinematics = PandaKinematics()
                        self.rectangle_source_frame_filter(kinematics,agent,origin,base)
                        for phase,gap,z in (("pre",.06,height+.23),("ready",.045,height),
                                            ("lift",-.012,height+(.52 if place else .20))):
                            position = np.r_[site-axis*sign*gap,z]
                            try:
                                seed = kinematics.solve(base.T@(position-origin),base.T@orientation,seed)
                            except ValueError:
                                report.update(reachable=False,failed_agent=agent,failed_phase=phase)
                                break
                        if not report["reachable"]:
                            break
                    reports.append(report)
                    if report["reachable"]:
                        selected = candidate
                        break
                self.log("rectangle_face_reachability",candidates=reports)
                if selected is None:
                    raise TeacherFailure("Neither opposite rectangle face pair has reachable grasp and lift poses")
                _,first,second,axis = selected
            else:
                first,second = np.array([left,center[1]]),np.array([right,center[1]])
                axis = np.array([1.,0.])
            shaped_sites = (first,second,axis)
            rotation = torch.tensor([[axis[0],-axis[1],0.],[axis[1],axis[0],0.],[0.,0.,1.]],dtype=torch.float32)
            frames = {a:quat_from_matrix(rotation@matrix_from_quat(torch.tensor(q))).tolist()
                      for a,q in frames.items()}
            # Open fingers straddle the vertex and provide separated contacts.
            # Find the first polygon intersection of each actual finger mesh,
            # instead of placing both tips at the sharp vertex itself.
            adjusted = []
            for agent,site,direction in ((team[0],first,axis),(team[1],second,-axis)):
                tangent = np.array([-direction[1],direction[0]])
                section = np.column_stack((polygon@direction,polygon@tangent))
                transverse = float(site@tangent)
                hand_r = matrix_from_quat(torch.tensor(frames[agent])).numpy()
                supports = []
                for finger in self.finger_collision_vertices(agent):
                    offsets = (finger@hand_r.T)[:,:2]
                    candidates_s = []
                    for offset in offsets:
                        value_t = transverse+float(offset@tangent)
                        hits = []
                        for p,q in zip(section,np.roll(section,-1,axis=0)):
                            if min(p[1],q[1]) <= value_t <= max(p[1],q[1]) and abs(p[1]-q[1])>1e-8:
                                hits.append(p[0]+(q[0]-p[0])*(value_t-p[1])/(q[1]-p[1]))
                        if hits:
                            candidates_s.append(min(hits)-float(offset@direction))
                    if not candidates_s:
                        raise TeacherFailure("An open finger does not intersect the object grasp section")
                    supports.append(min(candidates_s))
                adjusted.append(direction*float(np.mean(supports))+tangent*transverse)
            if self.env.cfg.shape == "triangle" and getattr(self,"triangle_applied_right_pitch",0.):
                from .teacher_contacts import prism_fingertip_pose
                actor = team[1]
                hand_r = matrix_from_quat(torch.tensor(frames[actor])).cpu().numpy()
                local_p,report = prism_fingertip_pose(self.local_vertices("object"),
                    self.finger_collision_vertices(actor),plan_rotation.T@hand_r,
                    plan_rotation.T@np.r_[-axis,0.],
                    plan_rotation.T@(np.r_[adjusted[1],height]-plan_position))
                adjusted[1] = (plan_position+plan_rotation@local_p)[:2]
                self.log("triangle_right_source_prism_plan",**report)
            shaped_sites = (*adjusted,axis)
            self.log("object_open_contact_plan",shape=self.env.cfg.shape,left_contact=first,right_contact=second,axis=axis,
                     open_finger_tcp_sites=adjusted)
        def shaped_targets(gap,z):
            first,second,axis = shaped_sites
            return {team[0]:([*(first-axis*gap),z],frames[team[0]]),
                    team[1]:([*(second+axis*gap),z],frames[team[1]])}
        def tracked_contact_targets(gap,z_offset=0.):
            # Supply contact causes small pose drift even before any robot
            # contact. Preserve the chosen material face pair but transform
            # its sites and hand orientations using the current cargo pose.
            self.require_upright_feed("object")
            item = self.env.scene["object"]
            position = item.data.root_pos_w[0].cpu().numpy()
            delta = matrix_from_quat(item.data.root_quat_w)[0].cpu().numpy() @ plan_rotation.T
            yaw = math.atan2(delta[1,0],delta[0,0])
            c,s = math.cos(yaw),math.sin(yaw)
            rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            current_height = float(self.world_vertices("object")[:,2].min()) + grasp_height + z_offset
            result = {}
            for agent,(point,quaternion) in shaped_targets(gap,height).items():
                transformed = rotation @ (np.asarray(point)-plan_position) + position
                transformed[2] = current_height
                hand_rotation = rotation @ matrix_from_quat(torch.tensor(quaternion)).cpu().numpy()
                result[agent] = (transformed.tolist(),quat_from_matrix(torch.tensor(hand_rotation)).tolist())
            return result
        targets = {team[0]: ([left-.06, center[1], height+.23], frames[team[0]]),
                   team[1]: ([right+.06, center[1], height+.23], frames[team[1]])}
        if shaped_sites is not None:
            targets = shaped_targets(.06,height+.23)
        self.joint_waypoint(targets, label="object_preapproach")
        targets = {team[0]: ([left-.045, center[1], height], frames[team[0]]),
                   team[1]: ([right+.045, center[1], height], frames[team[1]])}
        if shaped_sites is not None:
            targets = shaped_targets(.045,height)
        if self.env.cfg.shape == "triangle" and not triangle_tracking:
            self.joint_waypoint(targets,label="object_ready")
        elif rectangle_faces or triangle_tracking or getattr(self,"rectangle_aligned_regrasp_active",False):
            # Long joint interpolation swept the palm into the cargo. Short
            # Cartesian segments preserve clearance, and fresh cargo-relative
            # targets avoid an early finger strike at a stale supply position.
            start = {a:self.tcp(a)[0][0].cpu().numpy() for a in team}
            fixed_ready_targets = targets
            for index in range(12):
                targets = tracked_contact_targets(.045) if rectangle_faces or triangle_tracking else fixed_ready_targets
                waypoint = {a:((start[a]+(np.asarray(p)-start[a])*(index+1)/12).tolist(),q)
                            for a,(p,q) in targets.items()}
                self.joint_waypoint(waypoint,label=f"object_ready_segment_{index+1:02d}")
            self.log(f"{self.env.cfg.shape}_tracked_ready" if rectangle_faces or triangle_tracking else "rectangle_regrasp_ready",
                     plan_position=plan_position,targets=targets)
        else:
            # The selected rectangle face pair has reachable low targets.
            # Cartesian descent preserves palm clearance; a direct joint-space
            # interpolation between its valid endpoints struck the object.
            self.move(targets, label="object_ready")
        self.signal_ready(team,targets)
        targets = {team[0]: ([left+.004, center[1], height], frames[team[0]]),
                   team[1]: ([right-.004, center[1], height], frames[team[1]])}
        # The aligned regrasp in trial003 produced 23.5 N per hand from
        # the old 12 mm penetration. Its balancer could retract only 2 mm.
        # Start shallower and let measured force feedback build the grip.
        contact_gap = -.004 if getattr(self,"rectangle_aligned_regrasp_active",False) else -.012
        if getattr(self,"rectangle_aligned_regrasp_active",False):
            self.log("rectangle_regrasp_contact_plan",initial_penetration_m=-contact_gap)
        if shaped_sites is not None:
            targets = shaped_targets(contact_gap,height)
        if rectangle_faces or triangle_tracking:
            targets = tracked_contact_targets(contact_gap)
        if triangle_tracking:
            from .teacher_contacts import horizontal_grasp_axis
            self.triangle_grasp_axis = horizontal_grasp_axis(
                matrix_from_quat(torch.tensor(targets[team[0]][1])).cpu().numpy())
        # Contact may stop the TCP short of its penetration target; hold rather than fake attachment.
        for _ in range(40):
            self.tick(targets)
        self.log("clamped")
        if self.env.cfg.shape == "triangle":
            return self.triangle_pose_transfer(team,place=place,grasp_targets=targets)
        if self.env.cfg.shape == "cylinder" and getattr(self,"cylinder_pose_feedback",False):
            return self.opposed_pose_transfer(team,place=place,grasp_targets=targets,grasp_axis=[1.,0.,0.],
                                             right_pitch=getattr(self,"cylinder_right_carry_pitch",0.))
        if rectangle_faces and getattr(self,"rectangle_face_pose_feedback",False):
            axis = matrix_from_quat(torch.tensor(targets[team[0]][1])).cpu().numpy()[:,2]
            return self.opposed_pose_transfer(team,place=place,grasp_targets=targets,grasp_axis=axis,
                                             target_force=getattr(self,"rectangle_grasp_force",10.),
                                             right_pitch=-getattr(self,"rectangle_right_source_pitch",0.))
        if self.env.cfg.shape == "rectangle" and getattr(self,"rectangle_aligned_regrasp_active",False):
            self.rectangle_regrasp_loaded = True
            try:
                return self.opposed_pose_transfer(team,place=place,grasp_targets=targets,
                                                 grasp_axis=[1.,0.,0.],closed_grasp=True)
            finally:
                self.rectangle_regrasp_loaded = False
        before = float(self.env.scene["object"].data.root_pos_w[0, 2])
        lift_height = .52 if place else .20
        for index in range(250 if place else 100):
            dz = lift_height * (index+1)/(250 if place else 100)
            self.tick({a: ([p[0], p[1], p[2]+dz], q) for a,(p,q) in targets.items()})
        after = float(self.env.scene["object"].data.root_pos_w[0, 2])
        self.log("lift_probe", object_lift_m=after-before)
        if after-before < .12:
            raise TeacherFailure("Two-arm contact did not lift the object")
        result = {"object_lift_m": after-before, "task_success_measured": False}
        if not place:
            return result
        if float(self.world_vertices("object")[:,2].min()) < 1.17:
            raise TeacherFailure("The carried object did not clear the main conveyor frame")
        raised = {a: ([p[0],p[1],p[2]+lift_height],q) for a,(p,q) in targets.items()}
        for _ in range(20):
            self.tick(raised)
        current = self.env.scene["object"].data.root_pos_w[0].cpu().numpy()
        center_x = -.5*(2.19496+1.25517)
        delta = np.array([center_x-current[0], -current[1], 0.])
        # Center between the bases before crossing their Y coordinate.
        for index in range(70):
            self.tick({a: ([p[0]+delta[0]*(index+1)/70,p[1],p[2]],q) for a,(p,q) in raised.items()})
        raised = {a: ([p[0]+delta[0],p[1],p[2]],q) for a,(p,q) in raised.items()}
        delta[0] = 0.
        for index in range(200):
            fraction = .5-.5*math.cos(math.pi*(index+1)/200)
            self.tick({a: ((np.asarray(p)+delta*fraction).tolist(),q) for a,(p,q) in raised.items()})
            if index % 40 == 0:
                self.log("object_carry", fraction=fraction)
        carried = {a: ((np.asarray(p)+delta).tolist(),q) for a,(p,q) in raised.items()}
        for _ in range(20):
            self.tick(carried)
        self.log("object_above_center")
        bottom = self.world_vertices("object")[:,2].min()
        drop = max(0., float(bottom)-.90)
        for index in range(100):
            self.tick({a: ([p[0],p[1],p[2]-drop*(index+1)/100],q) for a,(p,q) in carried.items()})
        placed = {a: ([p[0],p[1],p[2]-drop],q) for a,(p,q) in carried.items()}
        for _ in range(20):
            self.tick(placed)
        self.log("object_placed_before_release")
        for index in range(50):
            # After placing the rectangle, the long sideways withdrawal
            # swept right link4 into the frame at seed105778. Separate the
            # fingertips briefly, then use the existing upward clearance.
            distance = (.025 if self.env.cfg.shape == "rectangle" else .08)*(index+1)/50
            released = {a: ([p[0]+(-distance if a.endswith("left") else distance), p[1],p[2]],q)
                        for a,(p,q) in placed.items()}
            if shaped_sites is not None:
                axis = np.r_[shaped_sites[2],0.]
                released = {a:((np.asarray(p)+axis*(-distance if a.endswith("left") else distance)).tolist(),q)
                            for a,(p,q) in placed.items()}
            self.tick(released)
        if self.env.cfg.shape == "rectangle":
            self.clear_object_before_park(team)
        self.park(team)
        self.tick(steps=100)
        position = self.env.scene["object"].data.root_pos_w[0].cpu().numpy()
        velocity = self.env.scene["object"].data.root_com_vel_w[0].cpu().numpy()
        self.log("object_transfer_measurement", center_error_m=float(np.linalg.norm(position[:2]-[center_x,0.])))
        if np.linalg.norm(position[:2]-[center_x,0.]) > .045 or abs(position[2]-.890265) > .025 or np.linalg.norm(velocity[:3]) > .02:
            raise TeacherFailure("Object was not released stably at the central assembly site")
        result["object_transfer_verified"] = True
        self.finish_team(team)
        return result
