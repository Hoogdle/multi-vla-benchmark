"""Contact-force feedback producing robot pose targets, with no simulator writes."""
import math
from bisect import bisect_right
import torch


def limit_contact_position_error(error, normal, tangential_limit_m, normal_limit_m=.018):
    """Limit carry motion without attenuating an independent clamp correction.

    A contact-normal position error supplies preload against a rigid face. A
    single norm clip couples that preload to the tangential tracking error,
    reducing grip when the carry trajectory lags. These remain robot targets;
    the force feedback and joint controller determine the actual contact force.
    """
    unit = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(1e-8)
    normal_error = torch.sum(error * unit, dim=-1, keepdim=True)
    tangent = error - normal_error * unit
    tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(1e-8)
    return (tangent * torch.clamp(tangential_limit_m / tangent_norm, max=1.)
            + torch.clamp(normal_error, -normal_limit_m, normal_limit_m) * unit)


class ForceGraspController:
    def __init__(self, ops, center, quat, contact_points, wrist_quats, offsets,
                 *, force_target_n=8., max_compression_m=.018, continuous_attitude_feedback=False,
                 max_relaxation_m=0., landing_yaw_excursion_deg=0.):
        if not math.isfinite(max_relaxation_m) or not 0. <= max_relaxation_m <= .012:
            raise ValueError("Normal relaxation must be finite and within 0 to 12 mm")
        if not math.isfinite(landing_yaw_excursion_deg) or abs(landing_yaw_excursion_deg) > 15.:
            raise ValueError("Landing yaw excursion must be finite and within +/-15 degrees")
        self.landing_yaw_excursion_deg = landing_yaw_excursion_deg
        self.ops = ops
        self.center_ref, self.quat_ref = center.clone(), quat.clone()
        self.points = {a: p.clone() for a, p in contact_points.items()}
        self.wrist_quats = {a: q.clone() for a, q in wrist_quats.items()}
        self.offsets = {a: o.clone() for a, o in offsets.items()}
        self.local_points = {a: ops.quat_apply_inverse(quat, p - center) for a, p in self.points.items()}
        self.force_target_n, self.max_compression_m = force_target_n, max_compression_m
        self.continuous_attitude_feedback = continuous_attitude_feedback
        self.max_relaxation_m = max_relaxation_m
        self.compression = dict.fromkeys(self.points, .006)
        self.stage = None
        self.stable = 0
        self.belt_support = None

    def set_belt_support(self, half_extents, belt_z):
        """Keep the nominal box supported while commanding only robot wrists."""
        half = torch.as_tensor(half_extents, device=self.center_ref.device,
                               dtype=self.center_ref.dtype).reshape(3)
        if not bool(torch.isfinite(half).all()) or bool((half <= 0).any()) or not math.isfinite(belt_z):
            raise ValueError("Belt support requires positive box half-extents and a finite height")
        if self.stage is not None:
            raise ValueError("Configure belt support before the first motion stage")
        self.belt_support = half, float(belt_z)

    def supported_height(self, quat):
        half, belt_z = self.belt_support
        rotation = self.ops.matrix_from_quat(quat)
        return belt_z + torch.sum(torch.abs(rotation[:, 2, :]) * half, dim=-1)

    @staticmethod
    def angle(a, b):
        dot = torch.sum(a * b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b))
        return 2 * math.acos(min(1., abs(float(dot))))

    def axis_angle(self, axis, angle):
        return torch.cat((torch.tensor([math.cos(angle / 2)], device=axis.device),
                          axis * math.sin(angle / 2))).unsqueeze(0)

    def begin_stage(self, name, current_center, current_quat, goal_center, goal_quat, duration):
        if self.stage is None:
            self.position_bias = torch.zeros_like(current_center)
            self.rotation_bias = torch.tensor([[1., 0., 0., 0.]], device=current_center.device)
            self.last_center, self.last_quat = current_center.clone(), current_quat.clone()
        # Preserve the loaded command and its steady-state compensation. Starting
        # at the measured object pose would abruptly remove the contact preload
        # and attitude correction that were needed to hold that measured pose.
        self.start_center = self.last_center.clone() - self.position_bias
        self.start_quat = self.ops.quat_mul(self.ops.quat_inv(self.rotation_bias), self.last_quat)
        self.stage = name
        self.stage_path = None
        self.stage_joint_references = None
        self.goal_center, self.goal_quat = goal_center.clone(), goal_quat.clone()
        if self.belt_support is not None:
            self.goal_center[:, 2] = self.supported_height(goal_quat)
        self.duration = duration
        self.progress = self.stable = self.steps = 0

    def set_stage_path(self, waypoints, duration, *, joint_waypoints=None):
        """Set a nominal box command path, retaining grasp and force feedback."""
        if self.steps or self.progress or duration < 1:
            raise ValueError("A stage path must be attached before its first control step")
        fractions = [float(p["fraction"]) for p in waypoints]
        if (len(fractions) < 2 or fractions[0] != 0. or fractions[-1] != 1.
                or any(not math.isfinite(t) for t in fractions)
                or any(b <= a for a, b in zip(fractions, fractions[1:]))):
            raise ValueError("Stage path fractions must strictly increase from zero to one")
        centers = [torch.as_tensor(p["center"], device=self.start_center.device, dtype=self.start_center.dtype).reshape(1, 3) for p in waypoints]
        quats = [torch.as_tensor(p["quat_wxyz"], device=self.start_quat.device, dtype=self.start_quat.dtype).reshape(1, 4) for p in waypoints]
        if any(not bool(torch.isfinite(v).all()) for v in centers+quats):
            raise ValueError("Stage path poses must be finite")
        if any(abs(float(torch.linalg.vector_norm(q))-1.) > 1e-4 for q in quats):
            raise ValueError("Stage path quaternions must be normalized")
        for position, quat, expected_position, expected_quat in (
            (centers[0], quats[0], self.start_center, self.start_quat),
            (centers[-1], quats[-1], self.goal_center, self.goal_quat)):
            if float(torch.linalg.vector_norm(position-expected_position)) > 1e-5 or self.angle(quat, expected_quat) > 1e-3:
                raise ValueError("Stage path must preserve the loaded start and original goal")
        joint_references = None
        if joint_waypoints is not None:
            if set(joint_waypoints) != set(self.points):
                raise ValueError("Joint guidance requires both original grasp agents")
            joint_references = {a: torch.as_tensor(values, device=self.start_center.device,
                dtype=self.start_center.dtype) for a, values in joint_waypoints.items()}
            if any(v.shape != (len(fractions), 7) or not bool(torch.isfinite(v).all()) for v in joint_references.values()):
                raise ValueError("Joint guidance requires one finite seven-joint posture per waypoint")
        self.stage_path = fractions, centers, quats
        self.stage_joint_references = joint_references
        self.duration = int(duration)

    def joint_reference_targets(self):
        if self.stage_joint_references is None:
            return {}
        fractions = self.stage_path[0]
        t = min(1., self.progress/self.duration)
        right = min(bisect_right(fractions, t), len(fractions)-1)
        left = right-1
        fraction = (t-fractions[left])/(fractions[right]-fractions[left])
        return {a: torch.lerp(values[left], values[right], fraction).unsqueeze(0)
                for a, values in self.stage_joint_references.items()}

    def targets(self, center, quat, forces):
        self.steps += 1
        # The box should track the nominal object trajectory. Robot commands
        # include intentional compensation for compliance; requiring the box to
        # reach that compensated command can deadlock a correctly held grasp.
        nominal_center = self.last_center - self.position_bias
        nominal_quat = self.ops.quat_mul(self.ops.quat_inv(self.rotation_bias), self.last_quat)
        tracking = (float(torch.linalg.vector_norm(center - nominal_center)) < .020
                    and self.angle(quat, nominal_quat) < math.radians(8))
        loaded = min(forces.values()) >= 2.
        if loaded and tracking:
            self.progress += 1
        t = min(1., self.progress / self.duration)
        tau = t*t*t*(t*(t*6 - 15) + 10)
        command_center = torch.lerp(self.start_center, self.goal_center, tau)
        command_quat = self.ops.quat_slerp(self.start_quat[0], self.goal_quat[0], tau).unsqueeze(0)
        if self.stage_path is not None:
            fractions, centers, quats = self.stage_path
            right = min(bisect_right(fractions, t), len(fractions)-1)
            left = right-1
            fraction = (t-fractions[left])/(fractions[right]-fractions[left])
            command_center = torch.lerp(centers[left], centers[right], fraction)
            command_quat = self.ops.quat_slerp(quats[left][0], quats[right][0], fraction).unsqueeze(0)
        if self.stage == "land" and self.landing_yaw_excursion_deg:
            # One common rigid rotation carries both original pad frames. The
            # smooth excursion vanishes at both ends of the descent; the final
            # rail alignment and all measured release criteria remain required.
            angle = math.radians(self.landing_yaw_excursion_deg) * 16.*tau*tau*(1.-tau)*(1.-tau)
            yaw = self.axis_angle(torch.tensor([0., 0., 1.], device=center.device), angle)
            command_quat = self.ops.quat_mul(yaw, command_quat)
        at_endpoint = t >= 1. if self.stage_path is not None else tau >= .999
        if at_endpoint and loaded:
            increment = torch.clamp(.02 * (self.goal_center - center), -.00005, .00005)
            self.position_bias = torch.clamp(self.position_bias + increment, -.020, .020)
        if loaded and (at_endpoint or self.continuous_attitude_feedback):
            # Track the current nominal attitude, not the final flip attitude.
            # Applying endpoint-only feedback leaves compliance-induced tilt
            # uncorrected throughout most of a loaded carry trajectory.
            attitude_target = command_quat if self.continuous_attitude_feedback else self.goal_quat
            error = self.ops.quat_mul(attitude_target, self.ops.quat_inv(quat))
            if float(error[0, 0]) < 0:
                error = -error
            length = float(torch.linalg.vector_norm(error[0, 1:]))
            if length > 1e-8:
                angle = 2 * math.atan2(length, float(error[0, 0]))
                increment = self.axis_angle(error[0, 1:] / length, min(.0002, .01 * angle))
                self.rotation_bias = self.ops.quat_mul(increment, self.rotation_bias)
                identity = torch.tensor([[1., 0., 0., 0.]], device=center.device)
                magnitude = self.angle(self.rotation_bias, identity)
                if magnitude > math.radians(10):
                    self.rotation_bias = self.ops.quat_slerp(identity[0], self.rotation_bias[0], math.radians(10)/magnitude).unsqueeze(0)
        command_center = command_center + self.position_bias
        command_quat = self.ops.quat_mul(self.rotation_bias, command_quat)
        if self.belt_support is not None:
            # A yaw leaves support height unchanged. During a quarter turn,
            # raise the center only by the changing box support extent so its
            # lowest corner remains on the belt. This replaces the free-air
            # lift and never writes an object pose into the simulator.
            self.position_bias[:, 2] = 0.
            command_center[:, 2] = self.supported_height(command_quat)
        self.last_center, self.last_quat = command_center.clone(), command_quat.clone()
        delta = self.ops.quat_mul(command_quat, self.ops.quat_inv(self.quat_ref))
        tool_z = torch.tensor([[0., 0., 1.]], device=center.device)
        result = {}
        for agent in self.points:
            increment = max(-.0001, min(.0001, .00002 * (self.force_target_n - forces[agent])))
            # The measured initial contact is already loaded. Zero additional
            # compression can therefore still exceed the force setpoint. A
            # bounded signed correction lets the pad ease that preload without
            # resetting the grasp reference or moving tangentially on the face.
            self.compression[agent] = max(-self.max_relaxation_m,
                                         min(self.max_compression_m, self.compression[agent] + increment))
            wrist_quat = self.ops.quat_mul(delta, self.wrist_quats[agent])
            point = command_center + self.ops.quat_apply(delta, self.points[agent] - self.center_ref)
            wrist_pos = point - self.ops.quat_apply(wrist_quat, self.offsets[agent])
            wrist_pos += self.compression[agent] * self.ops.quat_apply(wrist_quat, tool_z)
            result[agent] = wrist_pos, wrist_quat
        return result

    def measure(self, center, quat, forces, pad_points, speed):
        drift = {}
        for agent, point in pad_points.items():
            local = self.ops.quat_apply_inverse(quat, point - center)
            delta = local - self.local_points[agent]
            axis = int(torch.argmax(torch.abs(self.local_points[agent][0])))
            delta[:, axis] = 0.
            drift[agent] = float(torch.linalg.vector_norm(delta))
        position_error = float(torch.linalg.vector_norm(center - self.goal_center))
        angle_error = self.angle(quat, self.goal_quat)
        within = (position_error <= .005 and angle_error <= math.radians(5)
                  and min(forces.values()) >= 2 and max(drift.values()) <= .008 and speed < .02)
        result = {"stage": self.stage, "step": self.steps, "progress": self.progress,
                "position_error_m": position_error, "orientation_error_deg": math.degrees(angle_error),
                "forces_n": forces, "tangential_drift_m": drift, "speed_m_s": speed,
                "compression_m": dict(self.compression), "within_tolerance": within}
        if self.belt_support is not None:
            gap = float(center[0, 2] - self.supported_height(quat)[0])
            result["belt_support_gap_m"] = gap
            result["within_tolerance"] = within and abs(gap) <= .006
        return result
