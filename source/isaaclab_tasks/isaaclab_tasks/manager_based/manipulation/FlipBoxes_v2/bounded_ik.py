"""Joint-limit-aware Cartesian action decoder for the two Frankas.

The six-dimensional relative-pose action contract is unchanged. Bounds are
part of the least-squares solve, so a saturated joint cannot absorb a command
that another joint should execute. No box state or task phase is consulted.
"""

import numpy as np
import torch
from scipy.optimize import lsq_linear

from isaaclab.controllers import DifferentialIKController
from isaaclab.utils.math import compute_pose_error


class BoundedDifferentialIKController(DifferentialIKController):
    def __init__(self, cfg, num_envs, device, limits, *, joint_margin_rad=.01, damping_override=None):
        super().__init__(cfg, num_envs, device)
        self.limits = limits.detach().cpu().numpy()
        if not np.isfinite(joint_margin_rad) or joint_margin_rad < 0:
            raise ValueError("Joint margin must be finite and nonnegative")
        if np.any(self.limits[..., 1] - self.limits[..., 0] <= 2 * joint_margin_rad):
            raise ValueError("Joint margin leaves an empty feasible interval")
        self.joint_margin_rad = float(joint_margin_rad)
        if damping_override is not None and (not np.isfinite(damping_override) or damping_override <= 0):
            raise ValueError("Damping override must be finite and positive")
        self.damping_override = damping_override
        self.joint_reference = None
        self.free_tool_twist = False

    def set_free_tool_twist(self, enabled):
        self.free_tool_twist = bool(enabled)

    def set_joint_reference(self, reference):
        """Select a redundant posture while retaining Cartesian feedback and bounds."""
        if reference is None:
            self.joint_reference = None
            return
        value = reference.detach().cpu().numpy().copy()
        lower = self.limits[..., 0] + self.joint_margin_rad
        upper = self.limits[..., 1] - self.joint_margin_rad
        if value.shape != lower.shape or not np.isfinite(value).all():
            raise ValueError("Joint reference shape/values do not match the controlled joints")
        if np.any(value < lower-1e-6) or np.any(value > upper+1e-6):
            raise ValueError("Joint reference violates the reserved joint limits")
        self.joint_reference = np.clip(value, lower, upper)

    def compute(self, ee_pos, ee_quat, jacobian, joint_pos):
        position, rotation = compute_pose_error(
            ee_pos, ee_quat, self.ee_pos_des, self.ee_quat_des, rot_error_type="axis_angle"
        )
        errors = torch.cat((position, rotation), dim=1).detach().cpu().numpy()
        matrices = jacobian.detach().cpu().numpy()
        joints = joint_pos.detach().cpu().numpy()
        result = []
        weights = np.array([1., 1., 1., .3, .3, .3])
        damping = (max(0.015, float(self.cfg.ik_params["lambda_val"]))
                   if self.damping_override is None else self.damping_override)
        for index, (j, error, q) in enumerate(zip(matrices, errors, joints)):
            if self.free_tool_twist:
                # A zero twist residual still constrains twist velocity if
                # its Jacobian row is retained. Project the angular task as
                # well, leaving rotation about the current tool normal free.
                attitude = ee_quat[index].detach().cpu().numpy().astype(float)
                norm = np.linalg.norm(attitude)
                if not np.isfinite(norm) or norm < 1e-8:
                    raise ValueError("Free tool twist requires a valid wrist quaternion")
                w, x, y, z = attitude / norm
                normal = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
                projection = np.eye(3) - np.outer(normal, normal)
                j, error = j.copy(), error.copy()
                j[3:] = projection @ j[3:]
                error[3:] = projection @ error[3:]
            lower = self.limits[index, :, 0] + self.joint_margin_rad
            upper = self.limits[index, :, 1] - self.joint_margin_rad
            # A small regularized centering objective selects among redundant
            # solutions. It depends only on robot state, also during deployment.
            center_step = np.clip(0.04 * ((lower + upper) / 2 - q), -.025, .025)
            if self.joint_reference is not None:
                center_step = np.clip(self.joint_reference[index] - q, -.06, .06)
            matrix = np.vstack((weights[:, None] * j, damping * np.eye(len(q))))
            target = np.r_[weights * error, damping * center_step]
            lo = np.maximum(lower - q, -.06)
            hi = np.minimum(upper - q, .06)
            # PhysX can transiently overshoot a limit; keep a nonempty interval
            # commanding recovery rather than rejecting the next action.
            lo = np.minimum(lo, hi - 1e-6)
            solution = lsq_linear(matrix, target, bounds=(lo, hi), method="bvls", tol=1e-8)
            result.append(q + solution.x)
        return torch.as_tensor(np.stack(result), dtype=joint_pos.dtype, device=joint_pos.device)
