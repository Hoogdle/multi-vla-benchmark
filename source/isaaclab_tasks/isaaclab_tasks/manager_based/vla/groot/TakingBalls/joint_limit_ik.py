"""Experimental bounded IK for diagnosing physical expert joint-limit stalls.

Only installed by the runner's explicit diagnostic flag. This is not the
controller used by the current training datasets or learned-policy evaluation.
"""
import numpy as np
import torch
from scipy.optimize import lsq_linear

from isaaclab.utils.math import compute_pose_error


class BoundedIK:
    def __init__(self, original, limits):
        self.original = original
        self.limits = limits.detach().cpu().numpy()
        if not original.cfg.use_relative_mode or original.cfg.command_type != "pose":
            raise ValueError("bounded IK diagnostic requires relative pose actions")
        self.moving = None
        self.hold_targets = {}

    @property
    def action_dim(self):
        return self.original.action_dim

    def set_command(self, command, ee_pos=None, ee_quat=None):
        self.moving = command.abs().amax(dim=-1) > 1e-8
        self.original.set_command(command, ee_pos, ee_quat)

    def compute(self, ee_pos, ee_quat, jacobian, joint_pos):
        dp, dr = compute_pose_error(ee_pos, ee_quat, self.original.ee_pos_des,
                                   self.original.ee_quat_des, rot_error_type="axis_angle")
        errors = torch.cat((dp, dr), dim=-1).detach().cpu().numpy()
        js = jacobian.detach().cpu().numpy()
        qs = joint_pos.detach().cpu().numpy()
        targets = qs.copy()
        for i, (j, q, error) in enumerate(zip(js, qs, errors)):
            if not bool(self.moving[i]):
                targets[i] = self.hold_targets.setdefault(i, q.copy())
                continue  # A hold command must not trigger posture motion.
            self.hold_targets.pop(i, None)
            lower, upper = self.limits[i, :, 0], self.limits[i, :, 1]
            # Smooth inward preference within 0.35 rad of either hard stop.
            inward = 0.04*(np.clip((0.35-(q-lower))/0.35, 0., 1.)
                            - np.clip((0.35-(upper-q))/0.35, 0., 1.))
            regularizer = 0.03
            a = np.vstack((j, regularizer*np.eye(len(q))))
            b = np.concatenate((error, regularizer*inward))
            # Solve within joint limits rather than relying on PhysX to clip an
            # infeasible target. Bound per-physics-step motion as well.
            lo = np.maximum(lower+0.002-q, -0.06)
            hi = np.minimum(upper-0.002-q, 0.06)
            if np.any(lo >= hi):
                raise RuntimeError("joint state is outside bounded IK recovery range")
            delta = np.linalg.lstsq(a, b, rcond=None)[0]
            if np.any(delta < lo) or np.any(delta > hi):
                solution = lsq_linear(a, b, bounds=(lo, hi), method="bvls", tol=1e-8)
                if not solution.success or not np.isfinite(solution.x).all():
                    raise RuntimeError("bounded IK solver did not converge")
                delta = solution.x
            targets[i] += delta
        return torch.as_tensor(targets, dtype=joint_pos.dtype, device=joint_pos.device)


def install(env):
    for agent in ("north", "south"):
        term = env.action_manager.get_term(f"{agent}_arm")
        limits = env.scene[f"robot_{agent}"].data.joint_pos_limits[:, term._joint_ids]
        term._ik_controller = BoundedIK(term._ik_controller, limits)
