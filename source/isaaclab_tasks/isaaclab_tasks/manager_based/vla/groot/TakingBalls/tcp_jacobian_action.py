"""Diagnostic IK action whose Jacobian matches the measured TCP point and frame."""
import torch
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils.math import quat_apply, quat_inv, matrix_from_quat
from .jacobian_utils import shift_jacobian


class TCPJacobianAction(DifferentialInverseKinematicsAction):
    def _compute_frame_jacobian(self):
        body = self._body_idx
        robot = self._asset
        offset = robot.data.body_pos_w[:, body]-robot.data.body_com_pos_w[:, body]
        if self.cfg.body_offset is not None:
            offset = offset+quat_apply(robot.data.body_quat_w[:, body], self._offset_pos)
        jacobian = shift_jacobian(self.jacobian_w, offset)
        world_to_base = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3] = torch.bmm(world_to_base, jacobian[:, :3])
        jacobian[:, 3:] = torch.bmm(world_to_base, jacobian[:, 3:])
        return jacobian
