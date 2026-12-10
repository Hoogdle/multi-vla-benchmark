"""Translate PhysX COM Jacobians to the link points used by the safety checks."""
import torch


def shift_jacobian(jacobian, offset_world):
    result = jacobian.clone()
    # Velocity of the new point is v_COM + omega cross (point - COM).
    result[..., :3, :] += torch.cross(jacobian[..., 3:, :].transpose(-1, -2),
        offset_world.unsqueeze(-2).expand(*jacobian.shape[:-2], jacobian.shape[-1], 3),
        dim=-1).transpose(-1, -2)
    return result


def link_jacobians_world(robot):
    offset = 1 if robot.is_fixed_base else 0
    raw = robot.root_physx_view.get_jacobians()[0, :, :, :7]
    points = robot.data.body_pos_w[0, offset:]
    centers = robot.data.body_com_pos_w[0, offset:]
    if len(raw) != len(points):
        raise ValueError("body/Jacobian indexing mismatch")
    return shift_jacobian(raw, points-centers)
