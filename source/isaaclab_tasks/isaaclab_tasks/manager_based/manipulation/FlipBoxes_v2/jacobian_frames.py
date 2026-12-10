"""Reference-point conversion for world-frame geometric Jacobians."""
import torch


def com_to_link_jacobian(jacobian_w, link_to_com_w):
    """Convert COM linear velocity to link-origin velocity; keep angular rows.

    v_com = v_link + omega cross r. The source tensor is never modified.
    """
    result = jacobian_w.clone()
    offset = link_to_com_w.unsqueeze(-1).expand_as(result[..., 3:6, :])
    result[..., :3, :] += torch.linalg.cross(offset, result[..., 3:6, :], dim=-2)
    return result
