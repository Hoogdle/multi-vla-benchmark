"""Rigid parcel motion reconstructed from measured magnetic pad frames."""

import torch


def center_from_pad_motion(center_at_attach, midpoint_at_attach, midpoint_now, delta_quat_wxyz):
    """Rotate the center-to-contact-midpoint offset as part of the rigid body.

    Translating the center only is incorrect for off-center grasps: during a
    half turn it displaces the parcel by twice the original grasp offset.
    """
    offset = center_at_attach - midpoint_at_attach
    vector = delta_quat_wxyz[..., 1:]
    twice_cross = 2.0 * torch.cross(vector, offset, dim=-1)
    rotated = offset + delta_quat_wxyz[..., :1] * twice_cross + torch.cross(vector, twice_cross, dim=-1)
    return midpoint_now + rotated
