"""Choose corresponding face points with specified pre/post-flip heights."""
import torch


def plan_quarter_turn_contacts(center, box_rotation, half_extents, face_axis,
                               north_face_sign, goal_rotation, initial_height_m,
                               final_height_m, pad_face_radius_m):
    """Keep the same two face points through the turn; never move the box.

    The pad's circumscribed circle must fit inside each selected face. This
    conservative check is independent of axial wrist roll. Kinematic and
    collision feasibility must still be checked by the caller/execution.
    """
    normal = box_rotation[:, face_axis] * north_face_sign
    up = torch.tensor([0., 0., 1.], device=center.device, dtype=center.dtype)
    vertical = up - torch.dot(up, normal) * normal
    if float(torch.linalg.vector_norm(vertical)) < .5:
        raise ValueError("Quarter-turn pads require opposing side faces")
    vertical /= torch.linalg.vector_norm(vertical)
    tangent = torch.linalg.cross(normal, vertical)
    height_gain = float((goal_rotation @ tangent)[2])
    if abs(height_gain) < .5:
        raise ValueError("Contact height planning requires a quarter-turn goal")
    half = torch.as_tensor(half_extents, dtype=center.dtype, device=center.device)
    points = {}
    for agent, sign in (("north", 1.), ("south", -1.)):
        relative = sign * half[face_axis] * normal
        relative = relative + ((initial_height_m - relative[2]) / vertical[2]) * vertical
        relative = relative + ((final_height_m - (goal_rotation @ relative)[2]) / height_gain) * tangent
        local = box_rotation.T @ relative
        for axis in range(3):
            if axis != face_axis and float(torch.abs(local[axis]) + pad_face_radius_m) > float(half[axis]) + 1e-6:
                raise ValueError("Requested contact point would put part of the pad beyond its L/side face")
        points[agent] = center + relative.unsqueeze(0)
    return points
