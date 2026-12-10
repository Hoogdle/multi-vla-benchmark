"""Measured completion labels for training only; never a VLM runtime input."""
import math
import numpy as np


def obb_separation_margin(center_a, rotation_a, half_a, center_b, rotation_b, half_b):
    """Largest separating-axis gap, in metres; <=0 means overlapping/touching.

    A positive value is a conservative lower bound on Euclidean separation.
    Include the nine edge cross products as well as both boxes' face normals.
    """
    ca, cb = np.asarray(center_a, float), np.asarray(center_b, float)
    ra, rb = np.asarray(rotation_a, float), np.asarray(rotation_b, float)
    ha, hb = np.asarray(half_a, float), np.asarray(half_b, float)
    if ca.shape != (3,) or cb.shape != (3,) or ha.shape != (3,) or hb.shape != (3,):
        raise ValueError("OBB centers/extents must be length three")
    for rot in (ra, rb):
        if rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5):
            raise ValueError("OBB rotation must be orthonormal")
    if not all(np.isfinite(v).all() for v in (ca, cb, ha, hb, ra, rb)) or min(*ha, *hb) <= 0:
        raise ValueError("OBB geometry must be finite with positive extents")
    axes = [*ra.T, *rb.T, *(np.cross(a, b) for a in ra.T for b in rb.T)]
    gaps = []
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            continue
        axis = axis / norm
        gaps.append(abs((cb - ca) @ axis) - np.abs(ra.T @ axis) @ ha - np.abs(rb.T @ axis) @ hb)
    return float(max(gaps))


def measured_completion_label(*, barcode_score, bottom_gap_m, linear_speed_m_s,
                              angular_speed_rad_s, pad_gaps_m, pad_forces_n):
    values = [barcode_score, bottom_gap_m, linear_speed_m_s, angular_speed_rad_s,
              *pad_gaps_m.values(), *pad_forces_n.values()]
    if set(pad_gaps_m) != {"north", "south"} or set(pad_forces_n) != {"north", "south"}:
        raise ValueError("Completion requires both measured pads")
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Completion measurements must be finite")
    up = bool(barcode_score >= math.cos(math.radians(5)))
    supported = bool(-.006 <= bottom_gap_m <= .006 and linear_speed_m_s < .020
                     and angular_speed_rad_s < .15)
    clear = bool(all(pad_gaps_m[a] >= .008 and pad_forces_n[a] < .5 for a in pad_gaps_m))
    complete = up and supported and clear
    return {"schema": "flipboxes_completion_v1", "barcode_up": up,
            "box_on_belt": supported, "pads_clear": clear, "task_complete": complete,
            "button_agent": "south" if complete else None,
            "hold_agent": "north" if complete else None}
