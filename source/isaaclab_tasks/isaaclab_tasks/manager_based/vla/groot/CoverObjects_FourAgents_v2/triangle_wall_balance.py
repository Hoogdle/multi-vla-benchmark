"""Choose sleeve wall pinches whose support line crosses the measured mass center."""
import numpy as np
from scipy.spatial.transform import Rotation

from .teacher_contacts import convex_separation


def balanced_wall_grasp(outer, inner, mass_center, bottom, top, palms):
    outer, inner = np.asarray(outer), np.asarray(inner)
    center = np.asarray(mass_center)[:2]
    matching = np.linalg.norm(outer[:, None]-inner[None], axis=2).argmin(axis=1)
    if len(outer) != 3 or len(inner) != 3 or len(set(matching)) != 3:
        raise ValueError("Balanced wall grasp requires three matched sleeve corners")
    inner = inner[matching]
    walls = []
    for i in range(3):
        j = (i+1) % 3
        polygon = [outer[i], outer[j], inner[j], inner[i]]
        walls.append(np.array([[p[0], p[1], z] for z in (bottom, top) for p in polygon]))

    def cross(a, b):
        return a[0]*b[1]-a[1]*b[0]

    def sites(polygon, direction):
        found = []
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = q-p
            denominator = cross(direction, edge)
            if abs(denominator) < 1e-8:
                continue
            t, u = cross(p-center, edge)/denominator, cross(p-center, direction)/denominator
            if 0. < u < 1.:
                normal = np.array([edge[1], -edge[0]])
                found.append((t, center+t*direction, normal/np.linalg.norm(normal)))
        return sorted(found, key=lambda x: x[0])

    reports, selected, best = [], None, -np.inf
    for angle in np.linspace(-60., 60., 61):
        direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        osites, isites = sites(outer, direction), sites(inner, direction)
        if len(osites) != 2 or len(isites) != 2:
            continue
        if not all(points[0][0] < 0. < points[1][0] for points in (osites, isites)):
            continue
        corner_margin = min(float(np.linalg.norm(polygon-point, axis=1).min())
            for polygon, intersections in ((outer, osites), (inner, isites)) for _, point, _ in intersections)
        # The 60-degree wrist projects the finger along the wall. A 20 mm
        # site margin cleared the palm but lost the left pinch during lift
        # (physical probe 010). Reserve 40 mm to the corners on both surfaces.
        if corner_margin < .040:
            continue
        targets, clouds, margins = {}, {}, {}
        for agent, side in (("north_left", 0), ("north_right", 1)):
            point = .5*(osites[side][1]+isites[side][1])
            y_axis, z_axis = np.r_[osites[side][2], 0.], np.array([0., 0., -1.])
            rotation = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
            rotation = rotation@Rotation.from_euler("y", 60., degrees=True).as_matrix()
            position = np.r_[point, top]
            targets[agent] = (position, rotation)
            clouds[agent] = np.asarray(palms[agent])@rotation.T+position
            margins[agent] = min(convex_separation(clouds[agent], wall) for wall in walls)
        palm_gap = convex_separation(clouds["north_left"], clouds["north_right"])
        width = targets["north_right"][0][0]-targets["north_left"][0][0]
        passed = min(margins.values()) >= .002 and palm_gap >= .020
        row = dict(angle_deg=float(angle), corner_margin_m=corner_margin, palm_margins_m=margins,
                   inter_palm_margin_m=palm_gap, horizontal_span_m=float(width), passed=passed)
        reports.append(row)
        if passed and width > best:
            best, selected = width, dict(**row, targets=targets)
    return selected, reports
