"""Color and metric-depth sphere detection; no simulator object state input."""
from __future__ import annotations
import numpy as np

BALL_RADIUS = 0.0375
SOURCE_BOUNDS = ((-1.78, -.28, .63), (-1.22, .28, .80))


def rotation_matrix(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('finite nonzero wxyz camera quaternion required')
    w, x, y, z = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def fit_sphere(points, radius=BALL_RADIUS):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 16 or not np.isfinite(points).all():
        return None
    if len(points) > 1200:
        points = points[np.linspace(0, len(points)-1, 1200, dtype=int)]
    selected = points
    for _ in range(3):
        mean = selected.mean(axis=0)
        centered = selected-mean
        offset, _, rank, singular = np.linalg.lstsq(2*centered, (centered*centered).sum(axis=1), rcond=None)
        if rank < 3 or singular[-1] < 1e-5 or singular[0]/singular[-1] > 100:
            return None
        center = mean+offset
        distances = np.linalg.norm(points-center, axis=1)
        measured_radius = float(np.median(distances))
        residuals = np.abs(distances-measured_radius)
        selected = points[residuals <= max(.001, float(np.quantile(residuals, .9)))]
        if len(selected) < 16:
            return None
    error = float(np.sqrt(np.mean((np.linalg.norm(selected-center, axis=1)-measured_radius)**2)))
    if not .75*radius <= measured_radius <= 1.25*radius or error > .0025:
        return None
    return {'center': center.tolist(), 'radius': measured_radius, 'residual_m': error, 'points': len(selected)}


def detect_view(rgb, depth, intrinsic, position, quaternion_ros, *, camera, bounds=SOURCE_BOUNDS):
    """Use z-depth and the camera's ROS pose; pixel indexing follows Isaac unproject_depth."""
    import cv2
    rgb = np.asarray(rgb)
    depth = np.asarray(depth, dtype=np.float64).squeeze()
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    if (rgb.ndim != 3 or rgb.shape[2] < 3 or depth.shape != rgb.shape[:2]
            or intrinsic.shape != (3, 3) or position.shape != (3,)
            or not np.isfinite(intrinsic).all() or not np.isfinite(position).all()):
        raise ValueError('invalid RGB-D camera data')
    inverse = np.linalg.inv(intrinsic)
    rotation = rotation_matrix(quaternion_ros)
    red, green, blue = rgb[:, :, :3].astype(np.float32).transpose(2, 0, 1)
    masks = {'red': (red > 70) & (red > 1.4*green) & (red > 1.4*blue),
             'blue': (blue > 60) & (blue > 1.25*red) & (blue > 1.15*green)}
    valid = np.isfinite(depth) & (depth > .02) & (depth < 5.)
    found = []
    for color, mask in masks.items():
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask & valid).astype(np.uint8), connectivity=8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < 20:
                continue
            v, u = np.nonzero(labels == label)
            rays = np.column_stack((u, v, np.ones(len(u)))) @ inverse.T
            rays /= rays[:, 2:3]
            points = (rays*depth[v, u, None]) @ rotation.T + position
            estimate = fit_sphere(points)
            if estimate is None:
                continue
            center = np.asarray(estimate['center'])
            if bounds is not None and not (np.all(center >= bounds[0]) and np.all(center <= bounds[1])):
                continue
            found.append(dict(estimate, color=color, pixels=len(u), cameras=[camera]))
    return found


def merge_views(detections, distance=.025):
    """Merge repeated views of a sphere; the threshold is below inter-ball spacing."""
    merged = []
    for item in sorted(detections, key=lambda x: x['residual_m']):
        match = next((old for old in merged if old['color'] == item['color']
                      and np.linalg.norm(np.array(old['center'])-item['center']) < distance), None)
        if match is None:
            merged.append(dict(item, cameras=list(item['cameras'])))
        else:
            weight = match['points']+item['points']
            match['center'] = ((np.array(match['center'])*match['points']+
                                np.array(item['center'])*item['points'])/weight).tolist()
            match['points'] = weight
            match['pixels'] += item['pixels']
            match['cameras'] = sorted(set(match['cameras']+item['cameras']))
    return merged


def observe_source(env):
    """Read only rendered pixels/depth and camera calibration from the environment."""
    detections = []
    for name in ('external_north', 'external_south', 'north_wrist', 'south_wrist'):
        data = env.scene[name].data
        array = lambda value: value[0].detach().cpu().numpy()
        detections.extend(detect_view(array(data.output['rgb']), array(data.output['distance_to_image_plane']),
            array(data.intrinsic_matrices), array(data.pos_w), array(data.quat_w_ros), camera=name))
    return merge_views(detections)
