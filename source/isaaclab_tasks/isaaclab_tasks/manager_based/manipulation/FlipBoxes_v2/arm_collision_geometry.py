"""Authored convex arm colliders versus indexed scene triangles and solid boxes.

Does not certify self-collision, the opposite moving arm, or PhysX cooked shapes.
"""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

if __package__:
    from .joint_approach_path import TriangleIndex
else:
    spec = importlib.util.spec_from_file_location('arm_triangle_index', Path(__file__).with_name('joint_approach_path.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    TriangleIndex = module.TriangleIndex


def directions(values):
    values = np.asarray(values).reshape(-1, 3)
    norms = np.linalg.norm(values, axis=1)
    values = values[norms > 1e-9] / norms[norms > 1e-9, None]
    return np.unique(np.round(values, 8), axis=0)


class ConvexCollider:
    def __init__(self, vertices):
        vertices = np.asarray(vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError('Need finite 3D collider vertices')
        hull = ConvexHull(vertices)
        self.vertices = vertices[hull.vertices]
        self.normals = directions(hull.equations[:, :3])
        edges = np.concatenate([vertices[hull.simplices[:, i]]-vertices[hull.simplices[:, j]]
                                for i, j in ((0, 1), (1, 2), (2, 0))])
        self.edges = directions(edges)
        projections = self.vertices @ self.normals.T
        self.lo, self.hi = projections.min(0), projections.max(0)

    def intersects_triangles(self, triangles, margin):
        if not len(triangles):
            return False
        projections = triangles @ self.normals.T
        keep = ~((projections.min(1) > self.hi+margin) | (projections.max(1) < self.lo-margin)).any(1)
        for triangle in triangles[keep]:
            edges = np.roll(triangle, -1, axis=0)-triangle
            axes = directions(np.concatenate((np.cross(edges[0], edges[1])[None],
                np.cross(self.edges[:, None], edges[None]).reshape(-1, 3))))
            a, b = self.vertices @ axes.T, triangle @ axes.T
            if not np.any((a.max(0)+margin < b.min(0)) | (b.max(0) < a.min(0)-margin)):
                return True
        return False


def box_triangles(box):
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    points = np.asarray(box['center']) + (corners*np.asarray(box['half'])) @ np.asarray(box['rotation']).T
    return points[ConvexHull(points).simplices]


class ArmCollisionModel:
    def __init__(self, chain, geometry, obstacles, margin=.005):
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('Collision margin must be finite and nonnegative')
        self.chain, self.margin = chain, margin
        self.colliders = []
        for name, colliders in geometry['bodies'].items():
            if name not in chain.child_body_names:
                raise ValueError(f'Unknown collision body {name}')
            for collider in colliders:
                if collider['approximation'] != 'convexHull':
                    raise ValueError('Only authored convex hulls are supported')
                self.colliders.append((name, ConvexCollider(collider['vertices_body_m'])))
        self.meshes = [(o['name'], TriangleIndex(o['triangles'])) for o in obstacles if 'triangles' in o]
        self.boxes = [o for o in obstacles if 'triangles' not in o]

    def intersections(self, joints, extra_boxes=(), first_only=True):
        frames = self.chain.body_poses(joints)
        boxes = [(b, box_triangles(b)) for b in (*self.boxes, *extra_boxes)]
        hits = []
        for body, collider in self.colliders:
            pose = frames[body]
            rotation, translation = pose[:3, :3], pose[:3, 3]
            world = collider.vertices @ rotation.T + translation
            lo, hi = world.min(0)-self.margin, world.max(0)+self.margin
            for name, index in self.meshes:
                ids = index.query_aabb(lo, hi)
                triangles = (index.triangles[ids]-translation) @ rotation
                if collider.intersects_triangles(triangles, self.margin):
                    hits.append({'body': body, 'obstacle': name})
                    if first_only:
                        return hits
            for box, triangles in boxes:
                if np.any(triangles.max((0, 1)) < lo) or np.any(triangles.min((0, 1)) > hi):
                    continue
                in_box = np.abs((world-np.asarray(box['center'])) @ np.asarray(box['rotation'])) <= np.asarray(box['half'])+self.margin
                if in_box.all(1).any() or collider.intersects_triangles((triangles-translation) @ rotation, self.margin):
                    hits.append({'body': body, 'obstacle': box['name']})
                    if first_only:
                        return hits
        return hits
