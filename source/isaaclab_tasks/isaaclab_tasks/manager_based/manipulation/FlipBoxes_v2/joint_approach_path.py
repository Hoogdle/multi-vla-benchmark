"""Bounded joint paths with sampled hand/obstacle checks.

The hand envelope is conservative; other robot links and self collisions are
not certified here. Physical execution remains necessary. No simulation writes.
"""
import numpy as np
import time


def separated(ca, ra, ha, cb, rb, hb, margin=.002):
    axes = np.concatenate((ra.T, rb.T, np.cross(ra.T[:, None], rb.T[None]).reshape(-1, 3)))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-8] / norms[norms > 1e-8, None]
    gaps = np.abs(axes @ (cb-ca)) - np.abs(axes @ ra) @ ha - np.abs(axes @ rb) @ hb
    return bool(np.max(gaps) > margin)


def intersects_triangles(center, rotation, half, triangles, lower, upper, margin=.005):
    extent = np.abs(rotation) @ (half+margin)
    candidate = ((upper >= center-extent) & (lower <= center+extent)).all(axis=1)
    if not candidate.any():
        return False
    v = (triangles[candidate]-center) @ rotation
    h = half+margin
    keep = ((v.max(axis=1) >= -h) & (v.min(axis=1) <= h)).all(axis=1)
    v = v[keep]
    if not len(v):
        return False
    edges = np.roll(v, -1, axis=1)-v
    normal = np.cross(edges[:, 0], edges[:, 1])
    axes = np.concatenate((normal[:, None], np.cross(edges[:, :, None], np.eye(3)[None, None]).reshape(-1, 9, 3)), axis=1)
    projection = np.einsum('nvc,nac->nav', v, axes)
    radius = np.abs(axes) @ h
    separates = (projection.min(axis=2) > radius) | (projection.max(axis=2) < -radius)
    return bool((~separates.any(axis=1)).any())


class TriangleIndex:
    """AABB hierarchy avoids scanning the entire CAD mesh at every path sample."""
    def __init__(self, triangles):
        self.triangles = np.asarray(triangles)
        self.lower = self.triangles.min(axis=1)
        self.upper = self.triangles.max(axis=1)
        centers = (self.lower+self.upper)/2
        self.nodes = []

        def build(indices):
            lo, hi = self.lower[indices].min(0), self.upper[indices].max(0)
            index = len(self.nodes)
            self.nodes.append((lo, hi, None, None))
            if len(indices) <= 32:
                self.nodes[index] = (lo, hi, indices, None)
            else:
                axis = int(np.argmax(hi-lo))
                middle = len(indices)//2
                order = np.argpartition(centers[indices, axis], middle)
                children = (build(indices[order[:middle]]), build(indices[order[middle:]]))
                self.nodes[index] = (lo, hi, None, children)
            return index
        build(np.arange(len(self.triangles)))

    def query_aabb(self, lo, hi):
        """Return candidate triangle indices for an arbitrary world AABB."""
        pending, candidates = [0], []
        while pending:
            lower, upper, indices, children = self.nodes[pending.pop()]
            if np.any(upper < lo) or np.any(lower > hi):
                continue
            if children is None:
                candidates.append(indices)
            else:
                pending.extend(children)
        if not candidates:
            return np.empty(0, dtype=int)
        ids = np.concatenate(candidates)
        return ids[((self.upper[ids] >= lo) & (self.lower[ids] <= hi)).all(axis=1)]

    def intersects(self, center, rotation, half):
        extent = np.abs(rotation) @ (half+.005)
        ids = self.query_aabb(center-extent, center+extent)
        if not len(ids):
            return False
        return intersects_triangles(center, rotation, half, self.triangles[ids], self.lower[ids], self.upper[ids])


class JointApproachPath:
    def __init__(self, chain, hand_vertices, obstacles, *, seed=0, extra_envelopes=(), link_checker=None):
        self.chain = chain
        vertices = np.asarray(hand_vertices)
        self.hand_center = (vertices.min(axis=0)+vertices.max(axis=0))/2
        self.hand_half = (vertices.max(axis=0)-vertices.min(axis=0))/2
        self.envelopes = [(self.hand_center, self.hand_half)] + [(np.asarray(c), np.asarray(h)) for c, h in extra_envelopes]
        self.obstacles = [(np.asarray(o['center']), np.asarray(o['rotation']), np.asarray(o['half'])) for o in obstacles if 'triangles' not in o]
        self.meshes = []
        for obstacle in obstacles:
            if 'triangles' in obstacle:
                self.meshes.append(TriangleIndex(obstacle['triangles']))
        self.lower = chain.limits[:, 0]+.01
        self.upper = chain.limits[:, 1]-.01
        self.rng = np.random.default_rng(seed)
        self.checks = 0
        self.link_checker = link_checker

    def valid(self, q):
        self.checks += 1
        if np.any(q < self.lower) or np.any(q > self.upper) or not np.isfinite(q).all():
            return False
        pose = self.chain.forward(q)
        for local_center, half in self.envelopes:
            center = pose[:3, 3]+pose[:3, :3]@local_center
            if not all(separated(center, pose[:3, :3], half, c, r, h, margin=.005) for c, r, h in self.obstacles):
                return False
            if any(mesh.intersects(center, pose[:3, :3], half) for mesh in self.meshes):
                return False
        return self.link_checker is None or bool(self.link_checker(q))

    def edge(self, a, b, resolution=.01):
        count = max(1, int(np.ceil(np.max(np.abs(b-a))/resolution)))
        return all(self.valid(a+(b-a)*f) for f in np.linspace(0., 1., count+1))

    def plan(self, start, goal, iterations=1600, time_limit_s=10.):
        started = time.monotonic()
        start, goal = np.asarray(start), np.asarray(goal)
        if not self.valid(start) or not self.valid(goal):
            raise ValueError('Start or goal fails hand/obstacle or joint-bound checks')
        if self.edge(start, goal, resolution=.0025):
            return np.stack((start, goal))
        trees = [([start], [-1]), ([goal], [-1])]

        def extend(tree, target):
            nodes, parents = tree
            index = int(np.argmin(np.linalg.norm(np.asarray(nodes)-target, axis=1)))
            delta = target-nodes[index]
            distance = np.linalg.norm(delta)
            q = nodes[index]+delta*min(1., .3/max(distance, 1e-12))
            if not self.edge(nodes[index], q):
                return None
            nodes.append(q); parents.append(index)
            return len(nodes)-1

        def trace(tree, index):
            result = []
            while index >= 0:
                result.append(tree[0][index]); index = tree[1][index]
            return result[::-1]

        result = None
        for iteration in range(iterations):
            if time.monotonic()-started > time_limit_s:
                break
            side = iteration % 2
            target = (trees[1-side][0][-1] if iteration % 5 == 0 else self.rng.uniform(self.lower, self.upper))
            i = extend(trees[side], target)
            if i is None:
                continue
            for _ in range(60):
                j = extend(trees[1-side], trees[side][0][i])
                if j is None:
                    break
                if np.linalg.norm(trees[1-side][0][j]-trees[side][0][i]) < 1e-8:
                    first, second = trace(trees[side], i), trace(trees[1-side], j)
                    result = first+second[-2::-1] if side == 0 else second+first[-2::-1]
                    break
            if result is not None:
                break
        if result is None:
            raise ValueError('Bounded approach search found no path; this is not an infeasibility proof')
        # Deterministic farthest-visible shortcutting removes needless detours.
        short = [result[0]]
        index = 0
        while index < len(result)-1:
            next_index = next((j for j in range(len(result)-1, index, -1) if self.edge(result[index], result[j], resolution=.0025)), None)
            if next_index is None:
                raise ValueError('Dense approach check rejected a coarse edge')
            short.append(result[next_index]); index = next_index
        if not all(self.edge(a, b, resolution=.0025) for a, b in zip(short, short[1:])):
            raise ValueError('Dense approach check rejected the coarse path')
        return np.asarray(short)


    def shorten_to_duration(self, knots, *, speed_rad_s, duration_limit_s, time_limit_s=30.):
        """Trim checked corners at unchanged speed; retain the input on failed verification."""
        original = np.asarray(knots).copy()
        if speed_rad_s <= 0 or duration_limit_s <= 0 or time_limit_s < 0:
            raise ValueError("Speed/duration must be positive and search time nonnegative")

        def duration(q):
            return sum(max(.02, 1.875*float(np.max(np.abs(b-a)))/speed_rad_s)
                       for a, b in zip(q, q[1:]))

        if duration(original) <= duration_limit_s or time_limit_s == 0:
            return original
        result = original.copy()
        started = time.monotonic()
        for _ in range(3):
            changed = False
            for i in range(len(result)-2, 0, -1):
                if time.monotonic()-started >= time_limit_s:
                    break
                for fraction in (.75, .5, .25):
                    left = result[i]+fraction*(result[i-1]-result[i])
                    right = result[i]+fraction*(result[i+1]-result[i])
                    candidate = np.concatenate((result[:i], left[None], right[None], result[i+1:]))
                    if duration(candidate) >= duration(result)-.05:
                        continue
                    if self.edge(left, right, resolution=.0025):
                        result = candidate
                        changed = True
                        break
                if duration(result) <= duration_limit_s:
                    break
            if not changed or duration(result) <= duration_limit_s or time.monotonic()-started >= time_limit_s:
                break
        # Every edge is checked again: retained subsegments have a different sampling grid.
        if not all(self.edge(a, b, resolution=.0025) for a, b in zip(result, result[1:])):
            return original
        return result


def sample_path(knots, time_s, speed_rad_s=.35):
    """Stop smoothly at knots; equal joint speed cap for both arms."""
    knots = np.asarray(knots)
    if time_s < 0 or speed_rad_s <= 0:
        raise ValueError('Time and speed must be nonnegative/positive')
    elapsed = 0.
    for start, end in zip(knots, knots[1:]):
        duration = max(.02, 1.875*float(np.max(np.abs(end-start)))/speed_rad_s)
        if time_s <= elapsed+duration:
            t = np.clip((time_s-elapsed)/duration, 0., 1.)
            return start+(end-start)*(10*t**3-15*t**4+6*t**5), False
        elapsed += duration
    return knots[-1].copy(), True
