"""Read-only FK and bounded pose IK from the simulation's USD joint frames."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rotation(quat_wxyz):
    q = np.asarray(quat_wxyz)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def transform(pos, quat_wxyz):
    result = np.eye(4)
    result[:3, :3] = rotation(quat_wxyz)
    result[:3, 3] = pos
    return result


class UsdJointChain:
    def __init__(self, description, root_pos, root_quat_wxyz):
        self.root = transform(root_pos, root_quat_wxyz)
        self.names = description["joint_names"]
        self.limits = np.asarray(description["joint_limits"])
        self.segments = []
        self.base_body_name = description["base_body"].rsplit("/", 1)[-1]
        self.child_body_names = []
        for item in description["chain"]:
            parent = transform(item["parent_pos"], item["parent_quat_wxyz"])
            child_inv = np.linalg.inv(transform(item["child_pos"], item["child_quat_wxyz"]))
            index = self.names.index(item["name"]) if item["axis"] else None
            axis = np.eye(3)["XYZ".index(item["axis"])] if item["axis"] else None
            self.segments.append((parent, child_inv, index, axis))
            self.child_body_names.append(item["child"].rsplit("/", 1)[-1])
        offset = description.get("body_offset")
        self.offset = transform(offset["pos"], offset["quat_wxyz"]) if offset else np.eye(4)

    def forward(self, joints):
        pose = self.root.copy()
        for parent, child_inv, index, axis in self.segments:
            motion = np.eye(4)
            if index is not None:
                motion[:3, :3] = Rotation.from_rotvec(axis * joints[index]).as_matrix()
            pose = pose @ parent @ motion @ child_inv
        return pose @ self.offset

    def body_poses(self, joints):
        """Rigid-body frames along the same USD chain, before the tool offset."""
        pose = self.root.copy()
        frames = {self.base_body_name: pose.copy()}
        for name, (parent, child_inv, index, axis) in zip(self.child_body_names, self.segments):
            motion = np.eye(4)
            if index is not None:
                motion[:3, :3] = Rotation.from_rotvec(axis * joints[index]).as_matrix()
            pose = pose @ parent @ motion @ child_inv
            frames[name] = pose.copy()
        return frames

    def error(self, joints, target):
        measured = self.forward(joints)
        return np.r_[measured[:3, 3] - target[:3, 3],
                     Rotation.from_matrix(target[:3, :3] @ measured[:3, :3].T).as_rotvec()]

    def jacobian(self, joints):
        """World-frame geometric Jacobian of the same controlled frame as FK."""
        pose = self.root.copy()
        axes = []
        for parent, child_inv, index, axis in self.segments:
            pose = pose @ parent
            motion = np.eye(4)
            if index is not None:
                axes.append((index, pose[:3, 3].copy(), pose[:3, :3] @ axis))
                motion[:3, :3] = Rotation.from_rotvec(axis * joints[index]).as_matrix()
            pose = pose @ motion @ child_inv
        end = (pose @ self.offset)[:3, 3]
        jacobian = np.zeros((6, len(self.names)))
        for index, origin, axis in axes:
            jacobian[:3, index] = np.cross(axis, end-origin)
            jacobian[3:, index] = axis
        return jacobian

    def solve(self, target, reference, *, random_starts=12, seed=0,
              joint_margin_deg=None, center_weight=0., return_candidates=False,
              orientation_weight=.25):
        """Find a candidate; failure is not a proof of geometric infeasibility.

        This checks joint bounds only. Collision and dynamic execution still
        require simulation and are never inferred from this pose solver.
        """
        margin = .01 if joint_margin_deg is None else np.radians(joint_margin_deg)
        if not np.isfinite(margin) or margin < 0 or not np.isfinite(center_weight) or center_weight < 0:
            raise ValueError("Joint margin and centering weight must be finite and nonnegative")
        if not np.isfinite(orientation_weight) or orientation_weight <= 0:
            raise ValueError("Orientation residual weight must be finite and positive")
        lower, upper = self.limits[:, 0] + margin, self.limits[:, 1] - margin
        if np.any(upper <= lower):
            raise ValueError("Joint margin leaves an empty interval")
        reference = np.clip(reference, lower + 1e-6, upper - 1e-6)
        rng = np.random.default_rng(seed)
        starts = [reference, (lower + upper) / 2]
        starts += [rng.uniform(lower, upper) for _ in range(random_starts)]
        candidates = []
        def residual(q):
            error = self.error(q, target)
            return np.r_[error[:3], orientation_weight * error[3:], .0001 * (q - reference),
                         center_weight * (q - (lower + upper) / 2) / (upper - lower)]
        for start in starts:
            fit = least_squares(residual, start, bounds=(lower, upper), max_nfev=300,
                                ftol=1e-9, xtol=1e-9, gtol=1e-9)
            error = self.error(fit.x, target)
            position = float(np.linalg.norm(error[:3]))
            angle = float(np.linalg.norm(error[3:]))
            candidates.append({"joints": fit.x.tolist(), "position_error_m": position,
                               "orientation_error_deg": float(np.degrees(angle)),
                               "joint_travel_rad": float(np.linalg.norm(fit.x - reference)),
                               "min_joint_limit_margin_deg": float(np.degrees(np.minimum(fit.x - self.limits[:, 0], self.limits[:, 1] - fit.x).min())),
                               "pose_feasible": bool(position < .002 and angle < np.radians(2))})
        feasible = [c for c in candidates if c["pose_feasible"]]
        best = min(feasible, key=lambda c: c["joint_travel_rad"]) if feasible else min(
            candidates, key=lambda c: c["position_error_m"] + orientation_weight * np.radians(c["orientation_error_deg"]))
        result = {"best": best, "attempts": len(candidates), "feasible_candidates": len(feasible),
                  "collision_checked": False, "dynamic_execution_checked": False}
        if return_candidates:
            result["candidates"] = candidates
        return result
