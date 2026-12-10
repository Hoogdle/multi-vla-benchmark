"""Bounded Franka IK diagnostics using the repository URDF, without a simulator.

This is a pose feasibility check, not a collision-free motion planner. The CLI
first checks FK against an actual Isaac panda_hand observation before solving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rotation_wxyz(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()


class FrankaKinematics:
    def __init__(self, urdf: Path):
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain = []
        link = "panda_hand"
        while link != "panda_link0":
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.chain = []
        self.lower, self.upper = [], []
        for joint in reversed(chain):
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            movable = joint.get("type") == "revolute"
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ") if movable else None
            self.chain.append((transform, axis))
            if movable:
                self.lower.append(float(joint.find("limit").get("lower")))
                self.upper.append(float(joint.find("limit").get("upper")))
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)

    def fk(self, q):
        transform = np.eye(4)
        index = 0
        for origin, axis in self.chain:
            transform = transform @ origin
            if axis is not None:
                turn = np.eye(4)
                turn[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                transform = transform @ turn
                index += 1
        return transform[:3, 3], transform[:3, :3]

    def solve(self, position, rotation, initial, *, starts=12, limits=None):
        lower, upper = (self.lower, self.upper) if limits is None else np.asarray(limits).T
        lower, upper = lower + 0.015, upper - 0.015
        initial = np.clip(initial, lower, upper)
        rng = np.random.default_rng(0)
        seeds = [initial, (lower + upper) / 2]
        seeds.extend(rng.uniform(lower, upper, (max(0, starts - 2), 7)))

        def residual(q):
            p, r = self.fk(q)
            return np.r_[p - position, 0.3 * Rotation.from_matrix(rotation @ r.T).as_rotvec()]

        candidates = []
        for seed in seeds[:starts]:
            solution = least_squares(residual, seed, bounds=(lower, upper), max_nfev=140,
                                     ftol=1e-8, xtol=1e-8, gtol=1e-8)
            error = residual(solution.x)
            pos_error = float(np.linalg.norm(error[:3]))
            rot_error = float(np.linalg.norm(error[3:]) / 0.3)
            candidates.append({"q": solution.x.tolist(), "position_error_m": pos_error,
                               "rotation_error_rad": rot_error,
                               "feasible": pos_error < 0.003 and rot_error < 0.03,
                               "joint_distance": float(np.linalg.norm(solution.x - initial))})
        return min(candidates, key=lambda c: (not c["feasible"],
                   c["joint_distance"] if c["feasible"] else c["position_error_m"] + 0.3*c["rotation_error_rad"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=12)
    args = parser.parse_args()
    source = json.loads(args.report.read_text())
    model = FrankaKinematics(args.urdf)
    results = {"input_report": str(args.report), "collision_checked": False, "arms": {}}
    for name, arm in source["arms"].items():
        base_r = rotation_wxyz(arm["root_quat_wxyz"])
        base_p = np.asarray(arm["root_pos"])
        actual_p = base_r.T @ (np.asarray(arm["current_pos"]) - base_p)
        actual_r = base_r.T @ rotation_wxyz(arm["current_quat_wxyz"])
        fk_p, fk_r = model.fk(arm["joint_pos"])
        fk_errors = {"position_m": float(np.linalg.norm(actual_p - fk_p)),
                     "rotation_rad": float(Rotation.from_matrix(actual_r @ fk_r.T).magnitude())}
        if fk_errors["position_m"] > 0.002 or fk_errors["rotation_rad"] > 0.02:
            raise RuntimeError(f"URDF/Isaac frame mismatch for {name}: {fk_errors}")
        rows = []
        for roll in (0, 90, 180, -90):
            target_r = base_r.T @ rotation_wxyz(arm["contact_quat_wxyz"])
            target_r = target_r @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
            row = {"roll_delta_deg": roll}
            for target in ("pregrasp", "contact"):
                target_p = base_r.T @ (np.asarray(arm[f"{target}_pos"]) - base_p)
                row[target] = model.solve(target_p, target_r, arm["joint_pos"],
                                          starts=args.starts, limits=arm["joint_limits"])
            rows.append(row)
            print(name, roll, {k: (round(row[k]["position_error_m"], 4),
                                   round(row[k]["rotation_error_rad"], 4), row[k]["feasible"])
                               for k in ("pregrasp", "contact")}, flush=True)
        results["arms"][name] = {"fk_errors": fk_errors, "candidates": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
