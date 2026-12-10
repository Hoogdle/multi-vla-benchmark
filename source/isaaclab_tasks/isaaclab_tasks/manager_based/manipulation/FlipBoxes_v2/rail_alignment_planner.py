"""Read-only nominal path ranking for the physical expert's rail alignment.

This module returns an object yaw choice, never robot commands. It previews
unchanged DLS along a rigid clamp path; compliance, contact and collisions still
require the actual simulation. A rejected preview is not proof of infeasibility.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def candidate_yaws(heading):
    if not math.isfinite(heading):
        raise ValueError('Expected finite measured contact-face heading')
    return sorted(((k * math.pi / 2 - heading + math.pi) % (2 * math.pi) - math.pi
                   for k in range(4)), key=lambda d: (round(abs(d), 12), d))


def select_candidate(reports):
    admitted = [r for r in reports if r['nominal_path_admissible']]
    return min(admitted, key=lambda r: (r['joint_travel_rad'], abs(r['yaw_delta_rad']))) if admitted else None


def preview_arm(chain, joints, center, goal_center, yaw_delta, *, flip_axis,
                flip_angle, lift_height, damping, max_pos_step=.008, max_rot_step=.070,
                joint_margin_rad=math.radians(1)):
    """Predict one arm with its configured DLS; do not clip an invalid joint path."""
    q = np.asarray(joints, dtype=float).copy()
    center, goal_center = np.asarray(center), np.asarray(goal_center)
    wrist = chain.forward(q)
    relative = wrist[:3, 3] - center
    yaw_rotation = Rotation.from_euler('z', yaw_delta).as_matrix()
    final_axis = yaw_rotation @ np.asarray(flip_axis)
    final_axis = final_axis / np.linalg.norm(final_axis)
    travel, hand_travel, minimum_margin = 0., 0., math.inf
    previous_position = wrist[:3, 3].copy()
    stages = []
    for stage, steps in [('center', 600), ('align', 1200), ('lift', 420), ('flip', 900), ('land', 360)]:
        for step in range(steps + 40):
            u = min(1., step / steps)
            u = u ** 3 * (10 - 15*u + 6*u*u)
            if stage == 'center':
                pivot = center + u*(goal_center-center)
                delta = np.eye(3)
            elif stage == 'align':
                pivot = goal_center.copy()
                delta = Rotation.from_euler('z', yaw_delta*u).as_matrix()
            else:
                pivot = goal_center.copy()
                pivot[2] += lift_height*(u if stage == 'lift' else 1-u if stage == 'land' else 1)
                turn = 0. if stage == 'lift' else flip_angle*(u if stage == 'flip' else 1)
                delta = Rotation.from_rotvec(final_axis*turn).as_matrix() @ yaw_rotation
            position, rotation = pivot + delta @ relative, delta @ wrist[:3, :3]
            measured = chain.forward(q)
            error = np.r_[position-measured[:3, 3],
                          Rotation.from_matrix(rotation @ measured[:3, :3].T).as_rotvec()]
            for part, cap in [(slice(0, 3), max_pos_step), (slice(3, 6), max_rot_step)]:
                error[part] *= min(1., cap / max(np.linalg.norm(error[part]), 1e-12))
            jacobian = chain.jacobian(q)
            increment = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping*damping*np.eye(6), error)
            q += increment
            travel += float(np.abs(increment).sum())
            hand_travel += float(np.linalg.norm(position-previous_position))
            previous_position = position
            per_joint = np.minimum(q-chain.limits[:, 0], chain.limits[:, 1]-q)
            minimum_margin = min(minimum_margin, float(per_joint.min()))
            if per_joint.min() < joint_margin_rad:
                return dict(admissible=False, failed_stage=stage, failed_joint=int(per_joint.argmin())+1,
                            minimum_joint_margin_rad=minimum_margin, joint_travel_rad=travel,
                            hand_travel_m=hand_travel, completed_stages=stages)
        measured = chain.forward(q)
        position_error = float(np.linalg.norm(position-measured[:3, 3]))
        angle_error = float(Rotation.from_matrix(rotation @ measured[:3, :3].T).magnitude())
        stages.append(dict(stage=stage, position_error_m=position_error, rotation_error_rad=angle_error))
        if position_error > .003 or angle_error > math.radians(2):
            return dict(admissible=False, failed_stage=stage, failed_joint=None,
                        minimum_joint_margin_rad=minimum_margin, joint_travel_rad=travel,
                        hand_travel_m=hand_travel, completed_stages=stages)
    return dict(admissible=True, failed_stage=None, failed_joint=None,
                minimum_joint_margin_rad=minimum_margin, joint_travel_rad=travel,
                hand_travel_m=hand_travel, completed_stages=stages)


def plan_alignment(arms, center, goal_center, heading, *, flip_axis, flip_angle, lift_height,
                   max_pos_step=.008, max_rot_step=.070):
    reports = []
    for yaw in candidate_yaws(heading):
        paths = {agent: preview_arm(arm['chain'], arm['joints'], center, goal_center, yaw,
                                   flip_axis=flip_axis, flip_angle=flip_angle,
                                   lift_height=lift_height, damping=arm['damping'],
                                   max_pos_step=max_pos_step, max_rot_step=max_rot_step)
                 for agent, arm in arms.items()}
        reports.append(dict(yaw_delta_rad=yaw, yaw_delta_deg=math.degrees(yaw), arms=paths,
                            nominal_path_admissible=all(p['admissible'] for p in paths.values()),
                            joint_travel_rad=sum(p['joint_travel_rad'] for p in paths.values())))
    selected = select_candidate(reports)
    return dict(schema='flipboxes_rail_alignment_candidates_v1',
                scope='Read-only nominal center/yaw/lift/flip/landing DLS prediction; no collision or dynamic success certification',
                candidates=reports, selected_yaw_delta_rad=None if selected is None else selected['yaw_delta_rad'],
                selected_yaw_delta_deg=None if selected is None else selected['yaw_delta_deg'],
                selection='least total predicted joint travel among paths with at least 1 degree joint margin',
                runtime_robot_commands_generated=False)
