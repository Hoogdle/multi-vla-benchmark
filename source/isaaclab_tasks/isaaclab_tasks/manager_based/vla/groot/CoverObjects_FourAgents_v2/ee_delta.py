"""Pure NumPy contract for the policy's 6D relative TCP command.

The learned representation is ``[dx, dy, dz, rx, ry, rz]``.  The last three
values form one axis-angle rotation vector, never Euler angles.  Translation
and rotation are expressed in the robot base frame.  Quaternion values are
used only at the Isaac/IK boundary.
"""
from __future__ import annotations

import numpy as np
import xml.etree.ElementTree as ET

from .paths import checkout_root

EE_ACTION_SCALE = 0.5
MAX_TRANSLATION_STEP_M = 0.025
MAX_ROTATION_STEP_RAD = 0.12


def _rotation_xyz(rpy):
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def _matrix_from_wxyz(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _wxyz_from_matrix(matrix):
    r = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    values = np.array([1+r.trace(), 1+r[0,0]-r[1,1]-r[2,2],
                       1-r[0,0]+r[1,1]-r[2,2], 1-r[0,0]-r[1,1]+r[2,2]])
    index = int(np.argmax(values)); q = np.zeros(4)
    if index == 0:
        q[0] = .5*np.sqrt(max(values[0], 0.)); scale = .25/max(q[0], 1e-12)
        q[1:] = scale*np.array([r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]])
    else:
        i = index-1; q[index] = .5*np.sqrt(max(values[index], 0.)); scale = .25/max(q[index], 1e-12)
        others = [(i+1)%3, (i+2)%3]
        q[0] = scale*(r[others[1],others[0]]-r[others[0],others[1]])
        q[others[0]+1] = scale*(r[i,others[0]]+r[others[0],i])
        q[others[1]+1] = scale*(r[i,others[1]]+r[others[1],i])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _rotvec_from_matrix(matrix):
    quaternion = _wxyz_from_matrix(matrix)
    sine_half = np.linalg.norm(quaternion[1:])
    if sine_half < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0*np.arctan2(sine_half, quaternion[0])
    return quaternion[1:]*(angle/sine_half)


def _matrix_from_rotvec(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        skew = np.array([[0.,-vector[2],vector[1]],
                         [vector[2],0.,-vector[0]],[-vector[1],vector[0],0.]])
        return np.eye(3)+skew
    axis = vector/angle
    x,y,z = axis
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew@skew)


class PandaForwardKinematics:
    def __init__(self):
        root = checkout_root()
        urdf = root / "source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf"
        joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf).getroot().findall("joint")}
        self.origins = []
        for name in [*[f"panda_joint{i}" for i in range(1, 9)], "panda_hand_joint", "panda_end_effector"]:
            origin = joints[name].find("origin")
            transform = np.eye(4)
            transform[:3, :3] = _rotation_xyz(np.fromstring(origin.attrib["rpy"], sep=" "))
            transform[:3, 3] = np.fromstring(origin.attrib["xyz"], sep=" ")
            self.origins.append(transform)

    def forward(self, joints):
        result = np.eye(4)
        for index, origin in enumerate(self.origins):
            result = result @ origin
            if index < 7:
                angle = float(joints[index]); c, s = np.cos(angle), np.sin(angle)
                result = result @ np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
        return result


def _limit_vector_norm(vector, maximum):
    value = np.asarray(vector, dtype=np.float64).copy()
    norm = np.linalg.norm(value)
    if maximum <= 0:
        raise ValueError("Vector norm limit must be positive")
    if norm > maximum:
        value *= maximum/norm
    return value


def joint_target_to_ee_delta(current_joints, target_joints, *, kinematics=None,
                             action_scale=EE_ACTION_SCALE,
                             max_translation_step_m=MAX_TRANSLATION_STEP_M,
                             max_rotation_step_rad=MAX_ROTATION_STEP_RAD):
    """Convert measured q(t) and executed q target into one scaled 6D TCP action."""
    current = np.asarray(current_joints, dtype=np.float64).reshape(-1)
    target = np.asarray(target_joints, dtype=np.float64).reshape(-1)
    if current.size < 7 or target.size < 7 or not np.isfinite(np.r_[current, target]).all():
        raise ValueError("Expected finite current and target Panda joint vectors")
    model = kinematics or PandaForwardKinematics()
    present, desired = model.forward(current[:7]), model.forward(target[:7])
    translation = _limit_vector_norm(
        desired[:3, 3] - present[:3, 3], max_translation_step_m)
    # Left-multiplication makes the angular delta live in the fixed robot-base
    # axes: R_desired = R_delta_base @ R_present.
    delta_rotation = desired[:3, :3] @ present[:3, :3].T
    if action_scale <= 0:
        raise ValueError("EE action scale must be positive")
    rotvec = _limit_vector_norm(
        _rotvec_from_matrix(delta_rotation), max_rotation_step_rad)
    # Match Isaac Lab DifferentialInverseKinematicsActionCfg: the policy emits
    # a raw action, and the action term multiplies all six values by scale.
    result = (np.r_[translation, rotvec]/action_scale).astype(np.float32)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError("Could not construct a finite 6D EE delta")
    return result


def apply_ee_delta_world(current_position_w, current_quaternion_wxyz,
                         base_quaternion_wxyz, delta, *, action_scale=EE_ACTION_SCALE,
                         max_translation_step_m=MAX_TRANSLATION_STEP_M,
                         max_rotation_step_rad=MAX_ROTATION_STEP_RAD):
    """Compose a base-frame 6D command with a measured world-frame TCP pose."""
    position = np.asarray(current_position_w, dtype=np.float64).reshape(3)
    current_q = np.asarray(current_quaternion_wxyz, dtype=np.float64).reshape(4)
    base_q = np.asarray(base_quaternion_wxyz, dtype=np.float64).reshape(4)
    command = np.asarray(delta, dtype=np.float64).reshape(6)*action_scale
    if not np.isfinite(np.r_[position, current_q, base_q, command]).all():
        raise ValueError("Nonfinite EE delta composition input")
    command[:3] = _limit_vector_norm(command[:3], max_translation_step_m)
    command[3:] = _limit_vector_norm(command[3:], max_rotation_step_rad)
    base_r, current_r = _matrix_from_wxyz(base_q), _matrix_from_wxyz(current_q)
    delta_r = _matrix_from_rotvec(command[3:])
    target_position = position + base_r @ command[:3]
    target_r = base_r @ delta_r @ base_r.T @ current_r
    target_q = _wxyz_from_matrix(target_r).astype(np.float32)
    return target_position.astype(np.float32), target_q
