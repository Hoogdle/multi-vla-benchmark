"""RGB-D perception with articulated wrist-camera extrinsics from robot state.

USD camera poses can remain at the initial articulation pose with Fabric.
Robot hand kinematics and the fixed sensor mount provide the moving extrinsic.
No simulator ball positions or semantic object identities are read.
"""
import numpy as np
from .rgbd_ball_perception import rotation_matrix, detect_view, merge_views


def quaternion_product(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.r_[a[0]*b[0]-a[1:]@b[1:], a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:], b[1:])]


def calibrated_camera_pose(env, name):
    sensor = env.scene[name]
    array = lambda value: value[0].detach().cpu().numpy()
    if not name.endswith('_wrist'):
        return array(sensor.data.pos_w), array(sensor.data.quat_w_ros)
    robot = env.scene['robot_'+name.removesuffix('_wrist')]
    hand = robot.find_bodies('panda_hand')[0][0]
    position = array(robot.data.body_pos_w[:, hand])
    quaternion = array(robot.data.body_quat_w[:, hand])
    offset = sensor.cfg.offset
    if offset.convention != 'ros':
        raise ValueError('ROS wrist mount calibration required')
    return (position+rotation_matrix(quaternion)@np.asarray(offset.pos),
            quaternion_product(quaternion, offset.rot))


def observe_source(env):
    detections = []
    for name in ('external_north', 'external_south', 'north_wrist', 'south_wrist'):
        data = env.scene[name].data
        array = lambda value: value[0].detach().cpu().numpy()
        position, quaternion = calibrated_camera_pose(env, name)
        detections.extend(detect_view(array(data.output['rgb']), array(data.output['distance_to_image_plane']),
            array(data.intrinsic_matrices), position, quaternion, camera=name))
    return merge_views(detections)
