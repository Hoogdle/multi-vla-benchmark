"""Absolute joint drive targets; measured state stays an input, executed targets a label."""
import numpy as np

from .communication_contract import groot_communication_modality

JOINT_ACTION_DIM = 7
JOINT_STORED_ACTION_DIM = 9
JOINT_ACTION_REPRESENTATION = 'absolute_joint_position_target_rad_7d_plus_ready_candidate_1d_plus_training_stage_guard_1d'
JOINT_DELTA_ACTION_REPRESENTATION = 'executed_target_minus_observation_joint_position_rad_7d_plus_ready_candidate_1d_plus_training_stage_guard_1d'


def validate_joint_replay_context(metadata, *, seed, mode, yaw, x_jitter, y_jitter,
                                  pad_center_offset_m=None, pad_size_m=None):
    spawn = metadata['spawn']
    bounds = spawn['position_jitter_bounds_m']
    if seed != metadata['seed'] or mode != spawn['barcode_mode']:
        raise ValueError('Joint replay seed/barcode mode must match its recorded episode')
    for actual, expected in ((yaw, spawn['yaw_deg']), (x_jitter, bounds['x']), (y_jitter, bounds['y'])):
        if actual is None or not np.isfinite(actual) or not np.isclose(actual, expected, atol=1e-8, rtol=0):
            raise ValueError('Joint replay yaw/jitter must match its recorded episode')
    if pad_center_offset_m is not None or pad_size_m is not None:
        geometry = metadata['pad_contact_parameters']
        if (pad_center_offset_m is None or pad_size_m is None
                or not np.isclose(pad_center_offset_m, geometry['center_offset_m'], atol=1e-8, rtol=0)
                or not np.allclose(pad_size_m, geometry['size_m'], atol=1e-8, rtol=0)):
            raise ValueError('Joint replay pad geometry must match the recorded hardware')


def recorded_joint_target(step, agent):
    values = step.get('executed_joint_position_targets_rad', {})
    if agent not in ('north', 'south') or set(values) != {'north', 'south'}:
        raise ValueError('Recorded joint actions require both agents\' executed targets')
    target = np.asarray(values[agent], dtype=np.float32)
    if target.shape != (JOINT_ACTION_DIM,) or not np.isfinite(target).all():
        raise ValueError('Expected seven finite executed joint targets in radians')
    return target.copy()


def groot_joint_communication_modality():
    result = groot_communication_modality()
    result['action'] = {
        'joint_position_target': dict(start=0, end=7, absolute=True, dtype='float32'),
        'publish_ready': dict(start=7, end=8, absolute=True, dtype='float32'),
        'training_stage_guard': dict(start=8, end=9, absolute=True, dtype='float32'),
    }
    return result


def recorded_joint_delta(step, agent):
    """Each interval predicts drive target minus that interval's measured joints."""
    target = recorded_joint_target(step, agent)
    measured = np.asarray(step['agent_joint_positions_rad'][agent], dtype=np.float32).reshape(-1)
    if measured.shape != (7,) or not np.isfinite(measured).all():
        raise ValueError('Joint delta labels require seven finite measured arm positions')
    return target - measured


def groot_joint_delta_communication_modality():
    result = groot_joint_communication_modality()
    spec = result['action'].pop('joint_position_target')
    result['action'] = {'joint_position_delta': dict(spec, absolute=False), **result['action']}
    return result
