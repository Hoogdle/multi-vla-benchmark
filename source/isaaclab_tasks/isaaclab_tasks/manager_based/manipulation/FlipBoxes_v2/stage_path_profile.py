"""Bind an offline Cartesian command path to the exact loaded stage it models."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def select_recorded_stage_path(paths, stage):
    """Select one stage without allowing a later profile to overwrite an earlier one."""
    profiles = {}
    for path in paths:
        raw = Path(path).read_bytes()
        manifest = json.loads(raw)
        if manifest.get('schema') != 'flipboxes_recorded_stage_path_v1':
            raise ValueError('Unsupported stage path manifest')
        key = manifest.get('physical_stage')
        if key not in ('lift', 'align', 'flip', 'land'):
            raise ValueError('Unsupported physical carry stage')
        if key in profiles:
            raise ValueError(f'Multiple recorded paths for the same stage: {key}')
        profiles[key] = (manifest, hashlib.sha256(raw).hexdigest())
    return profiles.get(stage)


def attach_recorded_stage_path(ctrl, actual, manifest, step_dt, *, joint_guidance=False):
    if manifest['schema'] != 'flipboxes_recorded_stage_path_v1':
        raise ValueError('Unsupported stage path manifest')
    inputs = {}
    for name in ('snapshot', 'plan', 'dense_audit'):
        spec = manifest['inputs'][name]
        raw = Path(spec['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec['sha256']:
            raise ValueError(f'Stage path evidence changed: {name}')
        inputs[name] = json.loads(raw)
    expected, plan, audit = (inputs[k] for k in ('snapshot', 'plan', 'dense_audit'))
    if not audit['passed'] or audit['source_sha256'].get(manifest['inputs']['plan']['path']) != manifest['inputs']['plan']['sha256']:
        raise ValueError('Stage path lacks its bound dense kinematic audit')
    if not plan.get('all_sampled_stage_checks_pass', plan.get('all_sampled_landing_checks_pass', False)):
        raise ValueError('Stage path sample checks failed')
    stage = manifest['physical_stage']
    if any(s != stage for s in (ctrl.stage, actual['boundary_stage'], expected['boundary_stage'], plan['physical_stage'], audit['physical_stage'])):
        raise ValueError('Stage path belongs to a different physical stage')
    if actual['grasp_id'] != expected['grasp_id']:
        raise ValueError('Stage path belongs to a different grasp')

    def close(a, b, tolerance):
        if isinstance(a, dict):
            return isinstance(b, dict) and set(a) == set(b) and all(close(a[k], b[k], tolerance) for k in a)
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return a.shape == b.shape and bool(np.isfinite(a).all() and np.isfinite(b).all() and np.max(np.abs(a-b)) <= tolerance)

    if not close(actual['controller'], expected['controller'], 1e-4):
        raise ValueError('Loaded grasp frames, force compensation or stage goals differ from the plan')
    for agent in ('north', 'south'):
        current, reference = actual['arms'][agent], expected['arms'][agent]
        for key, tolerance in (('root_pos', 1e-5), ('root_quat_wxyz', 1e-5), ('joint_pos_rad', .001),
                               ('wrist_pos_w', 1e-4), ('wrist_quat_wxyz', 1e-4)):
            if not close(current[key], reference[key], tolerance):
                raise ValueError(f'Actual {agent} {key} differs from the planned starting state')
    measured = actual['boundary_measurement']
    if not actual['box_write_guard_active'] or min(measured['forces_n'].values()) < 2. or max(measured['tangential_drift_m'].values()) > .008:
        raise ValueError('Stage path requires both original physical contacts')
    duration = float(plan['duration_s'])
    if not math.isfinite(duration) or not 0. < step_dt or not 1. <= duration/step_dt < 2900:
        raise ValueError('Stage path duration leaves no measured completion margin')
    bias = expected['controller']
    rotation_bias = Rotation.from_quat(np.asarray(bias['rotation_bias'])[[1, 2, 3, 0]]).as_matrix()
    waypoints = []
    for node in plan['samples']:
        pose = np.asarray(node['box_pose_world'])
        rotation = rotation_bias.T @ pose[:3, :3]
        xyzw = Rotation.from_matrix(rotation).as_quat()
        waypoints.append({'fraction': node['fraction'], 'center': (pose[:3, 3]-bias['position_bias']).tolist(),
                          'quat_wxyz': xyzw[[3, 0, 1, 2]].tolist()})
    joint_waypoints = None
    if joint_guidance:
        joint_waypoints = {a: [node['arms'][a]['joints'] for node in plan['samples']] for a in ('north', 'south')}
        for agent, values in joint_waypoints.items():
            bounds = np.asarray(actual['arms'][agent]['joint_limits_rad'])
            values = np.asarray(values)
            if np.any(values < bounds[:, 0]+.01-1e-6) or np.any(values > bounds[:, 1]-.01+1e-6):
                raise ValueError('Planned joint guidance violates reserved joint limits')
    ctrl.set_stage_path(waypoints, round(duration/step_dt), joint_waypoints=joint_waypoints)
    return {'stage': stage, 'duration_s': duration, 'waypoints': len(waypoints),
            'planned_joint_targets_applied': False, 'joint_reference_guidance': bool(joint_guidance),
            'box_state_written': False}
