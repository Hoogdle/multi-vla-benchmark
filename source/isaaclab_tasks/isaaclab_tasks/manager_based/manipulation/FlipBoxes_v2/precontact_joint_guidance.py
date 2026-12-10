"""Validate proposed joint posture references against a fresh approach target.

References guide redundant IK only; they do not replace Cartesian targets,
change READY timing, or write robot/box states.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def posture_ready(joints, reference, tolerance_rad=.2):
    """A Cartesian arrival alone cannot establish the planned redundant posture."""
    actual, expected = np.asarray(joints), np.asarray(reference)
    if actual.shape != (7,) or expected.shape != (7,) or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Posture readiness requires seven finite joint angles')
    error = float(np.max(np.abs(actual-expected)))
    return error <= tolerance_rad, error


def load_precontact_references(path, context, live_arms):
    path = Path(path)
    config = json.loads(path.read_text())
    if config.get('schema') not in {'flipboxes_precontact_guidance_v1', 'flipboxes_precontact_guidance_v2'}:
        raise ValueError('Unsupported precontact guidance schema')
    gap = .08 if config['schema'] == 'flipboxes_precontact_guidance_v1' else config['precontact_gap_m']
    if not np.isfinite(gap) or not .02 <= gap <= .12:
        raise ValueError('Precontact gap must be within 2 to 12 cm')
    if context != config['expected_context']:
        raise ValueError('Precontact posture proposal belongs to a different diagnostic case')
    source_path = Path(config['proposal_path'])
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != config['proposal_sha256']:
        raise ValueError('Precontact proposal content changed')
    proposal = json.loads(source_path.read_text())
    if not proposal['fixed_grasp_shared_across_stages'] or not proposal['carry_boundary_checks']:
        raise ValueError('Require a proposal with connected carry stages')
    result, errors = {}, {}
    for agent in ('north', 'south'):
        live, stored = live_arms[agent], config['arms'][agent]
        trace = proposal['precontact'][agent]
        if not trace['local_outward_trace_pass'] or abs(trace['samples'][-1]['gap_m']-gap) > 1e-8:
            raise ValueError('Require a checked branch matching the declared precontact gap')
        if live['joint_names'] != stored['joint_names']:
            raise ValueError('Live joint indexing differs from proposal')
        for key, shape in (('root_pose', (4, 4)), ('precontact_target_world', (4, 4)), ('joint_limits', (7, 2))):
            value = np.asarray(live[key])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Invalid live approach geometry or joint limits')
        if np.max(np.abs(np.asarray(live['root_pose'])-stored['root_pose'])) > 2e-5:
            raise ValueError('Live robot base differs from proposal')
        expected_pose = np.asarray(trace['samples'][-1]['wrist_target_world'])
        actual_pose = np.asarray(live['precontact_target_world'])
        position = float(np.linalg.norm(actual_pose[:3, 3]-expected_pose[:3, 3]))
        angle = float(np.arccos(np.clip((np.trace(actual_pose[:3, :3] @ expected_pose[:3, :3].T)-1)/2, -1, 1)))
        if position > .015 or angle > np.radians(5):
            raise ValueError(f'{agent}: fresh precontact target differs from proposed grasp')
        limits = np.asarray(live['joint_limits'])
        result[agent] = {}
        for name, index in (('precontact', -1), ('closed', 0)):
            q = np.asarray(stored[name+'_joints_rad'], dtype=float)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError('Invalid joint posture reference')
            if np.max(np.abs(q-trace['samples'][index]['joints'])) > 1e-10:
                raise ValueError('Joint reference does not match the checked proposal')
            if np.any(q < limits[:, 0]+.01-1e-8) or np.any(q > limits[:, 1]-.01+1e-8):
                raise ValueError('Proposed posture violates live joint limits')
            result[agent][name] = q
        errors[agent] = {'position_difference_m': position, 'rotation_difference_deg': float(np.degrees(angle))}
    return result, {'scope': 'posture guidance only; fresh approach is not yet verified',
                    'config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'proposal_sha256': config['proposal_sha256'], 'target_differences': errors}
