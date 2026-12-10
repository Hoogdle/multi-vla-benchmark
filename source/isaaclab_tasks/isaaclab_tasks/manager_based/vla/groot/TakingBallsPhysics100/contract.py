"""Lossless time alignment shared by dataset conversion and policy execution."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

AGENTS = ('north', 'south')
PHYSICS_HZ = 100
ENV_HZ = 50
ACTION_DIM = 10
STATE_DIM = 13
MODEL_HORIZON = 16
BUSY_PHASES = {'request', 'above', 'descend', 'grasp', 'lift', 'withdraw', 'retry_lift', 'retry_withdraw'}
DONE_PHASES = {'done', 'button_above', 'button_press'}


@dataclass
class Capture:
    states: dict
    actions: dict
    image_indices: np.ndarray
    timestamps: np.ndarray
    source_rows: list
    metadata: dict


def load_capture(root):
    """Load genuine pre-physics observations and every applied joint target.

    RGB and communication observations are recorded at the 50 Hz environment
    boundary. Both physics rows reference that boundary's available RGB/memory.
    Training window starts must use even rows; dense action targets retain both
    substeps. This function does not certify an episode as replay-validated.
    """
    root = Path(root)
    result = json.loads((root/'result.json').read_text())
    meta = json.loads((root/'physics_commands_metadata.json').read_text())
    rows = json.loads((root/'samples.json').read_text())
    if (result.get('success') is not True or meta.get('physics_dt') != .01
            or meta.get('env_step_dt') != .02 or meta.get('decimation') != 2
            or meta.get('state_timing') != 'before_apply_action_and_before_physics_integration'):
        raise ValueError('Requires successful captured 100 Hz physical teacher data')
    arrays = {}
    for key, name, digest_key in (
        ('commands', 'physics_commands.npy', 'command_sha256'),
        ('joints', 'physics_joint_states.npy', 'joint_states_sha256')):
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[digest_key]:
            raise ValueError(f'Capture hash mismatch: {name}')
        arrays[key] = np.load(path, allow_pickle=False)
        if arrays[key].shape != (meta['commands'], 18) or not np.isfinite(arrays[key]).all():
            raise ValueError(f'Invalid capture shape or values: {name}')
    offset = meta['episode_start_substep']
    if offset != 2*result['rail_arrival_steps'] or meta['commands']-offset != 2*len(rows):
        raise ValueError('Capture and environment frame clocks disagree')
    commands, joints = arrays['commands'][offset:], arrays['joints'][offset:]
    memory = np.asarray([r['memory'] for r in rows], dtype=np.float32)
    if memory.shape != (len(rows), 4) or not np.isin(memory, (0, 1)).all():
        raise ValueError('Invalid communication observations')
    if (memory[:, :2].sum(axis=1) > 1).any():
        raise ValueError('Conflicting shared-basket ownership')
    states, actions = {}, {}
    for j, agent in enumerate(AGENTS):
        names = [f'panda_joint{i}' for i in range(1, 8)]+['panda_finger_joint1', 'panda_finger_joint2']
        if meta['joint_names'][agent] != names:
            raise ValueError('Unexpected joint ordering')
        own_state, own_target = joints[:, 9*j:9*j+9], commands[:, 9*j:9*j+9]
        if not np.array_equal(own_state[::2], np.asarray([r['joints'][agent] for r in rows], dtype=np.float32)):
            raise ValueError('Pre-action observation does not match the recorded environment frame')
        if not np.array_equal(own_target[1::2], np.asarray([r['joint_position_targets'][agent] for r in rows], dtype=np.float32)):
            raise ValueError('Last substep target does not match the environment record')
        fingers = own_target[:, 7:]
        opened = np.isclose(fingers, .04, atol=1e-7, rtol=0).all(axis=1)
        closed = np.isclose(fingers, 0., atol=1e-7, rtol=0).all(axis=1)
        if not np.logical_xor(opened, closed).all():
            raise ValueError('Teacher finger commands cannot be represented by the binary gripper action')
        protocol = np.asarray([[float(r['phase'][agent] in BUSY_PHASES),
                                float(r['phase'][agent] in DONE_PHASES)] for r in rows], dtype=np.float32)
        states[agent] = np.concatenate((own_state, np.repeat(memory, 2, axis=0)), axis=1)
        actions[agent] = np.concatenate((own_target[:, :7], np.where(opened, 1., -1.)[:, None],
                                         np.repeat(protocol, 2, axis=0)), axis=1).astype(np.float32)
    n = len(commands)
    return Capture(states, actions, np.arange(n)//2, np.arange(n, dtype=np.float64)/PHYSICS_HZ, rows, meta)


class PairBuffer:
    """Consume two consecutive 100 Hz commands per 50 Hz environment step."""
    def __init__(self, execution_horizon=10):
        if execution_horizon not in range(2, MODEL_HORIZON+1, 2):
            raise ValueError('Execution horizon must be even and between 2 and 16')
        self.horizon = execution_horizon
        self.chunk = None
        self.context = None
        self.offset = 0

    def needs_prediction(self, context):
        return self.chunk is None or self.context != context or self.offset >= self.horizon

    def replace(self, chunks, context):
        if set(chunks) != set(AGENTS):
            raise ValueError('Both robot chunks are required')
        converted = {a:np.asarray(chunks[a], dtype=np.float32) for a in AGENTS}
        if any(v.shape != (MODEL_HORIZON, ACTION_DIM) or not np.isfinite(v).all() for v in converted.values()):
            raise ValueError('Invalid dense physics action chunk')
        self.chunk = {a:v.copy() for a,v in converted.items()}
        self.offset, self.context = 0, context

    def pop(self, context):
        if self.needs_prediction(context):
            raise RuntimeError('A fresh prediction is required before consuming actions')
        result = {a:v[self.offset:self.offset+2].copy() for a,v in self.chunk.items()}
        self.offset += 2
        return result
