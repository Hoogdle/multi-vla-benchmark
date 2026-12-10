"""50 Hz observations and dense 100 Hz GR00T action chunks."""
from collections import deque

import numpy as np
from PIL import Image

from TakingBalls.dual_policy import DualTakingBallsPolicy as BasePolicy
from .contract import AGENTS, STATE_DIM, PairBuffer


class DualPhysicsPolicy(BasePolicy):
    def __init__(self, north_port, south_port, *, horizon=10, seed=42, **unused):
        self.buffer = PairBuffer(horizon)
        super().__init__(north_port, south_port, horizon=horizon, seed=seed,
                         representation='absolute_joint_10hz')
        self.history = {a:deque(maxlen=6) for a in AGENTS}
        self.last_pair = None

    def select_action(self, joints, images, memory, instructions):
        if set(instructions) != set(AGENTS) or len(memory) != 4:
            raise ValueError('Invalid observation context')
        for agent in AGENTS:
            state = np.asarray(list(joints[agent])+list(memory), dtype=np.float32)
            if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
                raise ValueError('Invalid policy state')
            self.history[agent].append(state)
        context = (tuple(memory), *(instructions[a] for a in AGENTS))
        if self.buffer.needs_prediction(context):
            requests = {}
            for agent in AGENTS:
                history = self.history[agent]
                state = np.stack((history[0], history[-1]))
                request = {'state.arm_joints':state[:, :7], 'state.gripper_joints':state[:, 7:9],
                           'state.shared_memory':state[:, 9:],
                           'annotation.human.action.task_description':[instructions[agent]]}
                for key, source in (('own_wrist', f'{agent}_wrist'), ('external_north', 'external_north'),
                                    ('external_south', 'external_south')):
                    pixels = Image.fromarray(np.asarray(images[source], dtype=np.uint8))
                    request[f'video.{key}'] = np.asarray(pixels.resize((224, 224), Image.Resampling.BILINEAR))[None]
                requests[agent] = request
            futures = {a:self.executors[a].submit(self.clients[a].get_action, requests[a]) for a in AGENTS}
            chunks = {}
            for agent, future in futures.items():
                response = future.result()
                parts = []
                for key, dim in self.parts:
                    part = np.asarray(response[f'action.{key}'], dtype=np.float32)
                    if part.shape != (16, dim) or not np.isfinite(part).all():
                        raise ValueError(f'Invalid {agent} action.{key}: {part.shape}')
                    parts.append(part)
                chunks[agent] = np.concatenate(parts, axis=1)
            self.buffer.replace(chunks, context)
        self.last_pair = self.buffer.pop(context)
        # Communication changes at the observed 50 Hz boundary. Motor targets
        # retain both physics substeps; training repeats protocol labels twice.
        return {a:v[0].copy() for a,v in self.last_pair.items()}
