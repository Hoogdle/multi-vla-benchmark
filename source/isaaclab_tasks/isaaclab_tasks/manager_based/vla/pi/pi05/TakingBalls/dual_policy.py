"""PI0.5 dual policy with the same 10Hz action and memory invalidation contract."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from pi05_inference_client import Pi05WebsocketClient

AGENTS = ('north', 'south')


class DualTakingBallsPi05Policy:
    def __init__(self, north_port, south_port, *, horizon=4, seed=42,
                 representation='absolute_joint_10hz', checkpoints=None, client_factory=Pi05WebsocketClient):
        if representation != 'absolute_joint_10hz' or not 1 <= horizon <= 16:
            raise ValueError('Requires direct joint actions and execution horizon 1..16')
        if north_port == south_port or checkpoints is None or set(checkpoints) != set(AGENTS):
            raise ValueError('Distinct ports and both expected checkpoint paths are required')
        self.action_dim, self.interval, self.horizon = 10, 5, horizon
        self.seed, self.call_index = seed, 0
        self.chunk, self.offset, self.repeat, self.context = None, 0, 0, None
        self.clients = {}
        self.executors = {a: ThreadPoolExecutor(max_workers=1) for a in AGENTS}
        try:
            for agent, port in zip(AGENTS, (north_port, south_port)):
                client = self.executors[agent].submit(client_factory, port=port).result()
                self.clients[agent] = client
                expected = dict(task='TakingBalls_CenterStop', agent=agent, action_dim=10,
                    state_dim=13, action_horizon=16, action_space='absolute_joint_10hz',
                    policy_backend='pi05', runtime_ik=False, checkpoint=str(checkpoints[agent]),
                    policy_rng_mode='episode_seed_and_call_index_v1')
                mismatch = {k:(v,client.metadata.get(k)) for k,v in expected.items() if client.metadata.get(k)!=v}
                if mismatch:
                    raise ValueError(f'Incompatible {agent} PI0.5 server: {mismatch}')
        except Exception:
            self.close()
            raise

    def select_action(self, joints, images, memory, instructions):
        if set(joints) != set(AGENTS) or set(instructions) != set(AGENTS) or len(memory) != 4:
            raise ValueError('Invalid dual observation context')
        context = (tuple(memory), *(instructions[a] for a in AGENTS))
        states = {a:np.asarray(list(joints[a])+list(memory),dtype=np.float32) for a in AGENTS}
        if any(s.shape!=(13,) or not np.isfinite(s).all() for s in states.values()):
            raise ValueError('Invalid own joint and memory state')
        if self.chunk is None or self.offset >= self.horizon or context != self.context:
            requests = {}
            for agent in AGENTS:
                request = {'observation/state':states[agent], 'prompt':instructions[agent],
                           '__policy_seed__':np.int64(self.seed), '__policy_call_index__':np.int64(self.call_index)}
                for key, source in [('own_wrist',f'{agent}_wrist'),('external_north','external_north'),
                                    ('external_south','external_south')]:
                    pixels = np.asarray(images[source])
                    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                        raise ValueError(f'Invalid RGB input: {source}')
                    request[f'observation/{key}'] = np.asarray(Image.fromarray(pixels).resize(
                        (224,224),Image.Resampling.BILINEAR))
                requests[agent] = request
            futures = {a:self.executors[a].submit(self.clients[a].infer,requests[a]) for a in AGENTS}
            chunks = {a:np.asarray(f.result()['actions'],dtype=np.float32) for a,f in futures.items()}
            if any(x.shape!=(16,10) or not np.isfinite(x).all() for x in chunks.values()):
                raise ValueError('Invalid PI0.5 action; no fallback is permitted')
            self.chunk, self.offset, self.repeat, self.context = chunks, 0, 0, context
            self.call_index += 1
        result = {a:self.chunk[a][self.offset].copy() for a in AGENTS}
        self.repeat += 1
        if self.repeat == self.interval:
            self.offset += 1
            self.repeat = 0
        return result

    def close(self):
        try:
            for agent, client in self.clients.items():
                self.executors[agent].submit(client.close).result()
        finally:
            self.clients.clear()
            for executor in self.executors.values():
                executor.shutdown(wait=True, cancel_futures=True)
