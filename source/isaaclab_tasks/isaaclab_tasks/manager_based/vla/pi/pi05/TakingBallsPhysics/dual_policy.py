"""PI0.5 predicts dense 100 Hz actions from current RGB/joints/memory/language."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from pi05_inference_client import Pi05WebsocketClient
from TakingBallsPhysics100.contract import AGENTS, PairBuffer


class DualPhysicsPolicy:
    def __init__(self,north_port,south_port,*,horizon=10,seed=42,checkpoints,
                 representation='absolute_joint_100hz',client_factory=Pi05WebsocketClient):
        if representation!='absolute_joint_100hz' or north_port==south_port or set(checkpoints)!=set(AGENTS):
            raise ValueError('Requires distinct robot servers and verified dense-physics checkpoints')
        self.buffer=PairBuffer(horizon)
        self.action_dim,self.seed,self.call_index=10,seed,0
        self.last_pair=None
        self.clients={}
        self.executors={a:ThreadPoolExecutor(max_workers=1) for a in AGENTS}
        try:
            for agent,port in zip(AGENTS,(north_port,south_port)):
                client=self.executors[agent].submit(client_factory,port=port).result()
                self.clients[agent]=client
                expected=dict(task='TakingBalls_CenterStop',agent=agent,action_dim=10,state_dim=13,
                    action_horizon=16,action_space='absolute_joint_100hz',physics_hz=100,observation_hz=50,
                    policy_backend='pi05',runtime_ik=False,checkpoint=str(checkpoints[agent]),
                    policy_rng_mode='episode_seed_and_call_index_v1')
                mismatch={k:(v,client.metadata.get(k)) for k,v in expected.items() if client.metadata.get(k)!=v}
                if mismatch:raise ValueError(f'Incompatible {agent} 100 Hz server: {mismatch}')
        except Exception:
            self.close();raise

    def select_action(self,joints,images,memory,instructions):
        if set(joints)!=set(AGENTS) or set(instructions)!=set(AGENTS) or len(memory)!=4:
            raise ValueError('Invalid observation context')
        states={a:np.asarray(list(joints[a])+list(memory),dtype=np.float32) for a in AGENTS}
        if any(v.shape!=(13,) or not np.isfinite(v).all() for v in states.values()):
            raise ValueError('Invalid own joint/memory state')
        context=(tuple(memory),*(instructions[a] for a in AGENTS))
        if self.buffer.needs_prediction(context):
            requests={}
            for agent in AGENTS:
                request={'observation/state':states[agent],'prompt':instructions[agent],
                    '__policy_seed__':np.int64(self.seed),'__policy_call_index__':np.int64(self.call_index)}
                for key,source in [('own_wrist',f'{agent}_wrist'),('external_north','external_north'),('external_south','external_south')]:
                    pixels=np.asarray(images[source])
                    if pixels.dtype!=np.uint8 or pixels.ndim!=3 or pixels.shape[-1]!=3:
                        raise ValueError('Invalid RGB input')
                    request[f'observation/{key}']=np.asarray(Image.fromarray(pixels).resize((224,224),Image.Resampling.BILINEAR))
                requests[agent]=request
            futures={a:self.executors[a].submit(self.clients[a].infer,requests[a]) for a in AGENTS}
            chunks={a:np.asarray(f.result()['actions'],dtype=np.float32) for a,f in futures.items()}
            self.buffer.replace(chunks,context)
            self.call_index+=1
        self.last_pair=self.buffer.pop(context)
        return {a:v[0].copy() for a,v in self.last_pair.items()}

    def close(self):
        try:
            for agent,client in self.clients.items():
                self.executors[agent].submit(client.close).result()
        finally:
            self.clients.clear()
            for executor in self.executors.values():executor.shutdown(wait=True,cancel_futures=True)
