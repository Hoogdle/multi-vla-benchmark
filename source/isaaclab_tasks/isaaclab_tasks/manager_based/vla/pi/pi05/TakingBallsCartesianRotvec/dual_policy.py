from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from pi05_inference_client import Pi05WebsocketClient

AGENTS=("north","south")


class DualTakingBallsPi05RotvecPolicy:
    def __init__(self,north_port,south_port,*,horizon=4,seed=42,representation="cartesian",checkpoints,
                 required_done_source=None,action_execution_mode="open_loop",
                 client_factory=Pi05WebsocketClient,
                 require_causal_controls_head=False):
        if require_causal_controls_head:
            raise ValueError("GR00T causal-controls attestation cannot be requested from PI0.5")
        if (representation!="cartesian" or action_execution_mode!="open_loop"
                or not 1<=horizon<=16 or north_port==south_port):
            setattr(self,"clients",{});raise ValueError("Bad rotvec policy contract")
        self.action_dim=9
        self.horizon,self.seed,self.call_index=horizon,seed,0;self.chunk=None;self.offset=0;self.context=None
        # The clean Cartesian dataset stores channel 6 as a closed probability
        # (0=open, 1=closed).  LearnedSupervisor consumes a signed actuator
        # command (+1=open, -1=closed), so convert at the point each action is
        # actually executed.  Hysteresis prevents an uncertain prediction from
        # chattering the fingers and, because future unexecuted chunk entries do
        # not update this state, keeps open-loop chunk semantics causal.
        self.gripper_closed={a:False for a in AGENTS}
        self.executors={a:ThreadPoolExecutor(max_workers=1) for a in AGENTS};self.clients={}
        try:
            for agent,port in zip(AGENTS,(north_port,south_port)):
                client=self.executors[agent].submit(client_factory,port=port).result();self.clients[agent]=client
                expected=dict(task="TakingBalls_CenterStop",agent=agent,action_dim=9,state_dim=13,action_horizon=16,
                    action_space="relative_ee_axis_angle_50hz",policy_backend="pi05",
                    checkpoint=str(checkpoints[agent]),policy_rng_mode="episode_seed_and_call_index_v1")
                if required_done_source is not None:
                    expected["done_source"]=required_done_source
                mismatch={k:(v,client.metadata.get(k)) for k,v in expected.items() if client.metadata.get(k)!=v}
                if "runtime_high_level_ik" in client.metadata:
                    runtime_expected=dict(runtime_ik=False,runtime_high_level_ik=False,
                        low_level_differential_controller="TCPJacobianAction_DLS")
                    mismatch.update({k:(v,client.metadata.get(k)) for k,v in runtime_expected.items()
                        if client.metadata.get(k)!=v})
                elif client.metadata.get("runtime_ik") is not True:
                    # Compatibility for the already-running step-2000 servers.
                    # Their historical runtime_ik=True label meant only the
                    # low-level DLS Cartesian servo.  Every newly started
                    # server publishes the explicit contract above.
                    mismatch["legacy_runtime_ik"]=(True,client.metadata.get("runtime_ik"))
                if mismatch:raise ValueError(f"Incompatible {agent} PI0.5 server: {mismatch}")
        except Exception:self.close();raise
        self.verified_checkpoints={
            agent:self.clients[agent].metadata["checkpoint"] for agent in AGENTS
        }
    def select_action(self,joints,images,memory,instructions):
        context=(tuple(memory),*(instructions[a] for a in AGENTS))
        if self.chunk is None or self.offset>=self.horizon or context!=self.context:
            requests={}
            for agent in AGENTS:
                state=np.asarray(list(joints[agent])+list(memory),dtype=np.float32)
                request={"observation/state":state,"prompt":instructions[agent],"__policy_seed__":np.int64(self.seed),
                         "__policy_call_index__":np.int64(self.call_index)}
                for key,source in (("own_wrist",f"{agent}_wrist"),("external_north","external_north"),("external_south","external_south")):
                    request[f"observation/{key}"]=np.asarray(Image.fromarray(np.asarray(images[source],dtype=np.uint8)).resize((224,224),Image.Resampling.BILINEAR))
                requests[agent]=request
            futures={a:self.executors[a].submit(self.clients[a].infer,requests[a]) for a in AGENTS}
            self.chunk={a:np.asarray(f.result()["actions"],dtype=np.float32) for a,f in futures.items()}
            if any(x.shape!=(16,9) or not np.isfinite(x).all() for x in self.chunk.values()):raise ValueError("Invalid PI action")
            self.offset,self.context=0,context;self.call_index+=1
        result={}
        for agent in AGENTS:
            action=self.chunk[agent][self.offset].copy()
            closed_probability=float(action[6])
            if closed_probability>=0.55:self.gripper_closed[agent]=True
            elif closed_probability<=0.45:self.gripper_closed[agent]=False
            action[6]=-1.0 if self.gripper_closed[agent] else 1.0
            result[agent]=action
        self.offset+=1;return result
    def close(self):
        for a,c in list(getattr(self,"clients",{}).items()):self.executors[a].submit(c.close).result()
        getattr(self,"clients",{}).clear()
        for e in getattr(self,"executors",{}).values():e.shutdown(wait=True,cancel_futures=True)
