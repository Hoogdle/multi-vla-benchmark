"""Serve the trained PI0.5 joint/READY contract through the existing paired-policy wire protocol."""
import argparse
import json
import os
from pathlib import Path
import traceback
import numpy as np

def policy_input(observation,stats,tokenizer):
    state=np.concatenate([np.asarray(observation[k],dtype=np.float32) for k in
        ('state.arm_joints','state.gripper_joints','state.shared_ready_memory')],axis=-1)
    if state.shape!=(2,11) or not np.isfinite(state).all():
        raise ValueError('Expected the same two11D measured history samples used for training')
    lo=np.tile(stats['observation.state']['q01'],2)
    hi=np.tile(stats['observation.state']['q99'],2)
    normalized=(2*(state.reshape(-1)-lo)/(hi-lo+1e-6)-1).astype(np.float32)
    prompt=observation['annotation.human.action.task_description']
    if len(prompt)!=1 or not isinstance(prompt[0],str) or not prompt[0].strip():
        raise ValueError('Expected one current VLM instruction')
    tokens,mask=tokenizer.tokenize(prompt[0],normalized)
    images={}
    for slot,key in {'base_0_rgb':'external_north','left_wrist_0_rgb':'own_wrist','right_wrist_0_rgb':'external_south'}.items():
        image=np.asarray(observation['video.'+key])
        if image.shape==(1,224,224,3):image=image[0]
        if image.shape!=(224,224,3) or image.dtype!=np.uint8:
            raise ValueError('PI serving requires the same224RGB images as training')
        images[slot]=image
    return dict(state=np.pad(normalized,(0,10)),image=images,image_mask={k:np.True_ for k in images},
        tokenized_prompt=tokens,tokenized_prompt_mask=mask)

def policy_output(actions,stats):
    actions=np.asarray(actions,dtype=np.float32)
    if actions.shape!=(16,32) or not np.isfinite(actions).all():
        raise ValueError('Invalid PI0.5 action chunk')
    lo=np.asarray(stats['action']['q01'][:7],np.float32)
    hi=np.asarray(stats['action']['q99'][:7],np.float32)
    # Invert the exact1e-6 denominator used in training; never integrate here.
    delta=((actions[:,:7]+1)/2*(hi-lo+1e-6)+lo).astype(np.float32)
    probability=np.array([np.clip((actions[0,7]+1)/2,0,1)],np.float32)
    return {'action.joint_position_delta':delta,'ready_probability':probability}

class ServingPolicy:
    def __init__(self,policy,stats,tokenizer,metadata):
        self.policy=policy;self.stats=stats;self.tokenizer=tokenizer;self.metadata=metadata
        self.seed=42;self.calls=0
    def set_policy_seed(self,payload):
        self.seed=int(payload['seed']);self.calls=0
        return {'status':'ok','seed':self.seed}
    def get_action(self,observation):
        inputs=policy_input(observation,self.stats,self.tokenizer)
        noise=np.random.default_rng(np.random.SeedSequence([self.seed,self.calls])).standard_normal((16,32),dtype=np.float32)
        self.calls+=1
        result=self.policy.infer(inputs,noise=noise)
        return policy_output(result['actions'],self.stats)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--dataset_bundle',type=Path,required=True)
    parser.add_argument('--agent',choices=('north','south'),required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--host',choices=('127.0.0.1','0.0.0.0'),default='127.0.0.1')
    args=parser.parse_args()
    from .a100_paths import configure,inside
    configure('pi05',args.agent)
    os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.30')
    import jax
    import jax.numpy as jnp
    import zmq
    from openpi.models import model as model_api
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies.policy import Policy
    from .a100_pi import install_masked_model
    from official_inference_client import MsgSerializer
    ckpt=inside(args.checkpoint)
    if not json.loads((ckpt/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs'):
        raise ValueError('Only a committed epoch checkpoint can be evaluated')
    stats=json.loads((ckpt/'flipboxes_normalization.json').read_text())
    expected=json.loads((inside(args.dataset_bundle)/'delta/groot_v2'/args.agent/'meta/stats.json').read_text())
    if stats!=expected:raise ValueError('Serving normalization differs from training')
    config=install_masked_model()(pi05=True,action_dim=32,action_horizon=16,max_token_len=384,
        discrete_state_input=True,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
    model=config.load(model_api.restore_params(ckpt/'params',dtype=jnp.bfloat16))
    metadata=dict(backend='pi05',agent=args.agent,checkpoint=str(ckpt),action='joint_delta7_plus_READY',
        state_history=[-4,0],ik=False,denoising_steps=10,normalization='same_training_quantiles')
    wrapped=ServingPolicy(Policy(model,sample_kwargs={'num_steps':10},metadata=metadata),stats,
        PaligemmaTokenizer(max_len=384),metadata)
    context=zmq.Context()
    socket=context.socket(zmq.REP);socket.setsockopt(zmq.LINGER,0)
    socket.bind(f'tcp://{args.host}:{args.port}')
    print(json.dumps(dict(event='pi05_server_ready',**metadata)),flush=True)
    try:
        while True:
            try:
                request=MsgSerializer.loads(socket.recv())
                endpoint=request.get('endpoint')
                if endpoint=='get_action':response=wrapped.get_action(request['data'])
                elif endpoint=='set_policy_seed':response=wrapped.set_policy_seed(request['data'])
                elif endpoint=='ping':response={'status':'ok',**metadata}
                elif endpoint=='get_metadata':response=metadata
                elif endpoint=='kill':
                    socket.send(MsgSerializer.dumps({'status':'stopped'}));break
                else:raise ValueError('Unsupported endpoint')
            except Exception:
                response={'error':traceback.format_exc()}
            socket.send(MsgSerializer.dumps(response))
    finally:socket.close();context.term()
if __name__=='__main__':main()
