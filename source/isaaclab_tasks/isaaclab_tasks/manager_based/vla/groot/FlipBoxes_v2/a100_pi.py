"""PI0.5 direct joint-delta and learned READY on the same physical40 dataset."""
from collections import OrderedDict
import dataclasses
import json
import math
import os
from pathlib import Path
import numpy as np
from .communication_contract import split_ready_training_chunk
from .a100_paths import BASE, PI_BASE, PRETRAINED, inside

# Padded training channels 8:11 contain loss metadata. They are zeroed before
# embedding/noising and never appear in observation/state or serving responses.
def action_pack(chunk, own_memory, positive_weight, stats):
    motion, ready, valid = split_ready_training_chunk(chunk, motion_action_dim=7)
    out=np.zeros((len(chunk),32),np.float32)
    low=np.asarray(stats['q01'][:7],np.float32);high=np.asarray(stats['q99'][:7],np.float32)
    out[:,:7]=2*(motion-low)/(high-low+1e-6)-1
    out[:,7]=2*float(ready[0])-1
    out[:,8]=valid
    out[0,9]=float(own_memory<.5)
    out[0,10]=float(positive_weight if ready[0]>=.5 else 1.)
    return out

class Dataset:
    def __init__(self,bundle,agent):
        self.root=inside(bundle)/'delta/groot_v2'/agent
        self.agent=agent
        self.audit=json.loads((inside(bundle)/'delta/dataset_audit.json').read_text())
        self.stats=json.loads((self.root/'meta/stats.json').read_text())
        self.tasks={r['task_index']:r['task'] for r in map(json.loads,(self.root/'meta/tasks.jsonl').read_text().splitlines())}
        import hashlib
        packed=inside(bundle)/'pi_arrays'/f'{agent}.npz'
        provenance=json.loads((packed.parent/f'{agent}_provenance.json').read_text())
        if hashlib.sha256(packed.read_bytes()).hexdigest()!=provenance['arrays_sha256']:
            raise ValueError('Prepared PI arrays changed')
        self.episodes=[]
        with np.load(packed,allow_pickle=False) as values:
            for i in range(40):
                prefix=f'episode_{i:06d}'
                self.episodes.append({k:values[prefix+'_'+k] for k in ('state','action','task')})
        self.ends=np.cumsum([len(e['state']) for e in self.episodes])
        if len(self.episodes)!=40 or self.ends[-1]!=self.audit['agents'][agent]['frames']:
            raise ValueError('PI dataset differs from approved physical40')
        self.readers=OrderedDict();self.tokenizer=None
    def __len__(self):return int(self.ends[-1])
    def __getstate__(self):
        state=dict(self.__dict__);state['readers']=OrderedDict();state['tokenizer']=None;return state
    def lowdim(self,index):
        ep=int(np.searchsorted(self.ends,index,side='right'))
        frame=index-(int(self.ends[ep-1]) if ep else 0)
        data=self.episodes[ep]
        ids=np.minimum(np.arange(frame,frame+16),len(data['state'])-1)
        actions=action_pack(data['action'][ids],data['state'][frame,9+(self.agent=='south')],
            self.audit['agents'][self.agent]['ready_positive_sample_weight'],self.stats['action'])
        state=data['state'][[max(0,frame-4),frame]].reshape(-1)
        low=np.tile(self.stats['observation.state']['q01'],2)
        high=np.tile(self.stats['observation.state']['q99'],2)
        state=(2*(state-low)/(high-low+1e-6)-1).astype(np.float32)
        return ep,frame,state,actions,self.tasks[int(data['task'][frame])]
    def __getitem__(self,index):
        from decord import VideoReader,cpu
        from openpi.models.tokenizer import PaligemmaTokenizer
        ep,frame,state,actions,prompt=self.lowdim(int(index))
        if self.tokenizer is None:self.tokenizer=PaligemmaTokenizer(max_len=384)
        tokens,mask=self.tokenizer.tokenize(prompt,state)
        images={}
        for slot,key in {'base_0_rgb':'external_north','left_wrist_0_rgb':'own_wrist','right_wrist_0_rgb':'external_south'}.items():
            vid=(ep,key)
            if vid not in self.readers:
                path=self.root/'videos/chunk-000'/f'observation.images.{key}'/f'episode_{ep:06d}.mp4'
                self.readers[vid]=VideoReader(str(path),ctx=cpu(0),num_threads=1)
                while len(self.readers)>12:self.readers.popitem(last=False)
            self.readers.move_to_end(vid)
            images[slot]=self.readers[vid][frame].asnumpy()
        return dict(state=np.pad(state,(0,32-len(state))),image=images,
            image_mask={k:np.True_ for k in images},tokenized_prompt=tokens,
            tokenized_prompt_mask=mask,actions=actions)

def install_masked_model():
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import pi0,pi0_config,model as model_api
    class MaskedPi0(pi0.Pi0):
        def compute_loss(self,rng,observation,actions,*,train=False):
            motion_valid=actions[...,8]
            ready_valid=actions[...,9]
            ready_weight=actions[...,10]
            # Prevent any label-phase metadata leaking into the model inputs.
            targets=actions.at[...,8:].set(0)
            preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
            observation=model_api.preprocess_observation(preprocess_rng,observation,train=train)
            noise=jax.random.normal(noise_rng,targets.shape)
            time=jax.random.beta(time_rng,1.5,1,targets.shape[:-2])*.999+.001
            x_t=time[...,None,None]*noise+(1-time[...,None,None])*targets
            u_t=noise-targets
            prefix_tokens,prefix_mask,prefix_ar_mask=self.embed_prefix(observation)
            suffix_tokens,suffix_mask,suffix_ar_mask,adarms_cond=self.embed_suffix(observation,x_t,time)
            input_mask=jnp.concatenate([prefix_mask,suffix_mask],axis=1)
            ar_mask=jnp.concatenate([prefix_ar_mask,suffix_ar_mask],axis=0)
            attn_mask=pi0.make_attn_mask(input_mask,ar_mask)
            positions=jnp.cumsum(input_mask,axis=1)-1
            (_,suffix_out),_=self.PaliGemma.llm([prefix_tokens,suffix_tokens],
                mask=attn_mask,positions=positions,adarms_cond=[None,adarms_cond])
            v_t=self.action_out_proj(suffix_out[:,-self.action_horizon:])
            errors=jnp.square(v_t-u_t)
            # Padding and future instruction phases contribute no supervised loss.
            motion=jnp.sum(jnp.mean(errors[...,:7],axis=-1)*motion_valid,axis=-1)/jnp.maximum(jnp.sum(motion_valid,axis=-1),1)
            ready=jnp.sum(errors[...,7]*ready_valid*ready_weight,axis=-1)
            return motion+ready
    @dataclasses.dataclass(frozen=True)
    class Config(pi0_config.Pi0Config):
        def create(self,rng):return MaskedPi0(self,rngs=nnx.Rngs(rng))
    return Config

def train_config(bundle,output,agent,batch_size=16):
    from openpi.training import config,optimizer,weight_loaders
    model=install_masked_model()(pi05=True,action_dim=32,action_horizon=16,max_token_len=384,
        discrete_state_input=True,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
    dataset=Dataset(bundle,agent)
    steps_per_epoch=len(dataset)//batch_size
    @dataclasses.dataclass(frozen=True)
    class DataConfig(config.DataConfigFactory):
        def create(self,assets_dirs,model_config):
            return config.DataConfig(repo_id='flipboxes_direct40_'+agent,asset_id='flipboxes_direct40_'+agent)
    cfg=config.TrainConfig(name='pi05_flipboxes_direct40_'+agent,exp_name='epoch15',
        model=model,data=DataConfig(),weight_loader=weight_loaders.CheckpointWeightLoader(str(PI_BASE)),
        freeze_filter=model.get_freeze_filter(),ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=max(1,15*steps_per_epoch//20),peak_lr=2.5e-5,
            decay_steps=15*steps_per_epoch,decay_lr=2.5e-6),
        batch_size=batch_size,num_workers=2,num_train_steps=15*steps_per_epoch,
        log_interval=50,save_interval=steps_per_epoch,keep_period=steps_per_epoch,
        wandb_enabled=False,seed=42 if agent=='north' else 43,fsdp_devices=1,
        assets_base_dir=str(inside(output)/agent/'assets'),
        checkpoint_base_dir=str(inside(output)/agent/'checkpoints'),
        policy_metadata=dict(task='FlipBoxes_v2',agent=agent,action_space='joint_drive_delta_7D_plus_READY',
            state_history_indices=[-4,0],physical_episodes=40,alignment_required=False,
            ready_prediction='flow_matching_channel7; current_step_only; balanced_positive_weight',
            loss_guard='phase/grasp/READY boundaries masked; metadata removed before model',
            normalization='training q01/q99 without clipping',epochs=15,
            steps_per_epoch=steps_per_epoch,epoch_definition='shuffled full dataset traversal; drop incomplete final batch'))
    return cfg,dataset

def install_loader(dataset):
    from openpi.training import data_loader
    original=data_loader.create_torch_data_loader
    def create(data_config,model_config,action_horizon,batch_size,*,sharding=None,
            skip_norm_stats=False,shuffle=False,num_batches=None,num_workers=0,seed=0,framework='jax'):
        if action_horizon!=16 or framework!='jax' or not shuffle:
            raise ValueError('Unexpected PI direct40 loader request')
        loader=data_loader.TorchDataLoader(dataset,local_batch_size=batch_size,sharding=sharding,
            shuffle=True,num_batches=num_batches,num_workers=num_workers,seed=seed,framework=framework)
        return data_loader.DataLoaderImpl(data_config,loader)
    data_loader.create_torch_data_loader=create
    return original
