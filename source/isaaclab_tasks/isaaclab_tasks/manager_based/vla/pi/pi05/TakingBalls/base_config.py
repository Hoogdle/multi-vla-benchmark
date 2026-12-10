"""Task-specific PI0.5 LoRA, using the verified fixed-role GR00T source data."""
import dataclasses
import os
from pathlib import Path
from openpi.models import pi0_config
from openpi.training import config, optimizer, weight_loaders
from openpi import transforms
from .policy import Inputs, Outputs

SOURCE_SHA256 = '5b86b0fd3cc2a8fe4cf69fabafa61f8900cd4bff0feb5130ca3aa52a7ffd23f1'
EXPECTED_EPISODES = 60
EXPECTED_FRAMES = 49943
MODEL_ACTION_HORIZON = 16
DATASET_SAMPLE_SHAPES = {'observation.state': (13,), 'action': (16, 10),
    **{f'observation.images.{k}': (3, 224, 224)
       for k in ('own_wrist', 'external_north', 'external_south')}}


def run_root():
    return Path(os.environ['TAKINGBALLS_PI_RUN']).resolve()


def dataset_repo_id(agent):
    return f'isaaclab/takingballs_fixed60_joint10hz_{agent}_v1'


@dataclasses.dataclass(frozen=True)
class DataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        repack = transforms.RepackTransform({'observation/state': 'observation.state',
            **{f'observation/{k}': f'observation.images.{k}'
               for k in ('own_wrist', 'external_north', 'external_south')},
            'actions': 'action', 'prompt': 'prompt'})
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[repack]),
            data_transforms=transforms.Group(inputs=[Inputs()], outputs=[Outputs()]),
            model_transforms=config.ModelTransformFactory()(model_config),
            action_sequence_keys=('action',))


def make_train_config(agent, *, exp_name='fixed60_steps24000', num_train_steps=24000, batch_size=16):
    if agent not in ('north', 'south'):
        raise ValueError(agent)
    model = pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=16,
        max_token_len=384, discrete_state_input=True,
        paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    return config.TrainConfig(name=f'pi05_takingballs_{agent}_lora', exp_name=exp_name,
        model=model, data=DataConfig(repo_id=dataset_repo_id(agent),
            base_config=config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_base/params'),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=1200, peak_lr=2.5e-5,
            decay_steps=num_train_steps, decay_lr=2.5e-6),
        batch_size=batch_size, num_workers=4, num_train_steps=num_train_steps,
        log_interval=100, save_interval=6000, keep_period=6000, wandb_enabled=False,
        seed=42 if agent=='north' else 43, fsdp_devices=1,
        assets_base_dir=str(run_root()/agent/'assets'),
        checkpoint_base_dir=str(run_root()/agent/'checkpoints'),
        policy_metadata=dict(task='TakingBalls_CenterStop', agent=agent,
            action_space='absolute_joint_10hz', action_dim=10, state_dim=13,
            source_manifest_sha256=SOURCE_SHA256, dataset_episodes=60,
            runtime_ik=False, sampling='uniform', done_augmentation=False))
