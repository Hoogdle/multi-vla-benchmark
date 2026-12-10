"""PI0.5 LoRA with the same dense 100 Hz motor contract as GR00T."""
import hashlib
import json
from pathlib import Path

from openpi.models import pi0_config
from openpi.training import config, optimizer, weight_loaders
from TakingBalls.base_config import DataConfig


def source_metadata(source):
    path = Path(source)/'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest.get('representation') != 'absolute_joint_100hz' or manifest.get('valid_window_start_stride') != 2:
        raise ValueError('Requires every 100 Hz command and real 50 Hz observation boundaries')
    return manifest, hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_repo_id(agent, source, prepared):
    if agent not in ('north', 'south'):
        raise ValueError(agent)
    _, checksum = source_metadata(source)
    identity = hashlib.sha256((checksum+str(Path(prepared).resolve())).encode()).hexdigest()[:16]
    return f'isaaclab/takingballs_physics100_{agent}_{identity}'


def make_config(agent, source, prepared, training_run, *, steps=24000, batch_size=16):
    manifest, checksum = source_metadata(source)
    repo_id = dataset_repo_id(agent, source, prepared)
    model = pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=16,
        max_token_len=384, discrete_state_input=True,
        paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    return config.TrainConfig(name=f'pi05_takingballs_physics100_{agent}_lora',
        exp_name=f"dense{manifest['physical_episodes']}_steps{steps}",
        model=model, data=DataConfig(repo_id=repo_id, base_config=config.DataConfig(prompt_from_task=True)),
        weight_loader=weight_loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_base/params'),
        freeze_filter=model.get_freeze_filter(), ema_decay=None, optimizer=optimizer.AdamW(clip_gradient_norm=1.),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=min(1200,max(1,steps//20)), peak_lr=2.5e-5,
            decay_steps=steps, decay_lr=2.5e-6), batch_size=batch_size, num_workers=4,
        num_train_steps=steps, log_interval=100, save_interval=6000, keep_period=6000,
        wandb_enabled=False, seed=42 if agent=='north' else 43, fsdp_devices=1,
        assets_base_dir=str(Path(prepared).resolve()/agent/'assets'),
        checkpoint_base_dir=str(Path(training_run).resolve()/agent/'checkpoints'),
        policy_metadata=dict(task='TakingBalls_CenterStop', agent=agent, action_space='absolute_joint_100hz',
            action_dim=10, state_dim=13, physics_hz=100, observation_hz=50,
            source_manifest_sha256=checksum, dataset_episodes=manifest['physical_episodes'],
            runtime_ik=False, sampling='real_observation_phase_and_entry', done_augmentation=False))
