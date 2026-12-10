"""Evaluate one immutable epoch checkpoint on the dedicated evaluation GPU."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import random

from .paths import artifact_path, configure_caches
from .task_contract import ACTION_DIM, AGENTS
from .dataset_contract import validate_dataset
from .motion_evaluation import ReplayReferences, EpochMotionAudit


def evaluate_groot(job, references, audit, training):
    import numpy as np
    import torch
    from .video_reader import install_groot_reader
    install_groot_reader()
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.data.schema import EmbodimentTag, DatasetMetadata
    from gr00t.model.transforms import DefaultDataCollator
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    if job.get('causal_done_head'):
        from .done_data_config import CoverObjectsDoneDataConfig as SelectedDataConfig
        from .done_head_model import (causal_done_positive_weight,
                                      install_from_pretrained_patch,
                                      load_done_head_weights,
                                      resolve_compact_done_parent)
        weight, _ = causal_done_positive_weight(Path(job['dataset']) / job['agent'])
        install_from_pretrained_patch(GR00T_N1_5, positive_weight=weight,
                                      train_motion=False)
    else:
        from .data_config import CoverObjectsDataConfig as SelectedDataConfig
    if torch.cuda.device_count() != 1: raise RuntimeError('Evaluator must see exactly one assigned GPU')
    config = SelectedDataConfig()
    checkpoint = Path(job['checkpoint'])
    metadata = json.loads((checkpoint/'experiment_cfg/metadata.json').read_text())
    dataset = LeRobotSingleDataset(dataset_path=Path(job['validation'])/job['agent'],
        modality_configs=config.modality_config(), transforms=config.transform(),
        embodiment_tag=EmbodimentTag('new_embodiment'), video_backend='torchvision_av')
    dataset.set_transforms_metadata(DatasetMetadata.model_validate(metadata['new_embodiment']))
    dataset.transforms.eval()
    dataset.transforms.transforms[-1].training = True
    dataset.transforms.transforms[-1].language_dropout_prob = 0.
    if list(dataset.all_steps) != references.locations: raise ValueError('Replay ordering mismatch')
    model_source = checkpoint
    if job.get('causal_done_head') and not job.get('joint_motion_done'):
        model_source, compact_manifest = resolve_compact_done_parent(checkpoint)
        if compact_manifest['parent_sha256'] != job.get('parent_model_sha256'):
            raise ValueError('Causal DONE checkpoint parent digest differs from queue provenance')
    model = GR00T_N1_5.from_pretrained(str(model_source), tune_llm=False, tune_visual=False,
        tune_projector=False, tune_diffusion_model=False).to('cuda')
    if job.get('causal_done_head'):
        load_done_head_weights(model, checkpoint)
    model.eval()
    seed = 10042+AGENTS.index(job['agent'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    def device(value):
        if isinstance(value, torch.Tensor): return value.to('cuda')
        if isinstance(value, dict): return {k: device(v) for k, v in value.items()}
        if isinstance(value, list): return [device(v) for v in value]
        if isinstance(value, tuple): return tuple(device(v) for v in value)
        return value
    loader = torch.utils.data.DataLoader(dataset, batch_size=job['validation_batch_size'],
        shuffle=False, drop_last=False, num_workers=4, prefetch_factor=2,
        persistent_workers=True, collate_fn=DefaultDataCollator())
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            inputs = device(batch)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(inputs)['loss']
                observation = {k: v for k, v in inputs.items() if k not in
                    ('action', 'action_mask', 'has_real_action', 'segmentation_target', 'segmentation_target_mask')}
                model_prediction = model.get_action(observation)
                predicted = model_prediction['action_pred']
            physical = dataset.transforms.unapply({'action': predicted.float().cpu()})
            physical = np.concatenate([np.asarray(physical[k]) for k in config.runtime_action_keys], axis=-1)
            if job.get('causal_done_head'):
                probability = model_prediction['done_probability'].float().cpu().numpy().reshape(-1)
                if physical.shape[1:] != (16, ACTION_DIM) or len(probability) != len(physical):
                    raise ValueError('causal DONE evaluation shape mismatch')
                physical[:, :, 9] = 0.0
                physical[:, 0, 9] = probability
            count = len(physical)
            audit.add(references.locations[offset:offset+count], physical, native_loss=float(loss))
            offset += count
            if offset % (job['validation_batch_size']*100) == 0:
                print(json.dumps(dict(epoch=job['epoch'], evaluated_frames=offset, total=len(dataset))), flush=True)


def evaluate_pi(job, references, audit, training):
    import numpy as np
    import torch
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi import transforms
    from openpi.models import model as model_lib
    from openpi.training import data_loader, checkpoints
    from CoverObjects_FourAgents_v2.base_config import make_train_config, dataset_repo_id
    from CoverObjects_FourAgents_v2.train_epochs import collate_numpy
    if jax.device_count() != 1 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('Evaluator must see exactly one assigned GPU')
    jax.config.update('jax_compilation_cache_dir', os.environ['JAX_COMPILATION_CACHE_DIR'])
    cfg = make_train_config(job['agent'], output=Path(job['training_output']).parent,
                            steps=job['total_steps'], batch_size=job['batch_size'])
    model = cfg.model.load(model_lib.restore_params(Path(job['checkpoint'])/'params', dtype=jnp.bfloat16))
    model.eval()
    graph, parameters = nnx.split(model)
    config = cfg.data.create(cfg.assets_dirs, cfg.model)
    saved_stats = checkpoints.load_norm_stats(Path(job['checkpoint'])/'assets', config.asset_id)
    config = dataclasses.replace(config, norm_stats=saved_stats, repo_id=dataset_repo_id(job['agent'], validation=True))
    raw_dataset = data_loader.create_torch_dataset(config, 16, cfg.model)
    # Match the training loader.  This A100 image has a working PyAV/FFmpeg-8
    # stack, while TorchCodec looks for unavailable FFmpeg 4-7 shared objects.
    current = raw_dataset
    while current is not None and not hasattr(current, 'video_backend'):
        current = getattr(current, '_dataset', None)
    if current is None:
        raise RuntimeError('Could not select a working decoder for the validation dataset')
    current.video_backend = 'pyav'
    dataset = data_loader.transform_dataset(raw_dataset, config)
    if len(dataset) != len(references.locations): raise ValueError('Replay coverage mismatch')
    loader = torch.utils.data.DataLoader(dataset, batch_size=job['validation_batch_size'], shuffle=False,
        drop_last=False, num_workers=0, collate_fn=collate_numpy)
    inverse = transforms.Unnormalize({'actions': saved_stats['actions']}, use_quantiles=config.use_quantile_norm)
    @jax.jit
    def predict(params, rng, observations, targets, phase_mask):
        policy = nnx.merge(graph, params)
        policy.eval()
        loss_key, sample_key = jax.random.split(rng)
        chunked = policy.compute_loss(loss_key, observations, targets, train=False)
        valid = phase_mask.astype(chunked.dtype)
        loss = jnp.sum(chunked * valid) / jnp.maximum(jnp.sum(valid), 1)
        return loss, policy.sample_actions(sample_key, observations, num_steps=10)
    offset = 0
    for index, batch in enumerate(loader):
        loss, predictions = predict(parameters, jax.random.fold_in(jax.random.key(10042+AGENTS.index(job['agent'])), index),
                                     model_lib.Observation.from_dict(batch), batch['actions'],
                                     batch['action_phase_mask'])
        physical = inverse({'actions': np.asarray(predictions)})['actions'][..., :ACTION_DIM]
        count = len(physical)
        audit.add(references.locations[offset:offset+count], physical, native_loss=float(loss))
        offset += count
        if index % 100 == 0: print(json.dumps(dict(epoch=job['epoch'], evaluated_frames=offset, total=len(dataset))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    configure_caches()
    job = json.loads(artifact_path(args.job).read_text())
    # Each evaluator stays on its agent's trainer GPU.  The queue assignment
    # and CUDA visibility must agree so a stale job cannot steal another
    # trainer's VRAM.
    assigned_gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    if assigned_gpu not in {'0', '1', '2', '3'}:
        raise RuntimeError(f'Invalid evaluator GPU assignment: {assigned_gpu!r}')
    from .epoch_queue import AGENT_EVALUATION_GPU
    expected_gpu = AGENT_EVALUATION_GPU.get(job.get('agent'))
    if job.get('evaluation_gpu') != expected_gpu or int(assigned_gpu) != expected_gpu:
        raise RuntimeError(
            f"Evaluator GPU mismatch: agent={job.get('agent')!r}, "
            f"job_gpu={job.get('evaluation_gpu')}, visible_gpu={assigned_gpu}, "
            f"expected={expected_gpu}")
    os.environ.update(HF_HUB_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1',
                      TOKENIZERS_PARALLELISM='false', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    training, train_hash = validate_dataset(artifact_path(job['dataset']))
    validation, val_hash = validate_dataset(artifact_path(job['validation']), training_root=artifact_path(job['dataset']))
    if (train_hash, val_hash) != (job['training_digest'], job['validation_digest']):
        raise ValueError('Evaluation job dataset identity mismatch')
    references = ReplayReferences(
        job['validation'], validation, job['agent'],
        causal_done_candidates=bool(job.get('causal_done_head')))
    audit = EpochMotionAudit(references, agent=job['agent'], epoch=job['epoch'],
        output=Path(job['training_output'])/'evaluations'/f"epoch_{job['epoch']:02d}",
        training_digest=train_hash, validation_digest=val_hash)
    {'groot': evaluate_groot, 'pi05': evaluate_pi}[job['backend']](job, references, audit, training)
    report = audit.finish()
    if job.get('causal_done_head') or job.get('joint_motion_done'):
        rows = [episode['messages']['done'] for episode in report['episodes']]
        tp = sum(row['tp'] for row in rows)
        fp = sum(row['fp'] for row in rows)
        fn = sum(row['fn'] for row in rows)
        metric = dict(
            tp=tp, fp=fp, fn=fn,
            precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            threshold=0.5,
            prediction=('current observation causal window' if job.get('causal_done_head')
                        else 'raw jointly-trained action-chunk pulse'))
        if job.get('causal_done_head'):
            report['causal_done_head'] = True
            report['causal_done_metrics'] = metric
        if job.get('joint_motion_done'):
            report['joint_motion_done'] = True
            report['joint_done_metrics'] = metric
        (audit.output/'metrics.json').write_text(
            json.dumps(report, indent=2, allow_nan=False))
    from .checkpoint_storage import acquire_checkpoint_lock, release_checkpoint_lock
    from .epoch_results import bind_epoch_checkpoint
    lock = acquire_checkpoint_lock(0)
    try:
        bind_epoch_checkpoint(job['training_output'], report, job['checkpoint'], job['optimizer_step'])
        # Every epoch still needs a closed-loop physics rollout.  Keep these
        # temporary checkpoints until run_temporal_training receives the
        # external physics completion receipt, then prune to best + last.
    finally: release_checkpoint_lock(lock)
    print(json.dumps(dict(evaluated=True, epoch=job['epoch'], agent=job['agent'], backend=job['backend'])), flush=True)


if __name__ == '__main__': main()
