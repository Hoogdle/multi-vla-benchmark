"""OpenPI samples only real observation boundaries while retaining dense targets."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from TakingBallsTemporal.sampling import AdvancingWeightedSampler
from .config import source_metadata,dataset_repo_id


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_subset(dataset,prepared,agent):
    from openpi.training import data_loader
    prepared=Path(prepared)
    audit=json.loads((prepared/f'{agent}_dataset_audit.json').read_text())
    source=Path(audit['source'])
    manifest,checksum=source_metadata(source)
    if not audit['passed'] or audit['source_manifest_sha256']!=checksum:
        raise ValueError('PI0.5 preparation audit is missing or stale')
    raw=dataset
    while isinstance(raw,data_loader.TransformedDataset):raw=raw._dataset
    if (raw.repo_id!=dataset_repo_id(agent,source,prepared)
            or Path(raw.root).resolve()!=Path(audit['output']).resolve() or len(raw)!=audit['dense_frames']):
        raise ValueError('Wrong PI0.5 dataset cache or frame count')
    for relative,checksum in audit['dataset_sha256'].items():
        if digest(Path(audit['output'])/relative)!=checksum:
            raise ValueError(f'Prepared dataset changed: {relative}')
    columns=raw.hf_dataset.select_columns(['episode_index','frame_index']).with_format('numpy')[:]
    eligible=np.flatnonzero(columns['frame_index']%2==0)
    indices=list(zip(columns['episode_index'][eligible].tolist(),columns['frame_index'][eligible].tolist()))
    groot=Path(__file__).resolve().parents[3]/'groot'
    sys.path.append(str(groot))
    from TakingBallsPhysics100.sampling import dataset_weights
    weights,report=dataset_weights(source/agent,indices)
    if len(eligible)!=audit['valid_observation_windows'] or len(weights)!=len(eligible):
        raise ValueError('OpenPI and GR00T disagree on eligible physical observations')
    report.update(prepared_root=str(prepared),dataset_audit_sha256=digest(prepared/f'{agent}_dataset_audit.json'),
        dense_frames=len(raw),eligible_global_indices_sha256=hashlib.sha256(eligible.astype('<i8').tobytes()).hexdigest())
    return torch.utils.data.Subset(dataset,eligible.tolist()),weights,report


def install_loader(prepared,agent,report_path):
    from openpi.shared import normalize
    from openpi.training import data_loader
    original=data_loader.create_torch_data_loader
    audit=json.loads((Path(prepared)/f'{agent}_dataset_audit.json').read_text())
    expected_norm=normalize.load(Path(audit['norm_stats']).parent)
    if digest(audit['norm_stats'])!=audit['norm_stats_sha256']:
        raise ValueError('Prepared PI0.5 normalization changed')

    def create(data_config,model_config,action_horizon,batch_size,*,sharding=None,
               skip_norm_stats=False,shuffle=False,num_batches=None,num_workers=0,seed=0,framework='jax'):
        if (data_config.repo_id!=audit['repo_id'] or action_horizon!=16 or framework!='jax'
                or skip_norm_stats or not shuffle or not data_config.use_quantile_norm or model_config.action_dim!=32):
            raise ValueError('Unexpected normalized dense-physics training contract')
        if data_config.norm_stats is None or set(data_config.norm_stats)!=set(expected_norm):
            raise ValueError('Missing PI0.5 normalization')
        for key in expected_norm:
            for field in ('mean','std','q01','q99'):
                if not np.array_equal(getattr(data_config.norm_stats[key],field),getattr(expected_norm[key],field)):
                    raise ValueError('Training normalization differs from the verified preparation')
        raw=data_loader.create_torch_dataset(data_config,action_horizon,model_config)
        subset,weights,report=verified_subset(raw,prepared,agent)
        dataset=data_loader.transform_dataset(subset,data_config)
        sampler=AdvancingWeightedSampler(weights,seed)
        report.update(seed=seed,replacement=True,samples_per_epoch=len(sampler),
            local_batch_size=batch_size,epoch_advance='each_TorchDataLoader_iteration',
            observation_or_target_modified=False)
        with Path(report_path).open('x') as stream:json.dump(report,stream,indent=2)
        loader=data_loader.TorchDataLoader(dataset,local_batch_size=batch_size,sharding=sharding,
            shuffle=False,sampler=sampler,num_batches=num_batches,num_workers=num_workers,seed=seed,framework=framework)
        return data_loader.DataLoaderImpl(data_config,loader)
    data_loader.create_torch_data_loader=create
    return original
