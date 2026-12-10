"""Process-local OpenPI loader with original temporal phase/access-entry weights."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import base_config as base


class AdvancingWeightedSampler(torch.utils.data.Sampler):
    """OpenPI restarts its Torch loader without set_epoch; advance on each iteration."""
    def __init__(self, weights, seed):
        self.weights = torch.as_tensor(weights, dtype=torch.double).clone()
        if (self.weights.ndim != 1 or not len(self.weights) or not torch.isfinite(self.weights).all()
                or not (self.weights > 0).all()):
            raise ValueError('Every original frame must have finite positive probability')
        self.seed = int(seed)
        self.next_epoch = 0

    def indices_for_epoch(self, epoch):
        if epoch < 0:
            raise ValueError('Nonnegative sampling epoch required')
        generator = torch.Generator().manual_seed(self.seed+epoch)
        return torch.multinomial(self.weights, len(self), replacement=True, generator=generator).tolist()

    def __iter__(self):
        epoch = self.next_epoch
        self.next_epoch += 1
        return iter(self.indices_for_epoch(epoch))

    def __len__(self):
        return len(self.weights)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_for_dataset(dataset, prepared_root, agent, critical_fraction=.5, entry_fraction=.05):
    from openpi.training import data_loader
    prepared_root = Path(prepared_root).resolve()
    ready = json.loads((prepared_root/'dataset_ready.json').read_text())
    audit_path = prepared_root/f'{agent}_dataset_audit.json'
    audit = json.loads(audit_path.read_text())
    if (ready['stage'] != 'dataset_ready' or sha(audit_path) != ready['agents'][agent]['audit_sha256']
            or audit['source_manifest_sha256'] != base.SOURCE_SHA256 or audit['entry_episodes'] != 60
            or not audit['passed'] or len(dataset) != base.EXPECTED_FRAMES[agent]):
        raise ValueError('Prepared temporal dataset is missing, changed, or incompatible')
    raw = dataset
    while isinstance(raw, data_loader.TransformedDataset):
        raw = raw._dataset
    if (raw.repo_id != base.dataset_repo_id(agent)
            or Path(raw.root).resolve() != (prepared_root/'dataset'/agent).resolve()):
        raise ValueError('Official loader uses the wrong dataset/cache alias')
    for relative, digest in audit['dataset_sha256'].items():
        if sha(Path(audit['output'])/relative) != digest:
            raise ValueError(f'Prepared data changed: {relative}')
    columns = raw.hf_dataset.select_columns(['episode_index', 'frame_index']).with_format('numpy')[:]
    indices = list(zip(columns['episode_index'].tolist(), columns['frame_index'].tolist()))
    source = Path(audit['source'])
    if sha(source/'manifest.json') != base.SOURCE_SHA256:
        raise ValueError('Original temporal source changed')
    # Reuse the audited mathematical weighting functions, without editing GR00T
    # or its queued candidate. Those modules use unqualified local imports.
    groot = Path(__file__).resolve().parents[3]/'groot/TakingBalls'
    sys.path.insert(0, str(groot))
    from temporal_entry_sampling import dataset_weights
    weights, report = dataset_weights(source/agent, indices, critical_fraction, entry_fraction)
    if report['entry_frames'] != audit['entry_frames'] or report['entry_episodes'] != 60:
        raise ValueError('OpenPI index ordering does not preserve audited entry frames')
    report.update(prepared_root=str(prepared_root), official_repo_id=raw.repo_id,
        official_indices_verified=len(indices), dataset_audit_sha256=sha(audit_path),
        source_sha256={str(p): sha(p) for p in (Path(__file__), Path(data_loader.__file__),
            groot/'temporal_entry_sampling.py', groot/'temporal_phase_sampling.py', groot/'temporal_sampling.py')})
    return weights, report


def install_weighted_loader(prepared_root, agent, report_path, critical_fraction=.5, entry_fraction=.05):
    """Install only in this process; the official trainer/model/optimizer stay intact."""
    import jax
    from openpi.shared import normalize
    from openpi.training import data_loader
    if agent not in base.EXPECTED_FRAMES or jax.process_count() != 1:
        raise ValueError('Single-process fixed-role training only')
    original = data_loader.create_torch_data_loader
    def create(data_config, model_config, action_horizon, batch_size, *, sharding=None,
               skip_norm_stats=False, shuffle=False, num_batches=None, num_workers=0, seed=0, framework='jax'):
        if (data_config.repo_id != base.dataset_repo_id(agent) or action_horizon != 16
                or framework != 'jax' or skip_norm_stats or not shuffle
                or not data_config.use_quantile_norm or model_config.action_dim != 32):
            raise ValueError('Weighted loader requires the matching normalized JAX training dataset')
        ready = json.loads((Path(prepared_root)/'dataset_ready.json').read_text())
        norm_path = Path(ready['agents'][agent]['norm_stats'])
        if sha(norm_path) != ready['agents'][agent]['norm_stats_sha256']:
            raise ValueError('Prepared normalization changed')
        expected_norm = normalize.load(norm_path.parent)
        if data_config.norm_stats is None or set(data_config.norm_stats) != set(expected_norm):
            raise ValueError('Missing or incompatible model normalization')
        for key in expected_norm:
            for field in ('mean', 'std', 'q01', 'q99'):
                if not np.array_equal(getattr(data_config.norm_stats[key], field), getattr(expected_norm[key], field)):
                    raise ValueError(f'Wrong model normalization: {key}.{field}')
        dataset = data_loader.create_torch_dataset(data_config, action_horizon, model_config)
        weights, report = weights_for_dataset(dataset, prepared_root, agent, critical_fraction, entry_fraction)
        dataset = data_loader.transform_dataset(dataset, data_config)
        sampler = AdvancingWeightedSampler(weights, seed)
        report.update(seed=seed, replacement=True, samples_per_epoch=len(sampler),
            epoch_advance='each_TorchDataLoader_iteration', local_batch_size=batch_size,
            observation_or_target_modified=False, inference_enabled=False)
        with Path(report_path).open('x') as stream:
            json.dump(report, stream, indent=2)
        loader = data_loader.TorchDataLoader(dataset, local_batch_size=batch_size, sharding=sharding,
            shuffle=False, sampler=sampler, num_batches=num_batches, num_workers=num_workers,
            seed=seed, framework=framework)
        return data_loader.DataLoaderImpl(data_config, loader)
    data_loader.create_torch_data_loader = create
    return original
