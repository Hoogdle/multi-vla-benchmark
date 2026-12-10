"""Repackage verified data; check values and real loader samples; compute train-only statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize
from openpi.training import data_loader
from openpi import transforms
from . import base_config as base
from prepare_pi05_dataset import install_cache_link


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--agent', choices=('north', 'south'), required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if digest(source/'manifest.json') != base.SOURCE_SHA256:
        raise ValueError('Requires the verified fixed-role 60-episode dataset')
    audit = json.loads((source/'audit.json').read_text())
    if audit.get('passed') is not True or audit.get('manifest_sha256') != base.SOURCE_SHA256:
        raise ValueError('Source audit missing or stale')
    original = source/args.agent
    output = base.run_root()/'dataset'/args.agent
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(original, output)
    tables = []
    checksums = {}
    for path in sorted(output.glob('data/**/*.parquet')):
        relative = path.relative_to(output)
        raw = pq.read_table(original/relative).replace_schema_metadata(None)
        pq.write_table(raw, path, compression='zstd')
        clean = pq.read_table(path).replace_schema_metadata(None)
        if not raw.equals(clean):
            raise ValueError(f'Repack changed parquet values: {relative}')
        checksums[str(relative)] = digest(path)
        tables.append(clean)
    for path in sorted(output.glob('videos/**/*.mp4')):
        relative = path.relative_to(output)
        value = digest(path)
        if value != digest(original/relative):
            raise ValueError(f'Repack changed video: {relative}')
        checksums[str(relative)] = value
    info = json.loads((output/'meta/info.json').read_text())
    if (len(tables), info['total_episodes'], info['total_frames'], info['fps']) != (60, 60, 49943, 10):
        raise ValueError('Unexpected episode/frame/fps counts')
    for path in sorted(output.glob('meta/*')):
        if path.is_file():
            if digest(path) != digest(original/'meta'/path.name):
                raise ValueError('Metadata changed')
            checksums[str(path.relative_to(output))] = digest(path)
    install_cache_link(output, base.dataset_repo_id(args.agent))
    config = base.make_train_config(args.agent)
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.create_torch_dataset(data_config, 16, config.model)
    transform = transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
    states, chunks = [], []
    offset = 0
    probes = 0
    for episode, table in enumerate(tables):
        state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        action = np.asarray(table['action'].to_pylist(), dtype=np.float32)
        n = len(state)
        if state.shape != (n, 13) or action.shape != (n, 10):
            raise ValueError('State/action shape mismatch')
        sequence = action[np.minimum(np.arange(n)[:, None]+np.arange(16), n-1)]
        for index in (0, n//2, n-1):
            raw = dataset[offset+index]
            sample = transform(raw)
            if not np.array_equal(sample['state'], state[index]):
                raise ValueError('Real loader state differs from parquet')
            if not np.array_equal(sample['actions'], sequence[index]):
                raise ValueError('Real loader action sequence/boundary differs from parquet')
            if not sample['prompt'] or set(sample['image']) != {'base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb'}:
                raise ValueError('Missing real language or camera input')
            probes += 1
        states.append(state)
        chunks.append(sequence.reshape(-1, 10))
        offset += n
        if episode % 10 == 0:
            print(json.dumps(dict(stage='loader_audit',agent=args.agent,episodes=episode+1,probes=probes)), flush=True)
    if offset != 49943 or len(dataset) != offset or probes != 180:
        raise ValueError('Audit incomplete')
    stats = {}
    for key, pieces, discrete_start in [('state', states, 9), ('actions', chunks, 7)]:
        values = np.concatenate(pieces).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite source values')
        q01, q99 = np.quantile(values, [.01, .99], axis=0)
        # Rare binary memory states must remain distinguishable after normalization.
        # Use only observed TRAIN extrema for categorical dimensions, no test data.
        q01[discrete_start:] = values.min(axis=0)[discrete_start:]
        q99[discrete_start:] = values.max(axis=0)[discrete_start:]
        if np.any(q99[discrete_start:] <= q01[discrete_start:]):
            raise ValueError('Training data lacks a categorical state/action class')
        stats[key] = normalize.NormStats(mean=values.mean(axis=0), std=values.std(axis=0), q01=q01, q99=q99)
    stats_dir = config.assets_dirs/base.dataset_repo_id(args.agent)
    normalize.save(stats_dir, stats)
    # Check the actual tokenization/normalization path before starting expensive training.
    data_config = config.data.create(config.assets_dirs, config.model)
    transformed = data_loader.transform_dataset(dataset, data_config)
    checked_tasks = set()
    tasks = json.loads((output/'meta/info.json').read_text())['total_tasks']
    offset = 0
    for table in tables:
        for i, task in enumerate(table['task_index'].to_pylist()):
            if task in checked_tasks:
                continue
            sample = transformed[offset+i]
            if not np.isfinite(sample['actions']).all() or sample['actions'].shape != (16, 32):
                raise ValueError('Invalid normalized/padded training action')
            # A completely full mask can indicate truncation; fail rather than silently lose the instruction.
            if np.asarray(sample['tokenized_prompt_mask']).all():
                raise ValueError('Prompt token budget exhausted')
            checked_tasks.add(task)
        offset += len(table)
    if len(checked_tasks) != tasks:
        raise ValueError('Not all task prompts audited')
    report = dict(passed=True, agent=args.agent, source=str(source), output=str(output),
        source_manifest_sha256=base.SOURCE_SHA256, episodes=60, frames=offset,
        loader_probes=probes, prompts_checked=len(checked_tasks), source_values_preserved=True,
        norm_stats_sha256=digest(stats_dir/'norm_stats.json'), dataset_sha256=checksums,
        normalization='all_training_frames_and_episode_clamped_16_action_chunks',
        categorical_quantiles='observed_training_min_max', runtime_ik=False,
        action_representation='absolute_joint_10hz', sampling='uniform', done_augmentation=False)
    with (base.run_root()/f'{args.agent}_dataset_audit.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(dict(stage='dataset_ready',agent=args.agent,frames=offset,probes=probes)),flush=True)


if __name__ == '__main__':
    main()
