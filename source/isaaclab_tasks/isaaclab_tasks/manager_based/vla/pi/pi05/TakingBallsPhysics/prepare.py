"""Repack dense commands for OpenPI and verify its real loader and normalization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
from openpi import transforms
from openpi.shared import normalize
from openpi.training import data_loader
from prepare_pi05_dataset import install_cache_link
from .config import make_config, dataset_repo_id, source_metadata


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agent', choices=('north','south'), required=True)
    parser.add_argument('--diagnostic_subset', action='store_true')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    manifest, checksum = source_metadata(source)
    if not args.diagnostic_subset and (not manifest.get('training_dataset_ready') or manifest['physical_episodes'] != 60):
        raise ValueError('Full preparation requires the 60 verified original demonstrations')
    audits = [source.parent/'official_loader_preflight.json', source/'official_loader_preflight.json']
    matching = [p for p in audits if p.exists() and json.loads(p.read_text()).get('dataset_manifest_sha256') == checksum
                and json.loads(p.read_text()).get('passed') is True]
    if not matching:
        raise ValueError('Source official-loader audit is missing or stale')
    dataset_root = output/'dataset'/args.agent
    dataset_root.mkdir(parents=True, exist_ok=False)
    original = source/args.agent
    hashes = {}
    for path in sorted(original.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(original)
        destination = dataset_root/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.parts[0] == 'videos':
            os.link(path, destination)
        elif path.suffix == '.parquet':
            raw = pq.read_table(path).replace_schema_metadata(None)
            pq.write_table(raw, destination, compression='zstd')
            if not raw.equals(pq.read_table(destination).replace_schema_metadata(None)):
                raise ValueError('OpenPI repack altered recorded values')
        else:
            shutil.copyfile(path, destination)
        hashes[str(relative)] = digest(destination)
    info = json.loads((dataset_root/'meta/info.json').read_text())
    if (info['fps'] != 100 or info['total_episodes'] != manifest['physical_episodes']
            or info['total_frames'] != manifest['agents'][args.agent]['frames']):
        raise ValueError('Dense frame/episode metadata mismatch')
    repo_id = dataset_repo_id(args.agent,source,output)
    install_cache_link(dataset_root,repo_id)
    cfg = make_config(args.agent,source,output,output/'untrained')
    data_config = cfg.data.create(cfg.assets_dirs,cfg.model)
    raw_dataset = data_loader.create_torch_dataset(data_config,16,cfg.model)
    transform = transforms.compose([*data_config.repack_transforms.inputs,*data_config.data_transforms.inputs])
    states, chunks, valid_global_indices, entry_global_indices = [], [], [], []
    task_probes = {}
    total, probes = 0, 0
    for episode,path in enumerate(sorted(dataset_root.glob('data/**/*.parquet'))):
        table = pq.read_table(path).to_pydict()
        state = np.asarray(table['observation.state'],dtype=np.float32)
        action = np.asarray(table['action'],dtype=np.float32)
        n = len(state)
        eligible = np.arange(0,n,2)
        sequence = action[np.minimum(eligible[:,None]+np.arange(16),n-1)]
        entries = eligible[(state[eligible,9:11] == 0).all(1) & (action[eligible,8] == 1)]
        for index in sorted({0,2*(n//4),n-2,*entries.tolist()}):
            sample = transform(raw_dataset[total+index])
            expected = action[np.minimum(index+np.arange(16),n-1)]
            if not np.array_equal(sample['state'],state[index]) or not np.array_equal(sample['actions'],expected):
                raise ValueError(f'OpenPI state/action clock mismatch: {episode}/{index}')
            if not sample['prompt'] or set(sample['image']) != {'base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb'}:
                raise ValueError('Missing language or camera observation')
            probes += 1
        for i in eligible:
            task_probes.setdefault(table['task_index'][i],total+int(i))
        states.append(state[eligible]);chunks.append(sequence.reshape(-1,10))
        valid_global_indices.extend((total+eligible).tolist())
        entry_global_indices.extend((total+entries).tolist())
        total += n
        print(json.dumps(dict(agent=args.agent,episodes=episode+1,loader_probes=probes)),flush=True)
    if total != len(raw_dataset) or len(valid_global_indices) != manifest['agents'][args.agent]['valid_observation_windows']:
        raise ValueError('Valid training observation count mismatch')
    statistics = {}
    for key,pieces,start in [('state',states,9),('actions',chunks,7)]:
        values = np.concatenate(pieces).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite training values')
        q01,q99 = np.quantile(values,[.01,.99],axis=0)
        q01[start:],q99[start:] = values.min(0)[start:],values.max(0)[start:]
        if (q99[start:] <= q01[start:]).any():
            raise ValueError('Missing categorical training class')
        statistics[key] = normalize.NormStats(mean=values.mean(0),std=values.std(0),q01=q01,q99=q99)
    stats_dir = cfg.assets_dirs/repo_id
    normalize.save(stats_dir,statistics)
    data_config = cfg.data.create(cfg.assets_dirs,cfg.model)
    transformed = data_loader.transform_dataset(raw_dataset,data_config)
    for index in task_probes.values():
        sample = transformed[index]
        if sample['actions'].shape != (16,32) or not np.isfinite(sample['actions']).all():
            raise ValueError('Invalid model action tensor')
        if np.asarray(sample['tokenized_prompt_mask']).all():
            raise ValueError('PI0.5 prompt token budget exhausted')
    for index in entry_global_indices:
        if not .99 <= float(transformed[index]['actions'][0,8]) <= 1.01:
            raise ValueError('Normalization erased an access-request positive')
    report = dict(passed=True,agent=args.agent,source=str(source),output=str(dataset_root),repo_id=repo_id,
        source_manifest_sha256=checksum,source_loader_audit_sha256=digest(matching[0]),
        episodes=manifest['physical_episodes'],dense_frames=total,valid_observation_windows=len(valid_global_indices),
        loader_probes=probes,entry_windows=len(entry_global_indices),prompts_checked=len(task_probes),
        physics_hz=100,observation_hz=50,action_representation='absolute_joint_100hz',
        valid_window_start_stride=2,source_values_preserved=True,dataset_sha256=hashes,
        normalization='real_50hz_states_and_dense_16_command_windows',categorical_quantiles='observed_training_min_max',
        norm_stats=str(stats_dir/'norm_stats.json'),norm_stats_sha256=digest(stats_dir/'norm_stats.json'),
        diagnostic_subset=args.diagnostic_subset,training_started=False)
    with (output/f'{args.agent}_dataset_audit.json').open('x') as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='dataset_sha256'},indent=2))


if __name__=='__main__':
    main()
