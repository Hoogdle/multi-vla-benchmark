"""Run the installed official OpenPI trainer after task-specific provenance checks."""

from mavla_paths import resolve_path as _mavla_path
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from . import base_config as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=('north', 'south'), required=True)
    parser.add_argument('--steps', type=int, default=24000)
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()
    expected_gpu = {'north':'1', 'south':'2'}[args.agent]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != expected_gpu:
        raise ValueError(f'{args.agent} requires physical GPU {expected_gpu} only')
    if min(args.steps, args.batch_size) <= 0:
        raise ValueError('Positive training limits required')
    root = base.run_root()
    audit = json.loads((root/f'{args.agent}_dataset_audit.json').read_text())
    if not audit['passed'] or audit['source_manifest_sha256'] != base.SOURCE_SHA256:
        raise ValueError('Missing or wrong dataset audit')
    dataset = root/'dataset'/args.agent
    for name, sha in audit['dataset_sha256'].items():
        if hashlib.sha256((dataset/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Dataset changed: {name}')
    config = base.make_train_config(args.agent, num_train_steps=args.steps, batch_size=args.batch_size)
    stats = config.assets_dirs/base.dataset_repo_id(args.agent)/'norm_stats.json'
    if hashlib.sha256(stats.read_bytes()).hexdigest() != audit['norm_stats_sha256']:
        raise ValueError('Normalization changed')
    official = Path(os.environ.get('OPENPI_ROOT',_mavla_path('openpi', '')))/'scripts/train.py'
    record = dict(agent=args.agent, gpu=int(expected_gpu), steps=args.steps, batch_size=args.batch_size,
        pid=os.getpid(), source_manifest_sha256=base.SOURCE_SHA256,
        initial_weights='gs://openpi-assets/checkpoints/pi05_base/params',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [official, *Path(__file__).parent.glob('*.py')]},
        checkpoint_dir=str(config.checkpoint_dir), model='pi0.5', adaptation='LoRA',
        action_representation='absolute_joint_10hz', runtime_ik=False,
        sampling='uniform', done_augmentation=False, max_token_len=384,
        dataset_audit_sha256=hashlib.sha256((root/f'{args.agent}_dataset_audit.json').read_bytes()).hexdigest())
    with (root/f'{args.agent}_training_started.json').open('x') as stream:
        json.dump(record, stream, indent=2)
    spec = importlib.util.spec_from_file_location('takingballs_official_openpi_train', official)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(config)
    final = config.checkpoint_dir/str(args.steps-1)
    if not (final/'params').is_dir() or not (final/'assets').is_dir():
        raise ValueError('Official trainer returned without final inference artifacts')
    record.update(completed=True, checkpoint=str(final), checkpoint_index=args.steps-1)
    with (root/f'{args.agent}_training_complete.json').open('x') as stream:
        json.dump(record, stream, indent=2)


if __name__ == '__main__':
    main()
