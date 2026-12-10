"""Train a verified PI0.5 dense-action candidate on its assigned GPU1 or GPU2."""

from mavla_paths import resolve_path as _mavla_path
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from .config import make_config,source_metadata
from .sampling import install_loader


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--training_run',type=Path,required=True)
    parser.add_argument('--agent',choices=('north','south'),required=True)
    parser.add_argument('--dry_run',action='store_true')
    args=parser.parse_args()
    gpu={'north':'1','south':'2'}[args.agent]
    if not args.dry_run and os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:
        raise ValueError(f'{args.agent} must use assigned physical GPU{gpu}')
    prepared,run=args.prepared.resolve(),args.training_run.resolve()
    audit_path=prepared/f'{args.agent}_dataset_audit.json'
    audit=json.loads(audit_path.read_text())
    source=Path(audit['source'])
    manifest,checksum=source_metadata(source)
    if (not audit['passed'] or audit['diagnostic_subset'] or not manifest.get('training_dataset_ready')
            or manifest['physical_episodes']!=60 or checksum!=audit['source_manifest_sha256']):
        raise ValueError('Full PI0.5 training requires all 60 verified original demonstrations')
    cfg=make_config(args.agent,source,prepared,run)
    package=Path(__file__).resolve().parent
    dependencies=[*sorted(package.glob('*.py')),package.parent/'TakingBalls/base_config.py',
        package.parent/'TakingBalls/policy.py',package.parent/'TakingBallsTemporal/sampling.py',
        package.parents[2]/'groot/TakingBallsPhysics100/sampling.py']
    pins={str(p):digest(p) for p in dependencies}
    record=dict(agent=args.agent,gpu=int(gpu),steps=24000,batch_size=16,completed=False,
        checkpoint_dir=str(cfg.checkpoint_dir),prepared_root=str(prepared),source_dataset=str(source),
        source_manifest_sha256=checksum,dataset_audit_sha256=digest(audit_path),source_sha256=pins,
        initial_weights='gs://openpi-assets/checkpoints/pi05_base/params',action_representation='absolute_joint_100hz',
        physics_hz=100,observation_hz=50,runtime_ik=False,model='pi0.5',adaptation='LoRA',
        sampling='real_observation_phase_and_entry',done_augmentation=False)
    if args.dry_run:
        print(json.dumps(record,indent=2));return
    if cfg.checkpoint_dir.exists() or (run/f'{args.agent}_training_started.json').exists():
        raise FileExistsError('Never silently restart this candidate')
    run.mkdir(parents=True,exist_ok=True)
    (run/f'{args.agent}_training_started.json').write_text(json.dumps(record,indent=2))
    original=install_loader(prepared,args.agent,run/f'{args.agent}_sampling.json')
    from openpi.training import data_loader
    try:
        path=Path(_mavla_path('openpi', 'scripts/train.py'))
        spec=importlib.util.spec_from_file_location('takingballs_physics100_official_train',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.main(cfg)
    finally:data_loader.create_torch_data_loader=original
    for path,checksum in pins.items():
        if digest(Path(path))!=checksum:raise ValueError(f'Training source changed: {path}')
    final=cfg.checkpoint_dir/'23999'
    norm=final/'assets'/cfg.data.repo_id/'norm_stats.json'
    if (not (final/'params').is_dir() or not json.loads((final/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs')
            or digest(norm)!=audit['norm_stats_sha256']):
        raise ValueError('No committed final checkpoint with the correct normalization')
    record.update(completed=True,checkpoint=str(final),norm_stats_sha256=digest(norm))
    (run/f'{args.agent}_training_complete.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':main()
