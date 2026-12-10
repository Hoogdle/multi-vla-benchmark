"""Evaluate fixed-role GR00T checkpoints with learned joint control and fresh seeds.

The held-out (2,2) case tests team coordination with familiar individual
instructions. Fixed robot colors cannot identify color-language understanding.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import evaluate_learned_only as evaluator
from compositional_split import PARTITIONS, read_split, validate_training_dataset
from evaluate_groot import build_cases, source_snapshot
from evaluate_visual_done_heldout import validate_checkpoint_pair


def split_cases(split, partition, seed_base, repetitions, training_seeds):
    if seed_base < 0:
        raise ValueError('nonnegative evaluation seed base required')
    allowed = {row['command_id'] for row in split['partitions'][partition]}
    cases = [dict(case, command_id=case['case'] % 50)
             for case in build_cases(seed_base, repetitions) if case['case'] % 50 in allowed]
    if {case['seed'] for case in cases} & set(training_seeds):
        raise ValueError('evaluation and training spawn seeds overlap')
    return cases


def training_record(run, split_path):
    marker = run/'composition_training_complete.json'
    if not marker.is_file():
        raise ValueError('requires newly trained fixed-role checkpoints; prior all-command models are ineligible')
    training = json.loads(marker.read_text())
    tag = training.get('compositional_split') or {}
    if (training.get('purpose') != 'compositional_candidate'
            or training.get('initialization') is not None
            or training.get('normalization_reference') is not None
            or training.get('representation') != 'absolute_joint_10hz'
            or training.get('data_config') != 'TakingBalls.data_config:TakingBallsJointDataConfig'
            or tag.get('sha256') != hashlib.sha256(split_path.read_bytes()).hexdigest()
            or tag.get('initialization') != 'original_pretrained_GR00T_only'
            or tag.get('normalization') != 'training_partition_only'):
        raise ValueError('incompatible split, motor representation, or model initialization')
    dataset = Path(training['dataset'])
    manifest = validate_training_dataset(dataset, split_path)
    if training.get('joint_label_source', 'measured_future') != manifest.get('joint_label_source', 'measured_future'):
        raise ValueError('checkpoint and dataset joint label semantics differ')
    digest = hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest()
    audit = json.loads((dataset/'audit.json').read_text())
    if (digest != training['dataset_manifest_sha256'] or audit.get('passed') is not True
            or audit.get('manifest_sha256') != digest):
        raise ValueError('training dataset or its audit changed')
    for row in training['schedule']:
        command = row['command']
        if (command.count('--base-model-path') != 1
                or command[command.index('--base-model-path')+1] != 'nvidia/GR00T-N1.5-3B'
                or '--no-resume' not in command
                or command.count('--dataset-path') != 1
                or Path(command[command.index('--dataset-path')+1]).resolve() != (dataset/row['agent']).resolve()):
            raise ValueError('training did not start from original GR00T on the declared dataset')
    validate_checkpoint_pair(training)
    return training, manifest, hashlib.sha256(marker.read_bytes()).hexdigest()


EXTRA_SOURCES = ('evaluate_compositional.py', 'compositional_split.py',
                 'evaluate_visual_done_heldout.py', 'collect_demonstrations.py')


def fixed_role_spec(args, root, options):
    split = read_split(options.split)
    training, manifest, training_hash = training_record(args.training_run, options.split)
    if args.max_steps <= 0 or args.north_port == args.south_port:
        raise ValueError('positive step limit and distinct policy ports required')
    cases = split_cases(split, options.partition, args.seed_base, options.repetitions, manifest['seeds'])
    repo = next(p for p in root.parents if (p/'scripts/environments/state_machine').is_dir())
    sources = source_snapshot(repo)
    for name in EXTRA_SOURCES:
        path = root/name
        sources[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    purposes = {'train': 'seen_command_new_layout_validation',
                'team_composition_test': 'unseen_team_count_combination',
                'extension_test': 'untrained_color_or_count_extension'}
    return dict(schema='takingballs_fixed_role_evaluation_v1', training=training, cases=cases,
                source_sha256=sources, policy_representation='absolute_joint_10hz',
                action_interval_steps=5, action_horizon=4, policy_cpu_threads=4,
                purpose=purposes[options.partition], partition=options.partition,
                comparison_limitations='Prior development used all 50 commands; these checkpoints restart from original GR00T. Fixed roles do not measure color-language understanding. Team holdout uses familiar per-agent instructions. Extension cases include untaught colors/counts.',
                max_steps=args.max_steps, sim_gpu=args.sim_gpu, policy_gpu=args.policy_gpu, retries=0,
                vlm_endpoint='http://127.0.0.1:8094', completion_vlm_endpoint='http://127.0.0.1:8095',
                split_sha256=hashlib.sha256(options.split.read_bytes()).hexdigest(),
                training_report_sha256=training_hash)


base_verify = evaluator.verify_variant_sources


def verify_sources(repo, expected):
    reduced = dict(expected)
    for name in EXTRA_SOURCES:
        path = Path(__file__).resolve().with_name(name)
        relative = str(path.relative_to(repo))
        if reduced.pop(relative, None) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f'fixed-role evaluation source changed: {relative}')
    base_verify(repo, reduced)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--partition', choices=PARTITIONS, required=True)
    parser.add_argument('--repetitions', type=int, default=3)
    options, remaining = parser.parse_known_args()
    if any(arg.split('=')[0] == '--diagnostic_indices' for arg in remaining):
        parser.error('case IDs are derived from --partition')
    ids = [row['command_id'] for row in read_split(options.split)['partitions'][options.partition]]
    if not any(arg.split('=')[0] == '--seed_base' for arg in remaining):
        remaining += ['--seed_base', '4000000']
    sys.argv = [sys.argv[0], *remaining, '--diagnostic_indices', *map(str, ids)]
    evaluator.validated_development_spec = lambda args, root: fixed_role_spec(args, root, options)
    evaluator.verify_variant_sources = verify_sources
    evaluator.main()


if __name__ == '__main__':
    main()
