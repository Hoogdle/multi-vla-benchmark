"""Same-seed diagnostic after single-teacher-episode learning. Never held-out.

Reuses the learned-only evaluator's server ownership and physical verdict, with
an explicit diagnostic preflight that permits the selected training seed.
"""
import copy
import hashlib
import json
from pathlib import Path

import evaluate_learned_only as evaluator
from evaluate_groot import build_cases, source_snapshot
from evaluate_visual_done_heldout import validate_checkpoint_pair


def diagnostic_spec(args, root):
    report_path = args.training_run/'north/single_episode_training_complete.json'
    report = json.loads(report_path.read_text())
    if report['agent'] != 'north' or report['effective_training_episodes'] != 1:
        raise ValueError('requires a completed one-episode north diagnostic')
    source_path = Path(report['source_training_run'])/'training_complete.json'
    training = copy.deepcopy(json.loads(source_path.read_text()))
    if report['dataset_manifest_sha256'] != training['dataset_manifest_sha256']:
        raise ValueError('warm-start normalization provenance mismatch')
    training['checkpoints']['north'] = report['checkpoint']
    for row in training['schedule']:
        if row['agent'] == 'north':
            row.update(steps=report['steps'], command=json.loads((args.training_run/'launch.json').read_text())['command'])
    training.update(purpose='single_episode_memorization_diagnostic',
                    effective_training_episodes=1, updated_agents=['north'],
                    unchanged_south_source=str(source_path), single_episode_report=report)
    manifest_path = Path(training['dataset'])/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != training['dataset_manifest_sha256']:
        raise ValueError('dataset manifest changed')
    validate_checkpoint_pair(training)
    case = next(case for case in build_cases(0, 1) if case['plan'] == report['plan'])
    if args.diagnostic_indices != [case['case']]:
        raise ValueError('diagnostic must evaluate only the chosen teacher command')
    case['seed'] = report['spawn_seed']
    if case['seed'] not in manifest['seeds']:
        raise ValueError('memorization diagnostic expects the exact training spawn seed')
    repo = next(p for p in root.parents if (p/'scripts/environments/state_machine').is_dir())
    sources = source_snapshot(repo)
    for path in (Path(__file__), root/'evaluate_visual_done_heldout.py'):
        sources[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(schema='takingballs_single_episode_diagnostic_v1', training=training, cases=[case],
                source_sha256=sources, policy_representation='absolute_joint_10hz',
                action_interval_steps=5, action_horizon=4, policy_cpu_threads=4,
                purpose='same_training_episode_memorization_not_generalization',
                comparison_limitations='Training seed deliberately reused; north overfit to one teacher episode; south checkpoint unchanged. Not a benchmark success rate.',
                max_steps=args.max_steps, sim_gpu=args.sim_gpu, policy_gpu=args.policy_gpu, retries=0,
                vlm_endpoint='http://127.0.0.1:8094', completion_vlm_endpoint='http://127.0.0.1:8095',
                training_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())


base_verify = evaluator.verify_variant_sources


def verify_sources(repo, expected):
    extras = [Path(__file__), Path(__file__).with_name('evaluate_visual_done_heldout.py')]
    reduced = dict(expected)
    for path in extras:
        relative = str(path.relative_to(repo))
        if reduced.pop(relative, None) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f'diagnostic source changed: {relative}')
    base_verify(repo, reduced)


if __name__ == '__main__':
    evaluator.validated_development_spec = diagnostic_spec
    evaluator.verify_variant_sources = verify_sources
    evaluator.main()
