"""Fixed-role baseline: north red, south blue; one or two transfers each.

Counts mean balls to MOVE, not balls to leave. Train (1,1), (1,2), (2,1);
reserve (2,2) for a new team combination. Other colors/counts are extensions,
not evidence of compositional language generalization from known primitives.
"""
import argparse
import hashlib
import json
from pathlib import Path

from task_contract import AGENTS, TaskPlan, all_plans

SCHEMA = 'takingballs_fixed_role_split_v1'
PARTITIONS = ('train', 'team_composition_test', 'extension_test')


def partition(plan):
    red, blue = plan.remove('red'), plan.remove('blue')
    if plan.red_agent != 'north' or red not in (1, 2) or blue not in (1, 2):
        return 'extension_test'
    if (red, blue) == (2, 2):
        return 'team_composition_test'
    return 'train'


def build_split():
    groups = {key: [] for key in PARTITIONS}
    for index, plan in enumerate(all_plans()):
        groups[partition(plan)].append({'command_id': index, 'plan': plan.to_dict(),
            'vla_instructions': {agent: plan.instruction(agent) for agent in AGENTS}})
    value = dict(schema=SCHEMA, count_semantics='number_of_balls_to_move', partitions=groups,
                 policy_representation='absolute_joint_10hz', runtime_ik=False,
                 initialization='original_pretrained_GR00T_only',
                 validation='train_commands_with_disjoint_spawn_seeds',
                 normalization='training_partition_only',
                 prompt_generalization='not_measured_by_template_composition_split',
                 training_roles={'north':'red', 'south':'blue'},
                 training_transfer_counts=[1, 2],
                 individual_color_understanding='not_identifiable_with_fixed_color_per_agent',
                 historical_exposure='Prior development models used all 50 commands; restart task fine-tuning and use fresh evaluation seeds.')
    validate_split(value)
    return value


def validate_split(value):
    if value.get('schema') != SCHEMA or set(value.get('partitions', {})) != set(PARTITIONS):
        raise ValueError('invalid compositional split schema')
    seen = set()
    for group, rows in value['partitions'].items():
        for row in rows:
            index = row['command_id']
            if type(index) is not int or not 0 <= index < 50 or index in seen:
                raise ValueError('duplicate or invalid command ID')
            plan = TaskPlan.from_dict(row['plan'])
            if plan != all_plans()[index] or partition(plan) != group:
                raise ValueError('command does not match the declared partition')
            if row['vla_instructions'] != {a: plan.instruction(a) for a in AGENTS}:
                raise ValueError('actual per-agent language differs from split')
            seen.add(index)
    if seen != set(range(50)):
        raise ValueError('split must account for all 50 commands')
    language = {a: {r['vla_instructions'][a] for r in value['partitions']['train']} for a in AGENTS}
    for row in value['partitions']['team_composition_test']:
        if not all(row['vla_instructions'][a] in language[a] for a in AGENTS):
            raise ValueError('team-only holdout contains an unseen individual instruction')
    for row in value['partitions']['extension_test']:
        if all(row['vla_instructions'][a] in language[a] for a in AGENTS):
            raise ValueError('extension does not contain unseen individual language')


def read_split(path):
    value = json.loads(Path(path).read_text())
    validate_split(value)
    return value


def validate_training_dataset(dataset, split_path):
    dataset, split_path = Path(dataset), Path(split_path)
    split = read_split(split_path)
    manifest = json.loads((dataset/'manifest.json').read_text())
    label_source = manifest.get('joint_label_source', 'measured_future')
    if label_source not in ('measured_future', 'recorded_target'):
        raise ValueError('unknown joint label source')
    expected_offset = 4 if label_source == 'recorded_target' else 5
    if manifest.get('joint_target_offset_steps', expected_offset) != expected_offset:
        raise ValueError('joint label timing does not match the declared source')
    tag = manifest.get('compositional_split', {})
    if (tag.get('partition') != 'train' or tag.get('sha256') != hashlib.sha256(split_path.read_bytes()).hexdigest()
            or tag.get('normalization') != 'training_partition_only'
            or manifest.get('representation') != 'absolute_joint_10hz'):
        raise ValueError('missing train-only split/normalization provenance')
    allowed = {row['command_id'] for row in split['partitions']['train']}
    found = set()
    actual_seeds = []
    plans = all_plans()
    for source in manifest['source_episodes']:
        result = json.loads((Path(source)/'result.json').read_text())
        if label_source == 'recorded_target' and (result.get('recorded_joint_position_targets') is not True
                or result.get('teacher_terminal_hold_requested_steps', 0) < 25
                or result.get('teacher_terminal_hold_completed_steps', 0) < result['teacher_terminal_hold_requested_steps']):
            raise ValueError('actuator-target training requires complete commands and verified terminal holds')
        if (result.get('success') is not True or result.get('controller') != 'physical_ik_expert'
                or result.get('environment') != 'TakingBalls_CenterStop'
                or result.get('completion_source') != 'vlm' or result.get('button_pressed') is not True
                or result.get('diagnostic_bounded_ik') or result.get('diagnostic_corrected_tcp_ik')):
            raise ValueError('requires successful teacher demonstrations')
        index = plans.index(TaskPlan.from_dict(result['plan']))
        if index not in allowed:
            raise ValueError('test command leaked into training')
        found.add(index)
        actual_seeds.append(result['spawn_seed'])
    if found != allowed or manifest['command_coverage'] != len(allowed):
        raise ValueError('training command coverage differs from declared split')
    if (manifest['seeds'] != actual_seeds or len(actual_seeds) != len(set(actual_seeds))
            or manifest['physical_episodes'] != len(actual_seeds)):
        raise ValueError('training episode count or spawn seeds do not match unique source episodes')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = build_split()
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
    print(json.dumps({key: len(rows) for key, rows in value['partitions'].items()}))
