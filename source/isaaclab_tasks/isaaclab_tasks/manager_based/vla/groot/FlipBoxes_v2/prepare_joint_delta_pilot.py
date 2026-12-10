"""Copy an audited joint pilot with delta labels; reuse immutable RGB and states."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected_episodes', type=int, default=2,
                        help='Exact approved source count; default preserves the two-episode comparison.')
    args = parser.parse_args()
    if not 1 <= args.expected_episodes <= 50:
        parser.error('expected_episodes must be between 1 and 50')
    import numpy as np
    import pandas as pd
    import torch
    from .joint_action_contract import (
        recorded_joint_delta, groot_joint_delta_communication_modality,
        JOINT_DELTA_ACTION_REPRESENTATION,
    )
    from .agent_contract import split_agent_sample

    source = args.source_bundle.resolve()
    manifest_path = source / 'lerobot_v3_dual/dual_agent_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    report = dict(source_bundle=str(source), source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  physical_episodes=manifest['num_physical_episodes'],
                  action_representation=JOINT_DELTA_ACTION_REPRESENTATION,
                  action_execution='q_target_t = measured_q_t + predicted_delta_t, once per action interval',
                  source_episodes=manifest['source_episodes'], agents={})
    if report['physical_episodes'] != args.expected_episodes:
        raise ValueError(f'Expected {args.expected_episodes} physical episodes, got {report["physical_episodes"]}')
    if len(manifest['source_episodes']) != args.expected_episodes:
        raise ValueError('Source records do not match the declared episode count')
    args.output.mkdir(parents=True, exist_ok=False)
    raw = {}
    for episode in manifest['source_episodes']:
        path = Path(episode['source'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != episode['source_sha256']:
            raise ValueError('Audited raw source changed')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['metadata']['status'] != 'success':
            raise ValueError('Only successful recorded trajectories are allowed')
        raw[episode['episode_index']] = payload['steps'][episode['source_frame_start']:episode['source_frame_stop_exclusive']]
    for agent in ('north', 'south'):
        original = source / 'groot_v2' / agent
        target = args.output / 'groot_v2' / agent
        target.mkdir(parents=True)
        shutil.copytree(original / 'meta', target / 'meta')
        (target / 'videos').symlink_to(original / 'videos', target_is_directory=True)
        all_actions = []
        max_reconstruction_error = 0.
        for parquet in sorted((original / 'data').rglob('*.parquet')):
            table = pd.read_parquet(parquet)
            episode_id = int(table.episode_index.iloc[0])
            steps = raw[episode_id]
            if len(steps) != len(table):
                raise ValueError('Raw and converted frame counts differ')
            converted_actions = []
            for row, step in zip(table.itertuples(index=False, name=None), steps):
                values = dict(zip(table.columns, row))
                action = np.asarray(values['action'], dtype=np.float32).copy()
                measured = np.asarray(step['agent_joint_positions_rad'][agent], dtype=np.float32)
                delta = recorded_joint_delta(step, agent)
                state, _ = split_agent_sample(step['obs_policy'], np.zeros(12, dtype=np.float32), agent)
                if not np.array_equal(np.asarray(values['observation.state'])[:9], state):
                    raise ValueError('Converted state differs from raw observation')
                expected = np.asarray(step['executed_joint_position_targets_rad'][agent], dtype=np.float32)
                if not np.array_equal(action[:7], expected):
                    raise ValueError('Input pilot does not contain executed joint targets')
                max_reconstruction_error = max(max_reconstruction_error, float(np.abs(measured + delta - expected).max()))
                action[:7] = delta
                converted_actions.append(action)
            table['action'] = converted_actions
            destination = target / parquet.relative_to(original)
            destination.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(destination, index=False)
            all_actions.extend(converted_actions)
        if max_reconstruction_error > 5e-7:
            raise ValueError('Delta labels do not reconstruct recorded executed targets')
        actions = np.stack(all_actions).astype(np.float64)
        stats_path = target / 'meta/stats.json'
        stats = json.loads(stats_path.read_text())
        stats['action'] = {name: value.tolist() for name, value in {
            'mean': actions.mean(0), 'std': actions.std(0), 'min': actions.min(0), 'max': actions.max(0),
            'q01': np.quantile(actions, .01, axis=0), 'q99': np.quantile(actions, .99, axis=0),
        }.items()}
        stats_path.write_text(json.dumps(stats, indent=2) + '\n')
        (target / 'meta/modality.json').write_text(json.dumps(groot_joint_delta_communication_modality(), indent=2) + '\n')
        info_path = target / 'meta/info.json'
        info = json.loads(info_path.read_text())
        info['features']['action']['names'][:7] = [f'panda_joint_{i}_drive_delta_rad' for i in range(1, 8)]
        info['robot_type'] = f'flipboxes_franka_{agent}_joint_drive_delta'
        info_path.write_text(json.dumps(info, indent=2) + '\n')
        report['agents'][agent] = dict(frames=len(actions), dataset=str(target),
            max_target_reconstruction_error_rad=max_reconstruction_error,
            delta_min_rad=actions[:, :7].min(0).tolist(), delta_max_rad=actions[:, :7].max(0).tolist(),
            state_and_rgb_unchanged=True, ready_and_stage_guard_unchanged=True,
            ready_positive_sample_weight=manifest['communication_contract']['ready_bce_sample_weights_by_agent'][agent]['positive'])
    report['completed'] = True
    (args.output / 'dataset_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['agents'], indent=2))


if __name__ == '__main__':
    main()
