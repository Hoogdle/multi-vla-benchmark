"""Verify real official-loader windows against original physics recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .contract import AGENTS, load_capture, PairBuffer
from .data_config import TakingBallsPhysicsDataConfig
from .dataset import PhysicsDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.dataset/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('representation') != 'absolute_joint_100hz':
        raise ValueError('Unexpected data representation')
    config = TakingBallsPhysicsDataConfig()
    checks = []
    for agent in AGENTS:
        dataset = PhysicsDataset(args.dataset/agent, modality_configs=config.modality_config(),
            embodiment_tag='new_embodiment', video_backend='decord')
        if len(dataset) != manifest['agents'][agent]['valid_observation_windows']:
            raise ValueError('Training observation count differs from recorded 50 Hz boundaries')
        if any(frame % 2 for _,frame in dataset.all_steps):
            raise ValueError('Sampler exposes an unobserved intermediate physics state')
        for episode, source in enumerate(manifest['source_episodes']):
            capture = load_capture(source)
            actions, states = capture.actions[agent], capture.states[agent]
            grasp = next(i for i,row in enumerate(capture.source_rows) if row['phase'][agent] == 'grasp')
            frames = sorted({0, 2*grasp, min(1000, len(actions)-2), len(actions)-2})
            for frame in frames:
                raw = dataset.get_step_data(episode, frame)
                expected = actions[np.minimum(frame+np.arange(16), len(actions)-1)]
                actual = np.concatenate([raw[key] for key in config.action_keys], axis=1).astype(np.float32)
                if not np.array_equal(actual, expected):
                    raise ValueError(f'Loader lost or changed a 100 Hz command: {agent}, {episode}, {frame}')
                actual_state = np.concatenate([raw[key] for key in config.state_keys], axis=1).astype(np.float32)
                expected_state = states[np.maximum(frame+np.array([-10, 0]), 0)]
                if not np.array_equal(actual_state, expected_state):
                    raise ValueError('Proprioception history does not match the runtime 0.1 second offset')
                if any(raw[key].shape != (1, 224, 224, 3) for key in config.video_keys):
                    raise ValueError('Invalid RGB observation window')
                buffer = PairBuffer(10)
                context = ('preflight',)
                buffer.replace({a:actual for a in AGENTS}, context)
                consumed = np.concatenate([buffer.pop(context)[agent] for _ in range(5)])
                if not np.array_equal(consumed, expected[:10]):
                    raise ValueError('Runtime action consumption disagrees with the loader')
                checks.append(dict(agent=agent, episode=episode, physics_frame=frame,
                    action_window_exact=True, state_history_exact=True, rgb_shape_valid=True,
                    consumed_first_ten_commands_exact=True))
    report = dict(passed=True, learned_task_success_measured=False,
        dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), checks=checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
