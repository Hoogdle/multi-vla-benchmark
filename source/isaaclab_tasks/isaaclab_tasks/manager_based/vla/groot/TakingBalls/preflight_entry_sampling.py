"""Validate the entry sampler against both real official datasets, without training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from gr00t.data.dataset import LeRobotSingleDataset
from TakingBalls.data_config import TakingBallsJointDataConfig
from finetune_entry_balanced import PhaseSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(purpose='official_loader_entry_sampler_preflight', training_or_task_success_measured=False,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), *(Path(__file__).with_name(n) for n in
                ('finetune_entry_balanced.py', 'temporal_entry_sampling.py',
                 'temporal_phase_sampling.py', 'temporal_sampling.py')))}, agents=[])
    exposure = json.loads((args.dataset.parent.parent/'centerstop_fixed_role_learning_007/request_sampling_audit.json').read_text())
    for agent in ('north', 'south'):
        cfg = TakingBallsJointDataConfig()
        dataset = LeRobotSingleDataset(args.dataset/agent, cfg.modality_config(), 'new_embodiment',
                                       video_backend='decord')
        sampler = PhaseSampler(dataset, 42, .5, .05)
        metadata = sampler.report
        previous = next(row for row in exposure['agents'] if row['agent'] == agent)
        assert metadata['manifest_sha256'] == exposure['manifest_sha256']
        assert metadata['frames'] == previous['frames']
        assert metadata['entry_frames'] == previous['strata']['unowned_positive']['frames']
        assert metadata['entry_episodes'] == 60
        expected = .05+.45*metadata['entry_frames']/metadata['frames']
        assert abs(metadata['entry_probability']-expected) < 1e-12
        first = list(sampler)
        assert first == list(sampler) and len(first) == len(dataset)
        assert min(first) >= 0 and max(first) < len(dataset)
        sampler.set_epoch(1)
        second = list(sampler)
        assert first != second and second == list(sampler)
        # Entry frames have higher mass than even the rarest critical phase in
        # this audited dataset. Match by the exact per-frame mixture weight.
        entry_weight = .45/len(dataset)+.05/metadata['entry_frames']
        mask = np.isclose(sampler.weights.numpy(), entry_weight, rtol=0, atol=1e-12)
        assert int(mask.sum()) == metadata['entry_frames']
        row = dict(**metadata, expected_draws_24000_batch16=expected*24000*16,
            sampled_entries_epoch0=int(mask[first].sum()), sampled_entries_epoch1=int(mask[second].sum()),
            epoch_repeatable=True, epoch_changes_sequence=True, full_index_coverage=True, passed=True)
        report['agents'].append(row)
        print(json.dumps(row), flush=True)
    report['passed'] = len(report['agents']) == 2 and all(row['passed'] for row in report['agents'])
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
