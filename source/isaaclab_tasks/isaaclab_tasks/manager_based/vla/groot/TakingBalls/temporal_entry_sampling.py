"""Sample original access-start frames more often; never modify observations/actions."""
from pathlib import Path

import numpy as np
from temporal_phase_sampling import dataset_weights as phase_dataset_weights


def add_entry_mass(phase_weights, entry, critical_fraction=.5, entry_fraction=.05):
    weights = np.asarray(phase_weights, dtype=np.float64)
    mask = np.asarray(entry)
    if (weights.ndim != 1 or not len(weights) or mask.shape != weights.shape or mask.dtype != bool
            or not np.isfinite(weights).all() or (weights <= 0).any()
            or not np.isclose(weights.sum(), 1.)
            or not 0 <= critical_fraction < 1
            or not 0 <= entry_fraction < 1-critical_fraction):
        raise ValueError('invalid weights, entry mask, or sampling fractions')
    if entry_fraction == 0:
        return weights.copy()
    if not mask.any():
        raise ValueError('no recorded access-start examples')
    # Move mass from the uniform component, keeping grasp-phase mass unchanged.
    result = weights-entry_fraction/len(weights)
    result[mask] += entry_fraction/mask.sum()
    if (result <= 0).any() or not np.isclose(result.sum(), 1.):
        raise ValueError('sampling mixture lost full data coverage')
    return result


def dataset_weights(dataset_path, all_steps, critical_fraction=.5, entry_fraction=.05):
    import pandas as pd
    path = Path(dataset_path)
    indices = [(int(e), int(f)) for e, f in all_steps]
    base, phase_report = phase_dataset_weights(path, indices, critical_fraction)
    masks = {}
    for episode in sorted({e for e, _ in indices}):
        frame = pd.read_parquet(path/'data'/f'chunk-{episode//1000:03d}'/f'episode_{episode:06d}.parquet',
                               columns=['observation.state', 'action', 'frame_index', 'episode_index'])
        state = np.stack(frame['observation.state'])
        action = np.stack(frame['action'])
        if (state.shape != (len(frame), 13) or action.shape != (len(frame), 10)
                or not np.isfinite(state).all() or not np.isfinite(action).all()
                or not np.isin(state[:, 9:], [0, 1]).all()
                or not np.isin(action[:, 8:], [0, 1]).all()
                or not np.array_equal(frame['frame_index'], np.arange(len(frame)))
                or not (frame['episode_index'] == episode).all()):
            raise ValueError(f'invalid recorded joint/memory/action data: episode {episode}')
        masks[episode] = np.all(state[:, 9:11] == 0, axis=1) & (action[:, 8] == 1)
        if len(frame) != sum(e == episode for e, _ in indices):
            raise ValueError('official indices and parquet length differ')
    selected = np.asarray([masks[e][f] for e, f in indices], dtype=bool)
    weights = add_entry_mass(base, selected, critical_fraction, entry_fraction)
    return weights, dict(name='phase_and_entry_sampling_temporal', agent=path.name,
        critical_fraction=critical_fraction, entry_fraction=entry_fraction,
        uniform_fraction=1-critical_fraction-entry_fraction,
        entry_definition='both_busy_bits_zero_and_current_recorded_access_target_one',
        frames=len(indices), entry_frames=int(selected.sum()),
        entry_episodes=sum(bool(mask.any()) for mask in masks.values()),
        entry_probability=float(weights[selected].sum()),
        baseline_entry_probability=float(base[selected].sum()),
        base_phase_sampling=phase_report, manifest_sha256=phase_report['manifest_sha256'],
        observation_or_target_modified=False, inference_enabled=False)
