"""Sample real RGB boundaries; preserve all dense future actuator targets."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def dataset_weights(dataset_path, all_steps, critical_fraction=.5, entry_fraction=.05):
    if not 0 < critical_fraction < 1 or not 0 < entry_fraction < 1-critical_fraction:
        raise ValueError('Preserve positive mass on every real observation boundary')
    path = Path(dataset_path)
    manifest_path = path.parent/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('representation') != 'absolute_joint_100hz' or path.name not in ('north', 'south'):
        raise ValueError('Expected a dense physics dataset')
    phases, entries, prescribed = [], [], []
    for episode, source in enumerate(manifest['source_episodes']):
        rows = json.loads((Path(source)/'samples.json').read_text())
        phase = [r['phase'][path.name] for r in rows]
        entry = [r['memory'][:2] == [0, 0] and r['phase'][path.name] == 'request' for r in rows]
        phases.extend(phase); entries.extend(entry)
        prescribed.extend((episode, 2*i) for i in range(len(rows)))
    if [(int(e), int(f)) for e,f in all_steps] != prescribed:
        raise ValueError('Training windows must follow every original 50 Hz boundary in order')
    phases, entries = np.asarray(phases), np.asarray(entries, dtype=bool)
    n = len(phases)
    weights = np.full(n, (1-critical_fraction-entry_fraction)/n, dtype=np.float64)
    critical = ('descend', 'grasp', 'lift')
    for phase in critical:
        mask = phases == phase
        if not mask.any():
            raise ValueError(f'Missing critical phase: {phase}')
        weights[mask] += critical_fraction/len(critical)/mask.sum()
    if not entries.any():
        raise ValueError('No causal access-request examples')
    weights[entries] += entry_fraction/entries.sum()
    if (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Invalid sampling distribution')
    report = dict(name='physics100_real_observation_phase_and_entry_sampling', agent=path.name,
        valid_windows=n, dense_action_stride=1, observation_start_stride=2,
        critical_fraction=critical_fraction, entry_fraction=entry_fraction,
        phase_windows=dict(Counter(phases.tolist())), entry_windows=int(entries.sum()),
        phase_probability={p:float(weights[phases == p].sum()) for p in sorted(set(phases))},
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        observation_or_target_modified=False)
    return weights, report
