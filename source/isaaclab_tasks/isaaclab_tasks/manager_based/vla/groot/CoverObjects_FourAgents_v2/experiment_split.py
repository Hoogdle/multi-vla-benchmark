"""Pinned episode-level 40/8 split and exact epoch accounting for the A100 run."""
from collections import Counter
import hashlib
import json
import math

from .task_contract import TRAINING_SHAPES, DEMONSTRATIONS_PER_SHAPE, VALIDATION_COUNTS, TRAINING_EPOCHS


def split_episodes(entries):
    expected = {shape: DEMONSTRATIONS_PER_SHAPE + VALIDATION_COUNTS[shape] for shape in TRAINING_SHAPES}
    if Counter(e['shape'] for e in entries) != Counter(expected):
        raise ValueError('Expected the audited 22 rectangle and 26 cylinder episodes')
    for key in ('episode_id', 'source_sha256', 'source'):
        if len({e[key] for e in entries}) != len(entries):
            raise ValueError(f'Duplicate {key} across train/validation input')
    if len({(e['shape'],e['spawn_seed']) for e in entries}) != len(entries):
        raise ValueError('Duplicate shape/spawn seed across train/validation input')
    train, validation, counts = [], [], Counter()
    for entry in entries:
        shape = entry['shape']
        target = train if counts[shape] < DEMONSTRATIONS_PER_SHAPE else validation
        target.append(dict(entry))
        counts[shape] += 1
    payload = dict(train=train, validation=validation,
                   method='First 20 per shape in frozen audited inventory order; remaining 2 rectangle/6 cylinder held out',
                   normalization_split='train', epochs=TRAINING_EPOCHS)
    return payload | {'split_sha256': hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}


def epoch_schedule(frames, batch_size, epochs=TRAINING_EPOCHS):
    if min(frames,batch_size,epochs) < 1:
        raise ValueError('Positive frame, batch and epoch counts required')
    steps_per_epoch = math.ceil(frames / batch_size)
    return dict(frames=frames,batch_size=batch_size,epochs=epochs,drop_last=False,
                steps_per_epoch=steps_per_epoch,total_steps=steps_per_epoch*epochs,
                evaluation_steps=[steps_per_epoch*i for i in range(1,epochs+1)],
                final_batch_samples=(frames-1)%batch_size+1)
