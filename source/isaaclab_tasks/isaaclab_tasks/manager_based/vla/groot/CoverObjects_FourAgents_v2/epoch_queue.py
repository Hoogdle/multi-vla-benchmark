"""Immutable epoch evaluation jobs; pending model weights are never discarded."""
import json
import time
from .paths import RUN_ROOT, artifact_path

QUEUE = RUN_ROOT/'evaluations/a100_training_001/epoch_queue'


def enqueue_epoch(**job):
    for name in ('checkpoint', 'training_output', 'dataset', 'validation'):
        job[name] = str(artifact_path(job[name]))
    job.update(created_ns=time.time_ns(), evaluation_gpu=3, schema='coverobjects_epoch_job_v1')
    directory = artifact_path(QUEUE/'pending')
    directory.mkdir(parents=True, exist_ok=True)
    tag = job.get("queue_tag")
    if tag is not None and (not isinstance(tag, str) or not tag.replace("_", "").isalnum()):
        raise ValueError("queue_tag must contain only letters, digits, and underscores")
    namespace = f"{tag}_" if tag else ""
    name = f"{job['backend']}_{namespace}{job['agent']}_epoch_{job['epoch']:02d}.json"
    if any((QUEUE/state/name).exists() for state in ('pending', 'running', 'completed', 'failed')):
        raise FileExistsError('Duplicate epoch evaluation job')
    temporary = directory/(name+'.tmp')
    temporary.write_text(json.dumps(job, indent=2)); temporary.replace(directory/name)


def queue_counts():
    return {state: len(list((QUEUE/state).glob('*.json'))) for state in ('pending', 'running', 'completed', 'failed')}
