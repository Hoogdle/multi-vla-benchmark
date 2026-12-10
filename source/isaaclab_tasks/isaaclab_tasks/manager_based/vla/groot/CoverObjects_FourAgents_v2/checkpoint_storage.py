"""Bound CoverObjects checkpoint storage without deleting epoch evaluation records."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .paths import RUN_ROOT, SERVER_PROFILE, artifact_path


def retained_paths(summary, *, best_only=False):
    # A100 exposes the same GPFS tree through both /home/ai-core and
    # /gpfsai/home/ai-core.  Compare canonical artifact paths so a keep entry
    # cannot miss its checkpoint solely because those aliases differ.
    selection = summary.get('best_by_causal_done', summary['best_by_active_motion_error'])
    result = {str(artifact_path(selection['checkpoint']))}
    if not best_only:
        result.add(str(artifact_path(summary['last_epoch']['checkpoint'])))
    return result


def physics_retained_paths(output, names=("physics_candidate.json", "physics_early_stop.json")):
    """Protect a checkpoint while four-policy physics is loading/running and after success."""
    result = set()
    for name in names:
        marker = output.parent / name
        if not marker.is_file():
            continue
        value = json.loads(marker.read_text())
        for checkpoint in value.get("checkpoints", {}).values():
            path = artifact_path(checkpoint)
            if path.is_relative_to(output):
                result.add(str(path))
    return result


def pending_physics_retained_paths(output):
    """Protect evaluated checkpoints whose required physics epoch is still pending."""
    summary_path = output / "evaluation_summary.json"
    if not summary_path.is_file():
        return set()
    summary = json.loads(summary_path.read_text())
    attempt = output.parent.name
    backend = output.parent.parent.name
    physics_root = artifact_path(
        RUN_ROOT / "evaluations/a100_training_001" / attempt / "physics" / backend)
    evaluated = set()
    completion_path = output.parent / "physics_evaluation_complete.json"
    for path in (physics_root / "progress.json", completion_path):
        if path.is_file():
            evaluated.update(int(epoch) for epoch in
                             json.loads(path.read_text()).get("evaluated_epochs", []))
    discard_path = output / "discarded_evaluation_epochs.json"
    if discard_path.is_file():
        evaluated.update(int(epoch) for epoch in
                         json.loads(discard_path.read_text()).get("epochs", []))
    result = set()
    for receipt in summary.get("epochs", []):
        if int(receipt["epoch"]) in evaluated:
            continue
        path = artifact_path(receipt["checkpoint"])
        if path.is_relative_to(output) and path.is_dir():
            result.add(str(path))
    return result


def quota_available_bytes():
    disk = shutil.disk_usage(RUN_ROOT).free
    if SERVER_PROFILE != 'a100': return disk
    output = subprocess.check_output(['/usr/lpp/mmfs/bin/mmlsquota', '-u', 'ai-core', 'gpfsai'], text=True)
    rows = [line.split() for line in output.splitlines() if ' USR ' in line]
    if len(rows) != 1: raise RuntimeError('Cannot verify A100 account quota')
    row = rows[0]
    used, limit, pending = int(row[2]), int(row[4]), int(row[5])
    if limit <= 0: raise RuntimeError('Unexpected unlimited A100 quota record')
    return max(0, min(disk, (limit-used-pending)*1024))


def acquire_checkpoint_lock(required_bytes):
    path = artifact_path(RUN_ROOT/'cache/checkpoint_write.lock')
    while True:
        stream = path.open('a')
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            available = quota_available_bytes()
            reserve = 5*1024**3 if required_bytes else 1024**2
            if available >= int(required_bytes)+reserve: return stream
        except BaseException:
            release_checkpoint_lock(stream); raise
        release_checkpoint_lock(stream)
        progress = RUN_ROOT/'evaluations/a100_training_001/evaluation_progress.json'
        if not required_bytes or not progress.exists() or json.loads(progress.read_text())['phase'] == 'failed':
            raise RuntimeError(f'Checkpoint storage cannot proceed: {available} available bytes')
        print(json.dumps(dict(phase='waiting_for_checkpoint_space', available_bytes=available,
                              required_bytes=int(required_bytes)+reserve)), flush=True)
        time.sleep(20)


def release_checkpoint_lock(stream):
    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    stream.close()


def prune_checkpoints(output, *, best_only=False, delete=None,
                      protect_pending_physics=False):
    """Delete only this policy's hash-bound checkpoints absent from its keep set."""
    output = artifact_path(output)
    target = output/'evaluation_summary.json'
    if not target.exists(): return
    summary = json.loads(target.read_text())
    successful = physics_retained_paths(output, ("physics_early_stop.json",))
    if successful:
        # A measured task-success checkpoint supersedes the replay-error proxy as "best".
        keep = (successful if best_only else successful |
                {str(artifact_path(summary['last_epoch']['checkpoint']))})
    else:
        keep = retained_paths(summary, best_only=best_only)
    keep |= physics_retained_paths(output, ("physics_candidate.json",))
    if protect_pending_physics:
        keep |= pending_physics_retained_paths(output)
    for receipt in summary['epochs']:
        path = artifact_path(receipt['checkpoint'])
        if not path.is_relative_to(output) or path == output:
            raise ValueError('Checkpoint belongs to another policy or task')
        if str(path) in keep or not path.exists(): continue
        if path.is_symlink(): raise ValueError('Refusing checkpoint-directory symlink deletion')
        # Require the recorded payload file inventory before discarding a checkpoint.
        actual = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()}
        if actual != set(receipt['files_sha256']):
            raise ValueError('Checkpoint file inventory changed after its evaluation binding')
        if delete is None: shutil.rmtree(path)
        else: delete(path)
    summary['checkpoint_retention'] = 'best_only' if best_only else 'best_and_latest'
    summary['all_epoch_metrics_preserved'] = True
    summary['retained_checkpoints'] = sorted(keep)
    for receipt in summary['epochs']:
        receipt['payload_retained'] = Path(receipt['checkpoint']).exists()
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2)); temporary.replace(target)
