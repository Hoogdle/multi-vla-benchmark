"""Require an identified PI0.5 validation to finish before taking its simulation GPU."""
import hashlib
import json
from pathlib import Path


def validation_dependency(run, owner, process_ticks):
    state = json.loads((run/'validation_status.json').read_text())
    if (state['pid'], state['start_ticks']) != owner:
        raise RuntimeError('PI0.5 validation watcher identity changed')
    if state['stage'] == 'failed':
        raise RuntimeError(f'PI0.5 validation dependency failed: {state.get("error")}')
    if state['stage'] == 'candidate_validated':
        summary_path = run/'validation/summary.json'
        spec_path = run/'validation/evaluation_spec.json'
        report = json.loads(summary_path.read_text())
        spec = json.loads(spec_path.read_text())
        if (spec.get('controller') != 'pi05' or spec.get('partition') != 'train'
                or len(spec['cases']) != 3 or report['completed_cases'] != 3
                or report['prescribed_cases'] != 3 or len(report['results']) != 3
                or [row['case'] for row in report['results']] != spec['cases']
                or state['completed_cases'] != 3 or state['prescribed_cases'] != 3):
            raise RuntimeError('PI0.5 validation dependency is incomplete or inconsistent')
        # Completion, including an honest 0/3, releases the scheduling dependency.
        # Success is evaluated separately and must never be inferred from this gate.
        return dict(run=str(run), watcher_pid=owner[0], watcher_start_ticks=owner[1],
                    passed=report['passed'], completed_cases=3,
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (summary_path, spec_path)})
    if state['stage'] not in ('waiting_for_training', 'waiting_for_gpu', 'validation'):
        raise RuntimeError(f'Unexpected PI0.5 validation stage: {state["stage"]}')
    try:
        live = process_ticks(owner[0]) == owner[1]
    except FileNotFoundError:
        live = False
    if not live:
        # Recheck a terminal write racing the /proc read; an absent live handle alone
        # never licenses a new GPU job when the dependency has not finished.
        terminal = json.loads((run/'validation_status.json').read_text())
        if terminal['stage'] == 'candidate_validated':
            return validation_dependency(run, owner, process_ticks)
        raise RuntimeError('PI0.5 validation watcher stopped before completion')
    return None
