"""Run bounded CPU planning against a just-recorded physical stage boundary."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class LoadedStagePlanningError(RuntimeError):
    """A recorded attempt failed planning; it is not an excluded test pose."""


def plan_loaded_stage(snapshot, output_dir, planner, *, emit=print):
    snapshot, output_dir, planner = map(lambda p: Path(p).resolve(), (snapshot, output_dir, planner))
    state = json.loads(snapshot.read_text())
    if state.get('schema') != 'flipboxes_loaded_grasp_state_v1' or not state.get('box_write_guard_active'):
        raise LoadedStagePlanningError('Automatic planning requires an actual guarded boundary')
    if output_dir.exists():
        raise LoadedStagePlanningError('Automatic planning output already exists; refusing stale reuse')
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(planner), '--snapshot', str(snapshot), '--output_dir', str(output_dir)]
    log_path = output_dir.with_name(output_dir.name+'.planning.log')
    metadata = {'stage': state['boundary_stage'], 'grasp_id': state['grasp_id'],
                'snapshot': str(snapshot), 'output_dir': str(output_dir), 'command': command,
                'simulation_advances_during_planning': False,
                'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest()}
    start = time.monotonic()
    emit('[flip-physical-auto-plan] ' + json.dumps(dict(metadata, status='starting')))
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with log_path.open('x') as log:
        with subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT) as process:
            while True:
                try:
                    returncode = process.wait(timeout=30.)
                    break
                except subprocess.TimeoutExpired:
                    emit('[flip-physical-auto-plan] ' + json.dumps({
                        'status': 'running', 'stage': state['boundary_stage'], 'pid': process.pid,
                        'wall_time_s': time.monotonic()-start, 'output_dir': str(output_dir)}))
    metadata.update(returncode=returncode, wall_time_s=time.monotonic()-start)
    report_path = output_dir/'report.json'
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    metadata['planner_status'] = report.get('status', 'missing_report')
    trace = output_dir.with_name(output_dir.name+'.invocation.json')
    trace.write_text(json.dumps(metadata, indent=2)+'\n')
    emit('[flip-physical-auto-plan] ' + json.dumps(metadata))
    if returncode or report.get('status') != 'checked':
        raise LoadedStagePlanningError(f'Bounded stage planning failed: {trace}')
    if report.get('physical_stage') != state['boundary_stage'] or report.get('grasp_id') != state['grasp_id']:
        raise LoadedStagePlanningError('Planner result does not match this grasp stage')
    profile = output_dir/'profile.json'
    if Path(report['profile']).resolve() != profile or hashlib.sha256(profile.read_bytes()).hexdigest() != report['profile_sha256']:
        raise LoadedStagePlanningError('Planner profile identity mismatch')
    manifest = json.loads(profile.read_text())
    bound = manifest['inputs']['snapshot']
    if Path(bound['path']).resolve() != snapshot or bound['sha256'] != metadata['snapshot_sha256']:
        raise LoadedStagePlanningError('Planner profile is bound to a different physical snapshot')
    return profile
