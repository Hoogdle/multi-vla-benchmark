"""Prepare GR00T data from an approved set of unique physical episodes."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def validate_manifest(manifest):
    rows = manifest.get('episodes', [])
    if not (manifest.get('training_ready') is True and
            40 <= len(rows) <= 50 and manifest.get('physical_episodes') == len(rows)):
        raise ValueError('Need at least 40 approved physical episodes, with a matching completed manifest')
    counts = dict(Counter(row['spawn']['barcode_mode'] for row in rows))
    if manifest.get('barcode_mode_counts', counts) != counts:
        raise ValueError('Manifest composition does not match its source episodes')
    hashes, paths, poses = set(), set(), set()
    for row in rows:
        spawn = row['spawn']
        pose = tuple(spawn[key] for key in ('barcode_mode', 'yaw_deg', 'spawn_center_x_m', 'spawn_center_y_m'))
        path = str(Path(row['raw_file']).resolve())
        if row.get('robot_training_ready') is not True:
            raise ValueError('Unapproved physical episode')
        if row['raw_sha256'] in hashes or path in paths or pose in poses:
            raise ValueError('Duplicate physical episode')
        hashes.add(row['raw_sha256']); paths.add(path); poses.add(pose)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted_manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.accepted_manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    rows = validate_manifest(manifest)
    if args.output.exists():
        raise FileExistsError('Use a fresh immutable output')
    # Verify originals and authoritative audits before creating any output.
    import torch
    from .agent_contract import RAW_CAMERA_NAMES
    videos = []
    for row in rows:
        path = Path(row['raw_file']).resolve()
        audit = json.loads(Path(row['audit_file']).read_text())
        if (Path(audit['raw_file']).resolve() != path or not audit.get('robot_training_ready')
                or not audit.get('recording_schema_valid') or not audit['task_evidence']['passed']
                or audit.get('early_contact_before_both_ready_frames') != 0):
            raise ValueError(f'Physical audit no longer supports {path}')
        if digest(path) != row['raw_sha256']:
            raise ValueError(f'Approved source changed: {path}')
        data = torch.load(path, map_location='cpu', weights_only=False)
        meta = data['metadata']
        if meta['status'] != 'success' or meta['terminal_phase'] != 'done' or len(data['steps']) != row['recorded_steps']:
            raise ValueError(f'Incomplete raw recording: {path}')
        files = {}
        for camera in RAW_CAMERA_NAMES:
            name = meta['videos'][camera]
            if Path(name).name != name or not (path.parent/name).is_file():
                raise ValueError(f'Missing or unsafe video path: {name}')
            files[name] = (path.parent/name).resolve()
        videos.append(files)
        del data
    output = args.output.resolve()
    output.mkdir(parents=True)
    (output/'accepted_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    state = dict(stage='preparing', pid=os.getpid(), child_pid=None, physical_episodes=len(rows),
                 source_manifest_sha256=digest(manifest_path))
    def save():
        p = output/'status.tmp'
        p.write_text(json.dumps(state, indent=2)+'\n'); p.replace(output/'status.json')
    save()
    # Separate directories preserve each original video's name, even when raw
    # basenames repeat across collection folders. No demo bytes are rewritten.
    for index, (row, files) in enumerate(zip(rows, videos)):
        folder = output/'raw_links'/f'{index:06d}'
        folder.mkdir(parents=True)
        raw = Path(row['raw_file']).resolve()
        (folder/raw.name).symlink_to(raw)
        for name, source in files.items():
            (folder/name).symlink_to(source)
    task = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    def run(command, name):
        (output/f'{name}.command.json').write_text(json.dumps(list(map(str, command)), indent=2)+'\n')
        with (output/f'{name}.log').open('x') as log:
            child = subprocess.Popen(list(map(str, command)), cwd=task.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
            state.update(stage=name, child_pid=child.pid); save()
            code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    try:
        absolute = output/'absolute'
        run([sys.executable, '-m', 'FlipBoxes_v2.convert_dual_agent_dataset',
             '--input_dir', output/'raw_links', '--pattern', '*/*.pt',
             '--output_root', absolute/'lerobot_v3_dual', '--max_episodes', len(rows),
             '--joint_position_actions', '--include_ready_memory', '--require_face_labels',
             '--allow_partial_ready_coverage', '--skip_initial_steps_for_flip', '61'], 'convert_dual')
        converted = json.loads((absolute/'lerobot_v3_dual/dual_agent_manifest.json').read_text())
        if (converted['num_physical_episodes'] != len(rows) or
                {row['source_sha256'] for row in converted['source_episodes']} != {row['raw_sha256'] for row in rows}):
            raise ValueError('Conversion did not retain exactly the approved source set')
        for agent in ('north', 'south'):
            run([sys.executable, task.parent/'convert_lerobot_v3_to_groot_v2.py',
                 '--source', absolute/'lerobot_v3_dual'/agent, '--output', absolute/'groot_v2'/agent,
                 '--modality_factory', 'FlipBoxes_v2.joint_action_contract:groot_joint_communication_modality',
                 '--tasks_from_source'], f'convert_{agent}')
        run([sys.executable, '-m', 'FlipBoxes_v2.prepare_joint_delta_pilot',
             '--source_bundle', absolute, '--output', output/'delta', '--expected_episodes', len(rows)], 'delta_labels')
        report = json.loads((output/'delta/dataset_audit.json').read_text())
        if not report['completed'] or report['physical_episodes'] != len(rows):
            raise ValueError('Delta label preparation incomplete')
        state.update(stage='completed', child_pid=None, datasets=report['agents'])
        save()
    except BaseException:
        state.update(stage='failed', child_pid=None, error=traceback.format_exc()); save()
        raise


if __name__ == '__main__':
    main()
