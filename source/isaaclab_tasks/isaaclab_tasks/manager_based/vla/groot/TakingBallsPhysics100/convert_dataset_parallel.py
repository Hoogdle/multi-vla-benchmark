"""Export verified original demonstrations without dropping physics commands.

Full export requires all original 60 sources and successful replay through the
new execution path for all three quota conditions. Diagnostic subsets never
receive a training-ready marker. Run this module only on the remote server.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import shutil
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import AGENTS, load_capture
from .video import DenseVideoWriter


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(array):
    return {name:value.tolist() for name,value in dict(min=array.min(0), max=array.max(0),
        mean=array.mean(0), std=array.std(0), q01=np.quantile(array, .01, axis=0),
        q99=np.quantile(array, .99, axis=0)).items()}


def validate_runtime_replays(paths):
    coverage, records = set(), []
    for root in paths:
        result = read(root/'result.json')
        contract = result.get('learned_execution_contract', {})
        if (result.get('success') is not True or result.get('failure') is not None
                or result.get('policy_representation') != 'absolute_joint_100hz'
                or contract.get('replay_diagnostic') is not True
                or contract.get('runtime_ik') is not False
                or contract.get('motor_filter_bypassed') is not False
                or contract.get('post_actuator_target_override') is not False
                or contract.get('automatic_done_request') is not False
                or contract.get('execution_audit', {}).get('maximum_actuator_command_error') != 0
                or result.get('max_interarm_force_n') != 0
                or result.get('max_south_joint_motion_during_button_rad', 1) > .02
                or result.get('max_button_depth_m', 0) < .01
                or result.get('completion_decision') != {'decision':'press_button','button_agent':'north','other_agent_action':'hold'}):
            raise ValueError(f'Invalid actual execution-path replay: {root}')
        p = result['plan']
        coverage.add((5-p['keep']['red'], 5-p['keep']['blue']))
        records.append(dict(path=str(root.resolve()), result_sha256=digest(root/'result.json')))
    return coverage, records


def encode_video(job):
    source, destination, source_frames = job
    writer = DenseVideoWriter()
    writer.convert(source, destination, source_frames)
    return writer.records[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_dataset', type=Path, required=True)
    parser.add_argument('--recovery_roots', type=Path, nargs='+', required=True)
    parser.add_argument('--runtime_replays', type=Path, nargs='*', default=[])
    parser.add_argument('--indices', type=int, nargs='+')
    parser.add_argument('--diagnostic_subset', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video_workers', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.video_workers <= 16:
        raise ValueError('Video worker count must be in 1..16')
    original = read(args.source_dataset/'manifest.json')
    if len(original['source_episodes']) != 60:
        raise ValueError('Expected the fixed original 60 joint demonstrations')
    indices = args.indices if args.indices is not None else list(range(60))
    if not indices or len(set(indices)) != len(indices) or any(i not in range(60) for i in indices):
        raise ValueError('Invalid source indices')
    if not args.diagnostic_subset and indices != list(range(60)):
        raise ValueError('Full export must preserve all original episodes in order')
    runtime_coverage, runtime_records = validate_runtime_replays(args.runtime_replays)
    if not args.diagnostic_subset and runtime_coverage != {(1, 1), (1, 2), (2, 1)}:
        raise ValueError('All three actual runtime replay conditions must pass before full export')
    audits = {}
    for root in args.recovery_roots:
        for path in sorted(root.glob('episode_*/audit.json')):
            record = read(path)
            index = record['index']
            if index not in indices:
                continue
            if index in audits:
                raise ValueError(f'Duplicate recovered source index: {index}')
            audits[index] = (path, record)
    if set(audits) != set(indices):
        raise ValueError(f'Missing original-source recovery audits: {sorted(set(indices)-set(audits))}')
    selected, counts = [], Counter()
    for index in indices:
        audit_path, audit = audits[index]
        source, captured, replay = map(Path, (audit['source'], audit['capture'], audit['replay']))
        if source.resolve() != Path(original['source_episodes'][index]).resolve():
            raise ValueError('Recovery audit does not match the prescribed original source')
        if (audit.get('success') is not True or audit['capture_comparison'].get('exact') is not True
                or audit['replay_comparison'].get('exact') is not True
                or digest(captured/'result.json') != audit['capture_result_sha256']
                or digest(replay/'result.json') != audit['replay_result_sha256']):
            raise ValueError(f'Recovery evidence changed or failed: {index}')
        capture = load_capture(captured)
        result = read(captured/'result.json')
        p = result['plan']
        quota = (5-p['keep']['red'], 5-p['keep']['blue'])
        if p['assign'] != {'red':'north', 'blue':'south'} or quota not in {(1, 1), (1, 2), (2, 1)}:
            raise ValueError('Unexpected training instruction or held-out quota combination')
        if result['spawn_seed'] != read(source/'result.json')['spawn_seed']:
            raise ValueError('Original spawn seed changed')
        if (capture.metadata['command_sha256'] != audit['command_sha256']
                or capture.metadata['joint_states_sha256'] != audit['joint_states_sha256']):
            raise ValueError('Recovered dense arrays differ from replay-verified arrays')
        rows = capture.source_rows
        if [r['step'] for r in rows] != list(range(len(rows))) or len(rows) != result['steps']:
            raise ValueError('Invalid original frame sequence')
        if any(a['memory_next'] != b['memory'] for a,b in zip(rows, rows[1:])):
            raise ValueError('Noncausal communication observation')
        counts[quota] += 1
        selected.append((index, captured, result, capture, audit_path))
    if not args.diagnostic_subset and counts != Counter({(1, 1):20, (1, 2):20, (2, 1):20}):
        raise ValueError('Original fixed-role training distribution changed')
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name+'.partial')
    temporary.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='takingballs_physics100_dataset_v1', representation='absolute_joint_100hz',
        environment='TakingBalls_CenterStop', physical_episodes=len(selected), fps=100, observation_hz=50,
        state_dim=13, action_dim=10, valid_window_start_stride=2, state_history_physics_offsets=[-10, 0],
        action_physics_offsets=list(range(16)), joint_label_source='every_recorded_actuator_command',
        image_frame_mapping='physics_frame // 2', source_indices=indices,
        source_episodes=[str(p.resolve()) for _,p,_,_,_ in selected],
        original_source_episodes=[original['source_episodes'][i] for i in indices],
        source_dataset_manifest_sha256=digest(args.source_dataset/'manifest.json'),
        seeds=[r['spawn_seed'] for _,_,r,_,_ in selected], command_coverage=len(counts),
        recovery_audits=[dict(path=str(p), sha256=digest(p)) for *_,p in selected],
        runtime_replays=runtime_records, diagnostic_subset=args.diagnostic_subset,
        training_dataset_ready=not args.diagnostic_subset, agents={})
    converter = DenseVideoWriter()
    cameras = ('own_wrist', 'external_north', 'external_south')
    cache_root = temporary/'.verified_video_cache'
    cache_root.mkdir()
    jobs = {}
    for agent in AGENTS:
        for _, path, _, capture, _ in selected:
            for camera in cameras:
                source = path/(f'{agent}_wrist.mp4' if camera == 'own_wrist' else f'{camera}.mp4')
                key = (digest(source), len(capture.source_rows))
                if key not in jobs:
                    destination = cache_root/f'{key[0]}_{key[1]}.mp4'
                    jobs[key] = (str(source), str(destination), key[1])
    # Spawn isolates AV encoders without inheriting the parent's loaded captures.
    # Every unique source is encoded and fully decoded/checked exactly once.
    with ProcessPoolExecutor(max_workers=args.video_workers,
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(encode_video, job):key for key, job in jobs.items()}
        for completed, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            record = future.result()
            if (record['source_sha256'] != key[0] or record['source_frames'] != key[1]
                    or record['exact_decoded_sequence'] is not True):
                raise ValueError('Parallel video result does not match its prescribed source')
            converter.cache[key] = (Path(record['destination']), record)
            if completed % 10 == 0 or completed == len(jobs):
                print(json.dumps(dict(stage='parallel_video_conversion', completed=completed,
                    prescribed=len(jobs), workers=args.video_workers)), flush=True)
    manifest['parallel_video_conversion'] = dict(workers=args.video_workers,
        unique_sources=len(jobs), full_decoded_sequence_checks=len(jobs),
        assembly='hardlinks_from_verified_private_cache')
    for agent in AGENTS:
        root = temporary/agent
        (root/'meta').mkdir(parents=True)
        info = read(args.source_dataset/agent/'meta/info.json')
        modality = read(args.source_dataset/agent/'meta/modality.json')
        modality['action'] = {'joint_position':{'start':0, 'end':7, 'absolute':True, 'dtype':'float32'},
            **{key:{'start':i, 'end':i+1, 'absolute':True, 'dtype':'float32'}
               for i,key in enumerate(('gripper','access_request','done_candidate'), 7)}}
        tasks, episodes, episode_stats, all_states, all_actions, valid_starts = {}, [], [], [], [], []
        total = 0
        for episode_index, (_,path,result,capture,_) in enumerate(selected):
            states, actions = capture.states[agent], capture.actions[agent]
            n = len(actions)
            ids = []
            for row in capture.source_rows:
                language = row['language'][agent]
                tasks.setdefault(language, len(tasks))
                ids.extend((tasks[language], tasks[language]))
            table = pa.table({'observation.state':pa.array(states.tolist(), type=pa.list_(pa.float32(), 13)),
                'action':pa.array(actions.tolist(), type=pa.list_(pa.float32(), 10)),
                'timestamp':capture.timestamps.astype(np.float32), 'frame_index':np.arange(n, dtype=np.int64),
                'episode_index':np.full(n, episode_index, dtype=np.int64),
                'index':np.arange(total, total+n, dtype=np.int64), 'task_index':np.asarray(ids, dtype=np.int64),
                'annotation.human.action.task_description':np.asarray(ids, dtype=np.int64)})
            destination = root/f'data/chunk-{episode_index//1000:03d}/episode_{episode_index:06d}.parquet'
            destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, destination)
            # Verify serialization preserves each float32 actuator target.
            decoded = pq.read_table(destination).to_pydict()
            for key, expected in (('observation.state', states), ('action', actions)):
                if not np.array_equal(np.asarray(decoded[key], dtype=np.float32), expected):
                    raise ValueError(f'Parquet altered {key}')
            for camera in cameras:
                source = path/(f'{agent}_wrist.mp4' if camera == 'own_wrist' else f'{camera}.mp4')
                destination = root/f'videos/chunk-{episode_index//1000:03d}/observation.images.{camera}/episode_{episode_index:06d}.mp4'
                converter.convert(source, destination, len(capture.source_rows))
            episodes.append(dict(episode_index=episode_index, length=n,
                tasks=list(dict.fromkeys(row['language'][agent] for row in capture.source_rows))))
            episode_stats.append(dict(episode_index=episode_index,
                stats={'observation.state':stats(states), 'action':stats(actions)}))
            valid_starts.append(dict(episode_index=episode_index, first=0, stop=n, stride=2))
            all_states.append(states); all_actions.append(actions); total += n
        info.update(fps=100, total_episodes=len(episodes), total_frames=total, total_tasks=len(tasks),
            total_videos=3*len(episodes), total_chunks=(len(episodes)+999)//1000,
            splits={'train':f'0:{len(episodes)}'}, physics100_valid_window_start_stride=2)
        info['features']['action']['shape'] = [10]
        for camera in cameras:
            info['features'][f'observation.images.{camera}']['video_info']['video.fps'] = 100
        for name,value in {'info':info, 'modality':modality, 'stats':{
            'observation.state':stats(np.concatenate(all_states)), 'action':stats(np.concatenate(all_actions))}}.items():
            (root/'meta'/f'{name}.json').write_text(json.dumps(value, indent=2))
        for name,rows in {'episodes':episodes, 'episodes_stats':episode_stats,
            'valid_window_starts':valid_starts, 'tasks':[dict(task_index=i, task=t) for t,i in tasks.items()]}.items():
            (root/'meta'/f'{name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        manifest['agents'][agent] = dict(frames=total, valid_observation_windows=total//2, tasks=len(tasks))
    manifest['video_conversion'] = [dict(record,
        destination=str(Path(record['destination']).relative_to(temporary))) for record in converter.records]
    shutil.rmtree(cache_root)  # Final hardlinks retain all verified video bytes.
    manifest['converter_source_sha256'] = digest(__file__)
    (temporary/'manifest.json').write_text(json.dumps(manifest, indent=2))
    temporary.rename(args.output)
    print(json.dumps({k:v for k,v in manifest.items() if k != 'video_conversion'}, indent=2))


if __name__ == '__main__':
    main()
