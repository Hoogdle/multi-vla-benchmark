"""Collect declared teacher commands on the server; retain every failed attempt.

Training collection may retry a command with a new seed. This is explicitly not
an evaluation: held-out evaluation must run its predeclared seeds without retries.
"""
from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from task_contract import TaskPlan, all_plans


def collection_indices(indices, split_path):
    if split_path is None:
        return indices, None
    from compositional_split import read_split
    split = read_split(split_path)
    allowed = sorted(row['command_id'] for row in split['partitions']['train'])
    if indices is not None and (not indices or len(indices) != len(set(indices)) or not set(indices) <= set(allowed)):
        raise ValueError('split collection may contain only unique training commands')
    return allowed if indices is None else indices, {'path': str(split_path.resolve()),
                     'sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
                     'partition': 'train'}


def instruction(plan):
    return (f"빨간 공은 {plan.red_agent}로 옮겨서 {plan.red_keep}개만 남기고, "
            f"파란 공은 {plan.agent('blue')}로 옮겨서 {plan.blue_keep}개만 남겨줘.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path(_mavla_path('isaaclab', '')))
    parser.add_argument('--isaac_python', type=Path, default=Path(_mavla_path('isaac_python', '')))
    parser.add_argument('--vlm_endpoint', default='http://127.0.0.1:8092')
    parser.add_argument('--completion_vlm_endpoint', help='Separate visual completion endpoint')
    parser.add_argument('--command_indices', nargs='+', type=int, help='Collect only these original 0..49 matrix indices for supplemental training data')
    parser.add_argument('--compositional_split', type=Path, help='Derive training commands from the fixed-role split')
    parser.add_argument('--gpus', nargs='+', type=int, choices=(0, 4), default=[0, 4])
    parser.add_argument('--seed_base', type=int, default=610000)
    parser.add_argument('--seeds_per_command', type=int, default=3)
    parser.add_argument('--attempts_per_seed', type=int, default=3)
    parser.add_argument('--max_steps', type=int, default=16000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    args.command_indices, split_tag = collection_indices(args.command_indices, args.compositional_split)
    if min(args.seeds_per_command, args.attempts_per_seed, args.max_steps) <= 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error('positive counts and unique GPUs required')
    plans = list(all_plans())
    if args.command_indices is not None and (len(set(args.command_indices)) != len(args.command_indices)
            or any(i < 0 or i >= len(plans) for i in args.command_indices)):
        parser.error('command indices must be unique and in 0..49')
    jobs = [{'index': i, 'plan': plan.to_dict(), 'repeat': repeat,
             'seed': args.seed_base + repeat*100000 + i*100}
            for repeat in range(args.seeds_per_command) for i, plan in enumerate(plans)
            if args.command_indices is None or i in args.command_indices]
    jobs.sort(key=lambda j: (j['repeat'], sum(j['plan']['remove'].values()), j['index']))
    runner = args.repo/'scripts/environments/state_machine/taking_balls_ik.py'
    spec = {'schema': 'takingballs_collection_v1', 'environment': 'TakingBalls_CenterStop',
            'jobs': jobs, 'attempts_per_seed': args.attempts_per_seed,
            'max_steps': args.max_steps, 'vlm_endpoint':args.vlm_endpoint,
            'completion_vlm_endpoint':args.completion_vlm_endpoint or args.vlm_endpoint,
            'runner_sha256': hashlib.sha256(runner.read_bytes()).hexdigest()}
    if split_tag is not None:
        spec['compositional_split'] = split_tag
    if args.dry_run:
        print(json.dumps(spec, indent=2)); return
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    # Atomic directory creation prevents two drivers from launching the same set.
    # A stale lock is never silently removed: inspect its recorded PID first.
    lock = args.output/'driver.lock'
    lock.mkdir()
    (lock/'pid.json').write_text(json.dumps({'pid': os.getpid(), 'host': os.uname().nodename}))
    mutex = threading.Lock()
    outcomes = []
    pending = iter(jobs)
    try:
        spec_path = args.output/'collection_spec.json'
        if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
            raise ValueError('resume specification or source changed; use a new output directory')
        spec_path.write_text(json.dumps(spec, indent=2))
        def worker(gpu):
            while True:
                with mutex:
                    job = next(pending, None)
                if job is None:
                    return
                plan = TaskPlan.from_dict(job['plan'])
                for attempt in range(args.attempts_per_seed):
                    name = f"command_{job['index']:02d}_repeat_{job['repeat']:02d}_attempt_{attempt:02d}"
                    episode = args.output/name
                    seed = job['seed'] + attempt
                    command = [str(args.isaac_python), '-u', str(runner), '--headless', '--device', 'cpu',
                               '--seed', str(seed), '--vlm_endpoint', args.vlm_endpoint,
                               '--instruction', instruction(plan), '--record', '--max_steps', str(args.max_steps),
                               '--output', str(episode)]
                    if args.completion_vlm_endpoint:
                        command += ['--completion_vlm_endpoint', args.completion_vlm_endpoint]
                    record_path = args.output/f'{name}.attempt.json'
                    if record_path.exists():
                        record = json.loads(record_path.read_text())
                        if 'returncode' not in record:
                            raise RuntimeError(f'unfinished attempt: inspect PID {record.get("pid")} before recovery: {record_path}')
                    else:
                        if episode.exists():
                            raise RuntimeError(f'untracked episode requires inspection: {episode}')
                        with (args.output/f'{name}.log').open('w') as log:
                            process = subprocess.Popen(command, cwd=args.repo, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                                       stdout=log, stderr=subprocess.STDOUT)
                            record = {'job': job, 'attempt': attempt, 'seed': seed, 'gpu': gpu,
                                      'pid': process.pid, 'command': command, 'start_time': time.time(),
                                      'runner_sha256': hashlib.sha256(runner.read_bytes()).hexdigest()}
                            record_path.write_text(json.dumps(record, indent=2))
                            record['returncode'] = process.wait()
                        record['end_time'] = time.time()
                    result_path = episode/'result.json'
                    result = json.loads(result_path.read_text()) if result_path.exists() else {}
                    accepted = (record['returncode'] == 0 and result.get('success') is True
                                and not result.get('diagnostic_bounded_ik')
                                and not result.get('diagnostic_corrected_tcp_ik')
                                and result.get('environment') == 'TakingBalls_CenterStop'
                                and result.get('completion_source') == 'vlm' and result.get('controller') == 'physical_ik_expert'
                                and result.get('max_interarm_force_n') == 0.0 and result.get('button_pressed') is True
                                and result.get('plan') == plan.to_dict() and result.get('spawn_seed') == seed)
                    record.update(accepted=accepted, failure=result.get('failure'), episode=str(episode.resolve()))
                    record_path.write_text(json.dumps(record, indent=2))
                    with mutex:
                        outcomes.append(record)
                        summary = {'attempts': len(outcomes), 'accepted_episodes': sum(r['accepted'] for r in outcomes),
                                   'required_episodes': len(jobs), 'outcomes': outcomes}
                        temp = args.output/'progress.tmp'
                        temp.write_text(json.dumps(summary, indent=2))
                        temp.replace(args.output/'progress.json')
                        print(json.dumps({k: record[k] for k in ('episode', 'seed', 'accepted', 'failure')}), flush=True)
                    if accepted:
                        break
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(worker, args.gpus))
        accepted = [r['episode'] for r in outcomes if r['accepted']]
        (args.output/'accepted_episodes.json').write_text(json.dumps(accepted, indent=2))
        if len(accepted) != len(jobs):
            raise RuntimeError(f'collection incomplete: {len(accepted)}/{len(jobs)} accepted; failures preserved')
    finally:
        (lock/'pid.json').unlink()
        lock.rmdir()


if __name__ == '__main__':
    main()
