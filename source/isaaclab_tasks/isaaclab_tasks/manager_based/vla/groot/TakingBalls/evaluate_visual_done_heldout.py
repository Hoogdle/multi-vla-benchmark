"""Held-out full command matrix for GR00T motor control with VLM-assisted done publication.

Separate from development evaluations and the learned-only communication baseline.
A saved protocol is required to launch; --dry_run prepares a reviewable specification.
"""
from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from evaluate_groot import AGENTS, TaskPlan, build_cases, instruction, verdict
from evaluate_groot import source_snapshot as base_source_snapshot

VARIANT = "groot_motor_with_vlm_done_publication"


def source_snapshot(repo):
    result = base_source_snapshot(repo)
    for path in (repo/'scripts/environments/state_machine/taking_balls_visual_done.py', Path(__file__).resolve()):
        result[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def verify_source_snapshot(repo, expected):
    actual = source_snapshot(repo)
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if changed:
        raise RuntimeError(f'evaluation source changed: {changed}')


def validate_checkpoint_pair(training):
    if (set(training['checkpoints']) != set(AGENTS)
            or sorted(item['agent'] for item in training['schedule']) != sorted(AGENTS)):
        raise ValueError('exactly two complete agent checkpoints required')
    for item in training['schedule']:
        checkpoint = Path(training['checkpoints'][item['agent']])
        if (type(item['steps']) is not int or item['steps'] <= 0
                or json.loads((checkpoint/'trainer_state.json').read_text())['global_step'] != item['steps']):
            raise ValueError('checkpoint training step mismatch')
        index = json.loads((checkpoint/'model.safetensors.index.json').read_text())
        shards = set(index['weight_map'].values())
        if not shards or any(Path(name).name != name or not (checkpoint/name).is_file()
                             or (checkpoint/name).stat().st_size <= 0 for name in shards):
            raise ValueError('missing checkpoint weight shards')
        metadata = json.loads((checkpoint/'experiment_cfg/metadata.json').read_text())
        statistics = json.loads((Path(training['dataset'])/item['agent']/'meta/stats.json').read_text())
        validate_statistics(metadata['new_embodiment']['statistics'], statistics)
        json.loads((checkpoint/'config.json').read_text())


def validate_statistics(metadata, dataset):
    fields = {'state': [('arm_joints', 0, 7), ('gripper_joints', 7, 9), ('shared_memory', 9, 13)],
              'action': [('joint_position', 0, 7), ('gripper', 7, 8),
                         ('access_request', 8, 9), ('done_candidate', 9, 10)]}
    for kind, parts in fields.items():
        raw = dataset['observation.state' if kind == 'state' else 'action']
        for metric in ('min', 'max', 'mean', 'std', 'q01', 'q99'):
            values = raw[metric]
            if len(values) != parts[-1][2] or not all(math.isfinite(x) for x in values):
                raise ValueError('invalid dataset normalization statistics')
            for field, start, end in parts:
                if metadata[kind][field][metric] != values[start:end]:
                    raise ValueError(f'checkpoint normalization mismatch: {kind}.{field}/{metric}')


def validate_protocol(protocol, spec):
    keys = ('cases', 'max_steps', 'retries', 'action_horizon', 'sim_gpu', 'policy_gpu',
            'policy_cpu_threads', 'vlm_endpoint', 'completion_vlm_endpoint', 'north_port', 'south_port',
            'policy_representation', 'coordination_variant', 'source_sha256',
            'training_record_sha256', 'training_run', 'purpose')
    changed = [key for key in keys if key not in protocol or protocol[key] != spec[key]]
    if changed:
        raise ValueError(f'held-out execution differs from declared protocol: {changed}')
    if (spec['purpose'] != 'heldout_full_matrix_visual_done' or spec['retries'] != 0
            or spec['coordination_variant'] != VARIANT):
        raise ValueError('incorrect held-out evaluation variant')
    cases = spec['cases']
    if len(cases) < 50 or len(cases) % 50 or [x['case'] for x in cases] != list(range(len(cases))):
        raise ValueError('complete ordered command repetitions required')
    seeds = [x['seed'] for x in cases]
    if len(seeds) != len(set(seeds)):
        raise ValueError('duplicate held-out seeds')
    excluded = protocol.get('excluded_development_seeds')
    if not isinstance(excluded, list) or any(type(x) is not int for x in excluded):
        raise ValueError('declare the excluded development seed list')
    if set(seeds) & set(excluded):
        raise ValueError('held-out and development seeds overlap')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed_base', type=int, default=920000)
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--max_steps', type=int, default=16000)
    parser.add_argument('--sim_gpu', type=int, choices=(0,4), default=0)
    parser.add_argument('--policy_gpu', type=int, choices=(0,4), default=4)
    parser.add_argument('--policy_cpu_threads', type=int, default=4)
    parser.add_argument('--north_port', type=int, default=5602)
    parser.add_argument('--south_port', type=int, default=5603)
    parser.add_argument('--vlm_endpoint', default='http://127.0.0.1:8094')
    parser.add_argument('--completion_vlm_endpoint', default='http://127.0.0.1:8095')
    parser.add_argument('--repo', type=Path, default=Path(_mavla_path('isaaclab', '')))
    parser.add_argument('--isaac_python', type=Path, default=Path(_mavla_path('isaac_python', '')))
    parser.add_argument('--groot_python', type=Path, default=Path(_mavla_path('groot_python', '')))
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--protocol', type=Path, help='Previously declared held-out evaluation protocol')
    args = parser.parse_args()
    if not args.dry_run and args.protocol is None:
        parser.error("a previously saved --protocol is required for held-out execution")
    marker = 'training_complete.json'
    if (args.training_run/'diagnostic_complete.json').exists():
        raise ValueError("held-out evaluation requires an unambiguous full training marker")
    training = json.loads((args.training_run/marker).read_text())
    dataset = Path(training['dataset'])
    manifest_path = dataset/'manifest.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != training['dataset_manifest_sha256']:
        raise ValueError('training dataset manifest changed')
    manifest = json.loads(manifest_path.read_text())
    representation = manifest.get('representation', 'cartesian')
    if representation != 'absolute_joint_10hz':
        raise ValueError('unknown action representation in training dataset')
    data_config = 'TakingBalls.data_config:TakingBallsJointDataConfig'
    if manifest['command_coverage'] != 50 or manifest.get('environment') != 'TakingBalls_CenterStop':
        raise ValueError('requires a complete CenterStop training matrix')
    cases = build_cases(args.seed_base, args.repetitions)
    if {c['seed'] for c in cases} & set(manifest['seeds']):
        raise ValueError('evaluation and training spawn seeds overlap')
    if args.max_steps <= 0 or args.north_port == args.south_port:
        raise ValueError('positive step limit and distinct ports required')
    if args.policy_cpu_threads <= 0:
        raise ValueError('positive policy CPU thread count required')
    validate_checkpoint_pair(training)
    spec = {'schema':'takingballs_groot_evaluation_v1', 'training':training, 'cases':cases,
            'policy_representation':representation, 'action_interval_steps':5,
            'policy_cpu_threads':args.policy_cpu_threads,
            'purpose':'heldout_full_matrix_visual_done',
            'coordination_variant': VARIANT,
            'max_steps':args.max_steps, 'sim_gpu':args.sim_gpu, 'policy_gpu':args.policy_gpu,
            'retries':0, 'action_horizon':4, 'vlm_endpoint':args.vlm_endpoint,
            'completion_vlm_endpoint':args.completion_vlm_endpoint}
    spec['source_sha256'] = source_snapshot(args.repo)
    spec['training_record_sha256'] = hashlib.sha256((args.training_run/marker).read_bytes()).hexdigest()
    spec['training_run'] = str(args.training_run.resolve())
    spec['north_port'], spec['south_port'] = args.north_port, args.south_port
    if args.protocol:
        validate_protocol(json.loads(args.protocol.read_text()), spec)
        spec['protocol_sha256'] = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if args.dry_run:
        print(json.dumps(spec,indent=2)); return
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'evaluation_spec.json').write_text(json.dumps(spec,indent=2))
    (args.output/'owner.json').write_text(json.dumps({'pid':os.getpid(), 'start_ticks':
        Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19]},indent=2))
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0,str(root))
    from official_inference_client import OfficialGrootClient
    processes, logs, outcomes = [], [], []
    active_sim = None
    try:
        for agent, port in zip(AGENTS,(args.north_port,args.south_port)):
            with socket.socket() as check:
                check.bind(('127.0.0.1',port))  # Do not connect to someone else's policy.
            log = (args.output/f'{agent}_server.log').open('w'); logs.append(log)
            command = [str(args.groot_python),str(root/'serve_groot_official.py'),
                       '--checkpoint',training['checkpoints'][agent], '--data_config',data_config,
                       '--gpu',str(args.policy_gpu),'--port',str(port)]
            command += ['--cpu_threads',str(args.policy_cpu_threads)]
            process = subprocess.Popen(command,cwd=root,env=dict(os.environ,HF_HUB_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1'),
                                       stdout=log,stderr=subprocess.STDOUT)
            processes.append(process)
            (args.output/f'{agent}_server.json').write_text(json.dumps({'pid':process.pid,'command':command},indent=2))
            deadline = time.monotonic()+180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{agent} policy server exited before readiness')
                client = OfficialGrootClient(port=port,timeout_ms=1000)
                try: ready = client.ping()
                finally: client.close()
                if ready: break
                time.sleep(1)
            else: raise TimeoutError(f'{agent} policy server startup timed out')
        for case in cases:
            verify_source_snapshot(args.repo, spec['source_sha256'])
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('owned inference server stopped; evaluation remains incomplete')
            episode = args.output/f"case_{case['case']:03d}"
            command = [str(args.isaac_python),'-u',str(args.repo/'scripts/environments/state_machine/taking_balls_visual_done.py'),
                       '--headless','--device','cpu','--controller','groot','--north_port',str(args.north_port),
                       '--south_port',str(args.south_port),'--seed',str(case['seed']),'--vlm_endpoint',args.vlm_endpoint,
                       '--policy_representation',representation,
                       '--completion_vlm_endpoint',args.completion_vlm_endpoint,
                       '--instruction',instruction(TaskPlan.from_dict(case['plan'])),'--record','--max_steps',str(args.max_steps),
                       '--output',str(episode)]
            record = {'case':case,'command':command,'start_time':time.time(),
                      'source_sha256':spec['source_sha256']}
            record_path = args.output/f"case_{case['case']:03d}.attempt.json"
            with (args.output/f"case_{case['case']:03d}.log").open('w') as log:
                process = subprocess.Popen(command,cwd=args.repo,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.sim_gpu)),
                                           stdout=log,stderr=subprocess.STDOUT)
                active_sim = process
                record['pid'] = process.pid; record_path.write_text(json.dumps(record,indent=2))
                record['returncode'] = process.wait()
                active_sim = None
            result_path = episode/'result.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            reason = verdict(result,case)
            if result.get('coordination_variant',{}).get('name') != VARIANT:
                reason = 'missing VLM done-publication variant provenance' 
            if result.get('policy_representation', 'cartesian') != representation:
                reason = 'policy action representation differs from training'
            record.update(passed=reason is None and record['returncode']==0,reason=reason,end_time=time.time(),result=result)
            try:
                verify_source_snapshot(args.repo, spec['source_sha256'])
            except RuntimeError as error:
                record.update(passed=False, reason=str(error), source_changed=True)
            record_path.write_text(json.dumps(record,indent=2))
            outcomes.append(record)
            summary = {'prescribed_cases':len(cases),'completed_cases':len(outcomes),
                       'purpose':spec['purpose'],
                       'passed':sum(r['passed'] for r in outcomes),'retries':0,'results':outcomes}
            temporary = args.output/'summary.tmp'; temporary.write_text(json.dumps(summary,indent=2)); temporary.replace(args.output/'summary.json')
            print(json.dumps({'case':case['case'],'passed':record['passed'],'reason':record['reason']}),flush=True)
            if record.get('source_changed'):
                raise RuntimeError(record['reason'])
    except Exception as error:
        (args.output/'abort_reason.json').write_text(json.dumps({'error':repr(error)},indent=2))
        raise
    finally:
        if active_sim is not None and active_sim.poll() is None:
            if episode.exists():
                (episode/'STOP').touch()
            else:
                active_sim.terminate()
            try: active_sim.wait(timeout=30)
            except subprocess.TimeoutExpired: active_sim.kill(); active_sim.wait()
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
        for log in logs: log.close()
    return 0 if len(outcomes) == len(cases) and all(r['passed'] for r in outcomes) else 1


if __name__ == '__main__':
    raise SystemExit(main())
