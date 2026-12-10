"""Evaluate both trained agents on all 50 commands and unseen seeds, without retries.

Owns only the two inference servers it launches. The existing Qwen VLM is reused.
Every prescribed case remains in the denominator, including crashes and timeouts.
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

from task_contract import AGENTS, TaskPlan, all_plans
from collect_demonstrations import instruction


def source_snapshot(repo):
    """Pin the policy adapter and simulation sources used by a future run.

    Existing remote VLM services are separate processes; their on-disk sources
    are deliberately not represented as a hash of the running service.
    """
    task_root = Path('source/isaaclab_tasks/isaaclab_tasks/manager_based')
    groot = task_root/'vla/groot'
    paths = [Path('scripts/environments/state_machine/taking_balls_ik.py'),
             *(groot/'TakingBalls'/name for name in ('task_contract.py', 'agent_contract.py',
                 'coordinated_env_cfg.py', 'dual_policy.py', 'data_config.py', 'evaluate_groot.py',
                 'jacobian_utils.py', 'tcp_jacobian_action.py', 'joint_control_utils.py')),
             groot/'serve_groot_official.py', groot/'official_inference_client.py']
    paths += [p.relative_to(repo) for p in (repo/task_root/'manipulation/TakingBalls').rglob('*.py')]
    return {str(p): hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in sorted(set(paths))}


def verify_source_snapshot(repo, expected):
    actual = source_snapshot(repo)
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if changed:
        raise RuntimeError(f'evaluation source changed: {changed}')


def build_cases(seed_base, repetitions):
    if repetitions < 1:
        raise ValueError('positive repetitions required')
    return [{'case': repeat*50+i, 'seed': seed_base+repeat*100+i, 'plan': plan.to_dict()}
            for repeat in range(repetitions) for i, plan in enumerate(all_plans())]


def verdict(result, case, *, controller='groot'):
    """Return the first contract failure for a rollout result.

    The physical task contract is shared by GR00T and PI0.5.  Callers that
    evaluate PI0.5 must explicitly select its backend label; the default keeps
    the original GR00T-only evaluation behavior.
    """
    if controller not in {'groot', 'pi05'}:
        raise ValueError(f'unsupported learned controller: {controller!r}')
    checks = {'controller': controller, 'environment': 'TakingBalls_CenterStop', 'success': True,
              'completion_source': 'vlm', 'button_pressed': True, 'center_stop_completed': True,
              'rail_mode_at_result': 'rail_on', 'memory': [0,0,1,1], 'plan': case['plan'],
              'spawn_seed': case['seed'], 'max_interarm_force_n': 0.0,
              'completion_decision': {'decision':'press_button','button_agent':'north','other_agent_action':'hold'}}
    for key, expected in checks.items():
        if result.get(key) != expected:
            return f'{key}: {result.get(key)!r}'
    if (result.get('failure') is not None or result.get('collision_probe') or result.get('early_button_probe')
            or result.get('diagnostic_bounded_ik')
            or result.get('diagnostic_corrected_tcp_ik')
            or result.get('unclassified_balls')):
        return 'failure/probe/unclassified balls present'
    motion = result.get('max_south_joint_motion_during_button_rad')
    depth = result.get('max_button_depth_m')
    if not isinstance(motion, (float,int)) or not math.isfinite(motion) or not 0 <= motion <= .02:
        return 'south hold verification failed'
    if not isinstance(depth, (float,int)) or not math.isfinite(depth) or not depth >= .01:
        return 'physical button depth not verified'
    plan = TaskPlan.from_dict(case['plan'])
    inventory = result.get('inventory', {})
    expected_names = {f'basket_group_000000_{color}_ball_{i:02d}' for color in ('red','blue') for i in range(5)}
    names = []
    for container in ('source', *AGENTS):
        for color in ('red','blue'):
            balls = inventory.get(container, {}).get(color)
            count = plan.keep(color) if container == 'source' else plan.remove(color) if container == plan.agent(color) else 0
            if not isinstance(balls, list) or len(balls) != count:
                return f'incorrect inventory: {container}/{color}'
            if any(not isinstance(n,str) or f'_{color}_ball_' not in n for n in balls):
                return 'ball identity/color mismatch'
            names.extend(balls)
    if len(names) != 10 or set(names) != expected_names:
        return 'ball conservation failed'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed_base', type=int, default=920000)
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--max_steps', type=int, default=16000)
    parser.add_argument('--sim_gpu', type=int, choices=(0,3,4), default=0)
    parser.add_argument('--policy_gpu', type=int, choices=(0,3,4), default=4)
    parser.add_argument('--policy_cpu_threads', type=int, default=4)
    parser.add_argument('--north_port', type=int, default=5560)
    parser.add_argument('--south_port', type=int, default=5561)
    parser.add_argument('--vlm_endpoint', default='http://127.0.0.1:8094')
    parser.add_argument('--completion_vlm_endpoint', default='http://127.0.0.1:8095')
    parser.add_argument('--repo', type=Path, default=Path(_mavla_path('isaaclab', '')))
    parser.add_argument('--isaac_python', type=Path, default=Path(_mavla_path('isaac_python', '')))
    parser.add_argument('--groot_python', type=Path, default=Path(_mavla_path('groot_python', '')))
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--protocol', type=Path, help='Previously declared held-out evaluation protocol')
    parser.add_argument('--diagnostic_indices', nargs='+', type=int,
                        help='Explicit intermediate-policy diagnostic on these 0..49 command indices; not the final evaluation')
    args = parser.parse_args()
    diagnostic = args.diagnostic_indices is not None
    if diagnostic and (args.protocol or len(set(args.diagnostic_indices)) != len(args.diagnostic_indices)
                       or any(i < 0 or i >= 50 for i in args.diagnostic_indices)):
        parser.error('diagnostic indices must be unique in 0..49 and cannot use the final protocol')
    marker = 'diagnostic_complete.json' if diagnostic else 'training_complete.json'
    training = json.loads((args.training_run/marker).read_text())
    dataset = Path(training['dataset'])
    manifest_path = dataset/'manifest.json'
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != training['dataset_manifest_sha256']:
        raise ValueError('training dataset manifest changed')
    manifest = json.loads(manifest_path.read_text())
    representation = manifest.get('representation', 'cartesian')
    if representation not in {'cartesian', 'absolute_joint_10hz'}:
        raise ValueError('unknown action representation in training dataset')
    data_config = ('TakingBalls.data_config:TakingBallsJointDataConfig' if representation == 'absolute_joint_10hz'
                   else 'TakingBalls.data_config:TakingBallsDataConfig')
    if (manifest['command_coverage'] != 50 and not diagnostic) or manifest.get('environment') != 'TakingBalls_CenterStop':
        raise ValueError('requires a complete CenterStop training matrix')
    cases = build_cases(args.seed_base, args.repetitions)
    if diagnostic:
        cases = [case for case in cases if case['case'] % 50 in args.diagnostic_indices]
        cases.sort(key=lambda case: (case['case']//50, args.diagnostic_indices.index(case['case'] % 50)))
    if args.protocol:
        protocol = json.loads(args.protocol.read_text())
        if (protocol['cases'] != cases or protocol['max_steps'] != args.max_steps
                or protocol['episode_retries'] != 0 or protocol['controller'] != 'groot'
                or protocol.get('policy_representation', 'cartesian') != representation):
            raise ValueError('requested evaluation differs from the declared protocol')
    if {c['seed'] for c in cases} & set(manifest['seeds']):
        raise ValueError('evaluation and training spawn seeds overlap')
    if args.max_steps <= 0 or args.north_port == args.south_port:
        raise ValueError('positive step limit and distinct ports required')
    if args.policy_cpu_threads <= 0:
        raise ValueError('positive policy CPU thread count required')
    for item in training['schedule']:
        checkpoint = Path(training['checkpoints'][item['agent']])
        if json.loads((checkpoint/'trainer_state.json').read_text())['global_step'] != item['steps']:
            raise ValueError('training checkpoint step mismatch')
    spec = {'schema':'takingballs_groot_evaluation_v1', 'training':training, 'cases':cases,
            'policy_representation':representation, 'action_interval_steps':5 if representation == 'absolute_joint_10hz' else 1,
            'policy_cpu_threads':args.policy_cpu_threads,
            'purpose':'intermediate_diagnostic' if diagnostic else 'heldout_full_matrix',
            'max_steps':args.max_steps, 'sim_gpu':args.sim_gpu, 'policy_gpu':args.policy_gpu,
            'retries':0, 'action_horizon':4, 'vlm_endpoint':args.vlm_endpoint,
            'completion_vlm_endpoint':args.completion_vlm_endpoint}
    spec['source_sha256'] = source_snapshot(args.repo)
    if args.protocol:
        spec['protocol_sha256'] = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if args.dry_run:
        print(json.dumps(spec,indent=2)); return
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'evaluation_spec.json').write_text(json.dumps(spec,indent=2))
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
            command = [str(args.isaac_python),'-u',str(args.repo/'scripts/environments/state_machine/taking_balls_ik.py'),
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
