"""PI0.5 validation on the same fixed-role cases; completed checkpoints required."""

from mavla_paths import resolve_path as _mavla_path
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = next(p for p in ROOT.parents if (p/'scripts/environments/state_machine').is_dir())
GROOT = REPO/'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/TakingBalls'
sys.path.insert(0,str(GROOT))
sys.path.append(str(ROOT.parent))
from compositional_split import read_split, validate_training_dataset
from evaluate_compositional import split_cases
from evaluate_groot import source_snapshot, verdict as physical_verdict, instruction, TaskPlan
from pi05_inference_client import Pi05WebsocketClient


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def pi05_verdict(result,case):
    if result.get('controller')!='pi05' or result.get('policy_backend')!='pi05':
        return 'missing PI0.5 motor backend'
    expected=dict(runtime_ik=False,scripted_grasp=False,rgbd_motor_assistance=False,
        visual_done_override=False,learned_access_and_done=True,
        outside_shared_region_motion_allowed=True,motor_source='pi05_direct_joint_and_gripper')
    contract=result.get('learned_execution_contract',{})
    if any(type(contract.get(k)) is not type(v) or contract.get(k)!=v for k,v in expected.items()):
        return 'missing or incompatible learned PI0.5 contract'
    if result.get('policy_representation')!='absolute_joint_10hz' or result.get('low_level_arm_controller')!='JointPositionAction':
        return 'unexpected arm action representation'
    # Backend checked above; reuse the identical physical/VLM/inventory checks.
    # This temporary copy never replaces the original PI0.5 result record.
    return physical_verdict(dict(result,controller='groot'),case)


def training_pair(run,split):
    records={}; manifest=None; dataset=None
    for agent in ('north','south'):
        record=json.loads((run/f'{agent}_training_complete.json').read_text())
        if (record.get('agent')!=agent or record.get('completed') is not True
                or record.get('initial_weights')!='gs://openpi-assets/checkpoints/pi05_base/params'
                or record.get('model')!='pi0.5' or record.get('runtime_ik') is not False
                or record.get('action_representation')!='absolute_joint_10hz'
                or record.get('steps')!=24000 or record.get('checkpoint_index')!=23999):
            raise ValueError('Requires completed original-base 24,000-step PI0.5 checkpoints')
        for filename,digest in record['source_sha256'].items():
            if sha(Path(filename))!=digest:
                raise ValueError(f'Training source changed: {filename}')
        audit_path=run/f'{agent}_dataset_audit.json'
        if sha(audit_path)!=record['dataset_audit_sha256']:
            raise ValueError('Dataset audit changed after training')
        audit=json.loads(audit_path.read_text())
        if (audit.get('passed') is not True or audit.get('episodes')!=60 or audit.get('frames')!=49943
                or audit.get('source_manifest_sha256')!=record['source_manifest_sha256']):
            raise ValueError('Invalid dataset audit')
        current=Path(audit['source']).resolve()
        if dataset is not None and current!=dataset:
            raise ValueError('Agents trained on different source datasets')
        dataset=current
        if sha(dataset/'manifest.json')!=record['source_manifest_sha256']:
            raise ValueError('Source dataset changed')
        for name,digest in audit['dataset_sha256'].items():
            if sha(Path(audit['output'])/name)!=digest:
                raise ValueError(f'PI dataset changed: {agent}/{name}')
        checkpoint=Path(record['checkpoint']).resolve()
        if checkpoint!=Path(record['checkpoint_dir']).resolve()/'23999':
            raise ValueError('Checkpoint differs from the completed training output')
        norm=checkpoint/'assets'/f'isaaclab/takingballs_fixed60_joint10hz_{agent}_v1'/'norm_stats.json'
        if not (checkpoint/'params').is_dir() or not (checkpoint/'_CHECKPOINT_METADATA').is_file() or sha(norm)!=audit['norm_stats_sha256']:
            raise ValueError('Incomplete checkpoint or mismatched inference normalization')
        records[agent]=record
    manifest=validate_training_dataset(dataset,split)
    if manifest['physical_episodes']!=60 or set(manifest['command_episode_counts'].values())!={20}:
        raise ValueError('Wrong fixed-role training counts')
    return records,manifest


def snapshot():
    values=source_snapshot(REPO)
    paths=[*ROOT.glob('*.py'),ROOT.parent/'pi05_inference_client.py',ROOT.parent/'serve_pi05.py',
        GROOT/'compositional_split.py',GROOT/'evaluate_compositional.py',GROOT/'learned_execution_contract.py',
        REPO/'scripts/environments/state_machine/taking_balls_pi05.py',
        REPO/'scripts/environments/state_machine/taking_balls_groot.py']
    paths += list((Path(_mavla_path('openpi', 'src/openpi'))).rglob('*.py'))
    values.update({str(p.resolve()):sha(p) for p in paths})
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_run',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--partition',choices=('train','team_composition_test'),default='train')
    parser.add_argument('--sim_gpu',type=int,choices=(0,4),default=0)
    parser.add_argument('--dry_run',action='store_true')
    args=parser.parse_args()
    run=args.training_run.resolve()
    training,manifest=training_pair(run,args.split)
    testing=args.partition=='team_composition_test'
    cases=split_cases(read_split(args.split),args.partition,500000000 if testing else 4000000,
                      10 if testing else 1,manifest['seeds'])
    sources=snapshot()
    checkpoints={a:r['checkpoint'] for a,r in training.items()}
    spec=dict(purpose='unseen_team_count_combination' if testing else 'seen_command_new_layout_validation',
        partition=args.partition,training=training,cases=cases,source_sha256=sources,
        split_sha256=sha(args.split),controller='pi05',policy_representation='absolute_joint_10hz',
        action_horizon=4,action_interval_steps=5,denoising_steps=10,max_steps=8000,
        sim_gpu=args.sim_gpu,policy_gpus={'north':1,'south':2},retries=0,
        limitations='Fixed roles do not measure color-language understanding. PI0.5 uses uniform sampling without GR00T phase sampling/done augmentation. Separate VLM and explicit safety gates remain.')
    if args.dry_run:
        print(json.dumps(spec,indent=2));return
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'evaluation_spec.json').write_text(json.dumps(spec,indent=2))
    (args.output/'owner.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19])))
    # Freeze checkpoint contents once, then watch their file identities during all trials.
    weights={str(p):dict(sha256=sha(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
             for folder in checkpoints.values() for p in Path(folder).rglob('*') if p.is_file()}
    (args.output/'checkpoint_files.json').write_text(json.dumps(weights,indent=2))
    def verify():
        if snapshot()!=sources:
            raise RuntimeError('Evaluation source changed during trials')
        for filename,record in weights.items():
            p=Path(filename)
            if not p.exists() or (p.stat().st_size,p.stat().st_mtime_ns)!=(record['size'],record['mtime_ns']):
                raise RuntimeError('Frozen checkpoint changed during trials')
    processes=[];logs=[];results=[];sim=None
    ports={'north':7311,'south':7312}
    try:
        for agent,gpu in [('north',1),('south',2)]:
            with socket.socket() as check:
                check.bind(('127.0.0.1',ports[agent]))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(ROOT.parent),
                TAKINGBALLS_PI_RUN=str(run),XLA_PYTHON_CLIENT_MEM_FRACTION='0.35',
                OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1')
            command=[str(Path(_mavla_path('pi_python', ''))),'-u','-m','TakingBalls.serve',
                     '--agent',agent,'--port',str(ports[agent])]
            log=(args.output/f'{agent}_server.log').open('x');logs.append(log)
            process=subprocess.Popen(command,cwd=ROOT.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append(process)
            (args.output/f'{agent}_server.json').write_text(json.dumps(dict(pid=process.pid,command=command)))
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{agent} PI0.5 server exited')
                try:
                    client=Pi05WebsocketClient(port=ports[agent])
                except (OSError,TimeoutError):
                    time.sleep(1);continue
                try:
                    if client.metadata.get('checkpoint')!=checkpoints[agent] or client.metadata.get('policy_backend')!='pi05':
                        raise ValueError('Wrong model server handshake')
                finally:
                    client.close()
                break
            else:
                raise TimeoutError(f'{agent} server did not become ready')
        for case in cases:
            verify()
            if any(p.poll() is not None for p in processes):
                raise RuntimeError('Owned PI0.5 server exited')
            episode=args.output/f"case_{case['case']:03d}"
            command=[sys.executable,'-u',str(REPO/'scripts/environments/state_machine/taking_balls_pi05.py'),
                '--headless','--device','cpu','--controller','pi05','--seed',str(case['seed']),
                '--north_port',str(ports['north']),'--south_port',str(ports['south']),
                '--north_checkpoint',checkpoints['north'],'--south_checkpoint',checkpoints['south'],
                '--action_horizon','4','--max_steps','8000','--record','--output',str(episode),
                '--vlm_endpoint','http://127.0.0.1:8094','--completion_vlm_endpoint','http://127.0.0.1:8095',
                '--instruction',instruction(TaskPlan.from_dict(case['plan']))]
            record=dict(case=case,command=command,start_time=time.time())
            path=args.output/f"case_{case['case']:03d}.attempt.json"
            with (args.output/f"case_{case['case']:03d}.log").open('x') as log:
                sim=subprocess.Popen(command,cwd=REPO,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.sim_gpu)),stdout=log,stderr=subprocess.STDOUT)
                record['pid']=sim.pid;path.write_text(json.dumps(record,indent=2))
                record['returncode']=sim.wait();sim=None
            result_path=episode/'result.json'
            result=json.loads(result_path.read_text()) if result_path.exists() else {}
            reason=pi05_verdict(result,case)
            if result.get('learned_execution_contract',{}).get('checkpoints')!=checkpoints:
                reason='wrong runtime checkpoint provenance'
            verify()
            record.update(result=result,reason=reason,passed=reason is None and record['returncode']==0,end_time=time.time())
            path.write_text(json.dumps(record,indent=2));results.append(record)
            (args.output/'summary.json').write_text(json.dumps(dict(purpose=spec['purpose'],prescribed_cases=len(cases),
                completed_cases=len(results),passed=sum(r['passed'] for r in results),retries=0,results=results),indent=2))
            print(json.dumps(dict(case=case['case'],passed=record['passed'],reason=reason)),flush=True)
    except Exception as error:
        (args.output/'evaluation_error.json').write_text(json.dumps(dict(error=repr(error))))
        raise
    finally:
        for process in ([sim] if sim is not None else [])+processes:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        for log in logs:log.close()


if __name__=='__main__':
    main()
