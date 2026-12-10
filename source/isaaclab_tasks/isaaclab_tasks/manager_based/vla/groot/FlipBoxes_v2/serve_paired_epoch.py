"""Prepare or start the two A100 policy servers for one saved, paused training epoch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from .a100_paths import BASE,GPU_ASSIGNMENTS,configure,inside
from .train_a100_groot import write_json

def prepare(run,backend,epoch,ports=(5816,5817)):
    run=inside(run);root=Path(__file__).resolve().parents[3]
    pairs={};commands={}
    for agent,port in zip(('north','south'),ports):
        request=json.loads((run/'epoch_requests'/f'epoch_{epoch:02d}_{agent}.json').read_text())
        status=json.loads((run/f'{agent}_status.json').read_text())
        available = (
            status['stage']=='awaiting_epoch_evaluation' and status['completed_epochs']==epoch
        ) or (
            status['stage']=='completed' and status['completed_epochs']>=epoch
        )
        if (request['backend']!=backend or request['agent']!=agent or request['epoch']!=epoch
                or not available):
            raise ValueError('Require both agents paused for this epoch or finished training before serving')
        checkpoint=inside(request['checkpoint'])
        if backend=='groot':
            trainer=json.loads((checkpoint/'trainer_state.json').read_text())
            if trainer['global_step']!=request['global_step']:raise ValueError('Incomplete GR00T checkpoint')
            index=json.loads((checkpoint/'model.safetensors.index.json').read_text())
            if not any('ready_head' in k for k in index['weight_map']):raise ValueError('Missing READY head')
            if any(not (checkpoint/f).is_file() or (checkpoint/f).stat().st_size==0 for f in set(index['weight_map'].values())):
                raise ValueError('Missing model shard')
            command=[str(BASE/'envs/groot/bin/python'),'-u',str(root/'code/groot/serve_groot_official.py'),
                '--checkpoint',str(checkpoint),'--data_config',
                f'FlipBoxes_v2.communication_data_config:FlipBoxes{agent.title()}JointDeltaCommunicationDataConfig',
                '--ready_head','--official_repo',str(BASE/'Isaac-GR00T'),
                '--gpu',str(GPU_ASSIGNMENTS[backend][agent]),'--port',str(port),'--cpu_threads','4']
        else:
            if not json.loads((checkpoint/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs'):
                raise ValueError('Uncommitted PI0.5 checkpoint')
            if not (checkpoint/'flipboxes_normalization.json').is_file():raise ValueError('Missing PI normalization')
            command=[str(BASE/'envs/openpi/bin/python'),'-u','-m','FlipBoxes_v2.serve_a100_pi',
                '--checkpoint',str(checkpoint),'--dataset_bundle',request['training_plan']['dataset_bundle'],
                '--agent',agent,'--port',str(port)]
        pairs[agent]=dict(checkpoint=str(checkpoint),global_step=request['global_step'],port=port,
            training_request=str(run/'epoch_requests'/f'epoch_{epoch:02d}_{agent}.json'))
        commands[agent]=command
    if pairs['north']['global_step']!=pairs['south']['global_step']:
        raise ValueError('Paired policies must have the same training step')
    return dict(backend=backend,epoch=epoch,agents=pairs,commands=commands)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--backend',choices=('groot','pi05'),required=True)
    parser.add_argument('--epoch',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare_only',action='store_true')
    args=parser.parse_args();configure()
    plan=prepare(args.run,args.backend,args.epoch)
    if args.prepare_only:print(json.dumps(plan,indent=2));return
    output=inside(args.output);output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3]
    write_json(output/'checkpoint_pair.json',plan)
    from official_inference_client import OfficialGrootClient
    processes=[];handles=[]
    try:
        import socket
        for agent,command in plan['commands'].items():
            with socket.socket() as probe:probe.bind(('127.0.0.1',plan['agents'][agent]['port']))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(GPU_ASSIGNMENTS[args.backend][agent]),
                PYTHONPATH=str(root/'runtime/groot_extra')+':'+str(BASE/'Isaac-GR00T')+':'+str(root/'code/groot'))
            log=(output/f'{agent}.log').open('x');handles.append(log)
            child=subprocess.Popen(command,cwd=root/'code/groot',env=env,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True);processes.append(child)
            write_json(output/f'{agent}_owner.json',dict(pid=child.pid,command=command))
        metadata={}
        for (agent,expected),child in zip(plan['agents'].items(),processes):
            client=OfficialGrootClient(port=expected['port'],timeout_ms=1000)
            try:
                deadline=time.monotonic()+900
                while time.monotonic()<deadline:
                    if child.poll() is not None:raise RuntimeError(f'{agent} inference server exited')
                    if client.ping():break
                    time.sleep(3)
                else:raise TimeoutError('Model load did not complete within15minutes')
                actual=client.call('get_metadata')
                if actual.get('checkpoint')!=expected['checkpoint'] or actual.get('backend')!=args.backend:
                    raise RuntimeError('Wrong checkpoint behind the ready server')
                metadata[agent]=actual
            finally:client.close()
        write_json(output/'status.json',dict(stage='serving',pid=os.getpid(),backend=args.backend,
            epoch=args.epoch,actual_servers=metadata,child_pids=[p.pid for p in processes]))
        # Evaluation supervisor creates this only after rollouts and result transfer finish.
        while not (output/'stop_after_evaluation').exists():
            if any(p.poll() is not None for p in processes):raise RuntimeError('An epoch server exited early')
            time.sleep(30)
        write_json(output/'status.json',dict(stage='completed',backend=args.backend,epoch=args.epoch))
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in handles:log.close()
if __name__=='__main__':main()
