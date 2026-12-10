"""Wait for an identified live collection, validate all commands, then train both agents.

The first trained models are candidates for held-out evaluation, not a success
claim. No data or model is transferred off the remote server.
"""

from mavla_paths import resolve_path as _mavla_path
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def start_ticks(pid):
    # comm can contain spaces; fields after its final ')' begin at stat field 3.
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]


def gpu_free_gib(gpu):
    output=subprocess.check_output(['nvidia-smi',f'--id={gpu}',
        '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    free=float(output.strip())/1024
    if not math.isfinite(free) or free < 0:
        raise ValueError('invalid GPU memory reading')
    return free


def collect_available(collections, manifests):
    episodes=[]
    for collection in collections:
        progress=collection/'progress.json'
        if progress.exists():
            episodes += [r['episode'] for r in json.loads(progress.read_text())['outcomes'] if r.get('accepted')]
    for manifest in manifests:
        episodes += json.loads(manifest.read_text())
    episodes=list(dict.fromkeys(str(Path(p).resolve()) for p in episodes))
    available={}
    for path in episodes:
        result=json.loads((Path(path)/'result.json').read_text())
        if (result.get('success') is not True or result.get('controller') != 'physical_ik_expert'
                or result.get('diagnostic_bounded_ik') or result.get('diagnostic_corrected_tcp_ik')):
            raise ValueError(f'supplement is not a successful physical demonstration: {path}')
        key=json.dumps(result['plan'],sort_keys=True)
        available.setdefault(key,set()).add(result['spawn_seed'])
    return episodes,available


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',type=Path,required=True)
    parser.add_argument('--supplemental_manifests',nargs='*',type=Path,default=[],
                        help='Additional completed physical episodes to cover failed collection commands')
    parser.add_argument('--supplemental_collections',nargs='*',type=Path,default=[],
                        help='Watch these live collections and begin only when their union covers all required commands/seeds')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training_steps',type=int,default=6000)
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--gpu',type=int,choices=(0,4),default=0)
    parser.add_argument('--representation',choices=('cartesian','absolute_joint_10hz'),default='cartesian')
    parser.add_argument('--min_free_gpu_gib',type=float,default=48.,
                        help='Require this free GPU memory in three consecutive checks before training')
    parser.add_argument('--groot_python',type=Path,default=Path(_mavla_path('groot_python', '')))
    args=parser.parse_args()
    args.collection=args.collection.resolve()
    args.output=args.output.resolve()
    args.supplemental_manifests=[p.resolve() for p in args.supplemental_manifests]
    args.supplemental_collections=[p.resolve() for p in args.supplemental_collections]
    if args.training_steps <= 0 or args.batch_size <= 0:
        parser.error('positive training steps and batch size required')
    if not math.isfinite(args.min_free_gpu_gib) or args.min_free_gpu_gib <= 0:
        parser.error('positive finite GPU memory headroom required')
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    status_path=args.output/'pipeline_status.json'
    def status(stage,**extra):
        record={'stage':stage,'pid':os.getpid(),'time':time.time(),**extra}
        temporary=args.output/'status.tmp';temporary.write_text(json.dumps(record,indent=2));temporary.replace(status_path)
        print(json.dumps(record),flush=True)
    try:
        lock=args.collection/'driver.lock/pid.json'
        if lock.exists() and not args.supplemental_collections:
            owner=json.loads(lock.read_text())
            if owner['host'] != os.uname().nodename:
                raise RuntimeError('collection must run on this server')
            pid=owner['pid']
            try: ticks=start_ticks(pid)
            except FileNotFoundError: raise RuntimeError('collection lock has no live process; inspect before recovery')
            status('waiting_for_collection',collection_pid=pid,collection_start_ticks=ticks)
            while True:
                try:
                    if start_ticks(pid) != ticks:break
                except FileNotFoundError:break
                # Completion removes the driver's lock after writing its outputs.
                if not lock.exists():break
                time.sleep(10)
        spec=json.loads((args.collection/'collection_spec.json').read_text())
        required=Counter(json.dumps(job['plan'],sort_keys=True) for job in spec['jobs'])
        collections=[args.collection,*args.supplemental_collections]
        owners={}
        for collection in collections:
            pid_file=collection/'driver.lock/pid.json'
            if pid_file.exists():
                owner=json.loads(pid_file.read_text())
                if owner['host'] != os.uname().nodename:
                    raise RuntimeError('collection must run on this server')
                try:
                    owners[collection]=(owner['pid'],start_ticks(owner['pid']))
                except FileNotFoundError:
                    pass  # The driver can finish between reading its lock and /proc.
        while True:
            accepted,available=collect_available(collections,args.supplemental_manifests)
            missing=[json.loads(key) for key,count in required.items() if len(available.get(key,set())) < count]
            if not missing:
                break
            live=[]
            for collection,(pid,ticks) in owners.items():
                try:
                    if (collection/'driver.lock/pid.json').exists() and start_ticks(pid)==ticks:
                        live.append(str(collection))
                except FileNotFoundError:
                    pass
            if not args.supplemental_collections or not live:
                raise ValueError(f'collection plus supplements missing {len(missing)} required commands/seeds: {missing}')
            status('waiting_for_coverage',episodes=len(accepted),missing=missing,live_collections=live)
            time.sleep(10)
        (args.output/'selected_episodes.json').write_text(json.dumps(accepted,indent=2))
        dataset=args.output/'dataset'
        conversion=[str(args.groot_python),str(root/'convert_dataset.py'),'--episodes',*accepted,'--output',str(dataset)]
        status('converting',episodes=len(accepted),command=conversion)
        with (args.output/'conversion.log').open('w') as log:
            subprocess.run(conversion,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        def audit(candidate, name):
            report=args.output/f'{name}_audit.json'
            command=[str(args.groot_python),str(root/'audit_dataset.py'),
                     '--dataset',str(candidate),'--output',str(report)]
            status(f'auditing_{name}',command=command)
            with (args.output/f'{name}_audit.log').open('w') as log:
                subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads(report.read_text())
            if (result.get('passed') is not True or result.get('manifest_sha256') !=
                    hashlib.sha256((candidate/'manifest.json').read_bytes()).hexdigest()):
                raise RuntimeError(f'{name} dataset audit did not pass')
        audit(dataset,'cartesian')
        if args.representation == 'absolute_joint_10hz':
            joint=args.output/'joint_dataset'
            command=[str(args.groot_python),str(root/'convert_joint_dataset.py'),
                     '--source_dataset',str(dataset),'--output',str(joint)]
            status('converting_joint',command=command)
            with (args.output/'joint_conversion.log').open('w') as log:
                subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
            audit(joint,'joint')
            dataset=joint
        command=[str(args.groot_python),str(root/'train.py'),'--dataset',str(dataset),'--output',str(args.output/'models'),
                 '--gpu',str(args.gpu),'--max_steps',str(args.training_steps),'--batch_size',str(args.batch_size)]
        ready=0
        while ready < 3:
            free=gpu_free_gib(args.gpu)
            ready=ready+1 if free >= args.min_free_gpu_gib else 0
            status('waiting_for_gpu',gpu=args.gpu,free_gpu_gib=free,
                   required_free_gpu_gib=args.min_free_gpu_gib,consecutive_ready_checks=ready)
            if ready < 3:
                time.sleep(10)
        status('training',command=command,steps_per_agent=args.training_steps)
        with (args.output/'training.log').open('w') as log:
            subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        completion=json.loads((args.output/'models/training_complete.json').read_text())
        status('candidates_ready_for_evaluation',checkpoints=completion['checkpoints'])
    except Exception as exc:
        status('failed',error=repr(exc))
        raise


if __name__=='__main__':main()
