"""Wait for the identified PI0.5 trainers, then run seen-command validation only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def ticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_run',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--sim_gpu',type=int,choices=(0,4),default=0)
    args=parser.parse_args()
    run=args.training_run.resolve()
    owners=json.loads((run/'processes.json').read_text())
    if {r['agent'] for r in owners}!={'north','south'} or len(owners)!=2:
        raise ValueError('Two identified agent drivers required')
    path=run/'validation_status.json'
    if path.exists():
        raise FileExistsError('A validation watcher already has a status record')
    def status(stage,**extra):
        value=dict(stage=stage,pid=os.getpid(),start_ticks=ticks(os.getpid()),time=time.time(),**extra)
        temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
        print(json.dumps(value),flush=True)
    try:
        while True:
            stages={}
            for owner in owners:
                agent=owner['agent'];state=json.loads((run/f'{agent}_status.json').read_text())
                if (state['pid'],state['start_ticks'])!=(owner['pid'],owner['start_ticks']):
                    raise RuntimeError('Training driver identity changed')
                stages[agent]=state['stage']
                if state['stage']=='training_complete':
                    if not (run/f'{agent}_training_complete.json').is_file():
                        raise RuntimeError('Missing checkpoint completion record')
                    continue
                if state['stage']=='failed':
                    raise RuntimeError(f'{agent} training failed: {state.get("error")}')
                try:
                    live=ticks(owner['pid'])==owner['start_ticks']
                except FileNotFoundError:
                    # Completion can race the previous status read.
                    terminal=json.loads((run/f'{agent}_status.json').read_text())
                    if terminal['stage']=='training_complete':
                        continue
                    live=False
                if not live:
                    raise RuntimeError(f'{agent} driver ended without completion')
            if all(stage=='training_complete' for stage in stages.values()):
                break
            status('waiting_for_training',agent_stages=stages)
            time.sleep(30)
        ready=0
        while ready<3:
            free={gpu:int(subprocess.check_output(['nvidia-smi',f'--id={gpu}',
                '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip()) for gpu in (args.sim_gpu,1,2)}
            ready=ready+1 if free[args.sim_gpu]>=16000 and free[1]>=48000 and free[2]>=48000 else 0
            status('waiting_for_gpu',free_mib=free,consecutive_ready_checks=ready)
            if ready<3:time.sleep(10)
        command=[sys.executable,'-u',str(Path(__file__).with_name('evaluate.py')),
            '--training_run',str(run),'--split',str(args.split.resolve()),
            '--partition','train','--output',str(run/'validation'),'--sim_gpu',str(args.sim_gpu)]
        with (run/'validation_driver.log').open('x') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            status('validation',child_pid=process.pid,child_start_ticks=ticks(process.pid),command=command)
            code=process.wait()
            if code:raise RuntimeError(f'PI0.5 validation exited {code}')
        summary=json.loads((run/'validation/summary.json').read_text())
        status('candidate_validated',passed=summary['passed'],completed_cases=summary['completed_cases'],
               prescribed_cases=summary['prescribed_cases'],heldout_test_run=False,goal_complete=False)
    except Exception as error:
        status('failed',error=repr(error))
        raise


if __name__=='__main__':
    main()
