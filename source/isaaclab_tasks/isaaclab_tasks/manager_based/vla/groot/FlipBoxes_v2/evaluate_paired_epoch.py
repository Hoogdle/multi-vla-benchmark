"""Build and run identical direct-flip development trials for a paired epoch checkpoint."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import traceback

EPOCH_CASES=[(65000,'side',-141.4),(65005,'down',-120.),(65010,'up',-141.4)]
MODE_MAX_STEPS={'side':3330,'down':8751,'up':391}
FINAL_CASES=[(65000,'side',-141.4),(65001,'side',-145.),(65002,'side',-137.),
 (65003,'side',-143.),(65004,'side',-139.),(65005,'down',-120.),(65006,'down',-125.),
 (65007,'down',-122.),(65008,'down',-118.),(65009,'down',-127.),
 (65010,'up',-141.4),(65011,'up',-120.),(65012,'side',-130.),
 (65013,'side',-150.),(65014,'down',-130.),(65015,'down',-115.),
 (65016,'down',-135.),(65017,'down',-110.),(65018,'down',-140.),
 (65019,'up',-135.)]
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def runner_command(*,backend,case,isaac_python,runner,video_dir,north_port,south_port,
                   approach_endpoint,completion_endpoint,vlm_enabled=True,
                   memory_bank_enabled=True,max_steps=None):
    seed,mode,yaw=case
    case_max_steps=(None if max_steps is None else min(max_steps,MODE_MAX_STEPS[mode]))
    c=[str(isaac_python),'-u',str(runner),'--contact_tool','pad','--headless','--enable_cameras',
       '--device','cpu','--dual_vla_backend',backend,
       '--north_vla_port',str(north_port),'--south_vla_port',str(south_port),
       '--camera_width','224','--camera_height','224','--vla_action_horizon','8',
       '--groot_action_execution_mode','temporal_ensemble','--vla_policy_seed',str(seed),
       '--ready_threshold','0.5','--ready_confirmation_replans','3',
       '--vla_warmup_steps','61','--seed',str(seed),
       '--log_action_stats','--policy_video_dir',str(video_dir),'--policy_video_every','1',
       '--policy_video_fps','50','--spawn_barcode_mode',mode,
       '--ready_communication','--face_assignment_mode',
       'external_vlm' if vlm_enabled else 'oracle',
       '--staged_vlm_policy','--contact_align_before_flip','--physical_contact_align',
       '--spawn_at_station',
       '--spawn_yaw_deg',str(yaw),'--spawn_x_jitter_m','.025','--spawn_y_jitter_m','.02',
       '--pad_static_friction','1.2','--pad_dynamic_friction','1.0',
       '--staged_contact_timeout_steps','1500','--physical_belt_supported_motion',
       '--staged_direct_flip','--reference_pad_geometry','--physical_training_camera_profile']
    if case_max_steps is None:
        c.append('--unlimited_steps')
    else:
        c.extend(['--max_steps',str(case_max_steps)])
    if vlm_enabled:
        c.extend(['--face_vlm_endpoint',approach_endpoint,'--audit_external_face_plan',
                  '--completion_vlm_endpoint',completion_endpoint])
    if not memory_bank_enabled:c.append('--memory_bank_off')
    return c

def analyze_trial(text,*,backend,mode,returncode,timed_out=False,vlm_enabled=True,
                  memory_bank_enabled=True):
    prefix='[flip-policy-staged] '
    records=[]
    for line in text.splitlines():
        if prefix+'{' in line:
            records.append(json.loads(line.split(prefix,1)[1]))
    terminal=records[-1] if records else {}
    audit_prefix='[flip-policy-face-audit] '
    face_audits=[json.loads(line.split(audit_prefix,1)[1]) for line in text.splitlines()
                 if audit_prefix in line]
    completion_events=[]
    for record in records:
        event=record.get('vlm_event') or {}
        if event.get('event')=='plan_completion':completion_events.append(event.get('response') or {})
    memory=terminal.get('memory',{})
    milestones=terminal.get('milestones',[])
    events={m['event'] for m in milestones}
    # The benchmark endpoint is semantic task completion: barcode up, then
    # button press. Contact/lift/landing remain reported stage diagnostics but
    # are not independent success gates. Down-facing starts additionally need
    # the reveal turn before the final flip.
    required={'final_flip','button'}
    if mode=='down':required.add('reveal_turn')
    if mode=='up':required={'button'}
    error=(terminal.get('vlm_event') or {}).get('error','')
    # Explicit backend and direct-motion provenance are mandatory.
    provenance=(terminal.get('policy_backend')==backend and terminal.get('motion_profile')=='direct_flip'
        and terminal.get('alignment_required') is False
        and terminal.get('shared_ready_memory_enabled')==memory_bank_enabled
        and terminal.get('coordinator_source')==(
            'external_vlm' if vlm_enabled else 'simulator_oracle')
        and terminal.get('physical_guards_use_measured_box_geometry') is True)
    unmanipulated=(mode!='up' or (memory.get('grasp_id')==-1 and not events.intersection(
        {'bilateral_contact','lift','reveal_turn','final_flip'})))
    down_regrasp=(mode!='down' or (memory.get('grasp_id',-1)>=1 and
        any(m['event']=='bilateral_contact' and m.get('grasp_id',-1)>=1 for m in milestones)))
    hold=terminal.get('north_max_errors',{})
    hold_ok=all(k in hold and hold[k]<=limit for k,limit in
        [('position_m',.003),('rotation_deg',3.),('joint_deg',.5)])
    complete=(not timed_out and returncode==0 and provenance and required<=events and
        memory.get('phase')=='done' and memory.get('completion_approved') is True
        and unmanipulated and down_regrasp and hold_ok
        and ('[flip-policy] STAGED_SUCCESS with fresh VLM approval' in text if vlm_enabled
             else '[flip-policy] STAGED_SUCCESS with simulator-oracle approval' in text)
        and '[flip-policy] COMMUNICATION_VIOLATION' not in text)
    required_flip_events={'final_flip'}
    if mode=='down':required_flip_events.add('reveal_turn')
    flipping_success=bool(
        mode in {'side','down'} and provenance and down_regrasp
        and required_flip_events<=events)
    button_after_flip_success=bool(flipping_success and complete)
    phase=memory.get('phase','unknown')
    if complete:failure_stage=None;kind='success'
    elif not records:failure_stage='infrastructure_before_first_task_record';kind='infra_timeout' if timed_out else 'infra_error'
    elif not provenance:failure_stage='backend_or_execution_contract';kind='infra_contract_error'
    elif not unmanipulated:failure_stage='unexpected_initial_up_manipulation';kind='task_failure'
    elif 'North violated' in error or not hold_ok and 'button' in events:failure_stage='north_hold_during_button';kind='task_failure'
    elif phase in ('initial','await_barcode'):failure_stage='initial_VLM' if phase=='initial' else 'reveal_VLM_and_replan';kind='task_failure'
    elif phase in ('l_approach','reveal_approach'):failure_stage='L_regrasp_contact' if memory.get('grasp_id',-1)>=1 else 'initial_approach_READY_contact';kind='task_failure'
    elif phase in ('reveal_turn','final_flip'):
        failure_stage=('lift' if 'lift' not in events else 'reveal_flip' if phase=='reveal_turn'
                       else 'final_flip' if 'final_flip' not in events else 'landing_release')
        kind='task_failure'
    elif phase=='await_completion':failure_stage='completion_VLM';kind='task_failure'
    elif phase=='button':failure_stage='button_press';kind='task_failure'
    else:failure_stage='terminal_success_evidence';kind='task_failure'
    if timed_out and records:kind='wall_clock_timeout'
    return dict(success=complete,flipping_success=flipping_success,
        button_after_flip_success=button_after_flip_success,
        result=kind,failure_stage=failure_stage,error=error,
        returncode=returncode,timed_out=timed_out,required_events=sorted(required),
        required_flip_events=(sorted(required_flip_events) if mode in {'side','down'} else []),
        missing_events=sorted(required-events),terminal=terminal,
        face_plan_count=len(face_audits),
        face_plan_correct=sum(a.get('assignment_match') is True for a in face_audits),
        face_plan_audits=face_audits,
        completion_decision_count=len(completion_events),
        completion_approval_count=sum(e.get('task_complete') is True for e in completion_events))

def failure_review(results):
    """Create a measured, per-trial diagnosis for failed qualification rollouts."""
    failed=[result for result in results if not result['success']]
    if not failed:return None
    stage_counts=dict(Counter(result['failure_stage'] for result in failed))
    checks={
        'initial_approach_READY_contact': 'inspect per-agent 6D action, pad force, and READY timing before contact',
        'L_regrasp_contact': 'inspect post-reveal L-face assignment, approach displacement, and bilateral pad force',
        'lift': 'inspect synchronized dz/rotvec output and whether both pad forces remain loaded after contact',
        'reveal_flip': 'inspect reveal rotvec direction, box barcode score, and contact retention',
        'final_flip': 'inspect final rotvec direction, box barcode score, and contact retention',
        'landing_release': 'inspect descent dz, belt gap, pad separation, and completion transition',
        'button_press': 'inspect south button trajectory and north hold tolerances',
        'backend_or_execution_contract': 'repair server/checkpoint/action/IK provenance before judging policy quality',
        'infrastructure_before_first_task_record': 'repair simulator startup or policy connectivity before judging policy quality',
    }
    return {'kind':'automatic_measured_failure_stage_review','failure_stage_counts':stage_counts,
        'per_trial':[{'seed':r['seed'],'mode':r['mode'],'yaw_deg':r['yaw_deg'],
            'failure_stage':r['failure_stage'],'result':r['result'],'returncode':r['returncode'],
            'terminal_phase':r.get('terminal',{}).get('memory',{}).get('phase'),
            'missing_events':r.get('missing_events',[]),'error':r.get('error','')} for r in failed],
        'next_checks':{stage:checks.get(stage,'inspect the terminal measured milestones and rollout log')
                       for stage in stage_counts}}

def vlm_snapshot(approach_endpoint,completion_endpoint):
    from urllib.request import urlopen
    snapshot={}
    for name,url in [('approach',approach_endpoint),('completion',completion_endpoint)]:
        with urlopen(url.rstrip('/')+'/health',timeout=10) as response:
            health=json.loads(response.read())
        if health.get('status')!='ok' or not health.get('bundle'):
            raise RuntimeError(f'{name} VLM is not healthy or has no model provenance')
        snapshot[name]={k:v for k,v in health.items() if k!='generation_counts'}
    return snapshot

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=('groot','pi05'),required=True)
    parser.add_argument('--epoch',type=int,required=True)
    parser.add_argument('--isaac_python',type=Path,required=True)
    parser.add_argument('--isaac_repo',type=Path,required=True)
    parser.add_argument('--runner',type=Path,required=True)
    parser.add_argument('--task_pythonpath',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--north_port',type=int,default=5816)
    parser.add_argument('--south_port',type=int,default=5817)
    parser.add_argument('--approach_endpoint',default='http://127.0.0.1:18898')
    parser.add_argument('--completion_endpoint',default='http://127.0.0.1:18893')
    parser.add_argument('--checkpoint_pair',type=Path,required=True,help='A100 paired epoch requests and bound server provenance')
    parser.add_argument('--suite',choices=('epoch3','final20','training_flip'),default='epoch3')
    parser.add_argument('--cases_json',type=Path,
                        help='Required for training_flip; exact dataset seed/mode/yaw cases.')
    parser.add_argument('--stop_after_successes',type=int,default=0,
                        help='Qualification only: stop after this many successes of any mode; 0 disables.')
    parser.add_argument('--stop_after_flip_successes',type=int,default=0,
                        help='Qualification only: stop after this many measured side/down flips; 0 disables.')
    parser.add_argument('--stop_after_button_after_flip_successes',type=int,default=0,
                        help='Qualification only: stop after this many side/down episodes that also press the button.')
    parser.add_argument('--memory_bank_off',action='store_true')
    parser.add_argument('--vlm_off',action='store_true',
                        help='Replace image VLM decisions with the declared simulator-oracle coordinator.')
    parser.add_argument('--prepare_only',action='store_true')
    parser.add_argument('--max_steps',type=int,default=None,
                        help='Optional hard rollout cap in simulator steps. Omit for unlimited evaluation.')
    parser.add_argument('--resume',action='store_true',
                        help='Reuse completed trial result.json files in an existing output directory.')
    args=parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError('--max_steps must be positive')
    pair=json.loads(args.checkpoint_pair.read_text())
    if pair.get('backend')!=args.backend or pair.get('epoch')!=args.epoch or set(pair.get('agents',{}))!={'north','south'}:
        raise ValueError('Require matched north/south checkpoints for the same backend and epoch')
    if args.suite=='training_flip':
        if args.cases_json is None:
            raise ValueError('--cases_json is required for the training_flip suite')
        payload=json.loads(args.cases_json.read_text())
        rows=payload.get('cases',[])
        cases=[(int(row['seed']),row['mode'],float(row['yaw_deg'])) for row in rows]
        if not cases or any(mode not in {'side','down'} for _,mode,_ in cases):
            raise ValueError('training_flip cases must contain only side/down dataset episodes')
        if len({(seed,mode,yaw) for seed,mode,yaw in cases})!=len(cases):
            raise ValueError('training_flip cases must be unique')
    else:
        if args.cases_json is not None:
            raise ValueError('--cases_json is only valid with --suite training_flip')
        cases=EPOCH_CASES if args.suite=='epoch3' else FINAL_CASES
    commands=[runner_command(backend=args.backend,case=case,isaac_python=args.isaac_python,
        runner=args.runner,video_dir=args.output/f'trial_{i:02d}'/'videos',
        north_port=args.north_port,south_port=args.south_port,approach_endpoint=args.approach_endpoint,
        completion_endpoint=args.completion_endpoint,vlm_enabled=not args.vlm_off,
        memory_bank_enabled=not args.memory_bank_off,max_steps=args.max_steps)
        for i,case in enumerate(cases)]
    if args.stop_after_successes < 0:
        raise ValueError('--stop_after_successes must be nonnegative')
    if args.stop_after_flip_successes < 0:
        raise ValueError('--stop_after_flip_successes must be nonnegative')
    if args.stop_after_button_after_flip_successes < 0:
        raise ValueError('--stop_after_button_after_flip_successes must be nonnegative')
    if sum(bool(value) for value in (args.stop_after_successes,args.stop_after_flip_successes,
                                     args.stop_after_button_after_flip_successes)) > 1:
        raise ValueError('Choose only one qualification stopping criterion')
    scope=('checkpoint_qualification'
           if (args.stop_after_successes or args.stop_after_flip_successes
               or args.stop_after_button_after_flip_successes)
           else 'final_heldout_ablation')
    plan=dict(backend=args.backend,epoch=args.epoch,gpu=args.gpu,suite=args.suite,
        cases=[dict(seed=s,mode=m,yaw_deg=y) for s,m,y in cases],checkpoint_pair=pair,commands=commands,
        vlm=not args.vlm_off,memory_bank=not args.memory_bank_off,
        coordinator_source='simulator_oracle' if args.vlm_off else 'external_vlm',
        scope=scope,stop_after_successes=args.stop_after_successes,
        stop_after_flip_successes=args.stop_after_flip_successes,max_steps=args.max_steps,
        stop_after_button_after_flip_successes=args.stop_after_button_after_flip_successes,
        cases_json=(str(args.cases_json) if args.cases_json else None),
        mode_max_steps=(None if args.max_steps is None else
                        {k:min(args.max_steps,v) for k,v in MODE_MAX_STEPS.items()}))
    if args.prepare_only:print(json.dumps(plan,indent=2));return
    args.output.mkdir(parents=True,exist_ok=args.resume)
    write(args.output/'plan.json',plan)
    # Servers are started by the A100 supervisor. Do not start/migrate any model here.
    from official_inference_client import OfficialGrootClient
    clients=[OfficialGrootClient(port=p) for p in (args.north_port,args.south_port)]
    try:
        if not all(c.ping() for c in clients):raise RuntimeError('One of the paired policy servers is unreachable')
        actual_servers={}
        for agent,client in zip(('north','south'),clients):
            metadata=client.call('get_metadata')
            if (metadata.get('backend')!=args.backend or metadata.get('agent')!=agent
                    or metadata.get('checkpoint')!=pair['agents'][agent]['checkpoint']
                    or metadata.get('action')!='cartesian6_plus_READY' or metadata.get('ik') is not True):
                raise RuntimeError(f'Bound server does not match the requested epoch checkpoint: {agent}')
            actual_servers[agent]=metadata
        write(args.output/'actual_servers.json',actual_servers)
    finally:
        for c in clients:c.close()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,PYTHONPATH=str(args.task_pythonpath),
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    before=(vlm_snapshot(args.approach_endpoint,args.completion_endpoint)
            if not args.vlm_off else None)
    write(args.output/'vlm_provenance.json',dict(before=before,after=None,
        verified=args.vlm_off,disabled=args.vlm_off))
    results=[]
    if args.resume:
        for i in range(len(cases)):
            result_path=args.output/f'trial_{i:02d}'/'result.json'
            if not result_path.exists():
                break
            results.append(json.loads(result_path.read_text()))
    def make_summary(completed=False):
        flip_trials=sum(r.get('mode') in {'side','down'} for r in results)
        flip_successes=sum(r.get('flipping_success') is True for r in results)
        button_after_flip_successes=sum(
            r.get('button_after_flip_success') is True for r in results)
        up_successes=sum(r['success'] and r.get('mode')=='up' for r in results)
        return dict(backend=args.backend,epoch=args.epoch,completed=completed,
            vlm_provenance_verified=False,suite=args.suite,vlm_on=not args.vlm_off,
            memory_bank_on=not args.memory_bank_off,prescribed_trials=len(cases),
            completed_trials=len(results),successes=sum(r['success'] for r in results),
            flip_trials=flip_trials,flip_successes=flip_successes,
            button_after_flip_successes=button_after_flip_successes,
            up_successes=up_successes,
            failed_trials=sum(not r['success'] for r in results),
            failure_stage_counts=dict(Counter(r['failure_stage'] for r in results if not r['success'])),
            failure_review=failure_review(results),continue_training=False,results=results,
            scope=plan['scope'])
    summary=make_summary()
    for i,(case,command) in enumerate(zip(cases,commands)):
        if i < len(results):
            continue
        directory=args.output/f'trial_{i:02d}'
        if args.resume and directory.exists():
            shutil.rmtree(directory)
        directory.mkdir()
        write(directory/'command.json',command)
        log=directory/'rollout.log'
        timed_out=False
        with log.open('x') as stream:
            process=subprocess.Popen(command,cwd=args.isaac_repo,env=env,stdout=stream,
                stderr=subprocess.STDOUT,start_new_session=True)
            write(directory/'owner.json',dict(pid=process.pid,command=command,started_at=time.time()))
            try:code=process.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                code=124
        result=analyze_trial(log.read_text(errors='replace'),backend=args.backend,mode=case[1],
            returncode=code,timed_out=timed_out,vlm_enabled=not args.vlm_off,
            memory_bank_enabled=not args.memory_bank_off)
        result.update(seed=case[0],mode=case[1],yaw_deg=case[2],log=str(log),videos=str(directory/'videos'))
        write(directory/'result.json',result);results.append(result)
        summary=make_summary()
        write(args.output/'review_required.json',summary)
        if args.stop_after_successes and summary['successes'] >= args.stop_after_successes:
            break
        if (args.stop_after_flip_successes
                and summary['flip_successes'] >= args.stop_after_flip_successes):
            break
        if (args.stop_after_button_after_flip_successes
                and summary['button_after_flip_successes']
                    >= args.stop_after_button_after_flip_successes):
            break
    after=(vlm_snapshot(args.approach_endpoint,args.completion_endpoint)
           if not args.vlm_off else None)
    write(args.output/'vlm_provenance.json',dict(before=before,after=after,
        verified=args.vlm_off or before==after,disabled=args.vlm_off))
    if not args.vlm_off and before!=after:
        raise RuntimeError('VLM model/protocol changed during this epoch evaluation')
    qualification_passed=bool(
        (args.stop_after_successes and summary['successes'] >= args.stop_after_successes)
        or (args.stop_after_flip_successes
            and summary['flip_successes'] >= args.stop_after_flip_successes)
        or (args.stop_after_button_after_flip_successes
            and summary['button_after_flip_successes']
                >= args.stop_after_button_after_flip_successes))
    summary.update(completed=True,vlm_provenance_verified=True,
        early_stopped=(len(results) < len(cases)),qualification_passed=qualification_passed)
    write(args.output/'review_required.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))
if __name__=='__main__':main()
