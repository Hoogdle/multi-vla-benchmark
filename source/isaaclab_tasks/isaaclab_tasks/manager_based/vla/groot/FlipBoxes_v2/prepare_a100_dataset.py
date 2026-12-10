"""Build the approved40 joint-delta V2 dataset directly, encoding each real camera once."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
from .a100_paths import configure, inside
from .prepare_collected40_dataset import digest, validate_manifest
from .communication_contract import ready_candidate_targets, conditioning_stage_guard, split_communication_sample, split_ready_training_chunk, balanced_ready_positive_sample_weight
from .joint_action_contract import recorded_joint_delta, recorded_joint_target, groot_joint_delta_communication_modality, JOINT_DELTA_ACTION_REPRESENTATION
from .staged_coordination import recorded_staged_instructions

CAMERAS = ('north_wrist_camera','south_wrist_camera','north_rear_camera','south_rear_camera')
def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(r)+'\n' for r in rows))
def statistics(values):
    return {k:v.tolist() for k,v in dict(mean=values.mean(0),std=values.std(0),
        min=values.min(0),max=values.max(0),q01=np.quantile(values,.01,axis=0),q99=np.quantile(values,.99,axis=0)).items()}

def episode(job):
    index,row,output=job
    import torch
    import pandas as pd
    import cv2
    import av
    torch.set_num_threads(1);cv2.setNumThreads(1)
    output=Path(output);path=inside(row['raw_file'])
    if digest(path)!=row['raw_sha256']:
        raise ValueError(f'Raw source hash mismatch: {path}')
    cached=output/'episode_audits'/f'{index:06d}.json'
    if cached.is_file():
        rec=json.loads(cached.read_text())
        if rec['source_sha256']!=row['raw_sha256']:raise ValueError('Cached source differs')
        for video in rec['videos'].values():
            if digest(Path(video['video']))!=video['video_sha256']:raise ValueError('Cached RGB changed')
        for agent in ('north','south'):
            table=pd.read_parquet(output/'intermediate'/agent/f'episode_{index:06d}.parquet')
            if len(table)!=rec['frames']:raise ValueError('Cached episode incomplete')
            split_ready_training_chunk(np.stack(table['action']),motion_action_dim=7)
        return rec
    demo=torch.load(path,map_location='cpu',weights_only=False)
    meta,steps=demo['metadata'],demo['steps']
    audit=json.loads(Path(row['audit_file']).read_text())
    if (meta['status']!='success' or meta['terminal_phase']!='done'
            or not audit['robot_training_ready'] or not audit['recording_schema_valid']
            or not audit['task_evidence']['passed']
            or audit.get('early_contact_before_both_ready_frames')!=0):
        raise ValueError('Physical success audit missing')
    if len(steps)!=row['recorded_steps']:
        raise ValueError('Recording length changed')
    ready,_=ready_candidate_targets(path,demo)
    start=61 if meta['face_assignment_oracle']['requires_flip'] else 0
    count=len(steps)-start
    if count<=0:raise ValueError('No retained frames')
    per_agent={a:[] for a in ('north','south')}
    ready_counts={a:dict(negative=0,positive=0) for a in per_agent}
    max_error=0.
    for frame,step in enumerate(steps[start:]):
        raw_frame=frame+start
        memory=np.asarray(step['communication_memory_bank'],dtype=np.float32)
        key=''.join(str(int(x>=.5)) for x in memory)
        guard=conditioning_stage_guard(key,step.get('staged_task_memory'))
        commands=recorded_staged_instructions(meta,step)
        if commands is None and step.get('staged_task_memory') is None:
            requires_flip=meta['face_assignment_oracle']['requires_flip']
            commands={a:('Hold your current pose without moving.' if requires_flip else
                f'{a.capitalize()} robot: the barcode face is already pointing upward. Do not approach or contact the box; hold the current pose.') for a in per_agent}
        if not isinstance(commands,dict) or set(commands)!=set(per_agent):raise ValueError('Missing staged instruction')
        for j,agent in enumerate(per_agent):
            state,_=split_communication_sample(step['obs_policy'],step['action'],memory,ready[raw_frame],agent)
            delta=recorded_joint_delta(step,agent)
            measured=np.asarray(step['agent_joint_positions_rad'][agent],dtype=np.float32)
            error=float(np.abs(measured+delta-recorded_joint_target(step,agent)).max())
            max_error=max(max_error,error)
            action=np.r_[delta,ready[raw_frame,j],guard].astype(np.float32)
            if memory[j]<.5:
                ready_counts[agent]['positive' if ready[raw_frame,j]>=.5 else 'negative']+=1
            per_agent[agent].append({'observation.state':state,'action':action,
                'timestamp':frame/50.,'frame_index':frame,'episode_index':index,'task':commands[agent]})
    if max_error>5e-7:raise ValueError('Joint delta does not reconstruct executed target')
    for agent,rows in per_agent.items():
        split_ready_training_chunk(np.stack([r['action'] for r in rows]),motion_action_dim=7)
        p=output/'intermediate'/agent/f'episode_{index:06d}.parquet'
        p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_parquet(p,index=False)
    # Decode sequentially from frame zero. OpenCV INTER_AREA matches the existing exporter.
    video_reports={}
    for camera in CAMERAS:
        filename=meta['videos'][camera]
        if Path(filename).name!=filename:raise ValueError('Unsafe raw video filename')
        source=path.parent/filename
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened():raise ValueError(f'Cannot decode {source}')
        dest=output/'cameras'/camera/f'episode_{index:06d}.mp4'
        dest.parent.mkdir(parents=True,exist_ok=True)
        encoded=0;decoded=0
        with av.open(str(dest),'w') as container:
            stream=container.add_stream('libx264',rate=50)
            stream.width=224;stream.height=224;stream.pix_fmt='yuv420p'
            stream.codec_context.thread_count=1
            stream.options={'crf':'18','preset':'fast'}
            while True:
                ok,bgr=cap.read()
                if not ok:break
                if decoded>=start and decoded<len(steps):
                    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    small=cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)
                    frame=av.VideoFrame.from_ndarray(small,format='rgb24')
                    for packet in stream.encode(frame):container.mux(packet)
                    encoded+=1
                decoded+=1
            for packet in stream.encode():container.mux(packet)
        cap.release()
        if decoded!=len(steps) or encoded!=count:
            raise ValueError(f'Camera and actions are not synchronized: {camera} {decoded}/{len(steps)}')
        with av.open(str(dest)) as c:
            if sum(1 for _ in c.decode(video=0))!=count:
                raise ValueError('Encoded video frame count mismatch')
        video_reports[camera]=dict(source=str(source),source_sha256=digest(source),
            video=str(dest),video_sha256=digest(dest),source_frames=decoded,retained_frames=encoded)
    return dict(episode_index=index,source=str(path),source_sha256=row['raw_sha256'],
        source_frame_start=start,source_frame_stop_exclusive=len(steps),frames=count,
        max_target_reconstruction_error_rad=max_error,ready_counts=ready_counts,videos=video_reports)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume_failed',action='store_true')
    args=parser.parse_args();configure()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import pandas as pd
    manifest=json.loads(inside(args.manifest).read_text());rows=validate_manifest(manifest)
    if manifest['barcode_mode_counts']!={'down':20,'side':15,'up':5} or manifest.get('alignment_required') is not False:
        raise ValueError('Wrong approved40 composition or motion contract')
    output=inside(args.output)
    if args.resume_failed:
        old=json.loads((output/'status.json').read_text())
        if old['stage']!='failed' or Path('/proc/'+str(old['pid'])).exists():
            raise ValueError('Resume only a terminal failed preparation')
        if json.loads((output/'accepted_manifest.json').read_text())!=manifest:
            raise ValueError('Resume manifest changed')
    else:
        output.mkdir(parents=True,exist_ok=False)
    write(output/'accepted_manifest.json',manifest)
    state=dict(stage='converting',pid=os.getpid(),physical_episodes=40,completed_episodes=0)
    write(output/'status.json',state)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records=[]
            for record in pool.map(episode,[(i,r,str(output)) for i,r in enumerate(rows)]):
                records.append(record)
                state['completed_episodes']=len(records);write(output/'status.json',state)
                write(output/'episode_audits'/f"{record['episode_index']:06d}.json",record)
                print(f"Converted {len(records)}/40",flush=True)
        agents={}
        for agent in ('north','south'):
            target=output/'delta/groot_v2'/agent
            (target/'meta').mkdir(parents=True)
            (target/'data/chunk-000').mkdir(parents=True)
            tasks={};episodes=[];all_state=[];all_action=[];global_index=0
            for rec in records:
                i=rec['episode_index']
                table=pd.read_parquet(output/'intermediate'/agent/f'episode_{i:06d}.parquet')
                for task in table['task']:
                    if task not in tasks:tasks[task]=len(tasks)
                indices=[tasks[t] for t in table.pop('task')]
                table['task_index']=np.asarray(indices,dtype=np.int64)
                table['annotation.human.action.task_description']=np.asarray(indices,dtype=np.int64)
                table['index']=np.arange(global_index,global_index+len(table),dtype=np.int64)
                global_index+=len(table)
                all_state.extend(table['observation.state']);all_action.extend(table['action'])
                table.to_parquet(target/'data/chunk-000'/f'episode_{i:06d}.parquet',index=False)
                episodes.append(dict(episode_index=i,length=len(table),
                    tasks=[list(tasks)[t] for t in dict.fromkeys(indices)]))
                for key,camera in {'own_wrist':agent+'_wrist_camera','external_north':'north_rear_camera','external_south':'south_rear_camera'}.items():
                    dest=target/'videos/chunk-000'/f'observation.images.{key}'/f'episode_{i:06d}.mp4'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.symlink_to(os.path.relpath(output/'cameras'/camera/f'episode_{i:06d}.mp4',dest.parent))
            features={'observation.state':dict(dtype='float32',shape=[11],names=[f'joint_{i}' for i in range(9)]+['north_READY','south_READY']),
                'action':dict(dtype='float32',shape=[9],names=[f'joint_{i}_drive_delta' for i in range(7)]+['READY','training_stage_guard'])}
            for key in ('timestamp','frame_index','episode_index','index','task_index','annotation.human.action.task_description'):
                features[key]=dict(dtype='float32' if key=='timestamp' else 'int64',shape=[1],names=None)
            for key in ('own_wrist','external_north','external_south'):
                features[f'observation.images.{key}']=dict(dtype='video',shape=[224,224,3],names=['height','width','channels'],
                    info={'video.fps':50.,'video.height':224,'video.width':224,'video.channels':3,'video.codec':'h264','video.pix_fmt':'yuv420p','video.is_depth_map':False,'has_audio':False})
            info=dict(codebase_version='v2.0',robot_type=f'flipboxes_franka_{agent}_joint_drive_delta',
                total_episodes=40,total_frames=global_index,total_tasks=len(tasks),total_videos=120,total_chunks=1,chunks_size=1000,
                fps=50.,splits={'train':'0:40'},data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
                video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',features=features)
            write(target/'meta/info.json',info)
            write(target/'meta/modality.json',groot_joint_delta_communication_modality())
            write(target/'meta/stats.json',{'observation.state':statistics(np.stack(all_state).astype(np.float64)),
                'action':statistics(np.stack(all_action).astype(np.float64))})
            jsonl(target/'meta/tasks.jsonl',[dict(task_index=i,task=t) for t,i in tasks.items()])
            jsonl(target/'meta/episodes.jsonl',episodes)
            counts={k:sum(r['ready_counts'][agent][k] for r in records) for k in ('positive','negative')}
            agents[agent]=dict(frames=global_index,dataset=str(target),physical_episodes=40,
                ready_positive_sample_weight=balanced_ready_positive_sample_weight(counts),ready_class_counts=counts,
                max_target_reconstruction_error_rad=max(r['max_target_reconstruction_error_rad'] for r in records))
        write(output/'delta/dataset_audit.json',dict(completed=True,physical_episodes=40,source_episodes=records,
            source_manifest_sha256=digest(output/'accepted_manifest.json'),agents=agents,
            action_representation=JOINT_DELTA_ACTION_REPRESENTATION,
            camera_conversion='sequential OpenCV decode and INTER_AREA 224 resize; encode each camera once; external views shared',
            source_and_target_frame_counts_verified=True))
        state.update(stage='completed',datasets=agents);write(output/'status.json',state)
    except BaseException:
        state.update(stage='failed',error=traceback.format_exc());write(output/'status.json',state);raise
if __name__=='__main__':main()
