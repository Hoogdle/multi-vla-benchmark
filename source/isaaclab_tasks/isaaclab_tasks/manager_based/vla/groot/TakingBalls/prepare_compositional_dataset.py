"""Materialize only training commands and recompute all statistics on that subset.

Run on the server. Existing verified 10Hz videos are hardlinked; no test episode,
test task vocabulary, or full-corpus normalization is copied into model metadata.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from compositional_split import read_split, validate_training_dataset
from convert_dataset import stats
from task_contract import AGENTS, TaskPlan, all_plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_dataset', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    split = read_split(args.split)
    old = json.loads((args.source_dataset/'manifest.json').read_text())
    if old.get('representation') != 'absolute_joint_10hz' or old.get('sample_stride') != 5:
        raise ValueError('requires the existing verified 10Hz joint dataset')
    if args.output.exists(): raise FileExistsError(args.output)
    selected = []
    counts = Counter()
    allowed = {row['command_id'] for row in split['partitions']['train']}
    for index, source in enumerate(old['source_episodes']):
        result = json.loads((Path(source)/'result.json').read_text())
        command = all_plans().index(TaskPlan.from_dict(result['plan']))
        if command in allowed:
            if not result.get('success') or result.get('controller') != 'physical_ik_expert':
                raise ValueError('source episode is not a successful teacher demonstration')
            selected.append((index, source, result))
            counts[command] += 1
    if set(counts) != allowed:
        raise ValueError(f'missing training commands: {sorted(allowed-set(counts))}')
    temporary = args.output.with_name(args.output.name+'.partial')
    temporary.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='takingballs_groot_dataset_v1', environment='TakingBalls_CenterStop',
                    representation='absolute_joint_10hz', sample_stride=5, fps=10, state_dim=13, action_dim=10,
                    physical_episodes=len(selected), command_coverage=len(counts), command_episode_counts=dict(counts),
                    source_episodes=[source for _,source,_ in selected], seeds=[r['spawn_seed'] for _,_,r in selected],
                    joint_label_source=old.get('joint_label_source', 'measured_future'),
                    joint_target_offset_steps=old.get('joint_target_offset_steps', 5),
                    joint_target_boundary=old.get('joint_target_boundary', 'final_observation_when_available_else_last_pre_action_state'),
                    terminal_observation_episodes=sum('final_joints' in r for _,_,r in selected),
                    agents={}, source_joint_dataset=str(args.source_dataset.resolve()),
                    source_joint_manifest_sha256=hashlib.sha256((args.source_dataset/'manifest.json').read_bytes()).hexdigest(),
                    compositional_split=dict(partition='train', normalization='training_partition_only',
                                             sha256=hashlib.sha256(args.split.read_bytes()).hexdigest(),
                                             path=str(args.split.resolve()), excluded_source_episodes=len(old['source_episodes'])-len(selected)))
    for agent in AGENTS:
        source_root, root = args.source_dataset/agent, temporary/agent
        (root/'meta').mkdir(parents=True)
        info = json.loads((source_root/'meta/info.json').read_text())
        if info['fps'] != 10: raise ValueError('incorrect frame rate')
        old_tasks = {row['task_index']:row['task'] for row in map(json.loads,(source_root/'meta/tasks.jsonl').read_text().splitlines())}
        tasks, episodes, episode_stats, states, actions = {}, [], [], [], []
        total = 0
        for new_index, (old_index, source, result) in enumerate(selected):
            relative = f'data/chunk-{old_index//1000:03d}/episode_{old_index:06d}.parquet'
            table = pq.read_table(source_root/relative)
            data = table.to_pydict()
            language = [old_tasks[i] for i in data['task_index']]
            expected_texts = {TaskPlan.from_dict(result['plan']).instruction(agent, button_authorized=b) for b in (False, True)}
            if not set(language) <= expected_texts:
                raise ValueError('source language does not match its recorded command')
            labels = []
            for text in language:
                if text not in tasks: tasks[text] = len(tasks)
                labels.append(tasks[text])
            n = len(labels)
            x, y = np.asarray(data['observation.state'],dtype=np.float32), np.asarray(data['action'],dtype=np.float32)
            if x.shape != (n,13) or y.shape != (n,10) or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('invalid numeric data')
            data.update(episode_index=[new_index]*n, index=list(range(total,total+n)),
                        task_index=labels, **{'annotation.human.action.task_description':labels})
            destination = root/f'data/chunk-{new_index//1000:03d}/episode_{new_index:06d}.parquet'
            destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pydict(data, schema=table.schema), destination)
            for camera in ('own_wrist','external_north','external_south'):
                old_video = source_root/f'videos/chunk-{old_index//1000:03d}/observation.images.{camera}/episode_{old_index:06d}.mp4'
                new_video = root/f'videos/chunk-{new_index//1000:03d}/observation.images.{camera}/episode_{new_index:06d}.mp4'
                with av.open(str(old_video)) as video:
                    if video.streams.video[0].frames != n:
                        raise ValueError('source video frame count differs from numeric labels')
                new_video.parent.mkdir(parents=True, exist_ok=True)
                os.link(old_video,new_video)
            episodes.append(dict(episode_index=new_index,length=n,tasks=list(dict.fromkeys(language))))
            episode_stats.append(dict(episode_index=new_index,stats={'observation.state':stats(x),'action':stats(y)}))
            states.append(x); actions.append(y); total += n
        info.update(total_episodes=len(selected), total_frames=total, total_tasks=len(tasks),
                    total_videos=3*len(selected),total_chunks=(len(selected)+999)//1000,
                    splits={'train':f'0:{len(selected)}'})
        for name,value in {'info':info,'stats':{'observation.state':stats(np.concatenate(states)),
                                               'action':stats(np.concatenate(actions))}}.items():
            (root/'meta'/f'{name}.json').write_text(json.dumps(value,indent=2))
        shutil.copyfile(source_root/'meta/modality.json',root/'meta/modality.json')
        for name,rows in {'episodes':episodes,'episodes_stats':episode_stats,
                          'tasks':[dict(task_index=i,task=text) for text,i in tasks.items()]}.items():
            (root/'meta'/f'{name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        manifest['agents'][agent] = dict(frames=total,tasks=len(tasks))
    (temporary/'manifest.json').write_text(json.dumps(manifest,indent=2))
    validate_training_dataset(temporary,args.split)
    temporary.rename(args.output)
    print(json.dumps({k:manifest[k] for k in ['physical_episodes','command_coverage','command_episode_counts','agents']}))


if __name__ == '__main__': main()
