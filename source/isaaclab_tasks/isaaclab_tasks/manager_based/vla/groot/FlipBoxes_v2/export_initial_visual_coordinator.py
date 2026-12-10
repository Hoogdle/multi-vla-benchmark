"""Reuse only verified pre-contact RGB from legacy episodes for v3 vision SFT.

Legacy actions and post-contact images never enter this dataset. Their assisted
motion is not a physical demonstration. Face labels are recomputed from the
recorded box and actual wrists, including neutral minimum-travel hidden grasps.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

from .convert_coordinator_vlm_to_qwen import barcode_evidence_from_record
from .staged_vlm_contract import CAMERAS, STAGED_APPROACH_PROMPT, staged_approach_label, serialize_staged_answer
from .train_coordinator_vlm_qwen import validate_training_samples


def initial_observation(demo):
    """Fail closed if the selected observation or its history includes contact."""
    rows = demo['steps']
    index = next((i for i, row in enumerate(rows) if row.get('camera_face_labels_event')), None)
    if index is None:
        raise ValueError('No initial camera event')
    row = rows[index]
    if row['camera_face_labels_event'] != 'approach':
        raise ValueError('First observation must be approach')
    for prior in rows[:index+1]:
        if prior['phase'] not in ('wait_box', 'settle'):
            raise ValueError('Observation history includes manipulation')
        forces = np.asarray(prior['pad_box_contact_forces_n'])
        if forces.shape != (2,) or not np.isfinite(forces).all() or np.abs(forces).max() > .01:
            raise ValueError('Observation history includes pad contact or invalid forces')
    if set(row['coordinator_camera_images']) != set(CAMERAS):
        raise ValueError('Missing synchronized initial RGB')
    for camera in CAMERAS:
        rgb = np.asarray(row['coordinator_camera_images'][camera])
        if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError('Legacy initial RGB must be native 224x224 uint8')
        truth = row['camera_face_labels'][camera]
        if (truth['image_width'], truth['image_height']) != (224, 224):
            raise ValueError('Projection and RGB sizes disagree')
        if any(not face.get('depth_occlusion_checked') for face in truth['faces'].values()
               if face.get('visible_in_camera') or face.get('visible_in_rgb')):
            raise ValueError('Need depth-checked initial visibility')
    return index, row


def export(raw_dir, physical_dataset, output):
    paths = sorted(raw_dir.glob('flip_demo_*.pt'))
    if len(paths) != 50:
        raise ValueError('This fixed development split requires the existing 50-source collection')
    if output.exists():
        raise FileExistsError(output)
    spec = importlib.util.spec_from_file_location('initial_visual_faces',
        Path(__file__).resolve().parents[3] / 'manipulation/FlipBoxes_v2/face_reasoning.py')
    faces = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = faces
    spec.loader.exec_module(faces)
    physical_manifest = json.loads((physical_dataset/'manifest.json').read_text())
    if physical_manifest['schema'] != 'flipboxes_staged_coordinator_dataset_v1' or physical_manifest['num_physical_episodes'] != 1:
        raise ValueError('Expected the separately verified one-episode physical dataset')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name+'.tmp.', dir=output.parent))
    (temp/'images').mkdir()
    records, samples, groups = {}, {}, defaultdict(list)
    try:
        for path in paths:
            demo = torch.load(path, map_location='cpu', weights_only=False)
            index, row = initial_observation(demo)
            old = demo['metadata']['face_assignment_oracle']['faces']
            half = [np.linalg.norm(np.asarray(old[a]['world_center'])-np.asarray(old[b]['world_center']))/2
                    for a, b in [('POS_X', 'NEG_X'), ('POS_Y_BARCODE', 'NEG_Y_OPPOSITE'), ('POS_Z', 'NEG_Z')]]
            assignment = faces.assign_task_faces(box_center_w=np.asarray(row['box_center_w']),
                box_quaternion_wxyz=np.asarray(row['box_root_state_w'])[3:7], half_extents_b=half,
                agent_reference_positions_w={a: np.asarray(p) for a,p in row['agent_controlled_positions_w'].items()},
                source='recorded_initial_pose_and_actual_wrists_training_only').as_dict()
            for camera in CAMERAS:
                for name, face in row['camera_face_labels'][camera]['faces'].items():
                    if face['visual_key'] != assignment['faces'][name]['visual_key']:
                        raise ValueError('Initial image projection and recomputed world keys disagree')
            evidence = barcode_evidence_from_record({'image_face_ground_truth': row['camera_face_labels']})
            answer = staged_approach_label(assignment, evidence)
            identity = 'legacy_initial.'+path.stem
            media = []
            for camera in CAMERAS:
                filename = f'images/{identity}.{camera}.png'
                Image.fromarray(np.asarray(row['coordinator_camera_images'][camera])).save(temp/filename)
                media.append(filename)
            samples[identity] = {'id': identity, 'image': media, 'conversations': [
                {'from': 'human', 'value': '\n'.join(f'Image {i+1}: {camera}\n<image>' for i,camera in enumerate(CAMERAS))+'\n\n'+STAGED_APPROACH_PROMPT},
                {'from': 'gpt', 'value': serialize_staged_answer(answer)}]}
            records[identity] = {'id': identity, 'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'frame_index': index, 'env_step': row['env_step'], 'event': 'plan_staged_approach',
                'scope': 'precontact_visual_supervision_only', 'motion_training_allowed': False,
                'history_phases': sorted({r['phase'] for r in demo['steps'][:index+1]}),
                'history_max_pad_force_n': max(float(np.abs(np.asarray(r['pad_box_contact_forces_n'])).max()) for r in demo['steps'][:index+1]),
                'assistant_json': answer, 'training_only_assignment': assignment,
                'images': media, 'sha256_model_png': {p: hashlib.sha256((temp/p).read_bytes()).hexdigest() for p in media}}
            groups[answer['barcode_status']].append(identity)
        if {k:len(v) for k,v in groups.items()} != {'side_visible':22, 'down_hidden':22, 'up':6}:
            raise ValueError('Source distribution differs from the fixed development split')
        # Fix the split by source order before any prediction: 18/18/4 train,
        # 4/4/2 development. Old full-model weights have seen all 50 images.
        development = {identity for status, count in [('side_visible',4), ('down_hidden',4), ('up',2)]
                       for identity in groups[status][-count:]}
        physical_samples = json.loads((physical_dataset/'qwen_sft.json').read_text())
        for sample in physical_samples:
            sample['id'] = 'physical.'+sample['id']
            renamed = []
            for name in sample['image']:
                destination = 'images/physical.'+Path(name).name
                shutil.copyfile(physical_dataset/name, temp/destination)
                renamed.append(destination)
            sample['image'] = renamed
        reports = {}
        for split in ('train', 'development'):
            selected = [identity for identity in samples if (identity in development) == (split == 'development')]
            values = [samples[i] for i in selected] + (physical_samples if split == 'train' else [])
            manifest = dict(physical_manifest)
            manifest.update(num_physical_episodes=len(selected)+(1 if split=='train' else 0),
                num_samples=len(values), num_sft_samples=len(values),
                dataset_scope='initial_visual_supervision_plus_separately_verified_physical_events',
                legacy_precontact_visual_only_episodes=len(selected),
                force_controlled_motion_episode_sources=1 if split=='train' else 0,
                newly_collected_physical_episodes=0,
                split=split, final_heldout_evaluation=False,
                old_full_model_has_seen_development_images=True,
                sources=[records[i] for i in selected]+(physical_manifest['sources'] if split=='train' else []),
                input_directories=[str(raw_dir),str(physical_dataset)],
                event_counts=dict(Counter('plan_staged_approach' if json.loads(s['conversations'][1]['value'])['schema'].endswith('v3') else 'plan_completion' for s in values)),
                completion_counts=physical_manifest['completion_counts'] if split=='train' else {},
                exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                face_reasoning_sha256=hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest())
            validate_training_samples(values, manifest)
            (temp/f'qwen_sft.{split}.json').write_text(json.dumps(values,indent=2)+'\n')
            (temp/f'{split}.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            reports[split] = {'samples':len(values), 'visual_only_legacy_sources':len(selected), 'events':manifest['event_counts']}
        (temp/'initial_records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records.values()))
        (temp/'export_summary.json').write_text(json.dumps(reports,indent=2)+'\n')
        temp.rename(output)
        return reports
    except BaseException:
        shutil.rmtree(temp)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw_dir',type=Path,required=True)
    parser.add_argument('--physical_dataset',type=Path,required=True)
    parser.add_argument('--output_dir',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.raw_dir.resolve(),args.physical_dataset.resolve(),args.output_dir.resolve()),indent=2))
