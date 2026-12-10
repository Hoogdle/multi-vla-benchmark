"""Compare old/new Qwen on the unchanged development split and separate new training images."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .external_vlm_planner import ExternalVlmPlannerClient
from .staged_vlm_contract import CAMERAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--endpoint', action='append', required=True, help='label=http://host:port')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    endpoints = dict(value.split('=', 1) for value in args.endpoint)
    clients = {name:ExternalVlmPlannerClient(url, timeout_s=120) for name,url in endpoints.items()}
    report = dict(stage='running', pid=os.getpid(), endpoints=endpoints, samples=[],
                  scope='Reused development conditions, plus explicitly separate new training images; not final heldout task success',
                  annotation_sha256={})
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2)+'\n')
        temp.replace(args.output)
    save()
    for split in ('development', 'train'):
        annotation = args.dataset/f'qwen_sft.{split}.json'
        report['annotation_sha256'][split] = hashlib.sha256(annotation.read_bytes()).hexdigest()
        for sample in json.loads(annotation.read_text()):
            truth = json.loads(sample['conversations'][1]['value'])
            if truth['schema'] != 'flipboxes_vlm_approach_v3' or (split=='train' and not sample['id'].startswith('belt.')):
                continue
            if len(sample['image']) != 8:
                raise ValueError('Expected fixed full/detail pairs')
            images = {}
            for camera, path in zip(CAMERAS, sample['image'][::2]):
                with Image.open(args.dataset/path) as image:
                    images[camera] = np.asarray(image.convert('RGB')).copy()
            row = dict(id=sample['id'], split=split, truth=truth, predictions={})
            report['samples'].append(row)
            for name, client in clients.items():
                response = client.plan_staged_approach(images)
                row['predictions'][name] = dict(response=response,
                    status_correct=response['barcode_status']==truth['barcode_status'],
                    plan_correct=all(response[k]==truth[k] for k in ('barcode_status', 'targets', 'visible_face_labels')),
                    exact_correct=response==truth)
                save()
    summary = defaultdict(dict)
    for split in ('development', 'train'):
        for name in clients:
            values = [s['predictions'][name] for s in report['samples'] if s['split']==split]
            summary[split][name] = dict(samples=len(values), **{key:sum(v[key] for v in values)
                for key in ('status_correct', 'plan_correct', 'exact_correct')})
    report.update(stage='completed', summary=dict(summary))
    save()
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
