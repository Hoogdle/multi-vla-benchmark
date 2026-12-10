"""Add new physical RGB labels to the fixed visual train split without altering development."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .train_coordinator_vlm_qwen import validate_training_samples


def merged_episode_counts(base, additional):
    # Historical visual-only bundles used num_physical_episodes for all source
    # episodes. New manifests distinguish visual sources from robot motions.
    physical = int(base.get('force_controlled_motion_episode_sources', base['num_physical_episodes']))
    physical += int(additional['num_physical_episodes'])
    visual = int(base.get('legacy_precontact_visual_only_episodes', 0))
    sources = len(base['sources']) + len(additional['sources'])
    if physical + visual != sources:
        raise ValueError('Physical and visual-only source counts do not account for every source episode')
    return dict(num_physical_episodes=physical, num_source_episodes=sources,
                force_controlled_motion_episode_sources=physical,
                newly_collected_physical_episodes=int(base.get('newly_collected_physical_episodes', 0))
                    + int(additional['num_physical_episodes']))


def export(base, additional, output):
    if output.exists():
        raise FileExistsError(output)
    original = json.loads((base/'qwen_sft.train.json').read_text())
    manifest = json.loads((base/'train.manifest.json').read_text())
    extra = json.loads((additional/'qwen_sft.json').read_text())
    extra_manifest = json.loads((additional/'manifest.json').read_text())
    counts = merged_episode_counts(manifest, extra_manifest)
    validate_training_samples(original, manifest)
    validate_training_samples(extra, extra_manifest)
    for key in ('approach_view_spec', 'completion_view_spec', 'image_preprocessing'):
        if manifest[key] != extra_manifest[key]:
            raise ValueError(f'Input contracts differ: {key}')
    old_hashes = {r.get('sha256', r.get('source_sha256')) for r in manifest['sources']}
    if any(r['sha256'] in old_hashes for r in extra_manifest['sources']):
        raise ValueError('Additional source already exists in the base training split')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name+'.tmp.', dir=output.parent))
    try:
        shutil.copytree(base, temp, dirs_exist_ok=True)
        for sample in extra:
            sample['id'] = 'belt.'+sample['id']
            images = []
            for source in sample['image']:
                destination = 'images/belt.'+Path(source).name
                shutil.copyfile(additional/source, temp/destination)
                images.append(destination)
            sample['image'] = images
        samples = original+extra
        if len({s['id'] for s in samples}) != len(samples):
            raise ValueError('Duplicate training sample identities')
        answers = [json.loads(s['conversations'][1]['value']) for s in samples]
        events = Counter('plan_completion' if a['schema']=='flipboxes_completion_v1' else 'plan_staged_approach' for a in answers)
        manifest.update(**counts,
            num_samples=len(samples), num_sft_samples=len(samples), event_counts=dict(events),
            completion_counts=dict(Counter(str(a['task_complete']).lower() for a in answers if 'task_complete' in a)),
            episode_count_semantics='num_physical_episodes counts motion sources; num_source_episodes also includes legacy visual-only sources',
            sources=manifest['sources']+extra_manifest['sources'],
            input_directories=manifest['input_directories']+extra_manifest['input_directories'],
            model_sample_image_sha256={s['id']: {p:hashlib.sha256((temp/p).read_bytes()).hexdigest() for p in s['image']} for s in samples},
            belt_addition=dict(base=str(base), additional=str(additional), new_training_examples=len(extra),
                original_train_samples=len(original), development_unchanged=True,
                additional_approach_source_resize=extra_manifest.get('approach_source_resize'),
                development_annotation_sha256=hashlib.sha256((base/'qwen_sft.development.json').read_bytes()).hexdigest()))
        validate_training_samples(samples, manifest)
        (temp/'qwen_sft.train.json').write_text(json.dumps(samples, indent=2)+'\n')
        (temp/'train.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if (temp/'qwen_sft.development.json').read_bytes() != (base/'qwen_sft.development.json').read_bytes():
            raise ValueError('Development split changed')
        temp.rename(output)
        return {k:manifest[k] for k in ('num_samples', 'event_counts', 'force_controlled_motion_episode_sources', 'legacy_precontact_visual_only_episodes')}
    except BaseException:
        shutil.rmtree(temp)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--additional', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.base.resolve(), args.additional.resolve(), args.output.resolve()), indent=2))
