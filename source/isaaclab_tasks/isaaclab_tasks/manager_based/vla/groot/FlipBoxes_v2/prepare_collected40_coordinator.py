"""Prepare Qwen RGB supervision from the same approved forty-demo snapshot."""
import argparse
import json
import os
from pathlib import Path
import traceback

from .prepare_collected40_dataset import digest, validate_manifest


def audit_development(base, merged):
    name = 'qwen_sft.development.json'
    if (base/name).read_bytes() != (merged/name).read_bytes():
        raise ValueError('Development annotations changed')
    development = json.loads((base/name).read_text())
    training = json.loads((merged/'qwen_sft.train.json').read_text())
    cache = {}
    def image_hash(root, relative):
        path = root/relative
        if path not in cache:
            cache[path] = digest(path)
        return cache[path]
    for sample in development:
        for image in sample['image']:
            if image_hash(base, image) != image_hash(merged, image):
                raise ValueError('Development image changed')
    development_inputs = {tuple(image_hash(merged, p) for p in s['image']) for s in development}
    training_inputs = {tuple(image_hash(merged, p) for p in s['image']) for s in training}
    if development_inputs & training_inputs:
        raise ValueError('Identical model image bundle occurs in training and development')
    return dict(development_samples=len(development), development_annotation_sha256=digest(base/name),
                development_images_unchanged=True, exact_image_bundle_overlap=0)


def validate_bundle_stage(status, rows, manifest_sha256, *, from_validated_raw=False):
    """Qwen needs approved raw links, not the independent GR00T video encoding."""
    if not from_validated_raw:
        if status.get('stage') != 'completed':
            raise ValueError('Robot dataset preparation has not completed')
        return
    # These phases begin only after the robot preparer verifies every original
    # and creates all raw links. Independently recheck hashes/audits below.
    if status.get('stage') not in {'convert_dual', 'convert_north', 'convert_south', 'delta_labels', 'completed'}:
        raise ValueError('Approved raw bundle is not ready for parallel Qwen export')
    if (status.get('physical_episodes') != len(rows) or
            status.get('source_manifest_sha256') != manifest_sha256):
        raise ValueError('Raw bundle status does not match the frozen manifest')


def prepare(bundle, base, output, *, from_validated_raw=False):
    manifest_path = bundle/'accepted_manifest.json'
    rows = validate_manifest(json.loads(manifest_path.read_text()))
    validate_bundle_stage(json.loads((bundle/'status.json').read_text()), rows,
                          digest(manifest_path), from_validated_raw=from_validated_raw)
    base_manifest = json.loads((base/'train.manifest.json').read_text())
    legacy_physical = int(base_manifest['force_controlled_motion_episode_sources'])
    if len(rows)+legacy_physical > 50:
        raise ValueError('Combined Qwen physical motion sources exceed fifty')
    directories = []
    for index, row in enumerate(rows):
        raw = Path(row['raw_file']).resolve()
        if digest(raw) != row['raw_sha256']:
            raise ValueError('Approved raw recording changed')
        audit = json.loads(Path(row['audit_file']).read_text())
        if (Path(audit['raw_file']).resolve() != raw or audit.get('robot_training_ready') is not True
                or audit.get('early_contact_before_both_ready_frames') != 0
                or audit.get('recording_schema_valid') is not True
                or audit.get('task_evidence', {}).get('passed') is not True):
            raise ValueError('Physical audit does not approve this recording')
        directory = bundle/'raw_links'/f'{index:06d}'
        if [p.resolve() for p in directory.glob('flip_demo_*.pt')] != [raw]:
            raise ValueError('Raw input directory differs from the approved episode')
        directories.append(directory)
    output.mkdir(parents=True, exist_ok=False)
    state = dict(stage='exporting', pid=os.getpid(), physical_episodes=len(rows),
                 source_manifest_sha256=digest(manifest_path),
                 parallel_to_robot_conversion=from_validated_raw)
    def save():
        temp = output/'status.tmp'
        temp.write_text(json.dumps(state, indent=2)+'\n'); temp.replace(output/'status.json')
    save()
    try:
        from .export_staged_coordinator_dataset import export as export_physical
        from .merge_belt_coordinator_training import export as merge_training
        physical = export_physical(directories[0], output/'physical',
            additional_input_dirs=directories[1:], approach_details=True)
        if (physical['num_physical_episodes'] != len(rows) or
                {s['sha256'] for s in physical['sources']} != {r['raw_sha256'] for r in rows}):
            raise ValueError('Qwen export changed the approved source set')
        state['stage'] = 'merging'; save()
        merge_training(base, output/'physical', output/'training')
        split = audit_development(base, output/'training')
        merged = json.loads((output/'training/train.manifest.json').read_text())
        if merged['num_physical_episodes'] != len(rows)+legacy_physical:
            raise ValueError('Merged physical source count is inconsistent')
        state.update(stage='completed', qwen_motion_sources=merged['num_physical_episodes'],
            visual_only_sources=merged['legacy_precontact_visual_only_episodes'],
            sft_samples=merged['num_sft_samples'], event_counts=merged['event_counts'],
            skipped_ambiguous_approach_examples=physical['skipped_ambiguous_approach_examples'],
            split_audit=split, training_directory=str(output/'training'),
            scope='Prepared RGB supervision; no Qwen training or model promotion performed')
        save()
        return state
    except BaseException:
        state.update(stage='failed', error=traceback.format_exc()); save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_bundle', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--from_validated_raw', action='store_true',
                        help='Export verified raw sources while independent GR00T conversion runs.')
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset_bundle.resolve(), args.base.resolve(), args.output.resolve(),
                             from_validated_raw=args.from_validated_raw), indent=2))
