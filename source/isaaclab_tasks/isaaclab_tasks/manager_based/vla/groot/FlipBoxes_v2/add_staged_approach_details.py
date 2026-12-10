"""Derive fixed detail views without changing samples, labels, or data splits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from .staged_approach_input import DETAIL_VIEW_SPEC, approach_image_views, approach_model_prompt
from .staged_vlm_contract import CAMERAS, STAGED_APPROACH_PROMPT
from .train_coordinator_vlm_qwen import validate_training_samples


def export(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name+'.tmp.',dir=output.parent))
    try:
        shutil.copytree(source,temp,dirs_exist_ok=True)
        summary = {}
        for split in ('train','development'):
            annotation = source/f'qwen_sft.{split}.json'
            manifest_path = source/f'{split}.manifest.json'
            samples = json.loads(annotation.read_text())
            manifest = json.loads(manifest_path.read_text())
            validate_training_samples(samples,manifest)
            if 'approach_view_spec' in manifest:
                raise ValueError('Expected the original four-view source dataset')
            changed = 0
            for sample in samples:
                answer = json.loads(sample['conversations'][1]['value'])
                if answer['schema'] != 'flipboxes_vlm_approach_v3':
                    continue
                original = list(sample['image'])
                images = {c:Image.open(source/p).convert('RGB') for c,p in zip(CAMERAS,original)}
                paths, media = [], []
                for index,(label,image) in enumerate(approach_image_views(images,DETAIL_VIEW_SPEC)):
                    original_path = Path(original[index//2])
                    if index % 2:
                        path = original_path.with_stem(original_path.stem+'.approach_detail')
                        image.save(temp/path)
                    else:
                        path = original_path
                    paths.append(str(path))
                    media.append(label+'\n<image>')
                sample['image'] = paths
                sample['conversations'][0]['value'] = '\n'.join(media)+'\n\n'+approach_model_prompt(STAGED_APPROACH_PROMPT,DETAIL_VIEW_SPEC)
                changed += 1
            manifest.update(approach_view_spec=DETAIL_VIEW_SPEC,
                detail_derivation={'source_dataset':str(source),
                    'source_annotation_sha256':hashlib.sha256(annotation.read_bytes()).hexdigest(),
                    'source_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    'changed_approach_samples':changed,'new_episodes':0,
                    'sample_ids_answers_and_splits_preserved':True},
                model_sample_image_sha256={s['id']:{p:hashlib.sha256((temp/p).read_bytes()).hexdigest() for p in s['image']} for s in samples})
            validate_training_samples(samples,manifest)
            (temp/annotation.name).write_text(json.dumps(samples,indent=2)+'\n')
            (temp/manifest_path.name).write_text(json.dumps(manifest,indent=2)+'\n')
            summary[split]={'samples':len(samples),'approach_details_added':changed}
        (temp/'detail_derivation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        temp.rename(output)
        return summary
    except BaseException:
        shutil.rmtree(temp)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir',type=Path,required=True)
    parser.add_argument('--output_dir',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(export(args.input_dir.resolve(),args.output_dir.resolve()),indent=2))
