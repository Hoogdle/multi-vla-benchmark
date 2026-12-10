"""Fifteen real GR00T dataset epochs, preserving every epoch for physical evaluation."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from .a100_paths import BASE, GROOT_BASE, GPU_ASSIGNMENTS, TASK, configure, inside

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agent', choices=('north','south'), required=True)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--prepare_only', action='store_true')
    parser.add_argument('--resume_from_checkpoint', type=Path)
    args = parser.parse_args()
    configure('groot', args.agent)
    if args.epochs != 15 or args.batch_size < 1:
        raise ValueError('The approved run is 15 epochs')
    bundle, output = inside(args.dataset_bundle), inside(args.output)
    from .prepare_collected40_dataset import digest, validate_manifest
    manifest = json.loads((bundle/'accepted_manifest.json').read_text())
    rows = validate_manifest(manifest)
    audit = json.loads((bundle/'delta/dataset_audit.json').read_text())
    if (json.loads((bundle/'status.json').read_text())['stage'] != 'completed'
            or manifest.get('alignment_required') is not False
            or manifest['barcode_mode_counts'] != {'down':20,'side':15,'up':5}
            or not audit['completed'] or audit['physical_episodes'] != 40
            or {r['raw_sha256'] for r in rows} != {r['source_sha256'] for r in audit['source_episodes']}):
        raise ValueError('Requires the completed direct-flip 20/15/5 bundle')
    for row in rows:
        if digest(inside(row['raw_file'])) != row['raw_sha256']:
            raise ValueError('Approved raw recording changed')
    dataset = bundle/'delta/groot_v2'/args.agent
    info = json.loads((dataset/'meta/info.json').read_text())
    report = audit['agents'][args.agent]
    if info['total_episodes'] != 40 or info['total_frames'] != report['frames'] or report['max_target_reconstruction_error_rad'] > 5e-7:
        raise ValueError('Dataset frame count or drive reconstruction mismatch')
    steps_per_epoch = math.ceil(info['total_frames']/args.batch_size)
    plan = dict(backend='groot', agent=args.agent, gpu=GPU_ASSIGNMENTS['groot'][args.agent],
        epochs=15, epoch_definition='one shuffled traversal of the complete dataset; last partial batch retained',
        batch_size=args.batch_size, frames=info['total_frames'], physical_episodes=40,
        barcode_mode_counts=manifest['barcode_mode_counts'], alignment_required=False,
        steps_per_epoch=steps_per_epoch, expected_steps=15*steps_per_epoch,
        base_model_path=str(GROOT_BASE), dataset_bundle=str(bundle),
        source_manifest_sha256=digest(bundle/'accepted_manifest.json'),
        evaluation='fresh live-VLM and shared-READY physical development rollout after each saved paired epoch',
        evaluation_results_available=False, controller_changes=False)
    if args.prepare_only:
        print(json.dumps(plan, indent=2)); return
    agent_output = output/args.agent
    resume_checkpoint = None
    if args.resume_from_checkpoint:
        resume_checkpoint = inside(args.resume_from_checkpoint)
        if resume_checkpoint.parent != agent_output:
            raise ValueError('Resume must use this exact agent output directory')
        saved_plan = json.loads((output/f'{args.agent}_training_plan.json').read_text())
        for key in ('backend','agent','epochs','batch_size','frames','steps_per_epoch','expected_steps',
                    'source_manifest_sha256','dataset_bundle'):
            if saved_plan.get(key) != plan.get(key):
                raise ValueError(f'Resume training contract changed: {key}')
        saved_state = json.loads((resume_checkpoint/'trainer_state.json').read_text())
        if saved_state['global_step'] != int(resume_checkpoint.name.removeprefix('checkpoint-')):
            raise ValueError('Resume checkpoint step mismatch')
        if saved_state['max_steps'] != plan['expected_steps']:
            raise ValueError('Resume must preserve the original 15-epoch schedule')
        for name in ('optimizer.pt','scheduler.pt','rng_state.pth'):
            if not (resume_checkpoint/name).is_file():
                raise ValueError(f'Resume checkpoint lacks {name}')
        shards = json.loads((resume_checkpoint/'model.safetensors.index.json').read_text())['weight_map']
        if not shards or not all((resume_checkpoint/name).is_file() for name in set(shards.values())):
            raise ValueError('Resume model checkpoint is incomplete')
        plan['resumed_from_checkpoint'] = str(resume_checkpoint)
    elif agent_output.exists():
        raise FileExistsError('Do not mix a new run with an existing agent checkpoint directory')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/f'{args.agent}_training_plan.json', plan)
    state = dict(stage='starting', pid=os.getpid(), agent=args.agent, gpu=plan['gpu'], completed_epochs=0)
    def status(**values):
        state.update(values); write_json(output/f'{args.agent}_status.json', state)
    status()
    try:
        import torch
        from transformers import TrainingArguments, TrainerCallback
        from gr00t.model.gr00t_n1 import GR00T_N1_5
        from .ready_head_model import install_from_pretrained_patch
        if torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0):
            raise RuntimeError('The assigned A100 must be the only visible CUDA device')
        install_from_pretrained_patch(GR00T_N1_5, positive_sample_weight=report['ready_positive_sample_weight'])
        script = BASE/'Isaac-GR00T/scripts/gr00t_finetune.py'
        spec = importlib.util.spec_from_file_location('flipboxes_official_epoch_train', script)
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official; spec.loader.exec_module(official)
        def epoch_arguments(**kw):
            kw.update(max_steps=-1, num_train_epochs=15, save_strategy='epoch',
                save_total_limit=None, seed=42 if args.agent=='north' else 43,
                dataloader_drop_last=False)
            return TrainingArguments(**kw)
        official.TrainingArguments = epoch_arguments
        original_runner = official.TrainRunner
        class EpochCallback(TrainerCallback):
            def on_train_begin(self, training_args, trainer_state, control, **kwargs):
                if trainer_state.max_steps != plan['expected_steps']:
                    raise ValueError('Actual HF epoch length differs from the audited dataset plan')
                status(stage='training', actual_total_steps=trainer_state.max_steps,
                    global_step=trainer_state.global_step,
                    completed_epochs=int(trainer_state.epoch or 0),
                    resumed_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
            def on_save(self, training_args, trainer_state, control, **kwargs):
                epoch = int(round(trainer_state.epoch))
                if not 1 <= epoch <= 15 or abs(trainer_state.epoch-epoch)>1e-5:
                    raise ValueError('Expected an actual completed epoch boundary')
                checkpoint = agent_output/f'checkpoint-{trainer_state.global_step}'
                saved = json.loads((checkpoint/'trainer_state.json').read_text())
                if saved['global_step'] != trainer_state.global_step:
                    raise ValueError('Incomplete checkpoint at epoch boundary')
                record = dict(backend='groot', agent=args.agent, epoch=epoch,
                    global_step=trainer_state.global_step, checkpoint=str(checkpoint),
                    training_plan=plan, evaluation_status='pending', completed_at=time.time())
                write_json(output/'epoch_requests'/f'epoch_{epoch:02d}_{args.agent}.json', record)
                status(stage='training', completed_epochs=epoch, global_step=trainer_state.global_step,
                    latest_checkpoint=str(checkpoint), evaluation_status='pending')
                from .epoch_evaluation_gate import await_evaluation
                await_evaluation(output,'groot',epoch,status)
        class EpochRunner(original_runner):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.trainer.add_callback(EpochCallback())
                if resume_checkpoint:
                    self.resume_from_checkpoint = str(resume_checkpoint)
        official.TrainRunner = EpochRunner
        config = official.ArgsConfig(dataset_path=[str(dataset)], output_dir=str(agent_output),
            data_config=f'FlipBoxes_v2.communication_data_config:FlipBoxes{args.agent.title()}JointDeltaCommunicationDataConfig',
            batch_size=args.batch_size, max_steps=-1, num_gpus=1, base_model_path=str(GROOT_BASE),
            tune_llm=False, tune_visual=False, tune_projector=True, tune_diffusion_model=True,
            learning_rate=1e-5, weight_decay=1e-5, warmup_ratio=.05,
            dataloader_num_workers=2, report_to='tensorboard', embodiment_tag='new_embodiment',
            video_backend='decord', resume=bool(resume_checkpoint))
        official.main(config)
        status(stage='completed', completed_epochs=15, evaluation_status='check_epoch_results_separately')
    except BaseException:
        status(stage='failed', error=traceback.format_exc()); raise
if __name__ == '__main__':
    main()
