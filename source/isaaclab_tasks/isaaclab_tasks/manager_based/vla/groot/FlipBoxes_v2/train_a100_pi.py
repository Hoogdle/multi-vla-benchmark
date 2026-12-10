"""Train PI0.5 for15 shuffled epochs on its assigned A100 and publish every epoch."""
import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from .a100_paths import BASE, PRETRAINED, GPU_ASSIGNMENTS, configure, inside
from .train_a100_groot import write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--agent',choices=('north','south'),required=True)
    parser.add_argument('--batch_size',type=int,default=16)
    parser.add_argument('--prepare_only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    configure('pi05',args.agent)
    os.environ.update(XLA_PYTHON_CLIENT_MEM_FRACTION='.85',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    # Reuse immutable, already copied tokenizer; keep all new caches within lde.
    token=Path(os.environ['OPENPI_DATA_HOME'])/'big_vision/paligemma_tokenizer.model'
    token.parent.mkdir(parents=True,exist_ok=True)
    if not token.exists():
        import shutil
        shutil.copy2(PRETRAINED/'openpi/big_vision/paligemma_tokenizer.model',token)
    if args.prepare_only:
        os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    bundle,output=inside(args.dataset_bundle),inside(args.output)
    from .prepare_collected40_dataset import validate_manifest,digest
    manifest=json.loads((bundle/'accepted_manifest.json').read_text())
    rows=validate_manifest(manifest)
    if (json.loads((bundle/'status.json').read_text())['stage']!='completed'
            or manifest['barcode_mode_counts']!={'down':20,'side':15,'up':5}
            or manifest.get('alignment_required') is not False):
        raise ValueError('Requires completed direct40 A100 dataset')
    for row in rows:
        if digest(inside(row['raw_file']))!=row['raw_sha256']:raise ValueError('Raw source changed')
    from .a100_pi import train_config,install_loader
    cfg,dataset=train_config(bundle,output,args.agent,args.batch_size)
    plan=dict(backend='pi05',agent=args.agent,gpu=GPU_ASSIGNMENTS['pi05'][args.agent],
        epochs=15,steps_per_epoch=cfg.save_interval,steps=cfg.num_train_steps,
        batch_size=args.batch_size,frames=len(dataset),physical_episodes=40,
        barcode_mode_counts=manifest['barcode_mode_counts'],alignment_required=False,
        source_manifest_sha256=digest(bundle/'accepted_manifest.json'),dataset_bundle=str(bundle),
        checkpoint_dir=str(cfg.checkpoint_dir),metadata=cfg.policy_metadata)
    if args.prepare_only:print(json.dumps(plan,indent=2));return
    output.mkdir(parents=True,exist_ok=True)
    plan_path=output/f'{args.agent}_training_plan.json'
    if args.resume:
        if not plan_path.exists() or not cfg.checkpoint_dir.exists():
            raise FileNotFoundError('PI resume requires the existing plan and checkpoint directory')
        saved_plan=json.loads(plan_path.read_text())
        for key in ('backend','agent','epochs','batch_size','frames','steps_per_epoch','steps',
                    'source_manifest_sha256','dataset_bundle'):
            if saved_plan.get(key)!=plan.get(key):
                raise ValueError(f'Resume training contract changed: {key}')
        cfg=dataclasses.replace(cfg,resume=True)
    elif plan_path.exists() or cfg.checkpoint_dir.exists():
        raise FileExistsError('Never silently reuse a prior PI candidate')
    write_json(plan_path,plan)
    state=dict(stage='starting',pid=os.getpid(),agent=args.agent,gpu=plan['gpu'],completed_epochs=0)
    def status(**values):
        state.update(values);write_json(output/f'{args.agent}_status.json',state)
    status()
    try:
        import jax
        if len(jax.devices())!=1 or 'A100' not in jax.devices()[0].device_kind:
            raise RuntimeError('The assigned A100 must be the only JAX device')
        install_loader(dataset)
        path=BASE/'openpi/scripts/train.py'
        source=path.read_text()
        old='if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:'
        if source.count(old)!=1:raise ValueError('Official PI checkpoint loop changed; inspect before patching')
        source=source.replace(old,'if (step + 1) % config.save_interval == 0 or step == config.num_train_steps - 1:')
        source=source.replace('_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)',
            '_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step + 1)')
        source=source.replace('str(epath.Path("~/.cache/jax").expanduser())',repr(os.environ['JAX_COMPILATION_CACHE_DIR']))
        module=type(sys)('flipboxes_pi_official_epoch_train');module.__file__=str(path)
        exec(compile(source,str(path),'exec'),module.__dict__)
        original_save=module._checkpoints.save_state
        def save_epoch(manager,train_state,loader,step):
            original_save(manager,train_state,loader,step)
            manager.wait_until_finished()
            if step % cfg.save_interval:raise ValueError('PI save is not at an epoch boundary')
            epoch=step//cfg.save_interval
            checkpoint=Path(cfg.checkpoint_dir)/str(step)
            metadata=json.loads((checkpoint/'_CHECKPOINT_METADATA').read_text())
            if not metadata.get('commit_timestamp_nsecs'):raise ValueError('PI checkpoint is not committed')
            # Our loader normalizes directly. Save the exact training quantiles explicitly.
            write_json(checkpoint/'flipboxes_normalization.json',dataset.stats)
            write_json(output/'epoch_requests'/f'epoch_{epoch:02d}_{args.agent}.json',
                dict(backend='pi05',agent=args.agent,epoch=epoch,global_step=step,checkpoint=str(checkpoint),
                    training_plan=plan,evaluation_status='pending',completed_at=time.time()))
            status(stage='training',completed_epochs=epoch,global_step=step,latest_checkpoint=str(checkpoint),
                evaluation_status='pending')
            from .epoch_evaluation_gate import await_evaluation
            await_evaluation(output,'pi05',epoch,status)
        module._checkpoints.save_state=save_epoch
        status(stage='training');module.main(cfg)
        status(stage='completed',completed_epochs=15,evaluation_status='check_epoch_results_separately')
    except BaseException:
        status(stage='failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
