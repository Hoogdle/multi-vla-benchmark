"""Finite PI0.5 epochs with physical-success early stop and replay audits."""
import argparse
import dataclasses
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from .shared import paths, task_contract as task
from coverobjects_shared.dataset_contract import validate_dataset


def collate_numpy(samples):
    import numpy as np
    if isinstance(samples[0], dict):
        return {key: collate_numpy([sample[key] for sample in samples]) for key in samples[0]}
    return np.stack(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True, help="Prepared four-agent PI output root")
    parser.add_argument("--agent", choices=task.AGENTS, required=True)
    parser.add_argument("--gpu", type=int, choices=paths.ALLOWED_GPUS, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8,
                        help="Spawned PyAV decode workers per finite loader")
    parser.add_argument("--preflight", action="store_true", help="Check one training update and inference; discard diagnostic weights")
    parser.add_argument("--async-evaluation", action="store_true")
    parser.add_argument("--early-stop-receipt")
    args = parser.parse_args()
    print(json.dumps({"event": "pi05_startup", "stage": "arguments_parsed",
                      "agent": args.agent, "gpu": args.gpu}), flush=True)
    paths.configure_caches()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    # Orbax/TensorStore must be loaded before PyTorch and the PI vision stack
    # in the A100 environment.  Loading it after those libraries can terminate
    # the interpreter inside a native initializer without a Python traceback.
    from openpi.training import checkpoints
    print(json.dumps({"event": "pi05_startup", "stage": "openpi_checkpoints_imported",
                      "agent": args.agent}), flush=True)
    root, val_root, output = map(paths.artifact_path, (args.dataset, args.validation, args.output))
    early_stop_receipt = paths.artifact_path(args.early_stop_receipt) if args.early_stop_receipt else None
    training, training_digest = validate_dataset(root)
    validation, validation_digest = validate_dataset(val_root, training_root=root)
    print(json.dumps({"event": "pi05_startup", "stage": "datasets_validated",
                      "agent": args.agent}), flush=True)
    preparation = json.loads((output/f"{args.agent}_preparation.json").read_text())
    norm_file = paths.artifact_path(Path(preparation["normalization"])/"norm_stats.json")
    if (preparation["dataset_manifest_sha256"] != training_digest or preparation["agent"] != args.agent
            or hashlib.sha256(norm_file.read_bytes()).hexdigest() != preparation["norm_stats_sha256"]):
        raise ValueError("PI normalization is not bound to this training dataset")
    import numpy as np
    import torch
    import jax
    import jax.numpy as jnp
    print(json.dumps({"event": "pi05_startup", "stage": "jax_imported",
                      "agent": args.agent}), flush=True)
    from flax import nnx
    print(json.dumps({"event": "pi05_startup", "stage": "flax_imported",
                      "agent": args.agent}), flush=True)
    from openpi import transforms
    print(json.dumps({"event": "pi05_startup", "stage": "openpi_transforms_imported",
                      "agent": args.agent}), flush=True)
    from openpi.models import model as model_lib
    print(json.dumps({"event": "pi05_startup", "stage": "openpi_model_imported",
                      "agent": args.agent}), flush=True)
    from openpi.training import data_loader
    print(json.dumps({"event": "pi05_startup", "stage": "openpi_data_loader_imported",
                      "agent": args.agent}), flush=True)
    from openpi.training import sharding
    print(json.dumps({"event": "pi05_startup", "stage": "openpi_training_imported",
                      "agent": args.agent}), flush=True)
    from .base_config import make_train_config, dataset_repo_id
    print(json.dumps({"event": "pi05_startup", "stage": "base_config_imported",
                      "agent": args.agent}), flush=True)
    from coverobjects_shared.experiment_split import epoch_schedule
    from coverobjects_shared.motion_evaluation import ReplayReferences, EpochMotionAudit
    from coverobjects_shared.epoch_results import bind_epoch_checkpoint
    from coverobjects_shared.checkpoint_storage import acquire_checkpoint_lock, release_checkpoint_lock, prune_checkpoints
    print(json.dumps({"event": "pi05_startup", "stage": "training_modules_imported",
                      "agent": args.agent}), flush=True)
    if jax.device_count() != 1 or jax.devices()[0].platform != "gpu":
        raise RuntimeError("PI policy must see exactly its assigned CUDA device")
    jax.config.update("jax_compilation_cache_dir", os.environ["JAX_COMPILATION_CACHE_DIR"])
    references = ReplayReferences(val_root, validation, args.agent)
    train_frames = sum(json.loads(line)["length"] for line in (root/args.agent/"meta/episodes.jsonl").read_text().splitlines())
    plan = epoch_schedule(train_frames, args.batch_size)
    cfg = make_train_config(args.agent, output=output, steps=plan["total_steps"], batch_size=args.batch_size)
    cfg = dataclasses.replace(cfg, keep_period=1)
    train_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    val_config = dataclasses.replace(train_config, repo_id=dataset_repo_id(args.agent, validation=True))
    raw_train_dataset = data_loader.create_torch_dataset(train_config, 16, cfg.model)
    raw_val_dataset = data_loader.create_torch_dataset(val_config, 16, cfg.model)

    def force_pyav(dataset):
        """Use the installed PyAV/FFmpeg-8 stack instead of unavailable TorchCodec FFmpeg 4-7 libs."""
        current = dataset
        while current is not None:
            if hasattr(current, "video_backend"):
                current.video_backend = "pyav"
                return
            current = getattr(current, "_dataset", None)
        raise RuntimeError("Could not select a working decoder for the LeRobot dataset")

    force_pyav(raw_train_dataset)
    force_pyav(raw_val_dataset)
    print(json.dumps({"event": "pi05_startup", "stage": "video_backend_selected",
                      "backend": "pyav", "agent": args.agent}), flush=True)
    train_dataset = data_loader.transform_dataset(raw_train_dataset, train_config)
    val_dataset = data_loader.transform_dataset(raw_val_dataset, val_config)
    if len(train_dataset) != train_frames or len(val_dataset) != len(references.locations):
        raise ValueError("Official PI loader omitted episode frames")
    # Finite loaders include the final partial batch; no infinite/drop-last loop.
    if args.num_workers < 1:
        raise ValueError("CoverObjects video training requires parallel decode workers")
    # Match OpenPI's supported multiprocessing contract.  ``spawn`` avoids
    # forking the already initialized JAX runtime, while persistent workers
    # prevent paying process and PyAV initialization cost again each epoch.
    loader_kwargs = dict(
        num_workers=args.num_workers,
        multiprocessing_context="spawn",
        persistent_workers=True,
        prefetch_factor=2,
        worker_init_fn=data_loader._worker_init_fn,
        collate_fn=collate_numpy,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(cfg.seed), **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.validation_batch_size, shuffle=False,
        drop_last=False, **loader_kwargs)
    if len(train_loader) != plan["steps_per_epoch"]:
        raise ValueError("PI training epoch coverage mismatch")
    agent_output = output/args.agent

    def physical_success():
        if early_stop_receipt is None or not early_stop_receipt.is_file():
            return None
        value = json.loads(early_stop_receipt.read_text())
        checkpoint = Path(value.get("checkpoints", {}).get(args.agent, ""))
        if (value.get("schema") != "coverobjects_physics_early_stop_v2"
                or value.get("backend") != "pi05"
                or not task.physical_early_stop_met(value.get("successes", 0), value.get("trials_attempted", 0))
                or value.get("required_successes") != task.PHYSICAL_EARLY_STOP_SUCCESSES
                or value.get("maximum_trials") != task.PHYSICAL_EVAL_MAX_TRIALS
                or value.get("task_success_measured") is not True
                or not checkpoint.is_relative_to(agent_output)):
            raise ValueError("Invalid PI0.5 physical-success early-stop receipt")
        return value
    (agent_output/"epoch_contract.json").write_text(json.dumps(dict(plan, gpu=args.gpu, agent=args.agent,
        dataloader_workers=args.num_workers, video_backend="pyav", multiprocessing_context="spawn",
        training_manifest_sha256=training_digest, validation_manifest_sha256=validation_digest,
        validation_frames=len(val_dataset), validation_episodes=8, seed=cfg.seed,
        evaluation="full teacher-forced native loss and physical motion audit"), indent=2))
    spec = importlib.util.spec_from_file_location("coverobjects_official_pi_train", paths.OPENPI_REPO/"scripts/train.py")
    official = importlib.util.module_from_spec(spec); sys.modules[spec.name] = official; spec.loader.exec_module(official)
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_rng, init_rng = jax.random.split(jax.random.key(cfg.seed))
    state, state_sharding = official.init_train_state(cfg, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    checkpoint_bytes = sum(getattr(x, "nbytes", 0) for x in jax.tree.leaves(state))
    def masked_train_step(config, rng, train_state, batch):
        model = nnx.merge(train_state.model_def, train_state.params)
        model.train()
        observation, actions, phase_mask = batch

        def loss_fn(model, loss_rng, observation, actions, phase_mask):
            chunked = model.compute_loss(loss_rng, observation, actions, train=True)
            valid = phase_mask.astype(chunked.dtype)
            return jnp.sum(chunked * valid) / jnp.maximum(jnp.sum(valid), 1)

        step_rng = jax.random.fold_in(rng, train_state.step)
        diff_state = nnx.DiffState(0, config.trainable_filter)
        loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
            model, step_rng, observation, actions, phase_mask)
        params = train_state.params.filter(config.trainable_filter)
        updates, new_opt_state = train_state.tx.update(grads, train_state.opt_state, params)
        new_params = official.optax.apply_updates(params, updates)
        nnx.update(model, new_params)
        new_params = nnx.state(model)
        new_state = dataclasses.replace(train_state, step=train_state.step + 1,
                                        params=new_params, opt_state=new_opt_state)
        if train_state.ema_decay is not None:
            new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
                lambda old, new: train_state.ema_decay * old + (1 - train_state.ema_decay) * new,
                train_state.ema_params, new_params))
        return new_state, {"loss": loss, "grad_norm": official.optax.global_norm(grads)}

    update = jax.jit(functools.partial(masked_train_step, cfg),
        in_shardings=(replicated, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated), donate_argnums=(1,))

    @jax.jit
    def evaluate(params, rng, observation, targets, phase_mask):
        model = nnx.merge(state.model_def, params)
        model.eval()
        loss_rng, sample_rng = jax.random.split(rng)
        chunked = model.compute_loss(loss_rng, observation, targets, train=False)
        valid = phase_mask.astype(chunked.dtype)
        loss = jnp.sum(chunked * valid) / jnp.maximum(jnp.sum(valid), 1)
        # Ground-truth actions are provided only to compute_loss.
        prediction = model.sample_actions(sample_rng, observation, num_steps=10)
        return loss, prediction

    def batch_to_device(batch):
        return jax.device_put((model_lib.Observation.from_dict(batch), batch["actions"],
                               batch["action_phase_mask"]), data_sharding)

    class AssetsForCheckpoint:
        def data_config(self): return train_config

    unnormalize = transforms.Unnormalize({"actions": train_config.norm_stats["actions"]}, use_quantiles=train_config.use_quantile_norm)
    if args.preflight:
        with sharding.set_mesh(mesh):
            state, info = update(train_rng, state, batch_to_device(next(iter(train_loader))))
        jax.block_until_ready(state)
        if int(state.step) != 1 or not np.isfinite(float(info["loss"])):
            raise ValueError("PI batch-size preflight training update failed")
        observation, targets, phase_mask = batch_to_device(next(iter(val_loader)))
        with sharding.set_mesh(mesh):
            loss, prediction = evaluate(state.params, jax.random.key(cfg.seed+10000),
                                        observation, targets, phase_mask)
        physical = unnormalize({"actions": np.asarray(prediction)})["actions"][..., :task.ACTION_DIM]
        if physical.shape[1:] != (16, task.ACTION_DIM) or not np.isfinite(physical).all() or not np.isfinite(float(loss)):
            raise ValueError("Official PI model forward/inference preflight failed")
        (agent_output/"preflight.json").write_text(json.dumps(dict(passed=True, diagnostic_optimizer_updates=1,
            scheduled_training_updates=0, diagnostic_weights_discarded=True, training_batch_size=args.batch_size,
            training_manifest_sha256=training_digest, validation_manifest_sha256=validation_digest,
            action_shape=list(physical.shape), native_loss=float(loss), task_success_measured=False,
            checkpoint_model_bytes=int(checkpoint_bytes)), indent=2))
        return
    manager, _ = checkpoints.initialize_checkpoint_dir(cfg.checkpoint_dir, keep_period=1, overwrite=False, resume=False)
    try:
        stopped = False
        for epoch in range(1, task.TRAINING_EPOCHS+1):
            seen = 0
            for batch in train_loader:
                if physical_success() is not None:
                    stopped = True
                    break
                count = len(batch["actions"])
                with sharding.set_mesh(mesh):
                    state, info = update(train_rng, state, batch_to_device(batch))
                loss = float(info["loss"])
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite PI training loss")
                seen += count
                if int(state.step) % 100 == 0:
                    print(json.dumps(dict(epoch=epoch, step=int(state.step), training_frames=seen, loss=loss)), flush=True)
            if stopped:
                break
            if seen != train_frames or int(state.step) != plan["evaluation_steps"][epoch-1]:
                raise ValueError("PI epoch did not process every training frame exactly once")
            if not args.async_evaluation:
                audit = EpochMotionAudit(references, agent=args.agent, epoch=epoch,
                    output=agent_output/"evaluations"/f"epoch_{epoch:02d}",
                    training_digest=training_digest, validation_digest=validation_digest)
                offset = 0
                for batch_index, batch in enumerate(val_loader):
                    observation, targets, phase_mask = batch_to_device(batch)
                    with sharding.set_mesh(mesh):
                        loss, prediction = evaluate(state.params,
                            jax.random.fold_in(jax.random.key(cfg.seed+10000), batch_index),
                            observation, targets, phase_mask)
                    physical = unnormalize({"actions": np.asarray(prediction)})["actions"][..., :task.ACTION_DIM]
                    count = len(physical)
                    audit.add(references.locations[offset:offset+count], physical, native_loss=float(loss))
                    offset += count
                    if batch_index % 100 == 0:
                        print(json.dumps(dict(epoch=epoch, validation_frames=offset, total=len(val_dataset))), flush=True)
                report = audit.finish()
            save_step = int(state.step)-1
            def delete_checkpoint(path):
                manager.delete(int(path.name))
                manager.wait_until_finished()
            if not args.async_evaluation: prune_checkpoints(agent_output, delete=delete_checkpoint)
            lock = acquire_checkpoint_lock(int(checkpoint_bytes*1.1))
            try:
                checkpoints.save_state(manager, state, AssetsForCheckpoint(), save_step)
                manager.wait_until_finished()
                if args.async_evaluation:
                    from coverobjects_shared.epoch_queue import enqueue_epoch
                    enqueue_epoch(backend='pi05', agent=args.agent, epoch=epoch,
                        checkpoint=Path(cfg.checkpoint_dir)/str(save_step), training_output=agent_output,
                        dataset=root, validation=val_root, training_digest=training_digest, validation_digest=validation_digest,
                        optimizer_step=int(state.step), total_steps=plan['total_steps'], batch_size=args.batch_size,
                        validation_batch_size=args.validation_batch_size,
                        causal_done_head=False, joint_motion_done=True)
                else:
                    bind_epoch_checkpoint(agent_output, report, Path(cfg.checkpoint_dir)/str(save_step), int(state.step))
                    prune_checkpoints(agent_output, delete=delete_checkpoint)
            finally:
                release_checkpoint_lock(lock)
        success = physical_success()
        if success is not None:
            (agent_output / "physical_early_stop_observed.json").write_text(json.dumps(dict(
                agent=args.agent, stopped=True, successful_epoch=success["epoch"],
                optimizer_step=int(state.step), receipt=str(early_stop_receipt)), indent=2) + "\n")
    finally:
        manager.wait_until_finished()
        manager.close()


if __name__ == "__main__": main()
