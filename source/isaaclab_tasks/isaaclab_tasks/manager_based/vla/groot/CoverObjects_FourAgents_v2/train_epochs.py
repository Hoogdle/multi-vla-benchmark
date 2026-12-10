"""Official GR00T training for at most 15 epochs with physical-success early stop."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

from .paths import ALLOWED_GPUS, GROOT_REPO, artifact_path, configure_caches
from .task_contract import (ACTION_DIM, AGENTS, PHYSICAL_EARLY_STOP_SUCCESSES,
                            PHYSICAL_EVAL_MAX_TRIALS, TRAINING_EPOCHS, SOUTH, PHASES,
                            physical_early_stop_met)
from .dataset_contract import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--gpu", type=int, choices=ALLOWED_GPUS, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--preflight", action="store_true", help="Load the real model and evaluate one held-out batch without updates")
    parser.add_argument("--async-evaluation", action="store_true")
    parser.add_argument("--early-stop-receipt")
    parser.add_argument("--base-model-path", default="nvidia/GR00T-N1.5-3B",
                        help="Pretrained model or an existing motion checkpoint to continue from")
    parser.add_argument("--base-model-sha256",
                        help="Required immutable parent digest for a compact causal-DONE checkpoint")
    parser.add_argument("--causal-done-head", action="store_true",
                        help="Train class-balanced causal DONE BCE while preserving the 9 other actions")
    parser.add_argument("--queue-tag", help="Unique queue namespace for a correction attempt")
    parser.add_argument("--epochs", type=int, default=TRAINING_EPOCHS,
                        help="Continuation epochs; capped by the declared 15-epoch contract")
    parser.add_argument("--south-handoff-focus", action="store_true",
                        help="Oversample south object-transfer contact/lift rows without changing labels")
    args = parser.parse_args()
    configure_caches()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), NO_ALBUMENTATIONS_UPDATE="1",
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(GROOT_REPO))
    train_root, val_root, output = map(artifact_path, (args.dataset, args.validation, args.output))
    early_stop_receipt = artifact_path(args.early_stop_receipt) if args.early_stop_receipt else None
    training, training_digest = validate_dataset(train_root)
    validation, validation_digest = validate_dataset(val_root, training_root=train_root)
    if output.exists():
        raise FileExistsError(output)
    if min(args.batch_size, args.validation_batch_size) < 1:
        raise ValueError("Positive batch sizes required")
    if not 1 <= args.epochs <= TRAINING_EPOCHS:
        raise ValueError("Continuation epochs must be in [1, 15]")
    if args.south_handoff_focus and args.agent not in SOUTH:
        raise ValueError("Handoff-focused sampling is defined only for south agents")
    if args.causal_done_head and (args.base_model_sha256 is None
            or len(args.base_model_sha256) != 64
            or any(character not in "0123456789abcdef" for character in args.base_model_sha256)):
        parser.error("--causal-done-head requires a 64-character --base-model-sha256")
    import numpy as np
    import torch
    from .video_reader import install_groot_reader
    install_groot_reader()
    from transformers import TrainerCallback
    from transformers.trainer_utils import SaveStrategy
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.data.schema import EmbodimentTag
    from gr00t.experiment.runner import TrainRunner
    from gr00t.model.transforms import DefaultDataCollator
    if args.causal_done_head:
        from gr00t.model.gr00t_n1 import GR00T_N1_5
        from .done_data_config import CoverObjectsDoneDataConfig as SelectedDataConfig
        from .done_head_model import (causal_done_positive_weight,
                                      causal_done_sampling_weights,
                                      compact_done_checkpoint,
                                      install_from_pretrained_patch)
        done_positive_weight, done_label_audit = causal_done_positive_weight(train_root / args.agent)
        install_from_pretrained_patch(GR00T_N1_5, positive_weight=done_positive_weight)
        data_config_name = "CoverObjects_FourAgents_v2.done_data_config:CoverObjectsDoneDataConfig"
    else:
        from .data_config import CoverObjectsDataConfig as SelectedDataConfig
        done_positive_weight, done_label_audit = None, None
        data_config_name = "CoverObjects_FourAgents_v2.data_config:CoverObjectsDataConfig"
    from .experiment_split import epoch_schedule
    from .motion_evaluation import ReplayReferences, EpochMotionAudit
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each policy must see exactly its assigned GPU")
    references = ReplayReferences(
        val_root, validation, args.agent,
        causal_done_candidates=args.causal_done_head)
    seed = 42+AGENTS.index(args.agent)

    def physical_success():
        if early_stop_receipt is None or not early_stop_receipt.is_file():
            return None
        value = json.loads(early_stop_receipt.read_text())
        checkpoint = Path(value.get("checkpoints", {}).get(args.agent, ""))
        if (value.get("schema") != "coverobjects_physics_early_stop_v2"
                or value.get("backend") != "groot"
                or not physical_early_stop_met(value.get("successes", 0), value.get("trials_attempted", 0))
                or value.get("required_successes") != PHYSICAL_EARLY_STOP_SUCCESSES
                or value.get("maximum_trials") != PHYSICAL_EVAL_MAX_TRIALS
                or value.get("task_success_measured") is not True
                or not checkpoint.is_relative_to(output)):
            raise ValueError("Invalid GR00T physical-success early-stop receipt")
        return value
    spec = importlib.util.spec_from_file_location("coverobjects_official_groot_train", GROOT_REPO/"scripts/gr00t_finetune.py")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official; spec.loader.exec_module(official)

    class AuditedRunner(TrainRunner):
        def __init__(self, model, training_args, train_dataset, resume_from_checkpoint=False):
            training_args.max_steps = -1
            training_args.num_train_epochs = args.epochs
            training_args.save_strategy = SaveStrategy.EPOCH
            training_args.save_total_limit = args.epochs
            training_args.save_only_model = True
            training_args.dataloader_drop_last = False
            training_args.logging_nan_inf_filter = False
            training_args.seed = seed
            super().__init__(model, training_args, train_dataset, resume_from_checkpoint)
            trainable_names = [name for name, parameter in model.named_parameters()
                               if parameter.requires_grad]
            if args.causal_done_head and (not trainable_names
                    or any(not name.startswith("done_head.") for name in trainable_names)):
                raise RuntimeError(f"DONE correction exposed non-head trainable tensors: {trainable_names}")
            done_sampling_audit = None
            done_positive_indices = []
            if args.causal_done_head:
                from types import MethodType
                weights, done_sampling_audit = causal_done_sampling_weights(
                    train_root / args.agent, train_dataset.all_steps)
                done_positive_indices = done_sampling_audit.pop("positive_dataset_indices")
                trainer = self.trainer

                def causal_done_sampler(this):
                    generator = torch.Generator()
                    generator.manual_seed(seed)
                    return torch.utils.data.WeightedRandomSampler(
                        weights, num_samples=len(train_dataset), replacement=True,
                        generator=generator)

                trainer._get_train_sampler = MethodType(causal_done_sampler, trainer)
            self.done_positive_indices = done_positive_indices
            phase_focus_audit = None
            if args.south_handoff_focus:
                import pyarrow.parquet as pq
                info = json.loads((train_root / args.agent / "meta/info.json").read_text())
                entries = [json.loads(line) for line in
                           (train_root / args.agent / "meta/episodes.jsonl").read_text().splitlines()]
                focus_weights = {}
                weight_counts = {}
                phase_column = 9 + PHASES.index("object_transfer")
                for episode in entries:
                    episode_index = int(episode["episode_index"])
                    path = train_root / args.agent / info["data_path"].format(
                        episode_chunk=episode_index // info["chunks_size"], episode_index=episode_index)
                    states = np.asarray(pq.read_table(path, columns=["observation.state"])[
                                        "observation.state"].to_pylist(), np.float32)
                    active = states[:, phase_column] >= .5
                    active_indices = np.flatnonzero(active)
                    start = int(active_indices[0]) if len(active_indices) else len(states)
                    for frame in range(len(states)):
                        if not active[frame]:
                            weight = .5
                        elif frame - start < 1200:
                            weight = 4.0
                        else:
                            weight = 2.0
                        focus_weights[(episode_index, frame)] = weight
                        weight_counts[str(weight)] = weight_counts.get(str(weight), 0) + 1
                weights = torch.as_tensor([focus_weights[tuple(location)]
                                           for location in train_dataset.all_steps], dtype=torch.double)
                trainer = self.trainer
                from types import MethodType
                def south_handoff_sampler(this):
                    generator = torch.Generator(); generator.manual_seed(seed)
                    return torch.utils.data.WeightedRandomSampler(
                        weights, num_samples=len(train_dataset), replacement=True, generator=generator)
                trainer._get_train_sampler = MethodType(south_handoff_sampler, trainer)
                phase_focus_audit = dict(strategy="weighted_random_sampler",
                    purpose="south object contact/lift retention",
                    early_object_transfer_weight=4.0, later_object_transfer_weight=2.0,
                    inactive_hold_weight=.5, early_window_frames=1200,
                    source_rows=weight_counts, labels_and_action_contract_unchanged=True)
            plan = epoch_schedule(len(train_dataset), args.batch_size, epochs=args.epochs)
            if len(self.trainer.get_train_dataloader()) != plan["steps_per_epoch"]:
                raise RuntimeError("Training sampler does not cover exactly one complete epoch")
            config = SelectedDataConfig()
            val_dataset = LeRobotSingleDataset(dataset_path=val_root/args.agent,
                modality_configs=config.modality_config(), transforms=config.transform(),
                embodiment_tag=EmbodimentTag("new_embodiment"), video_backend="torchvision_av")
            val_dataset.set_transforms_metadata(train_dataset.metadata)
            val_dataset.transforms.eval()
            # Retain supervised labels without stochastic language augmentation.
            val_dataset.transforms.transforms[-1].training = True
            val_dataset.transforms.transforms[-1].language_dropout_prob = 0.
            if list(val_dataset.all_steps) != references.locations:
                raise RuntimeError("Validation loader ordering differs from original replay frames")
            self.validation_dataset = val_dataset
            (output/"epoch_contract.json").write_text(json.dumps(dict(plan,
                training_manifest_sha256=training_digest, validation_manifest_sha256=validation_digest,
                gpu=args.gpu, agent=args.agent, validation_frames=len(val_dataset), validation_episodes=8,
                evaluation="full teacher-forced native loss and physical motion audit", seed=seed,
                causal_done_head=args.causal_done_head,
                done_label_audit=done_label_audit,
                done_sampling_audit=done_sampling_audit,
                trainable_parameter_names=trainable_names,
                trainable_parameter_count=sum(parameter.numel() for parameter in model.parameters()
                                              if parameter.requires_grad),
                parent_motion_parameters_frozen=bool(args.causal_done_head),
                parent_model=args.base_model_path,
                parent_model_sha256=args.base_model_sha256,
                queue_tag=args.queue_tag, continuation_epochs=args.epochs,
                south_handoff_focus=phase_focus_audit), indent=2))
            trainer = self.trainer
            reports = []
            from .checkpoint_storage import acquire_checkpoint_lock, release_checkpoint_lock, prune_checkpoints
            original_save = trainer._save_checkpoint
            checkpoint_lock = None
            model_bytes = sum(p.numel()*p.element_size() for p in model.state_dict().values())

            def guarded_save(*positional, **keywords):
                nonlocal checkpoint_lock
                if not args.async_evaluation: prune_checkpoints(output)
                checkpoint_lock = acquire_checkpoint_lock(int(model_bytes*1.05))
                try: return original_save(*positional, **keywords)
                except BaseException:
                    release_checkpoint_lock(checkpoint_lock); checkpoint_lock = None
                    raise
            trainer._save_checkpoint = guarded_save

            class AuditCallback(TrainerCallback):
                def on_step_begin(self, arguments, state, control, **kwargs):
                    if physical_success() is not None:
                        control.should_training_stop = True
                        control.should_epoch_stop = True
                    return control

                def on_epoch_end(self, arguments, state, control, **kwargs):
                    if physical_success() is not None:
                        control.should_save = False
                        return control
                    epoch = int(round(state.epoch))
                    if abs(state.epoch-epoch) > 1e-7 or state.global_step != plan["evaluation_steps"][epoch-1]:
                        raise RuntimeError("Evaluation did not occur at a complete epoch boundary")
                    if args.async_evaluation:
                        control.should_save = True
                        return control
                    audit = EpochMotionAudit(references, agent=args.agent, epoch=epoch,
                        output=output/"evaluations"/f"epoch_{epoch:02d}",
                        training_digest=training_digest, validation_digest=validation_digest)
                    py_rng, np_rng = random.getstate(), np.random.get_state()
                    was_training = model.training
                    try:
                        with torch.random.fork_rng(devices=[0]), torch.inference_mode():
                            random.seed(seed+10000); np.random.seed(seed+10000); torch.manual_seed(seed+10000)
                            model.eval()
                            loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.validation_batch_size,
                                shuffle=False, drop_last=False, num_workers=0, collate_fn=DefaultDataCollator())
                            offset = 0
                            for batch in loader:
                                inputs = trainer._prepare_inputs(batch)
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    loss = model(inputs)["loss"]
                                    inference_inputs = {k: v for k, v in inputs.items()
                                        if k not in ("action", "action_mask", "has_real_action", "segmentation_target", "segmentation_target_mask")}
                                    model_prediction = model.get_action(inference_inputs)
                                    prediction = model_prediction["action_pred"]
                                physical = val_dataset.transforms.unapply({"action": prediction.float().cpu()})
                                physical = np.concatenate([np.asarray(physical[k]) for k in config.runtime_action_keys], axis=-1)
                                if args.causal_done_head:
                                    probability = model_prediction["done_probability"].float().cpu().numpy().reshape(-1)
                                    if physical.shape[1:] != (16, ACTION_DIM) or len(probability) != len(physical):
                                        raise ValueError("causal DONE inference shape mismatch")
                                    physical[:, :, 9] = 0.0
                                    physical[:, 0, 9] = probability
                                count = len(physical)
                                audit.add(references.locations[offset:offset+count], physical, native_loss=float(loss))
                                offset += count
                                if offset % (args.validation_batch_size*100) == 0:
                                    print(json.dumps(dict(epoch=epoch, validation_frames=offset, total=len(val_dataset))), flush=True)
                            reports.append(audit.finish())
                    finally:
                        random.setstate(py_rng); np.random.set_state(np_rng); model.train(was_training)
                    trainer.log({"validation/native_loss": reports[-1]["native_validation_loss"],
                                 "validation/balanced_ee_mae": reports[-1]["balanced_shape_ee_mae"],
                                 "validation/active_chunk4_ee_mae": reports[-1]["balanced_active_phase_ee_mae"],
                                 "validation/inactive_violating_frames": reports[-1]["inactive_violating_frames"]})
                    control.should_save = True
                    return control

                def on_save(self, arguments, state, control, **kwargs):
                    nonlocal checkpoint_lock
                    from .epoch_results import bind_epoch_checkpoint
                    from train_groot_official import synchronize_checkpoint_trainability_metadata
                    checkpoint = output/f"checkpoint-{state.global_step}"
                    try:
                        if args.causal_done_head:
                            compact_done_checkpoint(checkpoint, model,
                                parent_model=Path(args.base_model_path),
                                parent_sha256=args.base_model_sha256)
                        else:
                            synchronize_checkpoint_trainability_metadata(checkpoint)
                        if args.async_evaluation:
                            from .epoch_queue import enqueue_epoch
                            enqueue_epoch(backend='groot', agent=args.agent, epoch=int(round(state.epoch)),
                                checkpoint=checkpoint, training_output=output, dataset=train_root, validation=val_root,
                                training_digest=training_digest, validation_digest=validation_digest,
                                optimizer_step=state.global_step, total_steps=plan['total_steps'],
                                batch_size=args.batch_size, validation_batch_size=args.validation_batch_size,
                                causal_done_head=args.causal_done_head,
                                parent_model_sha256=args.base_model_sha256,
                                queue_tag=args.queue_tag)
                        else:
                            bind_epoch_checkpoint(output, reports[-1], checkpoint, state.global_step)
                            prune_checkpoints(output)
                    finally:
                        if checkpoint_lock is not None:
                            release_checkpoint_lock(checkpoint_lock); checkpoint_lock = None

                def on_log(self, arguments, state, control, logs=None, **kwargs):
                    if logs and any(key in logs and not np.isfinite(logs[key]) for key in ("loss", "grad_norm")):
                        raise ValueError("Nonfinite GR00T training loss or gradient")

            trainer.add_callback(AuditCallback())

        def train(self):
            if not args.preflight:
                # Epoch checkpoints already contain the model; avoid another full root copy.
                self.trainer.train(resume_from_checkpoint=False)
                self.trainer.save_state()
                success = physical_success()
                if success is not None:
                    (output / "physical_early_stop_observed.json").write_text(json.dumps(dict(
                        agent=args.agent, stopped=True, successful_epoch=success["epoch"],
                        optimizer_step=int(self.trainer.state.global_step), receipt=str(early_stop_receipt)), indent=2) + "\n")
                return
            dataset = self.validation_dataset
            # Exercise the requested training batch, including backward memory, before launching 15 epochs.
            indices = np.random.default_rng(seed).choice(len(self.train_dataset), args.batch_size, replace=False)
            if args.causal_done_head:
                # A uniformly selected batch can contain no one-frame pulse.
                # Force one real positive row so preflight proves DONE gradients.
                indices[0] = self.done_positive_indices[seed % len(self.done_positive_indices)]
            training_batch = DefaultDataCollator()([self.train_dataset[int(i)] for i in indices])
            self.trainer.model.train()
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                training_loss = self.trainer.model(self.trainer._prepare_inputs(training_batch))["loss"]
            done_targets = training_batch.get("done_target") if args.causal_done_head else None
            if args.causal_done_head and int((done_targets >= 0.5).sum()) < 1:
                raise RuntimeError("Causal DONE preflight batch did not contain the forced positive")
            if not torch.isfinite(training_loss): raise ValueError("Nonfinite preflight training loss")
            training_loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.trainer.model.parameters()):
                raise ValueError("Nonfinite preflight training gradient")
            peak = torch.cuda.max_memory_allocated()
            optimizer_bytes = 2*sum(p.numel()*p.element_size() for p in self.trainer.model.parameters() if p.requires_grad)
            if peak+optimizer_bytes+2*1024**3 > torch.cuda.get_device_properties(0).total_memory:
                raise RuntimeError("Training batch leaves insufficient space for Adam optimizer states")
            self.trainer.model.zero_grad(set_to_none=True)
            del training_batch, training_loss
            batch = DefaultDataCollator()([dataset[i] for i in range(min(args.validation_batch_size, len(dataset)))])
            inputs = self.trainer._prepare_inputs(batch)
            self.trainer.model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = self.trainer.model(inputs)["loss"]
                inference = {k: v for k, v in inputs.items()
                    if k not in ("action", "action_mask", "has_real_action", "segmentation_target", "segmentation_target_mask")}
                model_prediction = self.trainer.model.get_action(inference)
                prediction = model_prediction["action_pred"]
            physical = dataset.transforms.unapply({"action": prediction.float().cpu()})
            physical = np.concatenate([np.asarray(physical[k]) for k in SelectedDataConfig.runtime_action_keys], axis=-1)
            if args.causal_done_head:
                probability = model_prediction["done_probability"].float().cpu().numpy().reshape(-1)
                physical[:, :, 9] = 0.0
                physical[:, 0, 9] = probability
            if physical.shape[1:] != (16, ACTION_DIM) or not np.isfinite(physical).all() or not np.isfinite(float(loss)):
                raise ValueError("Official GR00T model forward/inference preflight failed")
            (output/"preflight.json").write_text(json.dumps(dict(passed=True, optimizer_updates=0,
                training_manifest_sha256=training_digest, validation_manifest_sha256=validation_digest,
                action_shape=list(physical.shape), native_loss=float(loss), task_success_measured=False,
                training_batch_size=args.batch_size, backward_pass_verified=True, backward_peak_bytes=peak,
                done_positive_rows_in_training_batch=(int((done_targets >= 0.5).sum())
                                                      if done_targets is not None else None),
                checkpoint_model_bytes=sum(p.numel()*p.element_size() for p in self.trainer.model.state_dict().values())), indent=2))

    official.TrainRunner = AuditedRunner
    official.main(official.ArgsConfig(dataset_path=[str(train_root/args.agent)], output_dir=str(output),
        data_config=data_config_name, base_model_path=args.base_model_path,
        batch_size=args.batch_size, num_gpus=1, max_steps=-1, report_to="tensorboard",
        dataloader_num_workers=4, dataloader_prefetch_factor=2, gradient_accumulation_steps=1,
        video_backend="torchvision_av",
        tune_llm=False, tune_visual=False, tune_projector=False, tune_diffusion_model=False))


if __name__ == "__main__": main()
