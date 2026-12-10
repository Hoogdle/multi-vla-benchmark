"""Train TakingBalls GR00T agents from a full matrix or declared training split."""

from mavla_paths import resolve_path as _mavla_path
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 3, 4), default=0)
    parser.add_argument("--parallel_gpus", type=int, nargs=2, choices=(0, 3, 4),
                        help="Train north and south concurrently on these distinct GPUs, in that order")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--memory_limit_gib", type=float,
                        help="CUDA allocator bound; requires entry-balanced training")
    parser.add_argument("--disable_optimizer_foreach", action="store_true")
    parser.add_argument("--max_steps", type=int, help="Explicit optimizer-step budget per agent; overrides epochs")
    parser.add_argument("--save_every_epoch", action="store_true",
                        help="Save one checkpoint per exact dataset epoch")
    parser.add_argument("--official_repo", type=Path, default=Path(_mavla_path('groot', '')))
    parser.add_argument("--official_python", type=Path, default=Path(_mavla_path('groot_python', '')))
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--diagnostic_partial_matrix", action="store_true",
                        help="Intermediate learning diagnostic; writes diagnostic_complete.json, never a final training marker")
    parser.add_argument("--initialize_from_run", type=Path,
                        help="Warm-start the matching agents on the identical dataset; optimizer/schedule restart")
    parser.add_argument("--fixed_normalization_audit", type=Path,
                        help="Explicit changed-data warm start: require an audited fixed-normalization view")
    parser.add_argument("--done_publication_augmentation", action="store_true",
                        help="Joint-policy training only: withhold own done acknowledgment in verified stationary done examples")
    parser.add_argument("--phase_balanced_sampling", action="store_true",
                        help="Joint-policy training only: sample original descend/grasp/lift frames more often")
    parser.add_argument("--entry_sampling_fraction", type=float, default=0.,
                        help="Additional sampling mass on original unowned access-positive frames; requires temporal phase sampling")
    parser.add_argument("--compositional_split", type=Path,
                        help="Train only declared training combinations, initialized from original GR00T")
    args = parser.parse_args()
    if args.parallel_gpus and len(set(args.parallel_gpus)) != 2:
        parser.error("parallel training requires a separate GPU for each agent")
    if args.gradient_accumulation_steps <= 0:
        parser.error("positive gradient accumulation required")
    if args.memory_limit_gib is not None and (
            not math.isfinite(args.memory_limit_gib) or args.memory_limit_gib <= 0
            or not args.entry_sampling_fraction or args.parallel_gpus):
        parser.error("memory bound requires positive finite capacity and sequential entry-balanced training")
    if args.disable_optimizer_foreach and args.memory_limit_gib is None:
        parser.error("optimizer foreach override requires the memory wrapper")
    agent_gpus = dict(zip(("north", "south"), args.parallel_gpus or (args.gpu, args.gpu)))
    manifest = json.loads((args.dataset/"manifest.json").read_text())
    temporal_sampling = manifest.get("temporal_sampling")
    if not 0 <= args.entry_sampling_fraction < .5:
        raise ValueError("entry sampling fraction must be in [0, .5)")
    if args.entry_sampling_fraction and not (temporal_sampling and args.phase_balanced_sampling):
        raise ValueError("entry sampling requires the temporal dataset and phase-balanced sampling")
    if temporal_sampling:
        ready = json.loads((args.dataset.parent/"dataset_ready.json").read_text())
        if (ready.get("stage") != "dataset_ready" or Path(ready["dataset"]).resolve() != args.dataset.resolve()
                or ready.get("manifest_sha256") != hashlib.sha256((args.dataset/"manifest.json").read_bytes()).hexdigest()):
            raise ValueError("temporal dataset requires verified numeric, video and sampler audits")
        for name in ("numeric_audit.json", "video_audit.json", "phase_sampler_preflight.json"):
            path = args.dataset.parent/name
            if (hashlib.sha256(path.read_bytes()).hexdigest() != ready["audits"].get(name)
                    or json.loads(path.read_text()).get("passed") is not True):
                raise ValueError(f"temporal dataset audit changed: {name}")
    if manifest.get("compositional_split") and not args.compositional_split:
        raise ValueError("split-tagged datasets require --compositional_split")
    composition = None
    if args.compositional_split:
        if args.initialize_from_run or args.fixed_normalization_audit or args.diagnostic_partial_matrix:
            raise ValueError("compositional training starts from original pretrained GR00T; prior task checkpoints are forbidden")
        from compositional_split import validate_training_dataset
        validate_training_dataset(args.dataset, args.compositional_split)
        audit_path = args.dataset/"audit.json"
        audit = json.loads(audit_path.read_text())
        if (audit.get("passed") is not True or audit.get("manifest_sha256") !=
                hashlib.sha256((args.dataset/"manifest.json").read_bytes()).hexdigest()):
            raise ValueError("compositional dataset requires a matching official-loader audit")
        composition = dict(path=str(args.compositional_split.resolve()),
            sha256=hashlib.sha256(args.compositional_split.read_bytes()).hexdigest(),
            initialization="original_pretrained_GR00T_only", normalization="training_partition_only")
    representation = manifest.get("representation", "cartesian")
    if representation not in {"cartesian", "absolute_joint_10hz", "relative_joint_10hz"}:
        raise ValueError("unknown TakingBalls action representation")
    expected_action_dim = 9 if representation == "cartesian" else 10
    data_config = "TakingBallsJointDataConfig" if representation == "absolute_joint_10hz" else "TakingBallsDataConfig"
    inference_config = ("TakingBalls.data_config_delta:TakingBallsJointDeltaDataConfig"
                        if representation == "relative_joint_10hz" else f"TakingBalls.data_config:{data_config}")
    if representation == "relative_joint_10hz":
        audit = json.loads((args.dataset/"audit.json").read_text())
        if (audit.get("passed") is not True or audit.get("manifest_sha256") !=
                hashlib.sha256((args.dataset/"manifest.json").read_bytes()).hexdigest()
                or Path(audit["dataset"]).resolve() != args.dataset.resolve()):
            raise ValueError("joint increments require a matching official-loader audit")
        if args.initialize_from_run or args.fixed_normalization_audit:
            raise ValueError("joint increment candidate starts from the base model with its own statistics")
    if args.done_publication_augmentation and representation != "absolute_joint_10hz":
        raise ValueError("pending-done augmentation requires the joint representation")
    if args.phase_balanced_sampling and representation != "absolute_joint_10hz":
        raise ValueError("phase sampling requires the joint representation")
    fixed_role_final = (representation == "cartesian" and manifest.get("physical_episodes") == 40
                        and manifest.get("command_coverage") == 3
                        and manifest.get("action_space") ==
                        "[delta_x, delta_y, delta_z, rx, ry, rz, gripper, access, done]"
                        and manifest.get("vlm_outputs_in_training_language") is False)
    if ((manifest["command_coverage"] != 50 and not args.diagnostic_partial_matrix and not composition
         and not fixed_role_final)
            or manifest["state_dim"] != 13 or manifest["action_dim"] != expected_action_dim
            or manifest.get("environment") != "TakingBalls_CenterStop"):
        raise ValueError("a full, matching TakingBalls dataset is required")
    if args.epochs <= 0 or args.batch_size <= 0 or args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("positive epochs and batch size required")
    if args.output.exists():
        raise FileExistsError(args.output)
    initialization = None
    normalization_reference = None
    if args.fixed_normalization_audit and not args.initialize_from_run:
        raise ValueError("fixed-normalization warm start requires an initial model")
    if args.initialize_from_run:
        marker = "diagnostic_complete.json" if args.diagnostic_partial_matrix else "training_complete.json"
        initialization = json.loads((args.initialize_from_run/marker).read_text())
        dataset_hash = hashlib.sha256((args.dataset/"manifest.json").read_bytes()).hexdigest()
        if initialization["dataset_manifest_sha256"] != dataset_hash:
            if not args.fixed_normalization_audit:
                raise ValueError("warm-start requires identical dataset normalization and provenance")
            from fixed_normalization import verify_warm_start
            normalization_reference = verify_warm_start(args.dataset, initialization, args.fixed_normalization_audit)
        for item in initialization["schedule"]:
            checkpoint = Path(initialization["checkpoints"][item["agent"]])
            if json.loads((checkpoint/"trainer_state.json").read_text())["global_step"] != item["steps"]:
                raise ValueError("initial checkpoint step mismatch")
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from train_groot_official import synchronize_checkpoint_trainability_metadata, materialize_final_inference_checkpoint
    schedule = []
    for agent in ("north", "south"):
        training_config = (f"TakingBalls.memory_training_config:TakingBallsJoint{agent.capitalize()}MemoryDataConfig"
                           if args.done_publication_augmentation else inference_config)
        info = json.loads((args.dataset/agent/"meta/info.json").read_text())
        effective_batch = args.batch_size*args.gradient_accumulation_steps
        steps_per_epoch = math.ceil(info["total_frames"]/effective_batch)
        steps = args.max_steps or steps_per_epoch*args.epochs
        save_steps = steps_per_epoch if args.save_every_epoch else steps
        base_model = initialization["checkpoints"][agent] if initialization else "nvidia/GR00T-N1.5-3B"
        command = [str(args.official_python), str(args.official_repo/"scripts/gr00t_finetune.py"),
            "--dataset-path", str((args.dataset/agent).resolve()), "--output-dir", str((args.output/agent).resolve()),
            "--data-config", training_config, "--batch-size", str(args.batch_size),
            "--max-steps", str(steps), "--save-steps", str(save_steps), "--num-gpus", "1",
            "--base-model-path", base_model, "--no-tune-llm", "--no-tune-visual",
            "--tune-projector", "--tune-diffusion-model", "--learning-rate", "0.0001", "--weight-decay", "0.00001",
            "--warmup-ratio", "0.05", "--dataloader-num-workers", "4", "--report-to", "tensorboard",
            "--embodiment-tag", "new_embodiment", "--video-backend", "decord", "--no-resume"]
        if args.gradient_accumulation_steps != 1:
            command += ["--gradient-accumulation-steps", str(args.gradient_accumulation_steps)]
        if args.phase_balanced_sampling:
            sampler_script = "finetune_temporal_balanced.py" if temporal_sampling else "finetune_phase_balanced.py"
            if args.entry_sampling_fraction:
                sampler_script = "finetune_entry_balanced.py"
            command = [command[0], str(Path(__file__).parent/sampler_script),
                       "--official_script", command[1], "--critical_fraction", "0.5", *command[2:]]
            if args.entry_sampling_fraction:
                command += ["--entry_fraction", str(args.entry_sampling_fraction)]
        if args.memory_limit_gib is not None:
            command[1] = str(Path(__file__).parent/'finetune_memory_bounded.py')
            command += ['--memory_limit_gib', str(args.memory_limit_gib)]
            if args.disable_optimizer_foreach:
                command += ['--disable_optimizer_foreach']
        schedule.append({"agent": agent, "steps": steps, "steps_per_epoch": steps_per_epoch,
                         "save_steps": save_steps, "gpu": agent_gpus[agent], "command": command})
    print(json.dumps(schedule, indent=2))
    if args.dry_run:
        return
    args.output.mkdir(parents=True)
    (args.output/"schedule.json").write_text(json.dumps(schedule, indent=2))
    execution = dict(micro_batch=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
        effective_batch_per_agent=args.batch_size*args.gradient_accumulation_steps,
        memory_limit_gib=args.memory_limit_gib,
        optimizer_foreach=False if args.disable_optimizer_foreach else None,
        cuda_allocator_config='expandable_segments:True' if args.memory_limit_gib is not None else None,
        source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                       for name in ('train.py', *(['finetune_memory_bounded.py'] if args.memory_limit_gib is not None else []))})
    (args.output/'execution.json').write_text(json.dumps(execution, indent=2))
    augmentation = None
    sampling = None
    if args.phase_balanced_sampling:
        sampler_sources = (("temporal_phase_sampling.py", "finetune_temporal_balanced.py", "temporal_sampling.py")
                           if temporal_sampling else ("phase_sampling.py", "finetune_phase_balanced.py"))
        if args.entry_sampling_fraction:
            sampler_sources = ("temporal_phase_sampling.py", "temporal_sampling.py",
                               "temporal_entry_sampling.py", "finetune_entry_balanced.py")
        sampling = {"name": "phase_sampling_temporal" if temporal_sampling else "phase_sampling", "critical_fraction": .5,
            "critical_phases": ["descend", "grasp", "lift"],
            "observation_or_target_modified": False, "inference_enabled": False,
            "source_sha256": {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                              for name in sampler_sources}}
        if args.entry_sampling_fraction:
            sampling.update(name="phase_and_entry_sampling_temporal", entry_fraction=args.entry_sampling_fraction,
                uniform_fraction=.5-args.entry_sampling_fraction,
                entry_definition="both_busy_bits_zero_and_current_recorded_access_target_one")
        (args.output/"sampling.json").write_text(json.dumps(sampling, indent=2))
    if args.done_publication_augmentation:
        augmentation = {"name": "pending_done_publication", "probability": .5,
            "synthetic_communication_state": True, "physical_targets_modified": False,
            "inference_enabled": False,
            "source_sha256": {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                              for name in ("done_publication.py", "memory_training_config.py")}}
        (args.output/"augmentation.json").write_text(json.dumps(augmentation, indent=2))
    if initialization:
        (args.output/"initialization.json").write_text(json.dumps({"source_run": str(args.initialize_from_run.resolve()),
            "optimizer_resumed": False, "source_training": initialization,
            "normalization_reference": normalization_reference}, indent=2))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), NO_ALBUMENTATIONS_UPDATE="1",
               PYTHONPATH=os.pathsep.join((str(args.official_repo.resolve()), str(root))))
    if args.memory_limit_gib is not None:
        env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    checkpoints = {}

    def finalize(item):
        agent_root = args.output/item["agent"]
        synchronize_checkpoint_trainability_metadata(agent_root)
        checkpoint = materialize_final_inference_checkpoint(agent_root, expected_step=item["steps"], require_ready_head=False)
        synchronize_checkpoint_trainability_metadata(checkpoint)
        state = json.loads((checkpoint/"trainer_state.json").read_text())
        index = checkpoint/"model.safetensors.index.json"
        weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if (state["global_step"] != item["steps"] or any(not (checkpoint/name).is_file() for name in weights)
                or not (checkpoint/"experiment_cfg/metadata.json").is_file()):
            raise RuntimeError("final training checkpoint is incomplete")
        checkpoints[item["agent"]] = str(checkpoint.resolve())

    if args.parallel_gpus:
        processes = []
        with ExitStack() as stack:
            try:
                for item in schedule:
                    log = stack.enter_context((args.output/f"{item['agent']}.log").open("w"))
                    process = subprocess.Popen(item["command"], cwd=root,
                        env=dict(env, CUDA_VISIBLE_DEVICES=str(item['gpu'])),
                        stdout=log, stderr=subprocess.STDOUT)
                    processes.append((item, process))
                    (args.output/'training_processes.json').write_text(json.dumps([
                        dict(agent=row['agent'], gpu=row['gpu'], pid=proc.pid, command=row['command'])
                        for row, proc in processes], indent=2))
                pending = list(processes)
                while pending:
                    for item, process in list(pending):
                        code = process.poll()
                        if code is None:
                            continue
                        if code:
                            raise subprocess.CalledProcessError(code, item['command'])
                        finalize(item)
                        pending.remove((item, process))
                    if pending:
                        time.sleep(1)
            finally:
                # Only stop children owned by this invocation if a peer failed
                # or checkpoint finalization raised; preserve their artifacts.
                for _, process in processes:
                    if process.poll() is None:
                        process.terminate()
                for _, process in processes:
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    else:
        for item in schedule:
            # Recheck for South too: other workloads may have changed during North training.
            ready = 0
            while args.memory_limit_gib is not None and ready < 3:
                free = int(subprocess.check_output(['nvidia-smi', f'--id={item["gpu"]}',
                    '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())/1024
                ready = ready+1 if free >= args.memory_limit_gib+2 else 0
                (args.output/'capacity.json').write_text(json.dumps(dict(agent=item['agent'], gpu=item['gpu'],
                    free_gib=free, required_free_gib=args.memory_limit_gib+2, consecutive_ready_checks=ready,
                    time=time.time())))
                if ready < 3:
                    time.sleep(10)
            with (args.output/f"{item['agent']}.log").open("w") as log:
                process = subprocess.Popen(item['command'], cwd=root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT)
                (args.output/'training_processes.json').write_text(json.dumps([dict(agent=item['agent'],
                    gpu=item['gpu'], pid=process.pid, command=item['command'],
                    start_ticks=Path(f'/proc/{process.pid}/stat').read_text().rsplit(')', 1)[1].split()[19])], indent=2))
                if process.wait():
                    raise RuntimeError(f'{item["agent"]} training failed; inspect its log')
            finalize(item)
    marker = ("composition_training_complete.json" if composition else
              "diagnostic_complete.json" if args.diagnostic_partial_matrix else "training_complete.json")
    (args.output/marker).write_text(json.dumps({"schedule": schedule,
        "gpu": None if args.parallel_gpus else args.gpu, "agent_gpus": agent_gpus,
        "representation": representation, "data_config": inference_config,
        "joint_label_source": manifest.get("joint_label_source", "measured_future"),
        "purpose": "compositional_candidate" if composition else "intermediate_diagnostic" if args.diagnostic_partial_matrix else "full_matrix_candidate",
        "compositional_split": composition,
        "checkpoints": checkpoints, "dataset": str(args.dataset.resolve()),
        "initialization": str(args.initialize_from_run.resolve()) if initialization else None,
        "normalization_reference": normalization_reference,
        "training_augmentation": augmentation,
        "training_sampling": sampling,
        "training_execution": execution,
        "dataset_manifest_sha256": hashlib.sha256((args.dataset/"manifest.json").read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
