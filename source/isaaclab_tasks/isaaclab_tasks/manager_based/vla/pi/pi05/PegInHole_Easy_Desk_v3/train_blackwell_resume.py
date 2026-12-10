"""Train one final Desk PI0.5 agent on an explicitly selected Blackwell GPU."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import dataclasses
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

from .dataset import AGENTS, install_loader, training_config


BASE = Path(_mavla_path('home', ''))
OPENPI = BASE / "openpi"
def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def configure(gpu: int, xla_memory_fraction: float) -> None:
    pass  # Workstation is selected through release configuration.
    for key, suffix in {
        "HF_HOME": "huggingface", "HF_DATASETS_CACHE": "huggingface/datasets",
        "HF_LEROBOT_HOME": "lerobot", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
        "TMPDIR": "tmp", "OPENPI_DATA_HOME": "openpi", "JAX_COMPILATION_CACHE_DIR": "jax",
        "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib",
        "WANDB_DIR": "wandb",
    }.items():
        target = BASE / "desk_runs/cache" / suffix
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(xla_memory_fraction),
        XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false", NO_ALBUMENTATIONS_UPDATE="1",
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", HF_HUB_OFFLINE="1",
    )
    tokenizer = Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    if not tokenizer.exists():
        source = BASE / ".cache/openpi/big_vision/paligemma_tokenizer.model"
        shutil.copy2(source, tokenizer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, default="north_left")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        default=None,
        help="Resume with the original schedule but stop at this committed epoch boundary.",
    )
    parser.add_argument("--gpu", type=int, choices=(0, 3, 4), default=0)
    parser.add_argument("--xla-memory-fraction", type=float, default=0.72)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for path in (args.dataset, args.output):
        if not path.expanduser().resolve().is_relative_to(BASE.resolve()):
            raise ValueError(f"Desk artifacts must remain under {BASE}: {path}")
    if args.batch_size != 32 or args.epochs != 15:
        raise ValueError("Final Desk PI0.5 schedule is batch 32 for 15 epochs")
    stop_after_epochs = args.epochs if args.stop_after_epochs is None else args.stop_after_epochs
    if not 1 <= stop_after_epochs <= args.epochs:
        raise ValueError("--stop-after-epochs must be in [1, --epochs]")
    if not 0.0 < args.xla_memory_fraction <= 1.0:
        raise ValueError("XLA memory fraction must be in (0, 1]")
    configure(args.gpu, args.xla_memory_fraction)
    if args.prepare_only:
        os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    dataset_path = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    config, dataset = training_config(
        dataset_path, output, agent=args.agent, batch_size=args.batch_size, epochs=args.epochs
    )
    # Preserve the original 15-epoch LR schedule and shorten only the optimizer
    # loop so differently interrupted agents can meet at one epoch boundary.
    target_steps = stop_after_epochs * config.save_interval
    config = dataclasses.replace(config, resume=args.resume, num_train_steps=target_steps)
    plan = {
        "schema": "desk_pi05_training_plan_v1",
        "backend": "pi05", "agent": args.agent, "gpu": args.gpu,
        "xla_memory_fraction": args.xla_memory_fraction,
        "dataset": str(dataset_path), "dataset_manifest_sha256": dataset.manifest_sha256,
        "physical_episodes": 50, "frames": len(dataset), "batch_size": args.batch_size,
        "epochs": args.epochs, "stop_after_epochs": stop_after_epochs,
        "steps_per_epoch": config.save_interval,
        "expected_optimizer_steps": target_steps,
        "save_strategy": "every_epoch", "checkpoint_retention": "latest_only",
        "action_space": "relative_ee_xyz_axis_angle_gripper_READY",
        "joint_action_training": False, "vlm_output_in_vla_dataset": False,
        "ready_positive_weight": dataset.ready_positive_weight,
        "gripper_closed_weight": dataset.gripper_closed_weight,
    }
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    plan_path = output / f"{args.agent}_training_plan.json"
    checkpoint_dir = Path(config.checkpoint_dir)
    completed_epochs = 0
    global_step = 0
    if args.resume:
        steps = sorted(int(path.name) for path in checkpoint_dir.iterdir() if path.is_dir() and path.name.isdigit())
        if not steps:
            raise FileNotFoundError(f"No resumable checkpoint in {checkpoint_dir}")
        global_step = steps[-1]
        metadata = checkpoint_dir / str(global_step) / "_CHECKPOINT_METADATA"
        if not metadata.is_file() or not json.loads(metadata.read_text()).get("commit_timestamp_nsecs"):
            raise ValueError(f"Latest checkpoint is not committed: {metadata}")
        completed_epochs = global_step // config.save_interval
        plan["resumed_from_step"] = global_step
    elif plan_path.exists() or checkpoint_dir.exists():
        raise FileExistsError("Refusing to silently reuse an existing Desk PI0.5 run")
    atomic_json(plan_path, plan)
    state = {"stage": "starting", "pid": os.getpid(), "agent": args.agent, "gpu": args.gpu,
             "completed_epochs": completed_epochs, "global_step": global_step, "resume": args.resume}

    def status(**values) -> None:
        state.update(values)
        atomic_json(output / f"{args.agent}_status.json", state)

    status()
    try:
        import jax

        devices = jax.devices()
        if len(devices) != 1 or "NVIDIA" not in devices[0].device_kind.upper():
            raise RuntimeError(
                f"Desk PI0.5 must see exactly selected Blackwell GPU {args.gpu}: {devices}"
            )
        install_loader(dataset)
        official_path = OPENPI / "scripts/train.py"
        source = official_path.read_text()
        old = "if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:"
        if source.count(old) != 1:
            raise ValueError("Official openpi checkpoint loop changed")
        source = source.replace(old, "if (step + 1) % config.save_interval == 0 or step == config.num_train_steps - 1:")
        source = source.replace(
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)",
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step + 1)",
        )
        source = source.replace(
            'str(epath.Path("~/.cache/jax").expanduser())', repr(os.environ["JAX_COMPILATION_CACHE_DIR"])
        )
        module = type(sys)("desk_pi05_official_epoch_train")
        module.__file__ = str(official_path)
        exec(compile(source, str(official_path), "exec"), module.__dict__)
        original_save = module._checkpoints.save_state

        def save_epoch(manager, train_state, loader, step):
            original_save(manager, train_state, loader, step)
            manager.wait_until_finished()
            if step % config.save_interval:
                raise ValueError("Desk PI0.5 checkpoint is not at an epoch boundary")
            epoch = step // config.save_interval
            checkpoint = Path(config.checkpoint_dir) / str(step)
            metadata = checkpoint / "_CHECKPOINT_METADATA"
            if not metadata.is_file() or not json.loads(metadata.read_text()).get("commit_timestamp_nsecs"):
                raise ValueError("Desk PI0.5 checkpoint is not committed")
            atomic_json(checkpoint / "desk_normalization.json", dataset.stats)
            status(stage="training", completed_epochs=epoch, global_step=step,
                   latest_checkpoint=str(checkpoint), checkpoint_committed_at=time.time())

        module._checkpoints.save_state = save_epoch
        status(stage="training")
        module.main(config)
        status(stage="completed", completed_epochs=stop_after_epochs, global_step=target_steps)
    except BaseException:
        status(stage="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
