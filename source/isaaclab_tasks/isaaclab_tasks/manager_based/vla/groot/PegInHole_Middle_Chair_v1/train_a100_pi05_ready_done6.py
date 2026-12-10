"""Train one Chair Pi0.5 policy with six semantic READY/DONE channels."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from .a100_paths import (
    OPENPI_REPO, PI05_ALLOWED_GPUS, PLATFORM, PRETRAINED, configure, inside,
)
from .ready_done6_contract import MEMORY_CONTRACT, validate_dataset
from .train_a100_groot import atomic_json
from .training_contract import AGENTS, digest


EPOCHS = 10
BATCH_SIZE = 32
ALLOWED_GPUS = PI05_ALLOWED_GPUS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--anchor-stride", type=int, choices=(1, 5), default=1)
    parser.add_argument("--xla-memory-fraction", type=float, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.epochs != EPOCHS or args.batch_size != BATCH_SIZE:
        raise ValueError("Chair Pi0.5 READY/DONE-6D schedule is batch 32, epoch 10")
    if args.gpu not in ALLOWED_GPUS:
        raise ValueError(f"Chair Pi0.5 must run on one of GPUs {ALLOWED_GPUS}")
    configure()
    xla_memory_fraction = args.xla_memory_fraction
    if xla_memory_fraction is None:
        xla_memory_fraction = 0.45 if PLATFORM == "a100" else 0.40
    if not 0.1 <= xla_memory_fraction <= 0.5:
        raise ValueError("Chair Pi0.5 XLA memory fraction must be in [0.1, 0.5]")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        # One Pi0.5 and one GR00T trainer intentionally share each 80 GB A100.
        # Cap JAX below half the device so it cannot starve the PyTorch process.
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(xla_memory_fraction),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    tokenizer = Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model"
    tokenizer.parent.mkdir(parents=True, exist_ok=True)
    if not tokenizer.exists():
        source = PRETRAINED / "openpi/big_vision/paligemma_tokenizer.model"
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, tokenizer)
    if args.prepare_only:
        os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")

    bundle, output = inside(args.dataset_bundle), inside(args.output)
    manifest = validate_dataset(bundle)
    from .pi05_dataset_ready_done6 import (
        PI05_BINARY_POSITIVE_WEIGHTS,
        install_loader,
        training_config,
    )
    config, dataset = training_config(
        bundle,
        output,
        agent=args.agent,
        batch_size=BATCH_SIZE,
        anchor_stride=args.anchor_stride,
    )
    plan = {
        "schema": "chair_pi05_ready_done6_training_plan_v1",
        "backend": "pi05", "agent": args.agent, "physical_gpu": args.gpu,
        "allowed_gpus": list(ALLOWED_GPUS),
        "dataset": str(bundle), "dataset_manifest_sha256": digest(bundle / "manifest.json"),
        "physical_episodes": 40,
        "source_frames": manifest["agents"][args.agent]["frames"],
        "training_anchors": len(dataset),
        "source_trajectory_hz": 50,
        "observation_anchor_hz": 50 // args.anchor_stride,
        "anchor_stride": args.anchor_stride,
        "anchor_sampling": "regular_grid_plus_phase_memory_and_control_transitions",
        "anchor_audit": dataset.anchor_audit,
        "action_target_hz": 50,
        "action_horizon": 16,
        "memory_contract": MEMORY_CONTRACT, "semantic_memory_dim": 6,
        "semantic_state_dim": 15, "model_state_dim": 32,
        "padding_channels": 17,
        "instruction_contract": manifest["instruction_contract"],
        "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "steps_per_epoch": config.save_interval,
        "expected_optimizer_steps": config.num_train_steps,
        "save_strategy": "every_epoch",
        "checkpoint_retention": "latest_only_orbax_max_to_keep_1",
        "learning_rate": 1e-5,
        "xla_memory_fraction": xla_memory_fraction,
        "motion_and_done_training": "joint_from_pi05_base_first_step",
        "binary_positive_weights": PI05_BINARY_POSITIVE_WEIGHTS,
    }
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / f"{args.agent}_training_plan.json"
    if plan_path.exists() or config.checkpoint_dir.exists():
        raise FileExistsError("Refusing to reuse a Chair READY/DONE-6D Pi0.5 run")
    atomic_json(plan_path, plan)
    state = {
        "stage": "starting", "pid": os.getpid(), "agent": args.agent,
        "gpu": args.gpu, "memory_contract": MEMORY_CONTRACT,
        "completed_epochs": 0,
    }

    def status(**values) -> None:
        state.update(values)
        atomic_json(output / f"{args.agent}_status.json", state)

    status()
    try:
        import jax

        devices = jax.devices()
        device_name = devices[0].device_kind if devices else ""
        if len(devices) != 1 or not (
            (PLATFORM == "a100" and "A100" in device_name)
            or (PLATFORM == "blackwell" and "Blackwell" in device_name)
        ):
            raise RuntimeError(f"Unexpected Chair Pi0.5 device: {device_name}")
        install_loader(dataset)
        official_path = OPENPI_REPO / "scripts/train.py"
        source = official_path.read_text()
        old = (
            "if (step % config.save_interval == 0 and step > start_step) "
            "or step == config.num_train_steps - 1:"
        )
        if source.count(old) != 1:
            raise ValueError("Official OpenPI checkpoint loop changed")
        source = source.replace(
            old,
            "if (step + 1) % config.save_interval == 0 or step == config.num_train_steps - 1:",
        ).replace(
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)",
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step + 1)",
        ).replace(
            'str(epath.Path("~/.cache/jax").expanduser())',
            repr(os.environ["JAX_COMPILATION_CACHE_DIR"]),
        )
        module = type(sys)("chair_pi05_ready_done6_epoch_train")
        module.__file__ = str(official_path)
        exec(compile(source, str(official_path), "exec"), module.__dict__)
        original_save = module._checkpoints.save_state

        def save_epoch(manager, train_state, loader, step):
            original_save(manager, train_state, loader, step)
            manager.wait_until_finished()
            if step % config.save_interval:
                raise ValueError("Pi0.5 checkpoint is not at an epoch boundary")
            epoch = step // config.save_interval
            checkpoint = Path(config.checkpoint_dir) / str(step)
            metadata = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
            if not metadata.get("commit_timestamp_nsecs"):
                raise ValueError("Pi0.5 checkpoint is not committed")
            atomic_json(checkpoint / "chair_normalization.json", dataset.stats)
            status(
                stage="training", completed_epochs=epoch, global_step=step,
                latest_checkpoint=str(checkpoint), checkpoint_committed_at=time.time(),
            )

        module._checkpoints.save_state = save_epoch
        status(stage="training")
        module.main(config)
        status(
            stage="completed", completed_epochs=EPOCHS,
            global_step=plan["expected_optimizer_steps"],
        )
    except BaseException:
        status(stage="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
