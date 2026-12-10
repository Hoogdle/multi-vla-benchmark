"""Train one Chair π0.5 agent on its pinned physical A100 GPU."""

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

from .a100_paths import BASE, GPU_ASSIGNMENTS, OPENPI_REPO, PRETRAINED, configure, inside
from .training_contract import AGENTS, digest, validate_prepared_dataset
from .train_a100_groot import atomic_json


EPOCHS = 15
BATCH_SIZE = 32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, default="north_left")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs != EPOCHS or args.batch_size != BATCH_SIZE:
        raise ValueError("Approved Chair π0.5 schedule is batch 32 for exactly 15 epochs")

    configure(args.agent, backend="pi05")
    os.environ.update(
        XLA_PYTHON_CLIENT_MEM_FRACTION=".85",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    # PaligemmaTokenizer expects this immutable asset below OPENPI_DATA_HOME.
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
    manifest = validate_prepared_dataset(bundle)
    from .pi05_dataset import (
        PI05_BINARY_POSITIVE_WEIGHTS,
        install_loader,
        training_config,
    )

    config, dataset = training_config(
        bundle, output, agent=args.agent, batch_size=BATCH_SIZE
    )
    plan = {
        "schema": "chair_pi05_training_plan_v2_joint_weighted_binary",
        "backend": "pi05",
        "agent": args.agent,
        "gpu": GPU_ASSIGNMENTS["pi05"][args.agent],
        "dataset": str(bundle),
        "dataset_manifest_sha256": digest(bundle / "manifest.json"),
        "physical_episodes": 40,
        "frames": len(dataset),
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_per_epoch": config.save_interval,
        "expected_optimizer_steps": config.num_train_steps,
        "save_strategy": "every_epoch",
        "checkpoint_retention": "latest_only_orbax_max_to_keep_1",
        "learning_rate": 1e-5,
        "raw_dataset_schema": manifest["schema"],
        "motion_and_done_training": "joint_from_pi05_base_first_step",
        "binary_positive_weights": PI05_BINARY_POSITIVE_WEIGHTS,
        "done_positive_weight_cap": 25.0,
    }
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return

    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / f"{args.agent}_training_plan.json"
    if args.resume:
        if not plan_path.is_file() or not config.checkpoint_dir.is_dir():
            raise FileNotFoundError("π0.5 resume requires the prior plan and checkpoint directory")
        saved = json.loads(plan_path.read_text())
        for key in (
            "backend", "agent", "gpu", "dataset_manifest_sha256", "frames",
            "batch_size", "epochs", "steps_per_epoch", "expected_optimizer_steps",
        ):
            if saved.get(key) != plan.get(key):
                raise ValueError(f"π0.5 resume contract changed: {key}")
        config = dataclasses.replace(config, resume=True)
    elif plan_path.exists() or config.checkpoint_dir.exists():
        raise FileExistsError("Refusing to silently reuse an existing Chair π0.5 run")
    atomic_json(plan_path, plan)

    state = {
        "stage": "starting",
        "pid": os.getpid(),
        "agent": args.agent,
        "gpu": plan["gpu"],
        "completed_epochs": 0,
    }

    def status(**values) -> None:
        state.update(values)
        atomic_json(output / f"{args.agent}_status.json", state)

    status()
    try:
        import jax

        devices = jax.devices()
        if len(devices) != 1 or "A100" not in devices[0].device_kind:
            raise RuntimeError(
                "Chair π0.5 must see exactly one pinned physical A100 GPU"
            )
        install_loader(dataset)

        official_path = OPENPI_REPO / "scripts/train.py"
        source = official_path.read_text()
        old_save_condition = (
            "if (step % config.save_interval == 0 and step > start_step) "
            "or step == config.num_train_steps - 1:"
        )
        if source.count(old_save_condition) != 1:
            raise ValueError("Official openpi checkpoint loop changed; inspect before training")
        source = source.replace(
            old_save_condition,
            "if (step + 1) % config.save_interval == 0 or step == config.num_train_steps - 1:",
        )
        source = source.replace(
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)",
            "_checkpoints.save_state(checkpoint_manager, train_state, data_loader, step + 1)",
        )
        source = source.replace(
            'str(epath.Path("~/.cache/jax").expanduser())',
            repr(os.environ["JAX_COMPILATION_CACHE_DIR"]),
        )
        module = type(sys)("chair_pi05_official_epoch_train")
        module.__file__ = str(official_path)
        exec(compile(source, str(official_path), "exec"), module.__dict__)

        original_save = module._checkpoints.save_state

        def save_epoch(manager, train_state, loader, step):
            original_save(manager, train_state, loader, step)
            manager.wait_until_finished()
            if step % config.save_interval:
                raise ValueError("π0.5 checkpoint is not at an epoch boundary")
            epoch = step // config.save_interval
            checkpoint = Path(config.checkpoint_dir) / str(step)
            metadata_path = checkpoint / "_CHECKPOINT_METADATA"
            if not metadata_path.is_file():
                raise ValueError("π0.5 checkpoint metadata is missing")
            metadata = json.loads(metadata_path.read_text())
            if not metadata.get("commit_timestamp_nsecs"):
                raise ValueError("π0.5 checkpoint is not committed")
            atomic_json(checkpoint / "chair_normalization.json", dataset.stats)
            status(
                stage="training",
                completed_epochs=epoch,
                global_step=step,
                latest_checkpoint=str(checkpoint),
                checkpoint_committed_at=time.time(),
            )

        module._checkpoints.save_state = save_epoch
        status(stage="training")
        module.main(config)
        status(
            stage="completed",
            completed_epochs=EPOCHS,
            global_step=plan["expected_optimizer_steps"],
        )
    except BaseException:
        status(stage="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
