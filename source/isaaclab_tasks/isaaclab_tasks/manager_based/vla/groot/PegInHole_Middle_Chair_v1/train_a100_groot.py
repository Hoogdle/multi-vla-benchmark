"""Train one Chair GR00T policy for 15 epochs and retain only the latest checkpoint."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from .a100_paths import GROOT_BASE, GROOT_REPO, GPU_ASSIGNMENTS, configure, inside
from .discrete_supervision import audit_discrete_supervision
from .training_contract import AGENTS, digest, validate_prepared_dataset


TRAIN_AGENTS = AGENTS
EPOCHS = 15
BATCH_SIZE = 32
EVAL_INTERVAL_EPOCHS = 2
EVAL_START_EPOCH = 5
EVAL_RUNS = 5
EVAL_TRIALS = 5
DATALOADER_WORKERS = 8
# Reuse one fixed in-distribution panel at every evaluation boundary so epoch
# comparisons measure policy change rather than spawn change.  These are the
# first five successful physical demonstrations in the approved v2 manifest.
EVAL_TRAINING_SEEDS = (1000, 1001, 1002, 1004, 1006)
ASYNC_EVAL_EPOCHS = tuple(
    range(EVAL_START_EPOCH, EPOCHS + 1, EVAL_INTERVAL_EPOCHS)
)[:EVAL_RUNS]


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checkpoint_step(path: Path) -> int:
    if path.parent == path or not path.name.startswith("checkpoint-"):
        raise ValueError(f"Unsafe checkpoint path: {path}")
    return int(path.name.removeprefix("checkpoint-"))


def prune_to_latest(output: Path, latest: Path) -> list[str]:
    """Delete only older validated checkpoint-* siblings, as explicitly requested."""

    output = output.resolve()
    latest = latest.resolve()
    if latest.parent != output or not latest.is_dir():
        raise ValueError("Latest checkpoint is not a completed child of the agent output")
    latest_step = checkpoint_step(latest)
    removed = []
    for candidate in output.glob("checkpoint-*"):
        candidate = candidate.resolve()
        if candidate.parent != output or not candidate.is_dir() or candidate == latest:
            continue
        step = checkpoint_step(candidate)
        if step >= latest_step:
            raise ValueError("Refusing to delete a checkpoint newer than the declared latest")
        shutil.rmtree(candidate)
        removed.append(str(candidate))
    return removed


def wait_for_physical_eval(
    run_root: Path,
    agent: str,
    epoch: int,
    checkpoint: Path,
    eval_seeds: tuple[int, ...],
) -> dict:
    request = {
        "schema": "chair_physical_eval_request_v2",
        "agent": agent,
        "epoch": epoch,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step(checkpoint),
        "trials": EVAL_TRIALS,
        "seed_source": "approved_training_dataset",
        "seeds": list(eval_seeds),
        "status": "pending",
    }
    request_path = run_root / "eval_requests" / f"{agent}_epoch_{epoch:02d}.json"
    result_path = run_root / "eval_results" / f"{agent}_epoch_{epoch:02d}.json"
    atomic_json(request_path, request)
    print(f"CHAIR_EVAL_WAIT agent={agent} epoch={epoch} trials={EVAL_TRIALS}", flush=True)
    deadline = time.monotonic() + 24 * 60 * 60
    while not result_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Physical evaluation timed out: {result_path}")
        time.sleep(20)
    result = json.loads(result_path.read_text())
    result_seeds = [episode.get("seed") for episode in result.get("episodes", [])]
    if (
        result.get("schema") != "chair_physical_eval_result_v2"
        or result.get("agent") != agent
        or result.get("epoch") != epoch
        or result.get("checkpoint_step") != request["checkpoint_step"]
        or result.get("trials") != EVAL_TRIALS
        or len(result.get("episodes", [])) != EVAL_TRIALS
        or result.get("seed_source") != "approved_training_dataset"
        or result_seeds != list(eval_seeds)
    ):
        raise ValueError("Malformed or stale Chair physical evaluation result")
    return result


def queue_physical_eval_nonblocking(
    run_root: Path,
    agent: str,
    epoch: int,
    checkpoint: Path,
    eval_seeds: tuple[int, ...],
) -> dict:
    """Publish an immutable request and return immediately to training.

    The asynchronous watcher hard-links the completed checkpoint into its own
    snapshot directory before a later epoch can prune the trainer-visible name.
    """

    request = {
        "schema": "chair_physical_eval_request_v2",
        "agent": agent,
        "epoch": epoch,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step(checkpoint),
        "trials": EVAL_TRIALS,
        "seed_source": "approved_training_dataset",
        "seeds": list(eval_seeds),
        "status": "pending",
        "evaluation_mode": "async_nonblocking",
        "training_blocked": False,
    }
    request_path = run_root / "async_eval_requests" / f"{agent}_epoch_{epoch:02d}.json"
    atomic_json(request_path, request)
    print(
        f"CHAIR_EVAL_QUEUED_NONBLOCKING agent={agent} epoch={epoch} "
        f"trials={EVAL_TRIALS}",
        flush=True,
    )
    return request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=TRAIN_AGENTS, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.epochs != EPOCHS or args.batch_size != BATCH_SIZE:
        raise ValueError("Approved Chair GR00T schedule is batch 32 for exactly 15 epochs")
    configure(args.agent)
    bundle, run_root = inside(args.dataset_bundle), inside(args.output)
    manifest = validate_prepared_dataset(bundle)
    available_training_seeds = {
        int(episode["spawn_seed"]) for episode in manifest["episodes"]
    }
    eval_seeds = tuple(EVAL_TRAINING_SEEDS)
    if len(eval_seeds) != EVAL_TRIALS or len(set(eval_seeds)) != EVAL_TRIALS:
        raise ValueError("Chair evaluation requires five unique fixed training seeds")
    if not set(eval_seeds).issubset(available_training_seeds):
        raise ValueError("A requested evaluation seed is absent from the approved training dataset")
    dataset = bundle / "groot" / args.agent
    info = json.loads((dataset / "meta/info.json").read_text())
    discrete_positive_weights, discrete_audit = audit_discrete_supervision(dataset)
    steps_per_epoch = math.ceil(info["total_frames"] / BATCH_SIZE)
    plan = {
        "schema": "chair_groot_training_plan_v2_joint_discrete",
        "agent": args.agent,
        "gpu": GPU_ASSIGNMENTS["groot"][args.agent],
        "base_model": str(GROOT_BASE),
        "dataset": str(dataset),
        "dataset_manifest_sha256": digest(bundle / "manifest.json"),
        "physical_episodes": 40,
        "frames": info["total_frames"],
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_per_epoch": steps_per_epoch,
        "expected_optimizer_steps": steps_per_epoch * EPOCHS,
        "save_strategy": "every_epoch",
        "checkpoint_retention": "latest_only_delete_older_after_new_checkpoint",
        "physical_eval_interval_epochs": EVAL_INTERVAL_EPOCHS,
        "physical_eval_start_epoch": EVAL_START_EPOCH,
        "physical_eval_trials_per_interval": EVAL_TRIALS,
        "physical_eval_epochs": list(ASYNC_EVAL_EPOCHS),
        "physical_eval_mode": "async_nonblocking_checkpoint_snapshot_sidecar",
        "training_blocks_for_physical_eval": False,
        "physical_eval_seed_source": "approved_training_dataset",
        "physical_eval_seeds": list(eval_seeds),
        "physical_eval_same_panel_each_epoch": True,
        "learning_rate": 1e-5,
        "weight_decay": 1e-5,
        "warmup_ratio": 0.05,
        "dataloader_num_workers": DATALOADER_WORKERS,
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
        "motion_training_source": "fresh_nvidia_groot_n1.5_3b_base",
        "diffusion_action_dim": 6,
        "joint_discrete_outputs": [
            "gripper_closed", "request_candidate", "ready_candidate", "done_candidate"
        ],
        "joint_discrete_training": "from_base_in_same_optimizer_as_motion",
        "discrete_loss_weight": 0.01,
        "discrete_positive_weights": discrete_positive_weights,
        "discrete_supervision_audit": discrete_audit,
        "done_supervision": "first_DONE_within_current_same_phase_16_step_chunk",
        "done_post_latch_loss_masked": True,
    }
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    agent_output = run_root / args.agent
    if agent_output.exists():
        raise FileExistsError(agent_output)
    agent_output.mkdir(parents=True)
    atomic_json(run_root / f"{args.agent}_training_plan.json", plan)
    status = {"stage": "starting", "pid": os.getpid(), "agent": args.agent, "gpu": plan["gpu"]}

    def update_status(**values) -> None:
        status.update(values)
        atomic_json(run_root / f"{args.agent}_status.json", status)

    update_status()
    try:
        import torch
        from transformers import TrainerCallback, TrainingArguments
        from gr00t.model.gr00t_n1 import GR00T_N1_5

        from .discrete_head_model import (
            checkpoint_has_discrete_head,
            install_from_pretrained_patch,
        )

        if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Each Chair policy must see exactly its assigned A100")
        official_path = GROOT_REPO / "scripts/gr00t_finetune.py"
        spec = importlib.util.spec_from_file_location("chair_official_groot_train", official_path)
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official
        spec.loader.exec_module(official)
        os.environ["CHAIR_DISCRETE_POSITIVE_WEIGHTS"] = json.dumps(
            discrete_positive_weights
        )
        install_from_pretrained_patch(
            GR00T_N1_5, positive_weights=discrete_positive_weights
        )

        def epoch_arguments(**kwargs):
            kwargs.update(
                max_steps=-1,
                num_train_epochs=EPOCHS,
                save_strategy="epoch",
                save_total_limit=None,
                save_only_model=False,
                dataloader_drop_last=False,
                seed=42 + AGENTS.index(args.agent),
            )
            return TrainingArguments(**kwargs)

        official.TrainingArguments = epoch_arguments
        original_runner = official.TrainRunner

        class ChairEpochCallback(TrainerCallback):
            def on_train_begin(self, training_args, trainer_state, control, **kwargs):
                if trainer_state.max_steps != plan["expected_optimizer_steps"]:
                    raise ValueError("Actual GR00T optimizer-step count differs from the audited plan")
                model = kwargs.get("model")
                optimizer = kwargs.get("optimizer")
                if model is None or optimizer is None or not hasattr(model, "chair_discrete_head"):
                    raise RuntimeError("Chair joint discrete model/optimizer is unavailable")
                head_parameters = list(model.chair_discrete_head.parameters())
                if not head_parameters or any(not parameter.requires_grad for parameter in head_parameters):
                    raise RuntimeError("Chair discrete head is not trainable from the first step")
                optimizer_parameters = {
                    id(parameter)
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                }
                if any(id(parameter) not in optimizer_parameters for parameter in head_parameters):
                    raise RuntimeError("Chair discrete head is absent from the joint optimizer")
                if not any(
                    parameter.requires_grad
                    for name, parameter in model.named_parameters()
                    if name.startswith("action_head.")
                ):
                    raise RuntimeError("Chair motion diffusion is not jointly trainable")
                update_status(
                    stage="training", global_step=0, completed_epochs=0,
                    joint_motion_done_optimizer_verified=True,
                    discrete_head_parameters=sum(p.numel() for p in head_parameters),
                )

            def on_save(self, training_args, trainer_state, control, **kwargs):
                epoch = int(round(trainer_state.epoch))
                if not 1 <= epoch <= EPOCHS or abs(trainer_state.epoch - epoch) > 1e-5:
                    raise ValueError("Chair checkpoint was not saved at an epoch boundary")
                checkpoint = agent_output / f"checkpoint-{trainer_state.global_step}"
                state_path = checkpoint / "trainer_state.json"
                if not state_path.is_file() or json.loads(state_path.read_text()).get("global_step") != trainer_state.global_step:
                    raise ValueError("Chair epoch checkpoint is incomplete")
                if not checkpoint_has_discrete_head(checkpoint):
                    raise ValueError("Chair epoch checkpoint has no jointly trained discrete head")
                evaluation_request = None
                if epoch in ASYNC_EVAL_EPOCHS:
                    evaluation_request = queue_physical_eval_nonblocking(
                        run_root, args.agent, epoch, checkpoint, eval_seeds
                    )
                removed = prune_to_latest(agent_output, checkpoint)
                update_status(
                    stage="training", completed_epochs=epoch,
                    global_step=trainer_state.global_step, latest_checkpoint=str(checkpoint),
                    removed_checkpoints=removed,
                    latest_evaluation_request=evaluation_request,
                )

        class ChairEpochRunner(original_runner):
            def __init__(self, *positional, **keywords):
                super().__init__(*positional, **keywords)
                self.trainer.add_callback(ChairEpochCallback())

        official.TrainRunner = ChairEpochRunner
        config = official.ArgsConfig(
            dataset_path=[str(dataset)],
            output_dir=str(agent_output),
            data_config=(
                "PegInHole_Middle_Chair_v1.data_config:ChairDataConfig"
            ),
            batch_size=BATCH_SIZE,
            max_steps=-1,
            num_gpus=1,
            base_model_path=str(GROOT_BASE),
            tune_llm=False,
            tune_visual=False,
            tune_projector=True,
            tune_diffusion_model=True,
            learning_rate=1e-5,
            weight_decay=1e-5,
            warmup_ratio=0.05,
            dataloader_num_workers=DATALOADER_WORKERS,
            report_to="tensorboard",
            embodiment_tag="new_embodiment",
            video_backend="decord",
        )
        official.main(config)
        update_status(stage="completed", completed_epochs=EPOCHS, global_step=plan["expected_optimizer_steps"])
    except BaseException:
        update_status(stage="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
