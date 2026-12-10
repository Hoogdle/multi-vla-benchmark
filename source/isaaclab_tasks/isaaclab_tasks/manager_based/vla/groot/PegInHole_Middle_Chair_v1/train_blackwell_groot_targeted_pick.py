"""Two-epoch Blackwell refinement of the Chair south-left policy from epoch 10."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

from .a100_paths import (
    GROOT_ALLOWED_GPUS, GROOT_BASE, GROOT_REPO, PLATFORM, configure, inside,
)
from .anchor_sampling import load_anchor_map
from .discrete_supervision import audit_discrete_supervision_ready_done6
from .ready_done6_contract import MEMORY_CONTRACT, STATE_DIM, validate_dataset
from .train_a100_groot import atomic_json, prune_to_latest
from .training_contract import AGENTS, digest


EPOCHS = 2
BATCH_SIZE = 32
DATALOADER_WORKERS = 8
ALLOWED_GPUS = GROOT_ALLOWED_GPUS
DATA_CONFIG_50HZ = (
    "PegInHole_Middle_Chair_v1.data_config_ready_done6:ChairReadyDone6DataConfig"
)
DATA_CONFIG_10HZ = (
    "PegInHole_Middle_Chair_v1.data_config_ready_done6_anchor10:"
    "ChairReadyDone6Anchor10DataConfig"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--anchor-stride", type=int, choices=(1, 5), default=5)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.epochs != EPOCHS or args.batch_size != BATCH_SIZE:
        raise ValueError("Chair targeted refinement is batch 32 for exactly 2 epochs")
    if args.agent != "south_left":
        raise ValueError("This targeted run is restricted to the south_left manipulation bottleneck")
    if args.gpu not in ALLOWED_GPUS:
        raise ValueError(f"Chair GR00T must run on one of GPUs {ALLOWED_GPUS}")
    configure()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    bundle, run_root = inside(args.dataset_bundle), inside(args.output)
    base_checkpoint = inside(args.base_checkpoint)
    if not base_checkpoint.is_dir():
        raise FileNotFoundError(base_checkpoint)
    manifest = validate_dataset(bundle)
    dataset = bundle / "groot" / args.agent
    info = json.loads((dataset / "meta/info.json").read_text())
    positive_weights, discrete_audit = audit_discrete_supervision_ready_done6(dataset)
    anchor_map, anchor_audit = load_anchor_map(dataset, stride=args.anchor_stride)
    anchor_sets = {
        episode: frozenset(map(int, frames)) for episode, frames in anchor_map.items()
    }
    anchor_frames = sum(len(value) for value in anchor_sets.values())
    steps_per_epoch = math.ceil(anchor_frames / BATCH_SIZE)
    data_config = DATA_CONFIG_10HZ if args.anchor_stride == 5 else DATA_CONFIG_50HZ
    plan = {
        "schema": "chair_groot_ready_done6_targeted_refinement_v1",
        "objective": "south_left_pick_lift_manipulation_bottleneck",
        "source_checkpoint": str(base_checkpoint),
        "agent": args.agent,
        "physical_gpu": args.gpu,
        "allowed_gpus": list(ALLOWED_GPUS),
        "base_model": str(base_checkpoint),
        "dataset": str(dataset),
        "dataset_manifest_sha256": digest(bundle / "manifest.json"),
        "memory_contract": MEMORY_CONTRACT,
        "memory_dim": 6,
        "robot_state_dim": 9,
        "state_dim": STATE_DIM,
        "instruction_contract": manifest["instruction_contract"],
        "physical_episodes": 40,
        "source_frames": info["total_frames"],
        "training_anchors": anchor_frames,
        "source_trajectory_hz": 50,
        "observation_anchor_hz": 50 // args.anchor_stride,
        "anchor_stride": args.anchor_stride,
        "anchor_sampling": "regular_grid_plus_phase_memory_and_control_transitions",
        "anchor_audit": anchor_audit,
        "state_history_indices_50hz": [-5, 0] if args.anchor_stride == 5 else [-1, 0],
        "action_target_hz": 50,
        "action_horizon": 16,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "steps_per_epoch": steps_per_epoch,
        "expected_optimizer_steps": EPOCHS * steps_per_epoch,
        "save_strategy": "every_epoch",
        "checkpoint_retention": "latest_only_delete_older_after_new_checkpoint",
        "physical_eval_during_training": False,
        "learning_rate": 3e-6,
        "weight_decay": 1e-5,
        "warmup_ratio": 0.05,
        "dataloader_num_workers": DATALOADER_WORKERS,
        "tune_llm": False,
        "tune_visual": False,
        "tune_projector": True,
        "tune_diffusion_model": True,
        "diffusion_action_dim": 6,
        "joint_discrete_outputs": [
            "gripper_closed", "request_candidate", "ready_candidate", "done_candidate"
        ],
        "discrete_loss_weight": 0.01,
        "discrete_positive_weights": positive_weights,
        "discrete_supervision_audit": discrete_audit,
        "phase_guard_used_only_for_training_loss_mask": True,
        "phase_or_owner_exposed_to_vla": False,
    }
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return

    agent_output = run_root / args.agent
    if agent_output.exists():
        raise FileExistsError(agent_output)
    agent_output.mkdir(parents=True)
    atomic_json(run_root / f"{args.agent}_training_plan.json", plan)
    state = {
        "stage": "starting", "pid": os.getpid(), "agent": args.agent,
        "gpu": args.gpu, "memory_contract": MEMORY_CONTRACT,
    }

    def status(**values) -> None:
        state.update(values)
        atomic_json(run_root / f"{args.agent}_status.json", state)

    status()
    try:
        import torch
        from transformers import TrainerCallback, TrainingArguments
        from gr00t.model.gr00t_n1 import GR00T_N1_5

        from .discrete_head_model import (
            checkpoint_has_discrete_head, install_from_pretrained_patch,
            load_discrete_head_weights,
        )

        device_name = torch.cuda.get_device_name(0)
        if torch.cuda.device_count() != 1 or not (
            (PLATFORM == "a100" and "A100" in device_name)
            or (PLATFORM == "blackwell" and "Blackwell" in device_name)
        ):
            raise RuntimeError(f"Unexpected Chair GR00T device: {device_name}")
        official_path = GROOT_REPO / "scripts/gr00t_finetune.py"
        spec = importlib.util.spec_from_file_location("chair_ready_done6_train", official_path)
        official = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = official
        spec.loader.exec_module(official)
        original_dataset_class = official.LeRobotSingleDataset

        class AnchoredLeRobotSingleDataset(original_dataset_class):
            """Subsample only base indices; modality deltas still read full 50 Hz rows."""

            def _get_all_steps(self):
                steps = super()._get_all_steps()
                anchored = [
                    row for row in steps
                    if int(row[1]) in anchor_sets[int(row[0])]
                ]
                if len(anchored) != anchor_frames:
                    raise RuntimeError(
                        f"Chair anchor count changed: {len(anchored)} != {anchor_frames}"
                    )
                return anchored

        official.LeRobotSingleDataset = AnchoredLeRobotSingleDataset
        os.environ["CHAIR_DISCRETE_POSITIVE_WEIGHTS"] = json.dumps(positive_weights)
        install_from_pretrained_patch(GR00T_N1_5, positive_weights=positive_weights)
        patched_from_pretrained = GR00T_N1_5.from_pretrained.__func__

        def from_pretrained_with_restored_discrete(cls, *positional, **keywords):
            model = patched_from_pretrained(cls, *positional, **keywords)
            load_discrete_head_weights(model, base_checkpoint)
            print(f"Restored Chair discrete head from {base_checkpoint}")
            return model

        GR00T_N1_5.from_pretrained = classmethod(from_pretrained_with_restored_discrete)

        def epoch_arguments(**kwargs):
            kwargs.update(
                max_steps=-1, num_train_epochs=EPOCHS, save_strategy="epoch",
                save_total_limit=None, save_only_model=False,
                dataloader_drop_last=False, seed=42 + AGENTS.index(args.agent),
            )
            return TrainingArguments(**kwargs)

        official.TrainingArguments = epoch_arguments
        original_runner = official.TrainRunner

        class EpochCallback(TrainerCallback):
            def on_train_begin(self, training_args, trainer_state, control, **kwargs):
                if trainer_state.max_steps != plan["expected_optimizer_steps"]:
                    raise ValueError("READY/DONE-6D optimizer-step count changed")
                model, optimizer = kwargs.get("model"), kwargs.get("optimizer")
                if model is None or optimizer is None or not hasattr(model, "chair_discrete_head"):
                    raise RuntimeError("Joint motion/discrete model is unavailable")
                parameters = list(model.chair_discrete_head.parameters())
                optimizer_ids = {
                    id(parameter) for group in optimizer.param_groups for parameter in group["params"]
                }
                if not parameters or any(id(p) not in optimizer_ids for p in parameters):
                    raise RuntimeError("Discrete head is absent from the joint optimizer")
                status(
                    stage="training", global_step=0, completed_epochs=0,
                    joint_motion_done_optimizer_verified=True,
                    discrete_head_parameters=sum(p.numel() for p in parameters),
                )

            def on_save(self, training_args, trainer_state, control, **kwargs):
                epoch = int(round(trainer_state.epoch))
                if not 1 <= epoch <= EPOCHS or abs(trainer_state.epoch - epoch) > 1e-5:
                    raise ValueError("Checkpoint is not at an epoch boundary")
                checkpoint = agent_output / f"checkpoint-{trainer_state.global_step}"
                trainer_state_path = checkpoint / "trainer_state.json"
                if (
                    not trainer_state_path.is_file()
                    or json.loads(trainer_state_path.read_text()).get("global_step")
                    != trainer_state.global_step
                    or not checkpoint_has_discrete_head(checkpoint)
                ):
                    raise ValueError("READY/DONE-6D checkpoint is incomplete")
                removed = prune_to_latest(agent_output, checkpoint)
                status(
                    stage="training", completed_epochs=epoch,
                    global_step=trainer_state.global_step,
                    latest_checkpoint=str(checkpoint), removed_checkpoints=removed,
                )

        class EpochRunner(original_runner):
            def __init__(self, *positional, **keywords):
                super().__init__(*positional, **keywords)
                self.trainer.add_callback(EpochCallback())

        official.TrainRunner = EpochRunner
        config = official.ArgsConfig(
            dataset_path=[str(dataset)], output_dir=str(agent_output),
            data_config=data_config, batch_size=BATCH_SIZE, max_steps=-1,
            num_gpus=1, base_model_path=str(base_checkpoint), tune_llm=False,
            tune_visual=False, tune_projector=True, tune_diffusion_model=True,
            learning_rate=3e-6, weight_decay=1e-5, warmup_ratio=0.05,
            dataloader_num_workers=DATALOADER_WORKERS, report_to="tensorboard",
            embodiment_tag="new_embodiment", video_backend="decord",
        )
        official.main(config)
        status(
            stage="completed", completed_epochs=EPOCHS,
            global_step=plan["expected_optimizer_steps"],
        )
    except BaseException:
        status(stage="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
