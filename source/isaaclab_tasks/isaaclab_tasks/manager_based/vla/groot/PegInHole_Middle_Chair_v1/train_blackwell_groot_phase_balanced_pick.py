"""Phase/action-balanced refinement of the Chair south-left policy."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np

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


def build_phase_balanced_repeats(dataset: Path, anchor_map: dict[int, np.ndarray]):
    """Balance moving EE chunks against inactive holds using training-only labels."""
    import pyarrow.parquet as pq

    repeats: dict[int, dict[int, int]] = {}
    audit = {
        "schema": "chair_south_left_phase_action_balanced_sampling_v1",
        "motion_threshold": 1e-4,
        "future_action_horizon": 16,
        "active_repeat_by_phase": {
            "ABOVE": 4, "DESCEND": 3, "CLOSE": 3, "LIFT": 3, "other": 2,
        },
        "inactive_keep_rule": "all observable/control transitions plus every fifth remaining anchor",
        "private_phase_guard_used_for_sampling_only": True,
        "private_phase_guard_exposed_to_policy": False,
        "source_anchor_count": 0,
        "balanced_training_samples": 0,
        "active_source_anchors": 0,
        "active_training_samples": 0,
        "inactive_source_anchors": 0,
        "inactive_training_samples": 0,
        "per_phase": {},
    }
    files = sorted((dataset / "data").rglob("*.parquet"))
    if len(files) != 40:
        raise ValueError(f"Expected 40 Chair episode parquet files, got {len(files)}")
    early_repeat = {2: 4, 3: 3, 4: 3, 5: 3}
    for episode, path in enumerate(files):
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        episode_repeats: dict[int, int] = {}
        for ordinal, frame_value in enumerate(anchor_map[episode]):
            frame = int(frame_value)
            phase = int(action[frame, 10])
            stop = min(frame + 16, len(action))
            same_phase = action[frame:stop, 10] == action[frame, 10]
            moving = bool(np.any(
                np.linalg.norm(action[frame:stop, :6], axis=1)[same_phase] > 1e-4
            ))
            transition = frame == 0 or bool(
                action[frame, 10] != action[frame - 1, 10]
                or np.any(state[frame, 9:15] != state[frame - 1, 9:15])
                or np.any(action[frame, 6:10] != action[frame - 1, 6:10])
            )
            if moving:
                repeat = early_repeat.get(phase, 2)
            else:
                repeat = 1 if transition or ordinal % 5 == 0 else 0
            if repeat:
                episode_repeats[frame] = repeat
            label = str(phase)
            phase_row = audit["per_phase"].setdefault(
                label,
                {"source": 0, "samples": 0, "active_source": 0, "active_samples": 0},
            )
            phase_row["source"] += 1
            phase_row["samples"] += repeat
            audit["source_anchor_count"] += 1
            audit["balanced_training_samples"] += repeat
            if moving:
                phase_row["active_source"] += 1
                phase_row["active_samples"] += repeat
                audit["active_source_anchors"] += 1
                audit["active_training_samples"] += repeat
            else:
                audit["inactive_source_anchors"] += 1
                audit["inactive_training_samples"] += repeat
        if not episode_repeats:
            raise RuntimeError(f"No balanced samples retained for episode {episode}")
        repeats[episode] = episode_repeats
    if audit["source_anchor_count"] != sum(len(v) for v in anchor_map.values()):
        raise RuntimeError("Balanced sampler source-anchor audit changed")
    if audit["active_training_samples"] <= audit["inactive_training_samples"]:
        raise RuntimeError("Balanced sampler still contains more inactive than active training samples")
    return repeats, audit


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
    repeat_map, balance_audit = build_phase_balanced_repeats(dataset, anchor_map)
    anchor_frames = sum(len(value) for value in anchor_map.values())
    training_samples = int(balance_audit["balanced_training_samples"])
    steps_per_epoch = math.ceil(training_samples / BATCH_SIZE)
    data_config = DATA_CONFIG_10HZ if args.anchor_stride == 5 else DATA_CONFIG_50HZ
    plan = {
        "schema": "chair_groot_ready_done6_phase_action_balanced_refinement_v1",
        "objective": "south_left_pick_lift_motion_recovery",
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
        "balanced_training_samples": training_samples,
        "source_trajectory_hz": 50,
        "observation_anchor_hz": 50 // args.anchor_stride,
        "anchor_stride": args.anchor_stride,
        "anchor_sampling": "phase_action_balanced_repetition_and_inactive_downsampling",
        "anchor_audit": anchor_audit,
        "phase_action_balance_audit": balance_audit,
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
            """Balance base indices; modality deltas still read full 50 Hz rows."""

            def _get_all_steps(self):
                steps = super()._get_all_steps()
                anchored = []
                for row in steps:
                    repeat = repeat_map[int(row[0])].get(int(row[1]), 0)
                    anchored.extend([row] * repeat)
                if len(anchored) != training_samples:
                    raise RuntimeError(
                        f"Chair balanced sample count changed: {len(anchored)} != {training_samples}"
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
