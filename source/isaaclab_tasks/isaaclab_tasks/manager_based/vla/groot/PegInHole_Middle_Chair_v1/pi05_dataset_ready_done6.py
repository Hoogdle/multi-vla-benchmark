"""Pi0.5 dataset with six semantic READY/DONE memory channels."""

from __future__ import annotations

from collections import OrderedDict
import dataclasses
import json
from pathlib import Path

import numpy as np

from .a100_paths import PI05_BASE, inside
from .anchor_sampling import audit_anchor_arrays
from .pi05_dataset import (
    ACTION_HORIZON,
    PI05_BINARY_POSITIVE_WEIGHTS,
    array_stats,
    install_loader,
    install_masked_model,
    pack_action,
)
from .ready_done6_contract import MEMORY_CONTRACT, STATE_DIM, validate_dataset
from .training_contract import AGENTS, digest


MODEL_STATE_DIM = 32


class ChairPi05ReadyDone6Dataset:
    def __init__(self, bundle: str | Path, agent: str, *, anchor_stride: int = 1) -> None:
        if agent not in AGENTS:
            raise ValueError(f"Unknown Chair agent: {agent}")
        self.bundle = inside(bundle)
        self.agent = agent
        if type(anchor_stride) is not int or anchor_stride not in (1, 5):
            raise ValueError("Chair Pi0.5 anchor stride must be 1 or 5")
        self.anchor_stride = anchor_stride
        self.manifest = validate_dataset(self.bundle)
        self.root = self.bundle / "groot" / agent
        pi_audit = json.loads((self.bundle / "pi05/audit.json").read_text())
        pi_report = pi_audit.get("agents", {}).get(agent, {})
        if (
            pi_audit.get("schema") != "chair_ready_done6_pi05_npz_audit_v1"
            or pi_audit.get("passed") is not True
            or pi_report.get("episodes") != 40
            or pi_report.get("frames") != self.manifest["agents"][agent]["frames"]
            or len(pi_report.get("files_sha256", {})) != 40
        ):
            raise ValueError(f"Chair Pi0.5 READY/DONE-6D audit failed for {agent}")
        for relative, expected in pi_report.get("files_sha256", {}).items():
            path = (self.bundle / relative).resolve()
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"Chair Pi0.5 READY/DONE-6D NPZ changed: {relative}")
        self.tasks = {
            int(row["task_index"]): row["task"]
            for row in map(json.loads, (self.root / "meta/tasks.jsonl").read_text().splitlines())
        }
        self.episodes = []
        all_states, all_actions = [], []
        for episode in range(40):
            path = self.bundle / "pi05" / agent / f"episode_{episode:06d}.npz"
            with np.load(path, allow_pickle=False) as payload:
                semantic = payload["state"].astype(np.float32)
                actions = payload["action"].astype(np.float32)
                tasks = payload["task_index"].astype(np.int64)
            if semantic.ndim != 2 or semantic.shape[1] != STATE_DIM:
                raise ValueError(f"Malformed Chair READY/DONE state: {path}")
            states = np.zeros((len(semantic), MODEL_STATE_DIM), dtype=np.float32)
            states[:, :STATE_DIM] = semantic
            self.episodes.append({"state": states, "action": actions, "task": tasks})
            all_states.append(states)
            all_actions.append(actions)
        self.ends = np.cumsum([len(row["state"]) for row in self.episodes])
        if int(self.ends[-1]) != self.manifest["agents"][agent]["frames"]:
            raise ValueError("Chair Pi0.5 READY/DONE-6D row count changed")
        anchor_map, self.anchor_audit = audit_anchor_arrays(
            [
                (row["state"][:, :STATE_DIM], row["action"])
                for row in self.episodes
            ],
            stride=anchor_stride,
        )
        self.anchor_frames = [anchor_map[index] for index in range(40)]
        self.anchor_counts = np.asarray(
            [len(frames) for frames in self.anchor_frames], dtype=np.int64
        )
        self.anchor_ends = np.cumsum(self.anchor_counts)
        self.state_stats = array_stats(np.concatenate(all_states))
        self.action_stats = array_stats(np.concatenate(all_actions))
        self.readers = OrderedDict()
        self.tokenizer = None

    @property
    def stats(self) -> dict:
        return {"state": self.state_stats, "action": self.action_stats}

    def __len__(self) -> int:
        return int(self.anchor_ends[-1])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["readers"] = OrderedDict()
        state["tokenizer"] = None
        return state

    def lowdim(self, index: int):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.anchor_ends, index, side="right"))
        first = int(self.anchor_ends[episode - 1]) if episode else 0
        frame = int(self.anchor_frames[episode][index - first])
        row = self.episodes[episode]
        indices = np.minimum(
            np.arange(frame, frame + ACTION_HORIZON), len(row["action"]) - 1
        )
        actions = pack_action(row["action"][indices], self.action_stats)
        state = row["state"][frame]
        low = np.asarray(self.state_stats["q01"], dtype=np.float32)
        high = np.asarray(self.state_stats["q99"], dtype=np.float32)
        state = (2 * (state - low) / (high - low + 1e-6) - 1).astype(np.float32)
        state[STATE_DIM:] = 0.0
        return episode, frame, state, actions, self.tasks[int(row["task"][frame])]

    def __getitem__(self, index: int) -> dict:
        from decord import VideoReader, cpu
        from openpi.models.tokenizer import PaligemmaTokenizer

        episode, frame, state, actions, prompt = self.lowdim(int(index))
        if self.tokenizer is None:
            self.tokenizer = PaligemmaTokenizer(max_len=384)
        tokens, token_mask = self.tokenizer.tokenize(prompt, state)
        images = {}
        for slot, key in {"base_0_rgb": "overhead", "left_wrist_0_rgb": "own_wrist"}.items():
            reader_key = (episode, key)
            if reader_key not in self.readers:
                video = (
                    self.root / "videos/chunk-000" / f"observation.images.{key}"
                    / f"episode_{episode:06d}.mp4"
                )
                self.readers[reader_key] = VideoReader(
                    str(video), ctx=cpu(0), num_threads=1
                )
                while len(self.readers) > 8:
                    self.readers.popitem(last=False)
            self.readers.move_to_end(reader_key)
            images[slot] = self.readers[reader_key][frame].asnumpy()
        images["right_wrist_0_rgb"] = np.zeros_like(images["left_wrist_0_rgb"])
        return {
            "state": state,
            "image": images,
            "image_mask": {
                "base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "actions": actions,
        }


def training_config(
    bundle: Path,
    output: Path,
    *,
    agent: str,
    batch_size: int = 32,
    anchor_stride: int = 1,
):
    from openpi.training import config, optimizer, weight_loaders

    dataset = ChairPi05ReadyDone6Dataset(
        bundle, agent, anchor_stride=anchor_stride
    )
    steps_per_epoch = len(dataset) // batch_size
    model = install_masked_model()(
        pi05=True, action_dim=32, action_horizon=ACTION_HORIZON,
        max_token_len=384, discrete_state_input=True,
        paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
    )

    @dataclasses.dataclass(frozen=True)
    class DataConfig(config.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return config.DataConfig(
                repo_id=f"chair_ready_done6_{agent}",
                asset_id=f"chair_ready_done6_{agent}",
            )

    train = config.TrainConfig(
        name=f"pi05_chair_ready_done6_{agent}", exp_name="epoch10",
        model=model, data=DataConfig(),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(PI05_BASE)),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=max(1, 10 * steps_per_epoch // 20), peak_lr=1e-5,
            decay_steps=10 * steps_per_epoch, decay_lr=1e-6,
        ),
        batch_size=batch_size, num_workers=2,
        num_train_steps=10 * steps_per_epoch, log_interval=50,
        save_interval=steps_per_epoch, keep_period=None, wandb_enabled=False,
        seed=42, fsdp_devices=1,
        assets_base_dir=str(inside(output) / f"{agent}/assets"),
        checkpoint_base_dir=str(inside(output) / f"{agent}/checkpoints"),
        policy_metadata={
            "task": "PegInHole_Middle_Chair_v1", "agent": agent,
            "memory_contract": MEMORY_CONTRACT, "semantic_memory_dim": 6,
            "semantic_state_dim": STATE_DIM, "model_state_dim": MODEL_STATE_DIM,
            "padding_channels": 17,
            "model_state_layout": "joints9_READY3_DONE3_zero_padding17",
            "action_space": "relative_ee_6d_gripper_REQUEST_READY_DONE",
            "physical_episodes": 40, "epochs": 10, "batch_size": batch_size,
            "source_trajectory_hz": 50,
            "observation_anchor_hz": 50 // anchor_stride,
            "anchor_stride": anchor_stride,
            "anchor_sampling": "regular_grid_plus_phase_memory_and_control_transitions",
            "action_target_hz": 50,
            "action_horizon": ACTION_HORIZON,
            "steps_per_epoch": steps_per_epoch,
            "instruction_contract": "episode_static_assignment_and_predecessor_v1",
            "motion_and_binary_training": "joint_from_pi05_base_first_step",
            "binary_positive_weights": PI05_BINARY_POSITIVE_WEIGHTS,
        },
    )
    return train, dataset


__all__ = [
    "ChairPi05ReadyDone6Dataset", "training_config", "install_loader",
    "PI05_BINARY_POSITIVE_WEIGHTS",
]
