"""π0.5 dataset view over the audited Chair LeRobot bundle."""

from __future__ import annotations

from collections import OrderedDict
import dataclasses
import json
from pathlib import Path

import numpy as np

from .a100_paths import PI05_BASE, inside
from .training_contract import AGENTS, digest, validate_prepared_dataset


RUNTIME_ACTION_DIM = 10
ACTION_HORIZON = 16
PI_STATE_DIM = 32
PI05_BINARY_POSITIVE_WEIGHTS = {
    "gripper_closed": 4.5167998594888905,
    "request": 2.0,
    "ready": 2.0,
    "done": 25.0,
}


def validate_pi05_agent_view(bundle: Path, agent: str, manifest: dict) -> None:
    """Verify the immutable base view or its audited post-hoc agent extension."""

    if agent == "north_left":
        return
    audit_path = bundle / "pi05/all_agents_extension_audit.json"
    audit = json.loads(audit_path.read_text())
    report = audit.get("agents", {}).get(agent, {})
    if (
        audit.get("schema") != "chair_pi05_all_agents_extension_v1"
        or audit.get("passed") is not True
        or report.get("episodes") != 40
        or report.get("frames") != manifest["agents"][agent]["frames"]
        or len(report.get("files_sha256", {})) != 40
    ):
        raise ValueError(f"Chair Pi0.5 {agent} extension audit is invalid")
    for relative, expected in report["files_sha256"].items():
        path = (bundle / relative).resolve()
        if (
            not path.is_relative_to(bundle)
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"Chair Pi0.5 {agent} extension changed: {relative}")


def select_pi_state(full_state: np.ndarray, agent: str) -> np.ndarray:
    """Project the full 41D record to π0.5's fixed 32D state input."""

    full_state = np.asarray(full_state, dtype=np.float32)
    memory = full_state[9:]
    if full_state.shape != (41,) or memory.shape != (32,):
        raise ValueError("Chair π0.5 expects the full recorded 41D state")
    index = AGENTS.index(agent)
    selected_memory = np.r_[
        memory[0:10],       # phase one-hot
        memory[10:13],      # current owner one-hot
        memory[16 + index], # this agent's READY latch
        memory[19:22],      # inserted sockets
        memory[22:25],      # clear agents
        memory[25:28],      # done agents
    ]
    selected = np.r_[full_state[:9], selected_memory].astype(np.float32)
    if selected.shape != (PI_STATE_DIM,):
        raise AssertionError("Chair π0.5 state projection must remain 32D")
    return selected


def array_stats(values: np.ndarray) -> dict:
    values = values.astype(np.float64)
    return {
        key: value.tolist()
        for key, value in {
            "q01": np.quantile(values, 0.01, axis=0),
            "q99": np.quantile(values, 0.99, axis=0),
            "mean": values.mean(0),
            "std": values.std(0),
            "min": values.min(0),
            "max": values.max(0),
        }.items()
    }


def pack_action(chunk: np.ndarray, stats: dict) -> np.ndarray:
    chunk = np.asarray(chunk, dtype=np.float32)
    if chunk.shape != (ACTION_HORIZON, 11):
        raise ValueError("Chair π0.5 action chunk must be 16x11")
    output = np.zeros((ACTION_HORIZON, 32), dtype=np.float32)
    low = np.asarray(stats["q01"][:6], dtype=np.float32)
    high = np.asarray(stats["q99"][:6], dtype=np.float32)
    output[:, :6] = 2.0 * (chunk[:, :6] - low) / (high - low + 1e-6) - 1.0
    output[:, 6] = chunk[:, 6]
    output[:, 7:10] = 2.0 * chunk[:, 7:10] - 1.0
    # Channel 10 is loss metadata and is zeroed before model embedding.
    output[:, 10] = (chunk[:, 10] == chunk[0, 10]).astype(np.float32)
    return output


class ChairPi05Dataset:
    def __init__(self, bundle: str | Path, agent: str = "north_left") -> None:
        if agent not in AGENTS:
            raise ValueError(f"Unknown Chair agent: {agent}")
        self.bundle = inside(bundle)
        self.agent = agent
        self.manifest = validate_prepared_dataset(self.bundle)
        validate_pi05_agent_view(self.bundle, agent, self.manifest)
        self.root = self.bundle / "groot" / agent
        self.tasks = {
            row["task_index"]: row["task"]
            for row in map(
                json.loads,
                (self.root / "meta/tasks.jsonl").read_text().splitlines(),
            )
        }
        self.episodes = []
        all_states, all_actions = [], []
        for episode_index in range(40):
            episode_path = (
                self.bundle / "pi05" / agent / f"episode_{episode_index:06d}.npz"
            )
            with np.load(episode_path, allow_pickle=False) as payload:
                full_states = payload["state"].astype(np.float32)
                actions = payload["action"].astype(np.float32)
                tasks = payload["task_index"].astype(np.int64)
            if (
                full_states.ndim != 2
                or full_states.shape[1] != 41
                or actions.shape != (len(full_states), 11)
                or tasks.shape != (len(full_states),)
            ):
                raise ValueError(f"Malformed Chair π0.5 episode arrays: {episode_path}")
            states = np.stack([select_pi_state(value, agent) for value in full_states])
            self.episodes.append({"state": states, "action": actions, "task": tasks})
            all_states.append(states)
            all_actions.append(actions)
        self.ends = np.cumsum([len(episode["state"]) for episode in self.episodes])
        if int(self.ends[-1]) != self.manifest["agents"][agent]["frames"]:
            raise ValueError("Chair π0.5 rows differ from the audited GR00T dataset")
        self.state_stats = array_stats(np.concatenate(all_states))
        self.action_stats = array_stats(np.concatenate(all_actions))
        self.readers = OrderedDict()
        self.tokenizer = None

    @property
    def stats(self) -> dict:
        return {"state": self.state_stats, "action": self.action_stats}

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["readers"] = OrderedDict()
        state["tokenizer"] = None
        return state

    def lowdim(self, index: int):
        episode_index = int(np.searchsorted(self.ends, index, side="right"))
        first = int(self.ends[episode_index - 1]) if episode_index else 0
        frame = index - first
        episode = self.episodes[episode_index]
        action_indices = np.minimum(
            np.arange(frame, frame + ACTION_HORIZON), len(episode["action"]) - 1
        )
        actions = pack_action(episode["action"][action_indices], self.action_stats)
        state = episode["state"][frame]
        low = np.asarray(self.state_stats["q01"], dtype=np.float32)
        high = np.asarray(self.state_stats["q99"], dtype=np.float32)
        state = (2.0 * (state - low) / (high - low + 1e-6) - 1.0).astype(np.float32)
        return episode_index, frame, state, actions, self.tasks[int(episode["task"][frame])]

    def __getitem__(self, index: int) -> dict:
        from decord import VideoReader, cpu
        from openpi.models.tokenizer import PaligemmaTokenizer

        episode, frame, state, actions, prompt = self.lowdim(int(index))
        if self.tokenizer is None:
            self.tokenizer = PaligemmaTokenizer(max_len=384)
        tokens, token_mask = self.tokenizer.tokenize(prompt, state)
        images = {}
        for slot, key in {
            "base_0_rgb": "overhead",
            "left_wrist_0_rgb": "own_wrist",
        }.items():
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
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "actions": actions,
        }


def install_masked_model():
    """Mask future controller phases without exposing the guard to the model."""

    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_api
    from openpi.models import pi0, pi0_config

    class MaskedPi0(pi0.Pi0):
        def compute_loss(self, rng, observation, actions, *, train=False):
            valid = actions[..., 10]
            targets = actions.at[..., 10:].set(0)
            preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
            observation = model_api.preprocess_observation(
                preprocess_rng, observation, train=train
            )
            noise = jax.random.normal(noise_rng, targets.shape)
            time_value = (
                jax.random.beta(time_rng, 1.5, 1, targets.shape[:-2]) * 0.999
                + 0.001
            )
            x_t = time_value[..., None, None] * noise + (1 - time_value[..., None, None]) * targets
            u_t = noise - targets
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, time_value
            )
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            attention_mask = pi0.make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            (_, suffix_output), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attention_mask,
                positions=positions, adarms_cond=[None, adarms_cond]
            )
            velocity = self.action_out_proj(suffix_output[:, -self.action_horizon :])
            squared = jnp.square(
                velocity[..., :RUNTIME_ACTION_DIM]
                - u_t[..., :RUNTIME_ACTION_DIM]
            )
            coordinate_weight = jnp.ones_like(squared)
            coordinate_weight = coordinate_weight.at[..., 6].set(jnp.where(
                targets[..., 6] < 0.0,
                PI05_BINARY_POSITIVE_WEIGHTS["gripper_closed"], 1.0,
            ))
            for channel, name in ((7, "request"), (8, "ready"), (9, "done")):
                coordinate_weight = coordinate_weight.at[..., channel].set(jnp.where(
                    targets[..., channel] > 0.0,
                    PI05_BINARY_POSITIVE_WEIGHTS[name], 1.0,
                ))
            errors = jnp.sum(squared * coordinate_weight, axis=-1) / jnp.sum(
                coordinate_weight, axis=-1
            )
            return jnp.sum(errors * valid, axis=-1) / jnp.maximum(
                jnp.sum(valid, axis=-1), 1
            )

    @dataclasses.dataclass(frozen=True)
    class Config(pi0_config.Pi0Config):
        def create(self, rng):
            return MaskedPi0(self, rngs=nnx.Rngs(rng))

    return Config


def training_config(
    bundle: Path,
    output: Path,
    *,
    agent: str = "north_left",
    batch_size: int = 32,
):
    from openpi.training import config, optimizer, weight_loaders

    if agent not in AGENTS:
        raise ValueError(f"Unknown Chair agent: {agent}")
    dataset = ChairPi05Dataset(bundle, agent=agent)
    steps_per_epoch = len(dataset) // batch_size
    model = install_masked_model()(
        pi05=True,
        action_dim=32,
        action_horizon=ACTION_HORIZON,
        max_token_len=384,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )

    @dataclasses.dataclass(frozen=True)
    class DataConfig(config.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return config.DataConfig(
                repo_id=f"chair_physical40_{agent}",
                asset_id=f"chair_physical40_{agent}",
            )

    train_config = config.TrainConfig(
        name=f"pi05_chair_physical40_{agent}",
        exp_name="epoch15",
        model=model,
        data=DataConfig(),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(PI05_BASE)),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=max(1, 15 * steps_per_epoch // 20),
            peak_lr=1e-5,
            decay_steps=15 * steps_per_epoch,
            decay_lr=1e-6,
        ),
        batch_size=batch_size,
        num_workers=2,
        num_train_steps=15 * steps_per_epoch,
        log_interval=50,
        save_interval=steps_per_epoch,
        keep_period=None,
        wandb_enabled=False,
        seed=42,
        fsdp_devices=1,
        assets_base_dir=str(inside(output) / f"{agent}/assets"),
        checkpoint_base_dir=str(inside(output) / f"{agent}/checkpoints"),
        policy_metadata={
            "task": "PegInHole_Middle_Chair_v1",
            "agent": agent,
            "action_space": "relative_ee_6d_gripper_REQUEST_READY_DONE",
            "raw_state_dim": 41,
            "pi_state_dim": 32,
            "pi_state_projection": "joints9_phase10_owner3_own_ready1_inserted3_clear3_done3",
            "physical_episodes": 40,
            "epochs": 15,
            "batch_size": batch_size,
            "steps_per_epoch": steps_per_epoch,
            "checkpoint_retention": "orbax_max_to_keep_1_keep_period_none",
            "instruction_source": "simulator_oracle_plan_compiler",
            "motion_and_binary_training": "joint_from_pi05_base_first_step",
            "binary_positive_weights": PI05_BINARY_POSITIVE_WEIGHTS,
            "done_positive_weight_cap": 25.0,
        },
    )
    return train_config, dataset


def install_loader(dataset: ChairPi05Dataset) -> None:
    from openpi.training import data_loader

    def create(
        data_config,
        model_config,
        action_horizon,
        batch_size,
        *,
        sharding=None,
        skip_norm_stats=False,
        shuffle=False,
        num_batches=None,
        num_workers=0,
        seed=0,
        framework="jax",
    ):
        if action_horizon != ACTION_HORIZON or framework != "jax" or not shuffle:
            raise ValueError("Unexpected Chair π0.5 loader request")
        loader = data_loader.TorchDataLoader(
            dataset,
            local_batch_size=batch_size,
            sharding=sharding,
            shuffle=True,
            num_batches=num_batches,
            num_workers=num_workers,
            seed=seed,
            framework=framework,
        )
        return data_loader.DataLoaderImpl(data_config, loader)

    data_loader.create_torch_data_loader = create
