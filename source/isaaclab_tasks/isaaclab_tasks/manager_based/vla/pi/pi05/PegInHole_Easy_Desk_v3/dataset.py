"""Audited PI0.5 view of the Desk native Cartesian LeRobot dataset."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

from collections import OrderedDict
import dataclasses
import json
from pathlib import Path
import os

import numpy as np


AGENTS = ("north_left", "south_left", "south_right")
PHASES = ("inspect", "pick", "stage", "insert", "clear", "verify", "button", "done")
EPISODES = 50
STATE_DIM = 15
STORED_ACTION_DIM = 9
RUNTIME_ACTION_DIM = 8
ACTION_HORIZON = 16
PI_STATE_DIM = 32


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def select_pi_state(full_state: np.ndarray, agent: str) -> np.ndarray:
    """Zero-pad the complete 15D READY/DONE observation to PI0.5's 32D input."""

    full_state = np.asarray(full_state, dtype=np.float32)
    if full_state.shape != (STATE_DIM,):
        raise ValueError(f"Desk PI0.5 expects {STATE_DIM}D state, got {full_state.shape}")
    selected = np.r_[full_state, np.zeros(PI_STATE_DIM - STATE_DIM, dtype=np.float32)]
    if selected.shape != (PI_STATE_DIM,):
        raise AssertionError(f"Desk PI state projection is {selected.shape}")
    return selected


def ready_valid(full_state: np.ndarray, action: np.ndarray, agent: str) -> bool:
    index = AGENTS.index(agent)
    guard = int(np.asarray(action, dtype=np.float32)[8])
    return bool(
        guard // (len(AGENTS) + 1) == PHASES.index("stage")
        and guard % (len(AGENTS) + 1) == index
        and np.asarray(full_state, dtype=np.float32)[9 + index] < 0.5
    )


def pack_action(
    action_chunk: np.ndarray,
    state_chunk: np.ndarray,
    stats: dict,
    agent: str,
) -> np.ndarray:
    action_chunk = np.asarray(action_chunk, dtype=np.float32)
    state_chunk = np.asarray(state_chunk, dtype=np.float32)
    if action_chunk.shape != (ACTION_HORIZON, STORED_ACTION_DIM):
        raise ValueError(f"Desk PI0.5 action chunk is {action_chunk.shape}")
    if state_chunk.shape != (ACTION_HORIZON, STATE_DIM):
        raise ValueError(f"Desk PI0.5 state chunk is {state_chunk.shape}")
    output = np.zeros((ACTION_HORIZON, 32), dtype=np.float32)
    low = np.asarray(stats["q01"][:6], dtype=np.float32)
    high = np.asarray(stats["q99"][:6], dtype=np.float32)
    output[:, :6] = 2.0 * (action_chunk[:, :6] - low) / (high - low + 1e-6) - 1.0
    output[:, 6] = action_chunk[:, 6]              # signed gripper
    output[:, 7] = 2.0 * action_chunk[:, 7] - 1.0 # binary READY
    # Training-only metadata; neither channel is presented at inference.
    output[:, 8] = (action_chunk[:, 8] == action_chunk[0, 8]).astype(np.float32)
    output[:, 9] = np.asarray(
        [ready_valid(state, action, agent) for state, action in zip(state_chunk, action_chunk)],
        dtype=np.float32,
    )
    return output


class DeskPi05Dataset:
    def __init__(self, bundle: str | Path, agent: str = "north_left") -> None:
        import pandas as pd

        if agent not in AGENTS:
            raise ValueError(f"Unknown Desk agent: {agent}")
        self.bundle = Path(bundle).expanduser().resolve()
        self.agent = agent
        manifest_path = self.bundle / "manifest.json"
        audit_path = self.bundle / "full_source_audit.json"
        if not manifest_path.is_file() or not audit_path.is_file():
            raise FileNotFoundError("Desk portable manifest/full audit missing")
        self.manifest = json.loads(manifest_path.read_text())
        audit = json.loads(audit_path.read_text())
        if (
            self.manifest.get("passed") is not True
            or self.manifest.get("physical_episodes") != EPISODES
            or self.manifest.get("state_dim") != STATE_DIM
            or self.manifest.get("runtime_action_dim") != RUNTIME_ACTION_DIM
            or self.manifest.get("stored_action_dim") != STORED_ACTION_DIM
            or self.manifest.get("action_representation")
            != "native_relative_ee_xyz_axis_angle_plus_gripper_READY_10hz"
            or self.manifest.get("joint_label_source") is not None
            or self.manifest.get("vlm_output_in_vla_dataset") is not False
            or audit.get("passed") is not True
            or audit.get("maximum_exact_value_error") != {"state": 0.0, "action": 0.0}
        ):
            raise ValueError("Desk PI0.5 requires the audited final Cartesian dataset")
        self.manifest_sha256 = sha256(manifest_path)
        self.root = self.bundle / agent
        info = json.loads((self.root / "meta/info.json").read_text())
        if info.get("total_episodes") != EPISODES or info.get("fps") != 10:
            raise ValueError("Desk LeRobot metadata differs from final 50x10Hz contract")
        self.tasks = {
            row["task_index"]: row["task"]
            for row in map(json.loads, (self.root / "meta/tasks.jsonl").read_text().splitlines())
        }
        self.episodes = []
        all_states, all_actions = [], []
        for episode_index in range(EPISODES):
            path = self.root / "data/chunk-000" / f"episode_{episode_index:06d}.parquet"
            table = pd.read_parquet(path)
            full_states = np.stack(table["observation.state"]).astype(np.float32)
            actions = np.stack(table["action"]).astype(np.float32)
            tasks = table["task_index"].to_numpy(dtype=np.int64)
            if (
                full_states.ndim != 2
                or full_states.shape[1] != STATE_DIM
                or actions.shape != (len(full_states), STORED_ACTION_DIM)
                or tasks.shape != (len(full_states),)
                or not np.isfinite(full_states).all()
                or not np.isfinite(actions).all()
            ):
                raise ValueError(f"Malformed Desk episode: {path}")
            states = np.stack([select_pi_state(value, agent) for value in full_states])
            self.episodes.append(
                {"full_state": full_states, "state": states, "action": actions, "task": tasks}
            )
            all_states.append(states)
            all_actions.append(actions)
        self.ends = np.cumsum([len(episode["state"]) for episode in self.episodes])
        expected = self.manifest["checks"][AGENTS.index(agent)]["frames"]
        if int(self.ends[-1]) != expected:
            raise ValueError(f"Desk PI0.5 rows {self.ends[-1]} != audited {expected}")
        self.state_stats = array_stats(np.concatenate(all_states))
        self.action_stats = array_stats(np.concatenate(all_actions))
        ready_counts = self.manifest["checks"][AGENTS.index(agent)]["ready_class_counts"]
        self.ready_positive_weight = float(ready_counts["negative"] / ready_counts["positive"])
        raw_actions = np.concatenate(all_actions)
        closed = int(np.count_nonzero(raw_actions[:, 6] < 0.0))
        opened = int(len(raw_actions) - closed)
        if closed == 0 or opened == 0:
            raise ValueError("Desk gripper labels must contain open and closed examples")
        self.gripper_closed_weight = float(min(25.0, opened / closed))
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
        indices = np.minimum(np.arange(frame, frame + ACTION_HORIZON), len(episode["action"]) - 1)
        actions = pack_action(
            episode["action"][indices], episode["full_state"][indices], self.action_stats, self.agent
        )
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
            "base_0_rgb": "external_north",
            "left_wrist_0_rgb": "external_south",
            "right_wrist_0_rgb": "own_wrist",
        }.items():
            reader_key = (episode, key)
            if reader_key not in self.readers:
                video = (
                    self.root / "videos/chunk-000" / f"observation.images.{key}"
                    / f"episode_{episode:06d}.mp4"
                )
                if not video.is_file():
                    raise FileNotFoundError(video)
                self.readers[reader_key] = VideoReader(str(video), ctx=cpu(0), num_threads=1)
                while len(self.readers) > 12:
                    self.readers.popitem(last=False)
            self.readers.move_to_end(reader_key)
            image = self.readers[reader_key][frame].asnumpy()
            if image.shape[:2] != (224, 224):
                from PIL import Image

                image = np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR))
            images[slot] = image
        return {
            "state": state,
            "image": images,
            "image_mask": {key: np.True_ for key in images},
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
            "actions": actions,
        }


def install_masked_model(*, ready_positive_weight: float, gripper_closed_weight: float):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as model_api
    from openpi.models import pi0, pi0_config

    class MaskedDeskPi0(pi0.Pi0):
        def compute_loss(self, rng, observation, actions, *, train=False):
            phase_valid = actions[..., 8]
            ready_loss_valid = actions[..., 9]
            targets = actions.at[..., 8:].set(0)
            preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
            observation = model_api.preprocess_observation(preprocess_rng, observation, train=train)
            noise = jax.random.normal(noise_rng, targets.shape)
            time_value = jax.random.beta(time_rng, 1.5, 1, targets.shape[:-2]) * 0.999 + 0.001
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
            squared = jnp.square(velocity[..., :RUNTIME_ACTION_DIM] - u_t[..., :RUNTIME_ACTION_DIM])
            weight = jnp.broadcast_to(phase_valid[..., None], squared.shape)
            weight = weight.at[..., 6].multiply(jnp.where(
                targets[..., 6] < 0.0, gripper_closed_weight, 1.0
            ))
            ready_weight = jnp.where(targets[..., 7] > 0.0, ready_positive_weight, 1.0)
            weight = weight.at[..., 7].set(phase_valid * ready_loss_valid * ready_weight)
            return jnp.sum(squared * weight, axis=(-2, -1)) / jnp.maximum(jnp.sum(weight, axis=(-2, -1)), 1)

    @dataclasses.dataclass(frozen=True)
    class Config(pi0_config.Pi0Config):
        def create(self, rng):
            return MaskedDeskPi0(self, rngs=nnx.Rngs(rng))

    return Config


def training_config(bundle: Path, output: Path, *, agent: str, batch_size: int, epochs: int):
    # Initialize pandas/pyarrow before JAX creates its native thread pools.  On
    # the A100 image, importing JAX first can make the first parquet scan crash
    # in the Arrow native library.
    dataset = DeskPi05Dataset(bundle, agent=agent)
    from openpi.training import config, optimizer, weight_loaders

    steps_per_epoch = len(dataset) // batch_size
    model = install_masked_model(
        ready_positive_weight=dataset.ready_positive_weight,
        gripper_closed_weight=dataset.gripper_closed_weight,
    )(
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
            return config.DataConfig(repo_id=f"desk_physical50_{agent}", asset_id=f"desk_physical50_{agent}")

    train_config = config.TrainConfig(
        name=f"pi05_desk_physical50_{agent}",
        exp_name="epoch15",
        model=model,
        data=DataConfig(),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            os.environ.get(
                "DESK_PI05_BASE_CHECKPOINT",
                _mavla_path('isaaclab', 'coverobjects_runs/cache/openpi/openpi-assets/checkpoints/pi05_base/params'),
            )
        ),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=max(1, epochs * steps_per_epoch // 20),
            peak_lr=1e-5,
            decay_steps=epochs * steps_per_epoch,
            decay_lr=1e-6,
        ),
        batch_size=batch_size,
        num_workers=2,
        num_train_steps=epochs * steps_per_epoch,
        log_interval=50,
        save_interval=steps_per_epoch,
        keep_period=None,
        wandb_enabled=False,
        seed=42,
        fsdp_devices=1,
        assets_base_dir=str(output / agent / "assets"),
        checkpoint_base_dir=str(output / agent / "checkpoints"),
        policy_metadata={
            "task": "PegInHole_Easy_Desk_v3",
            "agent": agent,
            "action_space": "relative_ee_xyz_axis_angle_gripper_READY",
            "raw_state_dim": STATE_DIM,
            "pi_state_dim": PI_STATE_DIM,
            "physical_episodes": EPISODES,
            "epochs": epochs,
            "batch_size": batch_size,
            "steps_per_epoch": steps_per_epoch,
            "instruction_source": "simulator_oracle_plan_compiler",
            "vlm_output_in_vla_dataset": False,
            "phase_crossing_targets_masked": True,
            "ready_positive_weight": dataset.ready_positive_weight,
            "gripper_closed_weight": dataset.gripper_closed_weight,
        },
    )
    return train_config, dataset


def install_loader(dataset: DeskPi05Dataset) -> None:
    from openpi.training import data_loader

    def create(
        data_config, model_config, action_horizon, batch_size, *, sharding=None,
        skip_norm_stats=False, shuffle=False, num_batches=None, num_workers=0,
        seed=0, framework="jax",
    ):
        if action_horizon != ACTION_HORIZON or framework != "jax" or not shuffle:
            raise ValueError("Unexpected Desk PI0.5 loader request")
        loader = data_loader.TorchDataLoader(
            dataset, local_batch_size=batch_size, sharding=sharding, shuffle=True,
            num_batches=num_batches, num_workers=num_workers, seed=seed, framework=framework,
        )
        return data_loader.DataLoaderImpl(data_config, loader)

    data_loader.create_torch_data_loader = create
