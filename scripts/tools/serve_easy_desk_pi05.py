#!/usr/bin/env python3
"""Serve one Easy Desk PI0.5 agent with its native 7D EE+gripper and READY output."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


AGENTS = ("north_left", "south_left", "south_right")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--denoising-steps", type=int, default=10)
    return parser.parse_args()


def resize224(image):
    image = np.asarray(image)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.shape[:2] != (224, 224):
        from PIL import Image
        image = np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR))
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got {image.shape}/{image.dtype}")
    return image


class DeskServingPolicy:
    def __init__(self, policy, stats, tokenizer, checkpoint, agent, denoising_steps):
        self.policy = policy
        self.stats = stats
        self.tokenizer = tokenizer
        self.checkpoint = checkpoint
        self.agent = agent
        self.denoising_steps = denoising_steps

    @property
    def metadata(self):
        return {
            **self.policy.metadata,
            "backend": "pi05",
            "task": "PegInHole_Easy_Desk_v3",
            "agent": self.agent,
            "checkpoint": str(self.checkpoint),
            "policy_rng_mode": "episode_seed_and_call_index_v1",
            "action_horizon": 16,
            "runtime_action_dim": 8,
            "action_space": "relative_ee_xyz_axis_angle_gripper_plus_READY",
        }

    def _input(self, observation):
        arm = np.asarray(observation["state.arm_joints"], np.float32)
        grip = np.asarray(observation["state.gripper_joints"], np.float32)
        memory = np.asarray(observation["state.shared_memory"], np.float32)
        state_history = np.concatenate((arm, grip, memory), axis=-1)
        if state_history.shape != (2, 15) or not np.isfinite(state_history).all():
            raise ValueError(f"Expected two 15D measured states, got {state_history.shape}")
        state = np.r_[state_history[-1], np.zeros(17, np.float32)]
        low = np.asarray(self.stats["state"]["q01"], np.float32)
        high = np.asarray(self.stats["state"]["q99"], np.float32)
        if low.shape != (32,) or high.shape != (32,):
            raise ValueError("Checkpoint state normalization is not 32D")
        normalized = (2 * (state - low) / (high - low + 1e-6) - 1).astype(np.float32)
        prompt = observation["annotation.human.action.task_description"]
        if len(prompt) != 1 or not isinstance(prompt[0], str) or not prompt[0].strip():
            raise ValueError("Expected one nonempty task instruction")
        tokens, token_mask = self.tokenizer.tokenize(prompt[0], normalized)
        images = {
            "base_0_rgb": resize224(observation["video.external_north"]),
            "left_wrist_0_rgb": resize224(observation["video.external_south"]),
            "right_wrist_0_rgb": resize224(observation["video.own_wrist"]),
        }
        return {
            "state": normalized,
            "image": images,
            "image_mask": {key: np.True_ for key in images},
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": token_mask,
        }

    def infer(self, observation):
        observation = dict(observation)
        episode_seed = int(observation.pop("__policy_seed__"))
        call_index = int(observation.pop("__policy_call_index__"))
        noise = np.random.default_rng(
            np.random.SeedSequence([episode_seed, call_index])
        ).standard_normal((16, 32), dtype=np.float32)
        raw = np.asarray(self.policy.infer(self._input(observation), noise=noise)["actions"], np.float32)
        if raw.shape != (16, 32) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid PI0.5 output {raw.shape}")
        low = np.asarray(self.stats["action"]["q01"][:6], np.float32)
        high = np.asarray(self.stats["action"]["q99"][:6], np.float32)
        cartesian = ((raw[:, :6] + 1) * 0.5 * (high - low + 1e-6) + low).astype(np.float32)
        return {
            "action.cartesian_translation": cartesian[:, :3],
            "action.cartesian_rotation": cartesian[:, 3:6],
            "action.gripper": np.clip(raw[:, 6:7], -1, 1),
            "ready_probability": np.asarray([np.clip((raw[0, 7] + 1) * 0.5, 0, 1)], np.float32),
        }


def main():
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    visible_devices = [
        value.strip()
        for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if value.strip()
    ]
    if len(visible_devices) != 1:
        raise RuntimeError(
            "Expose exactly one physical GPU through CUDA_VISIBLE_DEVICES; "
            f"received {visible_devices!r}"
        )
    if not (checkpoint / "params").is_dir() or not (checkpoint / "_CHECKPOINT_METADATA").is_file():
        raise FileNotFoundError(f"Incomplete checkpoint: {checkpoint}")
    metadata = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    if not metadata.get("commit_timestamp_nsecs"):
        raise ValueError("Only a committed epoch checkpoint may be served")
    stats_path = checkpoint / "desk_normalization.json"
    stats = json.loads(stats_path.read_text())

    import jax.numpy as jnp
    from openpi.models import model as model_api
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.policies.policy import Policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    # The policy server does not run Isaac Sim.  Load the standalone dataset
    # model definition directly so importing it cannot pull Isaac Lab's Warp
    # and Omniverse runtime into the lightweight OpenPI environment.
    dataset_module_path = Path(
        os.environ.get(
            "EASY_DESK_PI05_DATASET_MODULE",
            _mavla_path('isaaclab', 'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05/PegInHole_Easy_Desk_v3/dataset.py'),
        )
    )
    spec = importlib.util.spec_from_file_location("easy_desk_pi05_dataset", dataset_module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Easy Desk PI0.5 model definition: {dataset_module_path}")
    dataset_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset_module)
    install_masked_model = dataset_module.install_masked_model

    model_config = install_masked_model(ready_positive_weight=1.0, gripper_closed_weight=1.0)(
        pi05=True,
        action_dim=32,
        action_horizon=16,
        max_token_len=384,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    model = model_config.load(model_api.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
    base_policy = Policy(model, sample_kwargs={"num_steps": args.denoising_steps}, metadata={})
    policy = DeskServingPolicy(
        base_policy, stats, PaligemmaTokenizer(max_len=384), checkpoint, args.agent, args.denoising_steps
    )
    print(json.dumps({"event": "easy_desk_pi05_server_ready", **policy.metadata}), flush=True)
    WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
