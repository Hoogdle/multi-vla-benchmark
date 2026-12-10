"""north/south PI0.5 config를 만드는 공통 factory.

두 agent는 서로 다른 dataset·checkpoint·normalization 통계를 가지지만 model 구조와
transform은 같다. agent 이름을 받는 factory로 중복 설정이 어긋나는 일을 막는다.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from typing_extensions import override

import openpi.models.pi0_config as pi0_config
from openpi.training import config as openpi_config
from openpi.training import optimizer as optimizer_config
from openpi.training import weight_loaders
import openpi.transforms as transforms

from .flipboxes_contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_REPRESENTATION,
    MAX_DEMONSTRATIONS,
    STATE_DIM,
    STATE_REPRESENTATION,
    TASK_ID,
    TASK_LANGUAGE,
)
from .flipboxes_policy import FlipBoxesInputs, FlipBoxesOutputs


THIS_DIR = Path(__file__).resolve().parent
MODEL_ACTION_DIM = 32
NORM_STATS_MANIFEST = "flipboxes_norm_manifest.json"
DATASET_SAMPLE_SHAPES = {
    "observation.state": (STATE_DIM,),
    "observation.images.own_wrist": (3, 224, 224),
    "observation.images.external_north": (3, 224, 224),
    "observation.images.external_south": (3, 224, 224),
    "action": (ACTION_HORIZON, ACTION_DIM),
}


@dataclasses.dataclass(frozen=True)
class LeRobotFlipBoxesDataConfig(openpi_config.DataConfigFactory):
    """LeRobot local semantic key를 model transform 입력 key로 repack한다."""

    @override
    def create(self, assets_dirs: Path, model_config) -> openpi_config.DataConfig:
        repack = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/own_wrist_image": "observation.images.own_wrist",
                        "observation/external_north_image": "observation.images.external_north",
                        "observation/external_south_image": "observation.images.external_south",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = transforms.Group(
            inputs=[FlipBoxesInputs(model_type=model_config.model_type)],
            outputs=[FlipBoxesOutputs()],
        )
        # action은 이미 Isaac Differential IK가 받는 relative 6D command다. state는
        # joint position 9D이고 action은 Cartesian 6D이므로 DeltaActions(action-state)는
        # 차원과 단위 모두 성립하지 않는다.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=openpi_config.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


def dataset_repo_id(agent: str) -> str:
    return f"isaaclab/flipboxes_{agent}_pi05_max50"


def make_model_config() -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        action_dim=MODEL_ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )


def read_dataset_counts(
    repo_id: str, *, maximum_demonstrations: int = MAX_DEMONSTRATIONS
) -> tuple[int, int]:
    """현재 cache에 연결된 실제 dataset 수를 읽고 config별 상한을 강제한다."""

    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

    metadata = LeRobotDatasetMetadata(repo_id)
    episodes, frames = int(metadata.total_episodes), int(metadata.total_frames)
    if not 1 <= maximum_demonstrations <= MAX_DEMONSTRATIONS:
        raise ValueError(
            f"maximum_demonstrations must be in [1,{MAX_DEMONSTRATIONS}], "
            f"got {maximum_demonstrations}"
        )
    if not 1 <= episodes <= maximum_demonstrations:
        raise RuntimeError(
            f"Dataset episodes must be in [1,{maximum_demonstrations}], got {episodes}"
        )
    if frames <= 0:
        raise RuntimeError("Dataset has no frames")
    return episodes, frames


def validate_normalization_action(raw_action: np.ndarray, transformed_action: np.ndarray) -> None:
    """normalization 전에 relative action이 delta/absolute로 바뀌지 않았는지 확인한다."""

    if raw_action.shape != transformed_action.shape or not np.allclose(
        raw_action, transformed_action, rtol=0.0, atol=1e-7
    ):
        raise RuntimeError("PI transform changed the FlipBoxes raw relative IK action")


def make_norm_manifest(
    agent: str,
    *,
    norm_stats_sha256: str,
    action_horizon: int,
    repo_id: str | None = None,
    maximum_demonstrations: int = MAX_DEMONSTRATIONS,
) -> dict:
    repo_id = repo_id or dataset_repo_id(agent)
    episodes, frames = read_dataset_counts(
        repo_id, maximum_demonstrations=maximum_demonstrations
    )
    return {
        "agent": agent,
        "action_representation": ACTION_REPRESENTATION,
        "state_representation": STATE_REPRESENTATION,
        "action_transform": "identity_before_normalization",
        "dataset_episodes": episodes,
        "dataset_frames": frames,
        "maximum_demonstrations": maximum_demonstrations,
        "action_horizon": action_horizon,
        "norm_stats_sha256": norm_stats_sha256,
    }


def make_train_config(
    agent: str,
    *,
    exp_name: str,
    num_train_steps: int = 30_000,
    batch_size: int = 32,
    repo_id: str | None = None,
    maximum_demonstrations: int = MAX_DEMONSTRATIONS,
) -> openpi_config.TrainConfig:
    if agent not in TASK_LANGUAGE:
        raise KeyError(f"Unknown FlipBoxes agent: {agent}")
    model = make_model_config()
    repo_id = repo_id or dataset_repo_id(agent)
    episodes, _ = read_dataset_counts(
        repo_id, maximum_demonstrations=maximum_demonstrations
    )
    return openpi_config.TrainConfig(
        name=f"pi05_flipboxes_{agent}_lora",
        exp_name=exp_name,
        model=model,
        data=LeRobotFlipBoxesDataConfig(
            repo_id=repo_id,
            base_config=openpi_config.DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params"
        ),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        optimizer=optimizer_config.AdamW(clip_gradient_norm=1.0),
        lr_schedule=optimizer_config.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            # 30k 고정이면 quality40의 39,480-step run 마지막 9,480 step이 이미
            # schedule 끝에 머문다. 요청한 전체 15 epoch에 맞춰 cosine을 펼친다.
            decay_steps=num_train_steps,
            decay_lr=2.5e-6,
        ),
        batch_size=batch_size,
        num_workers=4,
        num_train_steps=num_train_steps,
        log_interval=100,
        save_interval=1_000,
        keep_period=5_000,
        wandb_enabled=False,
        seed=42 if agent == "north" else 43,
        assets_base_dir=str(THIS_DIR / "artifacts" / agent / "assets"),
        checkpoint_base_dir=str(THIS_DIR / "artifacts" / agent / "checkpoints"),
        policy_metadata={
            "task": TASK_ID,
            "agent": agent,
            "dataset_episodes": episodes,
            "maximum_demonstrations": maximum_demonstrations,
            "action_space": ACTION_REPRESENTATION,
            "state_input": STATE_REPRESENTATION,
        },
    )
