"""south Franka 전용 PI0.5 config entrypoint."""

from . import base_config as _base
from .flipboxes_contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_REPRESENTATION as _ACTION_REPRESENTATION,
    TASK_LANGUAGE as _LANG,
)

AGENT = "south"
DATASET_REPO_ID = _base.dataset_repo_id(AGENT)
# north와 같은 50개의 물리 trajectory에서 south agent 관측·action만 분리했다.
# 두 dataset이 서로 다른 50개라는 뜻이 아니며, frame 수도 반드시 동일해야 한다.
EXPECTED_EPISODES = 50
EXPECTED_FRAMES = 102_776
DATASET_ACTION_DIM = ACTION_DIM
DATASET_SAMPLE_SHAPES = _base.DATASET_SAMPLE_SHAPES
TASK_LANGUAGE = _LANG[AGENT]
MODEL_ACTION_HORIZON = ACTION_HORIZON
MODEL_ACTION_DIM = _base.MODEL_ACTION_DIM
NORM_STATS_MANIFEST = _base.NORM_STATS_MANIFEST
ACTION_REPRESENTATION = _ACTION_REPRESENTATION


def make_model_config():
    return _base.make_model_config()


def make_train_config(
    *, exp_name="flipboxes_south_lora_max50", num_train_steps=30_000, batch_size=32
):
    return _base.make_train_config(
        AGENT,
        exp_name=exp_name,
        num_train_steps=num_train_steps,
        batch_size=batch_size,
    )


def validate_normalization_action(raw_action, transformed_action):
    return _base.validate_normalization_action(raw_action, transformed_action)


def make_norm_manifest(*, norm_stats_sha256, action_horizon):
    return _base.make_norm_manifest(
        AGENT, norm_stats_sha256=norm_stats_sha256, action_horizon=action_horizon
    )
