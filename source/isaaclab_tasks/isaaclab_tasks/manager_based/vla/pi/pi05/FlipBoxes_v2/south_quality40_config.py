"""품질 선별 40개 시연으로 학습하는 south Franka PI0.5 설정."""

from . import base_config as _base
from .flipboxes_contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_REPRESENTATION as _ACTION_REPRESENTATION,
    TASK_LANGUAGE as _LANG,
)

AGENT = "south"
DATASET_REPO_ID = "isaaclab/flipboxes_south_pi05_quality40"
EXPECTED_EPISODES = 40
EXPECTED_FRAMES = 84_193
MAXIMUM_DEMONSTRATIONS = 40
DATASET_ACTION_DIM = ACTION_DIM
DATASET_SAMPLE_SHAPES = _base.DATASET_SAMPLE_SHAPES
TASK_LANGUAGE = _LANG[AGENT]
MODEL_ACTION_HORIZON = ACTION_HORIZON
MODEL_ACTION_DIM = _base.MODEL_ACTION_DIM
NORM_STATS_MANIFEST = "flipboxes_quality40_norm_manifest.json"
ACTION_REPRESENTATION = _ACTION_REPRESENTATION


def make_model_config():
    return _base.make_model_config()


def make_train_config(
    *, exp_name="flipboxes_south_quality40_15epoch", num_train_steps=39_480, batch_size=32
):
    return _base.make_train_config(
        AGENT,
        exp_name=exp_name,
        num_train_steps=num_train_steps,
        batch_size=batch_size,
        repo_id=DATASET_REPO_ID,
        maximum_demonstrations=MAXIMUM_DEMONSTRATIONS,
    )


def validate_normalization_action(raw_action, transformed_action):
    return _base.validate_normalization_action(raw_action, transformed_action)


def make_norm_manifest(*, norm_stats_sha256, action_horizon):
    return _base.make_norm_manifest(
        AGENT,
        norm_stats_sha256=norm_stats_sha256,
        action_horizon=action_horizon,
        repo_id=DATASET_REPO_ID,
        maximum_demonstrations=MAXIMUM_DEMONSTRATIONS,
    )
