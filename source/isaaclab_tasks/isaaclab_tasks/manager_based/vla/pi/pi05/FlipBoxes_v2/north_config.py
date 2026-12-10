"""north Franka 전용 PI0.5 config entrypoint."""

from . import base_config as _base
from .flipboxes_contract import (
    ACTION_DIM,
    ACTION_HORIZON,
    ACTION_REPRESENTATION as _ACTION_REPRESENTATION,
    TASK_LANGUAGE as _LANG,
)

AGENT = "north"
DATASET_REPO_ID = _base.dataset_repo_id(AGENT)
# 성공 시연 수집을 정확히 50개에서 끝낸 canonical dataset의 고정 계약이다.
# metadata가 이 값과 다르면 norm-stat 계산이나 학습을 시작하기 전에 즉시 중단한다.
# 따라서 실수로 예전 4-demo dataset 또는 50개를 넘는 dataset을 학습할 수 없다.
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
    *, exp_name="flipboxes_north_lora_max50", num_train_steps=30_000, batch_size=32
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
