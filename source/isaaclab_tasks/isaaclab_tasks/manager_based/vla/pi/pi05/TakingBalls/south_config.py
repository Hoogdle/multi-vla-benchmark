from .base_config import EXPECTED_EPISODES, EXPECTED_FRAMES, MODEL_ACTION_HORIZON, DATASET_SAMPLE_SHAPES
from . import base_config as base
AGENT = 'south'
DATASET_REPO_ID = base.dataset_repo_id(AGENT)


def make_train_config(**kwargs):
    return base.make_train_config(AGENT, **kwargs)
