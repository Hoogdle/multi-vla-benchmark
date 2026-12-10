"""Data preparation only; no new PI0.5 training candidate is launched by this package."""
import dataclasses

from TakingBalls import base_config as original

SOURCE_SHA256 = 'e153cf06467824fc08ddc6f45248a6f38bf98a302a1f0038b2d95f75530020d0'
EXPECTED_FRAMES = {'north': 49917, 'south': 49918}
run_root = original.run_root


def dataset_repo_id(agent):
    if agent not in EXPECTED_FRAMES:
        raise ValueError(agent)
    return f'isaaclab/takingballs_fixed60_temporal_joint10hz_{agent}_v1'


def make_preparation_config(agent):
    # Keep the installed PI0.5 transforms/model shape; use a separate cache ID,
    # assets directory and truthful source metadata for this untrained dataset.
    config = original.make_train_config(agent)
    return dataclasses.replace(config,
        data=dataclasses.replace(config.data, repo_id=dataset_repo_id(agent)),
        policy_metadata=dict(config.policy_metadata, source_manifest_sha256=SOURCE_SHA256,
                             preparation_only=True, temporal_sampling=True))
