"""Bind an audited PI-compatible LeRobot dataset and compute train-only normalization."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .shared import paths, task_contract as task
from coverobjects_shared.dataset_contract import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation", help="Bind held-out data to a separate cache ID, reusing training normalization")
    parser.add_argument("--agent", choices=task.AGENTS, required=True)
    args = parser.parse_args()
    root, output = paths.artifact_path(args.dataset), paths.artifact_path(args.output)
    _, digest = validate_dataset(root)
    validation_root = paths.artifact_path(args.validation) if args.validation else None
    if validation_root:
        validate_dataset(validation_root, training_root=root)
    paths.configure_caches()
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np
    import pyarrow.parquet as pq
    from openpi.shared import normalize
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    from .base_config import make_train_config, dataset_repo_id
    cfg = make_train_config(args.agent, output=output)
    link = HF_LEROBOT_HOME / dataset_repo_id(args.agent)
    paths.artifact_path(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.resolve() != root / args.agent:
            raise ValueError("Refusing to replace another dataset's cache link")
    else:
        link.symlink_to(root / args.agent, target_is_directory=True)
    if validation_root:
        validation_link = HF_LEROBOT_HOME / dataset_repo_id(args.agent, validation=True)
        paths.artifact_path(validation_link)
        if validation_link.exists() or validation_link.is_symlink():
            if validation_link.resolve() != validation_root / args.agent:
                raise ValueError("Held-out cache ID already points to another dataset")
        else:
            validation_link.symlink_to(validation_root / args.agent, target_is_directory=True)
    states, actions = [], []
    for path in sorted((root / args.agent).glob("data/**/*.parquet")):
        table = pq.read_table(path)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        stored_action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if (state.shape != (len(table), task.STATE_DIM)
                or stored_action.shape != (len(table), task.TRAINING_ACTION_DIM)):
            raise ValueError("PI0.5 numeric contract mismatch")
        action = stored_action[:, :task.ACTION_DIM]
        states.append(state)
        # Match absolute-action horizon repetition at episode boundaries.
        actions.append(action[np.minimum(np.arange(len(table))[:, None] + np.arange(16), len(table)-1)].reshape(-1, task.ACTION_DIM))
    stats = {}
    for name, pieces in (("state", states), ("actions", actions)):
        values = np.concatenate(pieces)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite dataset values")
        stats[name] = normalize.NormStats(mean=values.mean(0), std=values.std(0),
            q01=np.quantile(values, .01, axis=0), q99=np.quantile(values, .99, axis=0))
        # Fixed categorical domains preserve rare READY/DONE/phase bits.
        # These are contract bounds, not statistics borrowed from evaluation data.
        start = 9 if name == "state" else 7
        stats[name].q01[start:] = 0.
        stats[name].q99[start:] = 1.
        if name == "actions":
            stats[name].q01[7] = -1.  # binary gripper uses a signed command
    destination = paths.artifact_path(cfg.assets_dirs / dataset_repo_id(args.agent))
    if (destination / "norm_stats.json").exists():
        raise FileExistsError("Normalization exists; use a new training output directory")
    normalize.save(destination, stats)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.agent}_preparation.json").write_text(json.dumps({"dataset": str(root),
        "dataset_manifest_sha256": digest, "normalization": str(destination), "agent": args.agent,
        "norm_stats_sha256": hashlib.sha256((destination / "norm_stats.json").read_bytes()).hexdigest(),
        "categorical_bounds": "fixed_task_contract"}, indent=2))


if __name__ == "__main__":
    main()
