"""Derive audited Pi0.5 NPZ views for every Chair agent from immutable parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .a100_paths import configure, inside
from .train_a100_groot import atomic_json
from .training_contract import AGENTS, digest, validate_prepared_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-bundle", type=Path, required=True)
    args = parser.parse_args()
    configure()
    bundle = inside(args.dataset_bundle)
    manifest = validate_prepared_dataset(bundle)
    audit_path = bundle / "pi05/all_agents_extension_audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)

    import pandas as pd

    reports = {}
    created = []
    try:
        for agent in AGENTS:
            if agent == "north_left":
                continue
            target = bundle / "pi05" / agent
            if target.exists():
                raise FileExistsError(target)
            target.mkdir(parents=True)
            created.append(target)
            hashes = {}
            frames = 0
            for episode in range(40):
                source = (
                    bundle / "groot" / agent / "data/chunk-000"
                    / f"episode_{episode:06d}.parquet"
                )
                table = pd.read_parquet(source)
                states = np.stack(table["observation.state"]).astype(np.float32)
                actions = np.stack(table["action"]).astype(np.float32)
                tasks = table["task_index"].to_numpy(dtype=np.int64)
                if states.shape != (len(table), 41) or actions.shape != (len(table), 11):
                    raise ValueError(f"Unexpected Chair arrays: {source}")
                destination = target / f"episode_{episode:06d}.npz"
                np.savez_compressed(
                    destination, state=states, action=actions, task_index=tasks
                )
                relative = str(destination.relative_to(bundle))
                hashes[relative] = digest(destination)
                frames += len(table)
            if frames != manifest["agents"][agent]["frames"]:
                raise ValueError(f"Frame count mismatch for {agent}: {frames}")
            reports[agent] = {
                "episodes": 40,
                "frames": frames,
                "source": f"groot/{agent}/data/chunk-000",
                "files_sha256": hashes,
            }
        atomic_json(
            audit_path,
            {
                "schema": "chair_pi05_all_agents_extension_v1",
                "passed": True,
                "base_manifest_sha256": digest(bundle / "manifest.json"),
                "derivation": "lossless state/action/task_index projection from audited parquet",
                "agents": reports,
            },
        )
    except BaseException:
        # Partial directories are intentionally preserved for forensic inspection;
        # the absent audit prevents either view from being used for training.
        raise


if __name__ == "__main__":
    main()
