"""Create audited NPZ views so OpenPI never imports pyarrow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .a100_paths import configure, inside
from .ready_done6_contract import validate_dataset
from .train_a100_groot import atomic_json
from .training_contract import AGENTS, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    configure()
    root = inside(args.dataset)
    manifest = validate_dataset(root)
    audit_path = root / "pi05/audit.json"
    if audit_path.exists():
        raise FileExistsError(audit_path)
    import pyarrow.parquet as pq

    reports = {}
    for agent in AGENTS:
        target = root / "pi05" / agent
        if target.exists():
            raise FileExistsError(target)
        target.mkdir(parents=True)
        hashes = {}
        frames = 0
        for episode in range(40):
            source = root / "groot" / agent / "data/chunk-000" / f"episode_{episode:06d}.parquet"
            table = pq.read_table(
                source, columns=["observation.state", "action", "task_index"]
            )
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            task = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
            if state.shape != (len(action), 15) or action.shape[1] != 11:
                raise ValueError(f"Malformed READY/DONE-6D arrays: {source}")
            destination = target / f"episode_{episode:06d}.npz"
            np.savez_compressed(destination, state=state, action=action, task_index=task)
            relative = str(destination.relative_to(root))
            hashes[relative] = digest(destination)
            frames += len(state)
        if frames != manifest["agents"][agent]["frames"]:
            raise ValueError(f"Pi0.5 frame count mismatch for {agent}")
        reports[agent] = {"episodes": 40, "frames": frames, "files_sha256": hashes}
    atomic_json(audit_path, {
        "schema": "chair_ready_done6_pi05_npz_audit_v1",
        "passed": True,
        "dataset_manifest_sha256": digest(root / "manifest.json"),
        "agents": reports,
    })
    print(json.dumps({a: {"episodes": r["episodes"], "frames": r["frames"]} for a, r in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
