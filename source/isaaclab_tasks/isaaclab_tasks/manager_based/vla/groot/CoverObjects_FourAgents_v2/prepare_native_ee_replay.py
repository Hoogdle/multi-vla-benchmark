"""Build a portable replay package directly from one audited native EE episode."""
import argparse
import json

import numpy as np

from .audit_raw_episode import audit_episode
from .convert_dataset import file_hash, temporal_plan
from .paths import RUN_ROOT, artifact_path
from .task_contract import AGENTS, NATIVE_EE_RAW_ACTION_DIM, PHASES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source, output = artifact_path(args.source), artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    audit = audit_episode(source)
    meta = json.loads((source / "episode.json").read_text())
    if (meta.get("action_representation") != "relative_ee_cartesian_axis_angle_10hz"
            or meta.get("action_label_source") != "executed_relative_ee_command"):
        raise ValueError("Replay preparation requires a native executed EE episode")
    rows = [json.loads(line) for line in (source / "frames.jsonl").read_text().splitlines()]
    plan = temporal_plan(rows)
    retained = set(plan["retained_indices"])
    actions = {}
    for agent in AGENTS:
        values = []
        for index, row in enumerate(rows):
            raw = np.asarray(row["agents"][agent]["action"], np.float32)
            if raw.shape != (NATIVE_EE_RAW_ACTION_DIM,) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid native EE action for {agent} at frame {index}")
            if index in retained:
                values.append(np.r_[raw, np.float32(PHASES.index(row["phase"]))].tolist())
        actions[agent] = values
    package = {
        "schema": "coverobjects_native_ee_replay_package_v1",
        "dataset_manifest_sha256": None,
        "episode_index": None,
        "shape": meta["shape"],
        "source_relative": str(source.relative_to(RUN_ROOT)),
        "source_sha256": meta["source_sha256"],
        "source_frames": plan["source_frames"],
        "retained_indices": plan["retained_indices"],
        "dropped_ranges": plan["dropped_ranges"],
        "actions": actions,
        "source_audit": audit,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(package, separators=(",", ":")) + "\n")
    print(json.dumps({"output": str(output), "sha256": file_hash(output),
                      "shape": meta["shape"], "frames": plan["converted_frames"]}), flush=True)


if __name__ == "__main__":
    main()
