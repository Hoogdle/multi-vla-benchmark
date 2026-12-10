"""Extract one audited converted episode into a portable physical-replay package."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import paths
from .convert_dataset import file_hash, temporal_plan
from .dataset_contract import validate_dataset
from .task_contract import AGENTS, TRAINING_ACTION_DIM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--episode-index", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dataset = paths.artifact_path(args.dataset)
    output = paths.artifact_path(args.output)
    manifest, digest = validate_dataset(dataset)
    if output.exists():
        raise FileExistsError(output)
    if not 0 <= args.episode_index < len(manifest["episodes"]):
        raise ValueError("Episode index is outside the audited dataset")
    episode = manifest["episodes"][args.episode_index]
    source = paths.artifact_path(episode["source"])
    rows = [json.loads(line) for line in (source/"frames.jsonl").read_text().splitlines()]
    plan = temporal_plan(rows)
    if (plan["converted_frames"] != episode["converted_frames"]
            or plan["dropped_ranges"] != episode["dropped_ranges"]):
        raise ValueError("Replay temporal plan differs from conversion manifest")
    actions = {}
    for agent in AGENTS:
        matches = list((dataset/agent/"data").glob(f"**/episode_{args.episode_index:06d}.parquet"))
        if len(matches) != 1:
            raise ValueError(f"Missing unique converted episode for {agent}")
        table = pq.read_table(matches[0], columns=["action", "frame_index", "episode_index"])
        values = np.asarray(table["action"].to_pylist(), np.float32)
        frame_index = np.asarray(table["frame_index"].to_pylist())
        episode_index = np.asarray(table["episode_index"].to_pylist())
        if (values.shape != (plan["converted_frames"], TRAINING_ACTION_DIM)
                or not np.isfinite(values).all()
                or not np.array_equal(frame_index, np.arange(len(values)))
                or not np.all(episode_index == args.episode_index)):
            raise ValueError(f"Invalid converted replay actions for {agent}")
        actions[agent] = values.tolist()
    source_relative = source.relative_to(paths.RUN_ROOT)
    package = {
        "schema": "coverobjects_converted_ee_replay_package_v1",
        "dataset_manifest_sha256": digest,
        "episode_index": args.episode_index,
        "shape": episode["shape"],
        "source_relative": str(source_relative),
        "source_sha256": episode["source_sha256"],
        "source_frames": plan["source_frames"],
        "retained_indices": plan["retained_indices"],
        "dropped_ranges": plan["dropped_ranges"],
        "actions": actions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(package, separators=(",", ":"))+"\n")
    print(json.dumps({"output":str(output), "sha256":file_hash(output),
                      "shape":episode["shape"], "frames":plan["converted_frames"]}), flush=True)


if __name__ == "__main__":
    main()
