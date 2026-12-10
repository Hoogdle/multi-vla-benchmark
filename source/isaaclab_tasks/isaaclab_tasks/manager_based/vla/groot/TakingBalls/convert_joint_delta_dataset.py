"""Convert an audited absolute-joint corpus to successive 10 Hz increments.

Each row predicts q(t+0.1s)-q(t), not a chunk-start-relative waypoint. Cameras,
observations, gripper, communication, language and episode selection are kept.
The source corpus is never modified. Videos are hardlinked into the new corpus.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from convert_dataset import stats


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dataset", type=Path, required=True)
    parser.add_argument("--source_audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_dataset.resolve()
    manifest = json.loads((source/"manifest.json").read_text())
    audit = json.loads(args.source_audit.read_text())
    source_hash = digest(source/"manifest.json")
    if (manifest.get("representation") != "absolute_joint_10hz"
            or manifest.get("environment") != "TakingBalls_CenterStop"
            or manifest.get("state_dim") != 13 or manifest.get("action_dim") != 10
            or manifest.get("fps") != 10 or audit.get("passed") is not True
            or audit.get("manifest_sha256") != source_hash
            or Path(audit["dataset"]).resolve() != source):
        raise ValueError("requires a matching, passed absolute-joint source audit")
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name+".partial")
    temporary.mkdir(parents=True, exist_ok=False)
    evidence = {"source_manifest_sha256": source_hash, "agents": {}}
    for agent in ("north", "south"):
        src, dst = source/agent, temporary/agent
        info = json.loads((src/"meta/info.json").read_text())
        if info["fps"] != 10 or audit["agents"][agent]["frames_checked"] != info["total_frames"]:
            raise ValueError("source frame audit mismatch")
        shutil.copytree(src/"meta", dst/"meta")
        shutil.copytree(src/"videos", dst/"videos", copy_function=os.link)
        all_actions, episode_stats = [], []
        max_error = 0.0
        for index in range(info["total_episodes"]):
            relative = f"data/chunk-{index//1000:03d}/episode_{index:06d}.parquet"
            table = pq.read_table(src/relative)
            states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            absolute = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            actions = absolute.copy()
            actions[:, :7] -= states[:, :7]
            if not np.isfinite(actions).all():
                raise ValueError("nonfinite joint increment")
            error = float(np.max(np.abs(states[:, :7]+actions[:, :7]-absolute[:, :7])))
            if error > 5e-7:
                raise ValueError("increment reconstruction failed")
            max_error = max(max_error, error)
            field = table.schema.field("action")
            converted = table.set_column(table.schema.get_field_index("action"), field,
                                         pa.array(actions.tolist(), type=field.type))
            (dst/relative).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(converted, dst/relative)
            all_actions.append(actions)
            episode_stats.append({"episode_index": index, "stats": {
                "observation.state": stats(states), "action": stats(actions)}})
        mod = json.loads((dst/"meta/modality.json").read_text())
        joint = mod["action"].pop("joint_position")
        mod["action"] = {"joint_delta": {**joint, "absolute": False}, **mod["action"]}
        (dst/"meta/modality.json").write_text(json.dumps(mod, indent=2))
        metadata = json.loads((dst/"meta/stats.json").read_text())
        metadata["action"] = stats(np.concatenate(all_actions))
        (dst/"meta/stats.json").write_text(json.dumps(metadata, indent=2))
        (dst/"meta/episodes_stats.jsonl").write_text("".join(json.dumps(row)+"\n" for row in episode_stats))
        evidence["agents"][agent] = {"frames": sum(len(a) for a in all_actions),
            "max_absolute_target_reconstruction_error_rad": max_error,
            "action_min": metadata["action"]["min"], "action_max": metadata["action"]["max"]}
    manifest.update(representation="relative_joint_10hz",
        action_semantics="successive_joint_increment_q_next_minus_q_current",
        action_anchor="observed_joints_at_each_10hz_target_start_held_for_5_control_steps",
        absolute_source_dataset=str(source), absolute_source_manifest_sha256=source_hash,
        absolute_source_audit=str(args.source_audit.resolve()), absolute_source_audit_sha256=digest(args.source_audit),
        converter_sha256=digest(__file__))
    (temporary/"manifest.json").write_text(json.dumps(manifest, indent=2))
    evidence["passed"] = True
    (temporary/"conversion_check.json").write_text(json.dumps(evidence, indent=2))
    temporary.rename(args.output)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
