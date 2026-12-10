#!/usr/bin/env python3
"""Build the compact assignment-code VLM curriculum without new demonstrations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

from .assignment_code import ASSIGNMENT_CODE_PROMPT, assignment_to_code
from .prepare_qwen_vlm_dataset import prompt
from .vlm_contract import ASSIGNMENT_CAMERAS, serialize_answer


ASSIGNMENT_PRESENTATIONS_PER_V3_ROW = 4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def assignment_prompt() -> str:
    return ASSIGNMENT_CODE_PROMPT.strip() + "\n\n" + "\n".join(
        f"current {camera}\n<image>" for camera in ASSIGNMENT_CAMERAS
    )


def convert_assignment(record: dict, *, suffix: str | None = None) -> dict:
    result = copy.deepcopy(record)
    target = json.loads(result["conversations"][1]["value"])
    result["conversations"][0]["value"] = assignment_prompt()
    result["conversations"][1]["value"] = serialize_answer(
        assignment_to_code(target)
    )
    result["assignment_model_output_contract"] = "chair_rank_code_v1"
    if suffix is not None:
        result["id"] = f"{result['id']}.code_boost_{suffix}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != "chair_qwen_sft_distance_rank_completion_vision_v3"
        or manifest.get("training_samples") != 320
        or manifest.get("physical_episodes") != 40
    ):
        raise ValueError("Chair VLM v4 requires the immutable vision-v3 dataset")
    source_train = json.loads((source / "train.json").read_text())
    source_eval = json.loads((source / "same_seed_eval.json").read_text())
    assignment_rows = [row for row in source_train if row.get("event") == "assignment"]
    completion_rows = [copy.deepcopy(row) for row in source_train if row.get("event") == "completion"]
    if len(assignment_rows) != 160 or len(completion_rows) != 160:
        raise ValueError("Vision-v3 balance changed")
    train = []
    for row in source_train:
        if row.get("event") == "assignment":
            train.extend(
                convert_assignment(row, suffix=str(repeat))
                for repeat in range(ASSIGNMENT_PRESENTATIONS_PER_V3_ROW)
            )
        else:
            train.append(copy.deepcopy(row))
    evaluation = [
        convert_assignment(row) if row.get("event") == "assignment" else copy.deepcopy(row)
        for row in source_eval
    ]
    if len(train) != 800 or len(evaluation) != 25:
        raise AssertionError("Chair compact-code curriculum size changed")
    if sum(row["event"] == "assignment" for row in train) != 640:
        raise AssertionError("Chair assignment boost changed")

    shutil.copytree(source, output, copy_function=os.link)
    replace_text(output / "train.json", json.dumps(train, indent=2) + "\n")
    replace_text(output / "same_seed_eval.json", json.dumps(evaluation, indent=2) + "\n")
    manifest.update(
        {
            "schema": "chair_qwen_sft_compact_assignment_vision_v4",
            "parent_dataset": str(source),
            "parent_manifest_sha256": sha256(manifest_path),
            "parent_train_sha256": sha256(source / "train.json"),
            "training_samples": len(train),
            "sample_counts": {"assignment": 640, "completion": 160},
            "assignment_model_output_contract": "chair_rank_code_v1",
            "assignment_http_output_contract": "chair_distance_rank_assignment_v2",
            "assignment_presentations_per_physical_episode": 16,
            "completion_presentations_per_physical_episode": 4,
            "expected_optimizer_steps_batch1_accum4_epoch15": 3000,
            "new_physical_demonstrations": 0,
        }
    )
    replace_text(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    if (output / "train.json").samefile(source / "train.json"):
        raise AssertionError("v4 annotation aliases the protected v3 inode")
    print(json.dumps({
        "output": str(output), "training_samples": len(train),
        "assignment_samples": 640, "completion_samples": 160,
        "train_sha256": sha256(output / "train.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
