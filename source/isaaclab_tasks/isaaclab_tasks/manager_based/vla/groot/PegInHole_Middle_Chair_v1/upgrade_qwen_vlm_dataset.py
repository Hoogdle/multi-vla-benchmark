#!/usr/bin/env python3
"""Create the immutable Chair VLM v3 view with the corrected seven-view prompt."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

from .prepare_qwen_vlm_dataset import prompt
from .vlm_contract import ASSIGNMENT_CAMERAS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def corrected(records: list[dict]) -> list[dict]:
    result = []
    for source in records:
        record = copy.deepcopy(source)
        if record.get("event") == "assignment":
            if len(record.get("image", [])) != len(ASSIGNMENT_CAMERAS):
                raise ValueError(f"Assignment camera count changed: {record.get('id')}")
            record["conversations"][0]["value"] = prompt(
                "assignment", ASSIGNMENT_CAMERAS
            )
        result.append(record)
    return result


def validate(records: list[dict], *, expected: int) -> None:
    if len(records) != expected:
        raise ValueError(f"Expected {expected} records, found {len(records)}")
    for record in records:
        if record.get("event") != "assignment":
            continue
        value = record["conversations"][0]["value"]
        if (
            "seven named current RGB views" not in value
            or "three current RGB views" in value
            or value.count("<image>") != 7
            or len(record["image"]) != 7
        ):
            raise ValueError(f"Uncorrected seven-view prompt: {record.get('id')}")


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
    train_path = source / "train.json"
    evaluation_path = source / "same_seed_eval.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != "chair_qwen_sft_distance_rank_completion_balanced_v2"
        or manifest.get("physical_episodes") != 40
        or manifest.get("training_samples") != 320
    ):
        raise ValueError("Chair VLM v3 requires the immutable balanced v2 source")
    train = corrected(json.loads(train_path.read_text()))
    evaluation = corrected(json.loads(evaluation_path.read_text()))
    validate(train, expected=320)
    validate(evaluation, expected=25)

    shutil.copytree(source, output, copy_function=os.link)
    replace_text(output / "train.json", json.dumps(train, indent=2) + "\n")
    replace_text(
        output / "same_seed_eval.json", json.dumps(evaluation, indent=2) + "\n"
    )
    manifest.update(
        {
            "schema": "chair_qwen_sft_distance_rank_completion_vision_v3",
            "parent_dataset": str(source),
            "parent_manifest_sha256": sha256(manifest_path),
            "parent_train_sha256": sha256(train_path),
            "assignment_prompt_contract": "seven_named_current_rgb_views",
            "assignment_prompt_image_count": 7,
            "training_method_required": "language_and_vision_attention_lora",
            "training_max_pixels_required": 640 * 480,
        }
    )
    replace_text(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    if (output / "train.json").samefile(train_path):
        raise AssertionError("v3 train annotation still aliases the v2 inode")
    if (output / "manifest.json").samefile(manifest_path):
        raise AssertionError("v3 manifest still aliases the v2 inode")
    print(
        json.dumps(
            {
                "output": str(output),
                "training_samples": len(train),
                "same_seed_eval_samples": len(evaluation),
                "train_sha256": sha256(output / "train.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
