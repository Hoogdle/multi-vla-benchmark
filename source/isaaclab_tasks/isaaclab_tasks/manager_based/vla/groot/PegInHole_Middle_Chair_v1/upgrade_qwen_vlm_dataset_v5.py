#!/usr/bin/env python3
"""Build single-token Chair VLM targets from v4 without new demonstrations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

from .decision_token import (
    ASSIGNMENT_TOKEN_CONTRACT,
    ASSIGNMENT_TOKEN_PROMPT,
    COMPLETION_TOKEN_CONTRACT,
    COMPLETION_TOKEN_PROMPT,
    assignment_code_to_token,
    completion_to_token,
)
from .vlm_contract import ASSIGNMENT_CAMERAS, COMPLETION_CAMERAS


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def prompt(text: str, cameras: tuple[str, ...]) -> str:
    return text.strip() + "\n\n" + "\n".join(
        f"current {camera}\n<image>" for camera in cameras
    )


def convert(record: dict) -> dict:
    result = copy.deepcopy(record)
    target = json.loads(result["conversations"][1]["value"])
    if result["event"] == "assignment":
        result["conversations"][0]["value"] = prompt(
            ASSIGNMENT_TOKEN_PROMPT, ASSIGNMENT_CAMERAS
        )
        result["conversations"][1]["value"] = assignment_code_to_token(target)
        result["model_output_contract"] = ASSIGNMENT_TOKEN_CONTRACT
        result["assignment_model_output_contract"] = ASSIGNMENT_TOKEN_CONTRACT
    elif result["event"] == "completion":
        result["conversations"][0]["value"] = prompt(
            COMPLETION_TOKEN_PROMPT, COMPLETION_CAMERAS
        )
        result["conversations"][1]["value"] = completion_to_token(target)
        result["model_output_contract"] = COMPLETION_TOKEN_CONTRACT
    else:
        raise ValueError(f"Unexpected Chair VLM event: {result.get('event')!r}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != "chair_qwen_sft_compact_assignment_vision_v4"
        or manifest.get("physical_episodes") != 40
        or manifest.get("training_samples") != 800
    ):
        raise ValueError("Chair decision-token v5 requires the audited v4 dataset")
    training = [convert(row) for row in json.loads((source / "train.json").read_text())]
    evaluation = [
        convert(row) for row in json.loads((source / "same_seed_eval.json").read_text())
    ]
    if len(training) != 800 or len(evaluation) != 25:
        raise ValueError("Chair decision-token sample count changed")
    shutil.copytree(source, output, copy_function=os.link)
    replace_text(output / "train.json", json.dumps(training, indent=2) + "\n")
    replace_text(output / "same_seed_eval.json", json.dumps(evaluation, indent=2) + "\n")
    manifest.update(
        {
            "schema": "chair_qwen_sft_decision_token_vision_v5",
            "parent_dataset": str(source),
            "parent_manifest_sha256": sha256(manifest_path),
            "parent_train_sha256": sha256(source / "train.json"),
            "assignment_model_output_contract": ASSIGNMENT_TOKEN_CONTRACT,
            "completion_model_output_contract": COMPLETION_TOKEN_CONTRACT,
            "model_target": "one constrained decision token followed by chat terminator",
            "new_physical_demonstrations": 0,
        }
    )
    replace_text(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    if source.joinpath("train.json").samefile(output / "train.json"):
        raise RuntimeError("v5 train annotation still aliases protected v4 input")
    print(
        json.dumps(
            {
                "output": str(output),
                "training_samples": len(training),
                "same_seed_eval_samples": len(evaluation),
                "train_sha256": sha256(output / "train.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
