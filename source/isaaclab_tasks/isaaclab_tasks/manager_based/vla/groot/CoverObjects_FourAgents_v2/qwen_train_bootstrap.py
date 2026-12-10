#!/usr/bin/env python3
"""Connect CoverObjects train/validation annotations to the official Qwen trainer."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys


def required(variable: str, *, directory: bool = False) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {variable}")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(path)
    return path


def main() -> None:
    repository = required("COVEROBJECTS_QWEN_REPO", directory=True)
    train_annotation = required("COVEROBJECTS_QWEN_TRAIN")
    validation_annotation = required("COVEROBJECTS_QWEN_VALIDATION")
    data_path = required("COVEROBJECTS_QWEN_DATA", directory=True)
    manifest_path = required("COVEROBJECTS_QWEN_MANIFEST")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "coverobjects_qwen_sft_v1":
        raise ValueError("Unexpected CoverObjects Qwen dataset schema")
    if manifest.get("physical_episodes") != {"train": 40, "validation": 8}:
        raise ValueError("Qwen training requires the frozen 40/8 physical episode split")

    framework = repository / "qwen-vl-finetune"
    train_module_dir = framework / "qwenvl" / "train"
    if not (train_module_dir / "train_qwen.py").is_file():
        raise FileNotFoundError(train_module_dir / "train_qwen.py")
    sys.path.insert(0, str(train_module_dir))
    sys.path.insert(0, str(framework))

    import qwenvl.data
    import qwenvl.data.data_processor as data_processor

    train_key = "coverobjects_qwen_train"
    validation_key = "coverobjects_qwen_validation"
    qwenvl.data.data_dict[train_key] = {
        "annotation_path": str(train_annotation), "data_path": str(data_path)
    }
    qwenvl.data.data_dict[validation_key] = {
        "annotation_path": str(validation_annotation), "data_path": str(data_path)
    }

    # The upstream repository exposes only a training dataset.  Add a held-out
    # dataset in this process without editing the upstream checkout.
    original_data_module = data_processor.make_supervised_data_module

    def train_and_validation(processor, data_args):
        training = original_data_module(processor, data_args)
        validation_args = copy.copy(data_args)
        validation_args.dataset_use = validation_key
        validation = original_data_module(processor, validation_args)
        training["eval_dataset"] = validation["train_dataset"]
        return training

    data_processor.make_supervised_data_module = train_and_validation
    import qwenvl.train.train_qwen as train_module
    train_module.make_supervised_data_module = train_and_validation

    import torch
    original_get_rank = torch.distributed.get_rank

    def initialized_rank(*args, **kwargs):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return 0
        return original_get_rank(*args, **kwargs)

    torch.distributed.get_rank = initialized_rank
    print(
        "COVEROBJECTS_QWEN_DATASET "
        f"train_episodes=40 validation_episodes=8 "
        f"train_samples={manifest['num_sft_samples']['train']} "
        f"validation_samples={manifest['num_sft_samples']['validation']}",
        flush=True,
    )
    try:
        train_module.train(attn_implementation="flash_attention_2")
    finally:
        torch.distributed.get_rank = original_get_rank


if __name__ == "__main__":
    main()
