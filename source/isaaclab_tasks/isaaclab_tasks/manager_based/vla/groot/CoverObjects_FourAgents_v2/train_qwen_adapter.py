#!/usr/bin/env python3
"""Fine-tune the CoverObjects Qwen2.5-VL-7B coordinator on Blackwell GPU 4."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .paths import RUN_ROOT, artifact_path, configure_caches, require_server


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(RUN_ROOT / "datasets/qwen/qwen25vl7b_sft_v1"))
    parser.add_argument("--output", default=str(RUN_ROOT / "checkpoints/qwen/qwen25vl7b_lora_v1"))
    parser.add_argument("--qwen_repo", default=_mavla_path('qwen', ''))
    parser.add_argument("--python", default=_mavla_path('isaac_python', ''))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", type=int, default=4, choices=(4,))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1.0e-4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    require_server()
    if args.epochs <= 0 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error("epochs and batch parameters must be positive")
    dataset = artifact_path(args.dataset)
    output = artifact_path(args.output)
    qwen_repo = Path(args.qwen_repo).expanduser().resolve()
    python = Path(args.python).expanduser().absolute()
    train_annotation = dataset / "train.json"
    validation_annotation = dataset / "validation.json"
    manifest_path = dataset / "manifest.json"
    for path in (train_annotation, validation_annotation, manifest_path, python):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not qwen_repo.is_dir():
        raise FileNotFoundError(qwen_repo)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("physical_episodes") != {"train": 40, "validation": 8}:
        raise ValueError("Refusing a Qwen dataset other than the frozen 40/8 split")
    if len(json.loads(train_annotation.read_text())) != manifest["num_sft_samples"]["train"]:
        raise ValueError("Training annotation count differs from manifest")
    if len(json.loads(validation_annotation.read_text())) != manifest["num_sft_samples"]["validation"]:
        raise ValueError("Validation annotation count differs from manifest")

    provenance = {
        "schema": "coverobjects_qwen_training_v1",
        "dataset": str(dataset),
        "manifest_sha256": file_hash(manifest_path),
        "train_annotation_sha256": file_hash(train_annotation),
        "validation_annotation_sha256": file_hash(validation_annotation),
        "base_model": args.model,
        "gpu": args.gpu,
        "method": "attention_lora",
        "lora_rank": args.lora_rank,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "evaluation": "held-out validation loss every epoch; structured generation evaluation before retention",
    }
    provenance_path = output / "coverobjects_qwen_training.json"
    resumable = output.is_dir() and any(output.glob("checkpoint-*/trainer_state.json"))
    complete = output.is_dir() and (output / "adapter_config.json").is_file() and (output / "trainer_state.json").is_file()
    if output.exists() and not (resumable or complete):
        raise FileExistsError(f"Output exists without a resumable/complete adapter: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if provenance_path.exists():
        if json.loads(provenance_path.read_text(encoding="utf-8")) != provenance:
            raise ValueError("Existing Qwen output has different immutable training provenance")
    else:
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if complete:
        state = json.loads((output / "trainer_state.json").read_text(encoding="utf-8"))
        if float(state.get("epoch", 0)) + 1e-6 >= args.epochs:
            print(f"Qwen adapter already complete: {output}", flush=True)
            return

    bootstrap = Path(__file__).with_name("qwen_train_bootstrap.py").resolve()
    command = [
        str(python), str(bootstrap),
        "--model_name_or_path", args.model,
        "--dataset_use", "coverobjects_qwen_train",
        "--data_flatten", "False",
        "--tune_mm_vision", "False",
        "--tune_mm_mlp", "False",
        "--tune_mm_llm", "True",
        "--bf16",
        "--lora_enable", "True",
        "--lora_r", str(args.lora_rank),
        "--lora_alpha", str(args.lora_rank * 2),
        "--lora_dropout", "0.0",
        "--output_dir", str(output),
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(args.batch_size),
        "--per_device_eval_batch_size", "1",
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--max_pixels", str(448 * 448),
        "--min_pixels", str(224 * 224),
        "--eval_strategy", "epoch",
        "--save_strategy", "epoch",
        "--save_total_limit", str(args.epochs + 1),
        "--learning_rate", str(args.learning_rate),
        "--weight_decay", "0.0",
        "--warmup_ratio", "0.05",
        "--max_grad_norm", "1.0",
        "--lr_scheduler_type", "cosine",
        "--logging_steps", "1",
        "--model_max_length", "4096",
        "--gradient_checkpointing", "True",
        "--dataloader_num_workers", "2",
        "--report_to", "none",
        "--run_name", "coverobjects-qwen25vl7b-lora-v1",
        "--seed", "42",
    ]
    print("COVEROBJECTS_QWEN_COMMAND " + " ".join(command), flush=True)
    if args.dry_run:
        return
    configure_caches()
    environment = os.environ.copy()
    environment.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "COVEROBJECTS_QWEN_REPO": str(qwen_repo),
        "COVEROBJECTS_QWEN_TRAIN": str(train_annotation),
        "COVEROBJECTS_QWEN_VALIDATION": str(validation_annotation),
        "COVEROBJECTS_QWEN_DATA": str(dataset),
        "COVEROBJECTS_QWEN_MANIFEST": str(manifest_path),
        "TOKENIZERS_PARALLELISM": "false",
    })
    subprocess.run(command, cwd=bootstrap.parent, env=environment, check=True)
    state_path = output / "trainer_state.json"
    if not state_path.is_file() or float(json.loads(state_path.read_text())["epoch"]) + 1e-6 < args.epochs:
        raise RuntimeError("Qwen trainer exited without the requested final epoch")
    print(f"COVEROBJECTS_QWEN_TRAINING_COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
