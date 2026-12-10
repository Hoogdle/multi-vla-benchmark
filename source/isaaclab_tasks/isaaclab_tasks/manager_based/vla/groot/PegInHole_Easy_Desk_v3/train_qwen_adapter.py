#!/usr/bin/env python3
"""Fine-tune a vision-enabled Qwen2.5-VL Desk coordinator adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-repo", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    qwen_repo = args.qwen_repo.expanduser().resolve()
    # Keep the venv entrypoint path. Resolving its symlink would invoke the
    # shared base interpreter and silently drop the Qwen-specific packages.
    python = args.python.expanduser().absolute()
    train = dataset / "qwen_sft.train.json"
    evaluation = dataset / "qwen_sft.development.json"
    manifest_path = dataset / "manifest.json"
    audit_path = dataset / "full_audit.json"
    for path in (train, evaluation, manifest_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.dry_run and (not qwen_repo.is_dir() or not python.is_file()):
        raise FileNotFoundError(f"Qwen repo/python missing: {qwen_repo}, {python}")
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (
        manifest.get("schema") != "desk_initial_visual_spatial_qwen_sft_v2"
        or audit.get("passed") is not True
        or audit.get("assistant_targets_parsed") != 50
        or audit.get("images_hash_checked") != 250
        or manifest.get("splits", {}).get("train", {}).get("samples") != 41
        or manifest.get("splits", {}).get("development", {}).get("samples") != 9
    ):
        raise ValueError("Desk Qwen training requires the complete audited 50-source dataset")
    if args.epochs <= 0 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("Desk Qwen schedule values must be positive")
    if output.exists():
        raise FileExistsError(f"Use a fresh Desk Qwen output directory: {output}")

    bootstrap = Path(__file__).with_name("qwen_vlm_train_bootstrap.py").resolve()
    command = [
        str(python), str(bootstrap),
        "--model_name_or_path", args.model,
        "--dataset_use", DATASET_KEY,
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
        "--save_total_limit", "2",
        "--load_best_model_at_end", "True",
        "--metric_for_best_model", "eval_loss",
        "--greater_is_better", "False",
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
        "--run_name", "desk-qwen25vl7b-spatial-plan-v2",
        "--seed", "42",
    ]
    print("DESK_QWEN_COMMAND " + " ".join(command), flush=True)
    if args.dry_run:
        return
    output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "schema": "desk_qwen_spatial_training_v1",
        "dataset_manifest_sha256": _sha256(manifest_path),
        "dataset_audit_sha256": _sha256(audit_path),
        "base_model": args.model,
        "method": "language_and_vision_qkv_attention_lora",
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "qkv"],
        "epochs": args.epochs,
        "micro_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "checkpoint_retention": "best_and_latest_only",
        "best_model_metric": "eval_loss",
    }
    (output / "desk_qwen_training.json").write_text(json.dumps(provenance, indent=2) + "\n")
    environment = os.environ.copy()
    cache_root = output.parents[2] / "cache"
    for directory in (cache_root, cache_root / "huggingface", cache_root / "torch", cache_root / "tmp"):
        directory.mkdir(parents=True, exist_ok=True)
    environment.update({
        "CUDA_VISIBLE_DEVICES": args.gpu,
        "HF_HOME": str(cache_root / "huggingface"),
        "TRANSFORMERS_CACHE": str(cache_root / "huggingface"),
        "TORCH_HOME": str(cache_root / "torch"),
        "TMPDIR": str(cache_root / "tmp"),
        "DESK_QWEN_REPO": str(qwen_repo),
        "DESK_QWEN_TRAIN": str(train),
        "DESK_QWEN_EVAL": str(evaluation),
        "DESK_QWEN_DATA_PATH": str(dataset),
        "DESK_QWEN_MANIFEST": str(manifest_path),
        "DESK_QWEN_VISION_LORA": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    subprocess.run(command, cwd=bootstrap.parent, env=environment, check=True)
    if not (output / "adapter_config.json").is_file():
        raise RuntimeError("Desk Qwen trainer exited without an adapter checkpoint")


DATASET_KEY = "desk_multiagent_planner"


if __name__ == "__main__":
    main()
