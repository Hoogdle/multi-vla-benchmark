#!/usr/bin/env python3
"""Fine-tune the Chair Qwen2.5-VL-7B coordinator on Blackwell."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess


DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-repo", type=Path, default=Path(_mavla_path('qwen', '')))
    parser.add_argument("--python", type=Path, default=Path(_mavla_path('isaac_python', '')))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--vision-lora", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pass  # Workstation is selected through release configuration.
    if args.epochs != 15 or args.batch_size != 1 or args.gradient_accumulation_steps != 4:
        raise ValueError("Chair Qwen schedule is pinned to 15 epochs, micro-batch 1, accumulation 4")
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    qwen_repo = args.qwen_repo.expanduser().resolve()
    python = args.python.expanduser().resolve()
    train = dataset / "train.json"
    evaluation = dataset / "same_seed_eval.json"
    manifest_path = dataset / "manifest.json"
    for path in (train, evaluation, manifest_path, python):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not qwen_repo.is_dir():
        raise FileNotFoundError(qwen_repo)
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") not in {
            "chair_qwen_sft_distance_rank_completion_v1",
            "chair_qwen_sft_distance_rank_completion_balanced_v2",
            "chair_qwen_sft_distance_rank_completion_vision_v3",
            "chair_qwen_sft_compact_assignment_vision_v4",
            "chair_qwen_sft_decision_token_vision_v5",
            "chair_qwen_sft_balanced_decision_token_vision_v6",
            "chair_qwen_sft_four_global_decision_token_vision_v7",
        }
        or manifest.get("physical_episodes") != 40
        or manifest.get("training_samples") not in {200, 320, 800}
        or len(manifest.get("assignment_permutation_counts", [])) != 6
    ):
        raise ValueError("Chair Qwen dataset failed the immutable training contract")
    needs_vision_lora = manifest.get("schema") in {
        "chair_qwen_sft_distance_rank_completion_vision_v3",
        "chair_qwen_sft_compact_assignment_vision_v4",
        "chair_qwen_sft_decision_token_vision_v5",
        "chair_qwen_sft_balanced_decision_token_vision_v6",
        "chair_qwen_sft_four_global_decision_token_vision_v7",
    }
    if needs_vision_lora and (
        not args.vision_lora
        or args.max_pixels < int(manifest["training_max_pixels_required"])
    ):
        raise ValueError("Chair vision VLM requires vision LoRA and full 640x480 pixels")
    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels:
        raise ValueError("Invalid Chair Qwen pixel bounds")
    training_samples = int(manifest["training_samples"])
    if len(json.loads(train.read_text())) != training_samples:
        raise ValueError("Chair Qwen annotation count changed")

    provenance = {
        "schema": "chair_qwen_training_distance_rank_completion_v2",
        "dataset": str(dataset),
        "dataset_manifest_sha256": sha256(manifest_path),
        "train_sha256": sha256(train),
        "same_seed_eval_sha256": sha256(evaluation),
        "base_model": args.model,
        "gpu": args.gpu,
        "method": (
            "language_and_vision_qkv_attention_lora"
            if args.vision_lora
            else "llm_attention_lora_vision_frozen"
        ),
        "lora_target_modules": (
            ["q_proj", "k_proj", "v_proj", "o_proj", "qkv"]
            if args.vision_lora
            else ["q_proj", "k_proj", "v_proj", "o_proj"]
        ),
        "lora_rank": args.lora_rank,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "epochs": args.epochs,
        "micro_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "expected_optimizer_steps": (training_samples // 4) * 15,
        "evaluation": "same five training seeds every epoch; diagnostic, not held-out",
        "checkpoint_retention": "latest_epoch_only",
    }
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = output / "chair_qwen_training.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError("Existing Chair Qwen run has different immutable provenance")
    if not provenance_path.exists():
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    complete = (output / "adapter_config.json").is_file() and (output / "trainer_state.json").is_file()
    if complete and float(json.loads((output / "trainer_state.json").read_text()).get("epoch", 0)) >= 15:
        print(f"CHAIR_QWEN_ALREADY_COMPLETE {output}")
        return

    bootstrap = Path(__file__).with_name("qwen_train_bootstrap.py").resolve()
    command = [
        str(python), str(bootstrap),
        "--model_name_or_path", args.model,
        "--dataset_use", "chair_qwen_train",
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
        "--max_pixels", str(args.max_pixels),
        "--min_pixels", str(args.min_pixels),
        "--eval_strategy", "epoch",
        "--save_strategy", "epoch",
        "--save_total_limit", "1",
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
        "--run_name", "chair-qwen25vl7b-distance-rank-completion-v1",
        "--seed", "42",
    ]
    print("CHAIR_QWEN_COMMAND " + " ".join(command), flush=True)
    if args.dry_run:
        return
    environment = os.environ.copy()
    cache = Path(_mavla_path('isaaclab', 'chair_runs/cache'))
    for key, suffix in {
        "HF_HOME": "huggingface", "HF_DATASETS_CACHE": "huggingface/datasets",
        "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton",
        "CUDA_CACHE_PATH": "cuda", "TMPDIR": "tmp", "WANDB_DIR": "wandb",
    }.items():
        path = cache / suffix
        path.mkdir(parents=True, exist_ok=True)
        environment[key] = str(path)
    environment.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "CHAIR_QWEN_REPO": str(qwen_repo),
        "CHAIR_QWEN_TRAIN": str(train),
        "CHAIR_QWEN_EVAL": str(evaluation),
        "CHAIR_QWEN_DATA": str(dataset),
        "CHAIR_QWEN_MANIFEST": str(manifest_path),
        "CHAIR_QWEN_VISION_LORA": "1" if args.vision_lora else "0",
        "TOKENIZERS_PARALLELISM": "false",
    })
    subprocess.run(command, cwd=bootstrap.parent, env=environment, check=True)
    state = output / "trainer_state.json"
    if not state.is_file() or float(json.loads(state.read_text()).get("epoch", 0)) < 15:
        raise RuntimeError("Chair Qwen trainer exited before epoch 15")
    adapter_config = json.loads((output / "adapter_config.json").read_text())
    targets = set(adapter_config.get("target_modules", []))
    if args.vision_lora and "qkv" not in targets:
        raise RuntimeError("Completed Chair VLM adapter is missing vision qkv LoRA")
    print(f"CHAIR_QWEN_TRAINING_COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
