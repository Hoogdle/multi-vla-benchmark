#!/usr/bin/env python3
"""Register the audited desk planner SFT set in the official Qwen-VL trainer."""

from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import sys


DATASET_KEY = "desk_multiagent_planner"
EVAL_DATASET_KEY = "desk_multiagent_planner_development"


def _require_gradient(value):
    if isinstance(value, tuple):
        return tuple(_require_gradient(item) for item in value)
    if hasattr(value, "requires_grad_"):
        return value.requires_grad_(True)
    return value


def _required(variable: str, *, directory: bool = False) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {variable}")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(path)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    repository = _required("DESK_QWEN_REPO", directory=True)
    annotation = _required("DESK_QWEN_TRAIN")
    evaluation = _required("DESK_QWEN_EVAL")
    data_path = _required("DESK_QWEN_DATA_PATH", directory=True)
    manifest_path = _required("DESK_QWEN_MANIFEST")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("passed") is not True
        or not isinstance(manifest.get("physical_episodes"), int)
        or manifest.get("physical_episodes") <= 0
        or manifest.get("samples") != manifest.get("physical_episodes")
        or manifest.get("assistant_label_source") != "simulator_oracle_plan_compiler"
        or manifest.get("model_generated_labels") is not False
        or manifest.get("vla_instruction_contamination") is not False
        or manifest.get("schema") != "desk_initial_visual_spatial_qwen_sft_v2"
        or manifest.get("public_leg_identifiers") != "frame_relative_spatial_relations_only"
        or manifest.get("private_simulator_ids_in_labels") is not False
        or manifest.get("multiple_valid_answers") is not True
        or manifest.get("evaluation_semantics")
        != "schema_validity_then_paired_physical_task_success_not_exact_string_match"
    ):
        raise ValueError("Qwen bootstrap requires an audited oracle planner dataset")
    if (
        manifest["annotation_sha256"].get("train") != _sha256(annotation)
        or manifest["annotation_sha256"].get("development") != _sha256(evaluation)
    ):
        raise ValueError("Qwen train/development annotation changed after audit")

    framework = repository / "qwen-vl-finetune"
    train_module_dir = framework / "qwenvl/train"
    if not (train_module_dir / "train_qwen.py").is_file():
        raise FileNotFoundError(train_module_dir / "train_qwen.py")
    sys.path.insert(0, str(train_module_dir))
    sys.path.insert(0, str(framework))
    import qwenvl.data
    import qwenvl.data.data_processor as data_processor

    qwenvl.data.data_dict[DATASET_KEY] = {
        "annotation_path": str(annotation),
        "data_path": str(data_path),
    }
    qwenvl.data.data_dict[EVAL_DATASET_KEY] = {
        "annotation_path": str(evaluation),
        "data_path": str(data_path),
    }
    original_data_module = data_processor.make_supervised_data_module

    def train_and_eval(processor, data_args):
        training = original_data_module(processor, data_args)
        eval_args = copy.copy(data_args)
        eval_args.dataset_use = EVAL_DATASET_KEY
        heldout = original_data_module(processor, eval_args)
        training["eval_dataset"] = heldout["train_dataset"]
        return training

    data_processor.make_supervised_data_module = train_and_eval

    if os.environ.get("DESK_QWEN_VISION_LORA") != "1":
        raise RuntimeError("Desk spatial VLM training requires vision qkv LoRA")
    import peft
    import transformers

    original_lora_config = peft.LoraConfig
    original_get_peft_model = peft.get_peft_model

    def desk_lora_config(*args, **kwargs):
        expected = ["q_proj", "k_proj", "v_proj", "o_proj"]
        if kwargs.get("target_modules") != expected:
            raise ValueError("Unexpected upstream Qwen LoRA target contract")
        kwargs["target_modules"] = [*expected, "qkv"]
        return original_lora_config(*args, **kwargs)

    peft.LoraConfig = desk_lora_config

    def desk_get_peft_model(model, config, *args, **kwargs):
        model.visual.patch_embed.register_forward_hook(
            lambda _module, _inputs, output: _require_gradient(output)
        )
        return original_get_peft_model(model, config, *args, **kwargs)

    peft.get_peft_model = desk_get_peft_model
    original_training_step = transformers.Trainer.training_step
    gradient_verified = False

    def verified_training_step(trainer, model, *args, **kwargs):
        nonlocal gradient_verified
        loss = original_training_step(trainer, model, *args, **kwargs)
        if not gradient_verified:
            vision_lora = [
                parameter
                for name, parameter in model.named_parameters()
                if "visual" in name and "qkv" in name and "lora_" in name
            ]
            finite_nonzero = [
                parameter for parameter in vision_lora
                if parameter.grad is not None
                and bool(__import__("torch").all(__import__("torch").isfinite(parameter.grad)))
                and bool(__import__("torch").any(parameter.grad != 0))
            ]
            if not vision_lora or not finite_nonzero:
                raise RuntimeError("Desk vision LoRA has no finite nonzero first-step gradient")
            gradient_verified = True
            print(
                f"DESK_QWEN_VISION_GRADIENT_VERIFIED parameters={len(vision_lora)} "
                f"nonzero={len(finite_nonzero)}",
                flush=True,
            )
        return loss

    transformers.Trainer.training_step = verified_training_step
    import qwenvl.train.train_qwen as train_module
    train_module.make_supervised_data_module = train_and_eval
    import torch

    original_get_rank = torch.distributed.get_rank

    def initialized_rank(*args, **kwargs):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return 0
        return original_get_rank(*args, **kwargs)

    torch.distributed.get_rank = initialized_rank
    print(
        f"DESK_QWEN_DATASET physical_episodes={manifest['physical_episodes']} train_samples="
        f"{manifest['splits']['train']['samples']} development_samples="
        f"{manifest['splits']['development']['samples']} annotation={annotation}",
        flush=True,
    )
    try:
        train_module.train(attn_implementation="flash_attention_2")
    finally:
        torch.distributed.get_rank = original_get_rank


if __name__ == "__main__":
    main()
