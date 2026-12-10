#!/usr/bin/env python3
"""Connect the Chair annotations to the official Qwen2.5-VL trainer."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys


def require_gradient(value):
    """Make a frozen vision patch embedding usable inside checkpointed blocks."""

    if isinstance(value, tuple):
        return tuple(require_gradient(item) for item in value)
    if hasattr(value, "requires_grad_"):
        return value.requires_grad_(True)
    return value


def enable_vision_checkpoint_gradients(model) -> None:
    model.visual.patch_embed.register_forward_hook(
        lambda _module, _inputs, output: require_gradient(output)
    )


def required(variable: str, *, directory: bool = False) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {variable}")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(path)
    return path


def main() -> None:
    repository = required("CHAIR_QWEN_REPO", directory=True)
    train_annotation = required("CHAIR_QWEN_TRAIN")
    eval_annotation = required("CHAIR_QWEN_EVAL")
    data_path = required("CHAIR_QWEN_DATA", directory=True)
    manifest_path = required("CHAIR_QWEN_MANIFEST")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") not in {
        "chair_qwen_sft_distance_rank_completion_v1",
        "chair_qwen_sft_distance_rank_completion_balanced_v2",
        "chair_qwen_sft_distance_rank_completion_vision_v3",
        "chair_qwen_sft_compact_assignment_vision_v4",
        "chair_qwen_sft_decision_token_vision_v5",
        "chair_qwen_sft_balanced_decision_token_vision_v6",
        "chair_qwen_sft_four_global_decision_token_vision_v7",
    }:
        raise ValueError("Unexpected Chair Qwen dataset schema")
    if manifest.get("physical_episodes") != 40 or manifest.get("training_samples") not in {200, 320, 800}:
        raise ValueError("Chair Qwen training requires the audited 40-episode SFT view")

    framework = repository / "qwen-vl-finetune"
    train_module_dir = framework / "qwenvl" / "train"
    if not (train_module_dir / "train_qwen.py").is_file():
        raise FileNotFoundError(train_module_dir / "train_qwen.py")
    sys.path.insert(0, str(train_module_dir))
    sys.path.insert(0, str(framework))

    import qwenvl.data
    import qwenvl.data.data_processor as data_processor

    train_key = "chair_qwen_train"
    eval_key = "chair_qwen_same_seed_eval"
    qwenvl.data.data_dict[train_key] = {
        "annotation_path": str(train_annotation), "data_path": str(data_path)
    }
    qwenvl.data.data_dict[eval_key] = {
        "annotation_path": str(eval_annotation), "data_path": str(data_path)
    }
    original_data_module = data_processor.make_supervised_data_module

    def train_and_eval(processor, data_args):
        training = original_data_module(processor, data_args)
        eval_args = copy.copy(data_args)
        eval_args.dataset_use = eval_key
        evaluation = original_data_module(processor, eval_args)
        training["eval_dataset"] = evaluation["train_dataset"]
        return training

    data_processor.make_supervised_data_module = train_and_eval

    if os.environ.get("CHAIR_QWEN_VISION_LORA") == "1":
        import peft
        import torch
        import transformers

        original_lora_config = peft.LoraConfig
        original_get_peft_model = peft.get_peft_model

        def chair_lora_config(*args, **kwargs):
            expected = ["q_proj", "k_proj", "v_proj", "o_proj"]
            if kwargs.get("target_modules") != expected:
                raise ValueError("Unexpected upstream Qwen LoRA target contract")
            # qkv is the attention projection used by Qwen2.5-VL's vision
            # blocks. The other four names remain the language attention
            # adapters used by the v1/v2 run.
            kwargs["target_modules"] = [*expected, "qkv"]
            return original_lora_config(*args, **kwargs)

        peft.LoraConfig = chair_lora_config

        def chair_get_peft_model(model, config, *args, **kwargs):
            enable_vision_checkpoint_gradients(model)
            return original_get_peft_model(model, config, *args, **kwargs)

        peft.get_peft_model = chair_get_peft_model

        original_training_step = transformers.Trainer.training_step
        gradient_verified = False

        def verified_training_step(trainer, model, *args, **kwargs):
            nonlocal gradient_verified
            loss = original_training_step(trainer, model, *args, **kwargs)
            if not gradient_verified:
                vision_lora = [
                    (name, parameter)
                    for name, parameter in model.named_parameters()
                    if "visual" in name and "qkv" in name and "lora_" in name
                ]
                finite_nonzero = [
                    name
                    for name, parameter in vision_lora
                    if parameter.grad is not None
                    and bool(torch.all(torch.isfinite(parameter.grad)))
                    and bool(torch.any(parameter.grad != 0))
                ]
                if not vision_lora or not finite_nonzero:
                    raise RuntimeError(
                        "Chair vision LoRA has no finite nonzero gradient on the first step"
                    )
                gradient_verified = True
                print(
                    "CHAIR_QWEN_VISION_GRADIENT_VERIFIED "
                    f"parameters={len(vision_lora)} nonzero={len(finite_nonzero)}",
                    flush=True,
                )
            return loss

        transformers.Trainer.training_step = verified_training_step
        print(
            "CHAIR_QWEN_VISION_LORA targets=q_proj,k_proj,v_proj,o_proj,qkv",
            flush=True,
        )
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
        "CHAIR_QWEN_DATASET "
        f"physical_episodes=40 train_samples={manifest['training_samples']} "
        f"same_seed_eval_samples={manifest['same_seed_eval_samples']}",
        flush=True,
    )
    try:
        train_module.train(attn_implementation="flash_attention_2")
    finally:
        torch.distributed.get_rank = original_get_rank


if __name__ == "__main__":
    main()
