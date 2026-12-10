#!/usr/bin/env python3
"""Evaluate the Chair Qwen adapter by constrained exact-match generation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

from .assignment_code import (
    ASSIGNMENT_CODE_SCHEMA,
    assignment_code_candidates,
    validate_assignment_code,
)
from .decision_token import (
    ASSIGNMENT_TOKEN_CONTRACT,
    COMPLETION_TOKEN_CONTRACT,
    assignment_token_candidates,
    completion_token_candidates,
    validate_token,
)
from .vlm_contract import (
    CAMERA_CONTRACTS,
    DEFAULT_CAMERA_CONTRACT,
    PROMPT_SERIALIZATION_CONTRACT,
    assignment_candidates,
    completion_candidates,
    cameras_for_contract,
    serialize_answer,
    validate_assignment,
    validate_completion,
)


FINAL_VLA_ABLATION_SEEDS = frozenset(range(50000, 50020))
VLM_APPROVAL_EPISODES = 20
VLM_EVALUATION_ELIGIBILITY_POLICY = "complete_valid_outputs_no_accuracy_threshold_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qwen_processor_source(adapter: Path, base_model: str | Path) -> Path | str:
    """Use final adapter processor files, or the immutable base for snapshots."""

    return adapter if (adapter / "preprocessor_config.json").is_file() else base_model


def serialized_candidate(candidate: dict | str) -> str:
    return candidate if isinstance(candidate, str) else serialize_answer(candidate)


def prefix_constraint(tokenizer, candidates: list[dict | str], input_length: int):
    eos = tokenizer.eos_token_id
    sequences = [
        tokenizer.encode(serialized_candidate(candidate), add_special_tokens=False) + [eos]
        for candidate in candidates
    ]

    def allowed(_batch_id, token_ids):
        prefix = token_ids[input_length:].tolist()
        tokens = {
            sequence[len(prefix)]
            for sequence in sequences
            if len(sequence) > len(prefix) and sequence[: len(prefix)] == prefix
        }
        if not tokens:
            raise ValueError("Chair Qwen generation left the finite JSON grammar")
        return sorted(tokens)

    return allowed


def multimodal_content(prompt: str, images: list[Image.Image]) -> list[dict]:
    """Build the exact text/image sequence used by the Qwen SFT loader.

    The upstream loader splits on ``<image>`` and strips every non-empty text
    segment before applying the chat template.  Inference must do the same:
    retaining the annotation's formatting newlines produces a different token
    prefix even when the human-readable prompt looks identical.
    """

    pieces = prompt.split("<image>")
    if len(pieces) != len(images) + 1:
        raise ValueError("Chair Qwen prompt/image count mismatch")
    content = []
    for index, image in enumerate(images):
        text = pieces[index].strip()
        if text:
            content.append({"type": "text", "text": text})
        content.append({"type": "image", "image": image})
    text = pieces[-1].strip()
    if text:
        content.append({"type": "text", "text": text})
    return content


def sequence_log_likelihood_decision(model, inputs, tokenizer, candidates):
    """Choose the globally most likely complete valid JSON candidate."""

    import torch

    prompt_length = inputs.input_ids.shape[1]
    scores = []
    with torch.inference_mode():
        for candidate in candidates:
            tokens = tokenizer.encode(
                serialized_candidate(candidate), add_special_tokens=False
            ) + [tokenizer.eos_token_id]
            suffix = torch.tensor(
                [tokens], dtype=inputs.input_ids.dtype, device=inputs.input_ids.device
            )
            input_ids = torch.cat((inputs.input_ids, suffix), dim=1)
            attention_mask = torch.cat(
                (
                    inputs.attention_mask,
                    torch.ones_like(suffix, dtype=inputs.attention_mask.dtype),
                ),
                dim=1,
            )
            extra = {
                key: value
                for key, value in inputs.items()
                if key not in {"input_ids", "attention_mask"}
            }
            logits = model(
                input_ids=input_ids, attention_mask=attention_mask, **extra
            ).logits
            predictive = logits[:, prompt_length - 1 : prompt_length + len(tokens) - 1]
            log_probabilities = torch.log_softmax(predictive.float(), dim=-1)
            token_score = log_probabilities.gather(
                -1, suffix.unsqueeze(-1)
            ).squeeze(-1).sum()
            scores.append(float(token_score.cpu()))
    best = max(range(len(candidates)), key=scores.__getitem__)
    return candidates[best], scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--annotation", default="same_seed_eval.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--expected-seeds", type=int, nargs="+")
    parser.add_argument("--approval-output", type=Path)
    parser.add_argument(
        "--decision-rule",
        choices=("sequence_log_likelihood", "greedy_constrained_generation"),
        default="greedy_constrained_generation",
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    adapter = args.adapter.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    dataset_manifest = json.loads((dataset / "manifest.json").read_text())
    camera_contract = dataset_manifest.get(
        "camera_contract", DEFAULT_CAMERA_CONTRACT
    )
    if camera_contract not in CAMERA_CONTRACTS:
        raise ValueError(f"Unsupported Chair VLM camera contract: {camera_contract!r}")
    assignment_cameras = cameras_for_contract(camera_contract, "assignment")
    completion_cameras = cameras_for_contract(camera_contract, "completion")
    if (
        dataset_manifest.get("assignment_cameras", list(assignment_cameras))
        != list(assignment_cameras)
        or dataset_manifest.get("completion_cameras", list(completion_cameras))
        != list(completion_cameras)
    ):
        raise ValueError("Chair VLM manifest camera names contradict its contract")
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    base = adapter_config["base_model_name_or_path"]

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels:
        raise ValueError("Invalid Chair Qwen pixel bounds")
    # Trainer checkpoints contain the adapter and tokenizer state but do not get
    # the vision processor files until the final output is saved.  Loading such a
    # checkpoint with AutoProcessor would therefore silently produce a tokenizer
    # and fail as soon as ``images=`` is passed.  The image processor is unchanged
    # by LoRA training, so fall back to the recorded base model for intermediate
    # checkpoints while retaining the final adapter directory when it is complete.
    processor_source = qwen_processor_source(adapter, base)
    processor = AutoProcessor.from_pretrained(
        processor_source, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="flash_attention_2"
    )
    model = PeftModel.from_pretrained(model, adapter).eval()
    records = json.loads((dataset / args.annotation).read_text())
    evaluation_seeds = sorted({int(record["spawn_seed"]) for record in records})
    if args.expected_seeds is not None and evaluation_seeds != sorted(args.expected_seeds):
        raise ValueError(
            f"Chair Qwen evaluation seed mismatch: {evaluation_seeds} != "
            f"{sorted(args.expected_seeds)}"
        )
    results = []
    counts = Counter()
    for index, record in enumerate(records):
        expected_cameras = (
            assignment_cameras
            if record.get("event") == "assignment"
            else completion_cameras
        )
        if record.get("camera_contract", camera_contract) != camera_contract:
            raise ValueError("Chair VLM row camera contract mismatch")
        if len(record.get("image", [])) != len(expected_cameras):
            raise ValueError("Chair VLM row image arity contradicts camera contract")
        prompt_value = record["conversations"][0]["value"]
        expected_suffix = "\n".join(
            f"current {camera}\n<image>" for camera in expected_cameras
        )
        if not prompt_value.endswith(expected_suffix):
            raise ValueError("Chair VLM prompt camera order contradicts camera contract")
        images = [Image.open(dataset / relative).convert("RGB") for relative in record["image"]]
        prompt = record["conversations"][0]["value"]
        messages = [{"role": "user", "content": multimodal_content(prompt, images)}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda:0")
        target_text = record["conversations"][1]["value"].strip()
        output_contract = record.get("model_output_contract")
        token_output = output_contract in {
            ASSIGNMENT_TOKEN_CONTRACT,
            COMPLETION_TOKEN_CONTRACT,
        }
        target = target_text if token_output else json.loads(target_text)
        assignment_token = (
            record["event"] == "assignment"
            and output_contract == ASSIGNMENT_TOKEN_CONTRACT
        )
        completion_token = (
            record["event"] == "completion"
            and output_contract == COMPLETION_TOKEN_CONTRACT
        )
        compact_assignment = (
            record["event"] == "assignment"
            and not assignment_token
            and target.get("schema") == ASSIGNMENT_CODE_SCHEMA
        )
        if assignment_token:
            candidates = assignment_token_candidates()
        elif completion_token:
            candidates = completion_token_candidates()
        elif compact_assignment:
            candidates = assignment_code_candidates()
        elif record["event"] == "assignment":
            candidates = assignment_candidates()
        else:
            candidates = completion_candidates()
        candidate_scores = None
        if args.decision_rule == "sequence_log_likelihood":
            answer, candidate_scores = sequence_log_likelihood_decision(
                model, inputs, processor.tokenizer, candidates
            )
        else:
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    prefix_allowed_tokens_fn=prefix_constraint(
                        processor.tokenizer, candidates, inputs.input_ids.shape[1]
                    ),
                )
            answer_text = processor.batch_decode(
                generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )[0].strip()
            answer = answer_text if token_output else json.loads(answer_text)
        if assignment_token:
            validate_token(answer, tuple(assignment_token_candidates()), ASSIGNMENT_TOKEN_CONTRACT)
        elif completion_token:
            validate_token(answer, tuple(completion_token_candidates()), COMPLETION_TOKEN_CONTRACT)
        elif compact_assignment:
            validate_assignment_code(answer)
        elif record["event"] == "assignment":
            validate_assignment(answer)
        else:
            validate_completion(answer)
        correct = answer == target
        counts[(record["event"], "correct" if correct else "wrong")] += 1
        results.append({
            "id": record["id"], "spawn_seed": record["spawn_seed"],
            "event": record["event"], "correct": correct,
            "answer": answer, "target": target,
            "candidate_sequence_log_likelihoods": candidate_scores,
        })
        print(f"CHAIR_QWEN_EVAL {index + 1}/{len(records)} correct={correct}", flush=True)
    assignment_results = [row for row in results if row["event"] == "assignment"]
    completion_results = [row for row in results if row["event"] == "completion"]
    assignment_exact = sum(row["correct"] for row in assignment_results) / len(assignment_results)
    completion_exact = sum(row["correct"] for row in completion_results) / len(completion_results)
    report = {
        "schema": "chair_qwen_constrained_generation_eval_v2",
        "adapter": str(adapter),
        "dataset": str(dataset),
        "annotation": str((dataset / args.annotation).resolve()),
        "annotation_sha256": sha256(dataset / args.annotation),
        "evaluation_seeds": evaluation_seeds,
        "samples": len(records),
        "exact_match": sum(record["correct"] for record in results) / len(results),
        "assignment_samples": len(assignment_results),
        "completion_samples": len(completion_results),
        "assignment_generation_exact_match": assignment_exact,
        "completion_generation_exact_match": completion_exact,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "decision_rule": args.decision_rule,
        "prompt_serialization_contract": PROMPT_SERIALIZATION_CONTRACT,
        "camera_contract": camera_contract,
        "assignment_cameras": list(assignment_cameras),
        "completion_cameras": list(completion_cameras),
        "assignment_model_output_contract": (
            ASSIGNMENT_TOKEN_CONTRACT
            if any(
                row["event"] == "assignment"
                and row.get("model_output_contract") == ASSIGNMENT_TOKEN_CONTRACT
                for row in records
            )
            else "chair_rank_code_v1"
            if any(
                row["event"] == "assignment"
                and json.loads(row["conversations"][1]["value"]).get("schema")
                == ASSIGNMENT_CODE_SCHEMA
                for row in records
            )
            else "chair_distance_rank_assignment_v2"
        ),
        "completion_model_output_contract": (
            COMPLETION_TOKEN_CONTRACT
            if any(
                row["event"] == "completion"
                and row.get("model_output_contract") == COMPLETION_TOKEN_CONTRACT
                for row in records
            )
            else "chair_completion_v1"
        ),
        "counts": [
            {"event": event, "verdict": verdict, "count": count}
            for (event, verdict), count in sorted(counts.items())
        ],
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    if args.approval_output is not None:
        expected_approval_seeds = (
            sorted(args.expected_seeds) if args.expected_seeds is not None else []
        )
        approval_path = args.approval_output.expanduser().resolve()
        approval = {
            "schema": "chair_vlm_approval_v1",
            "approved": (
                len(expected_approval_seeds) == VLM_APPROVAL_EPISODES
                and len(set(expected_approval_seeds)) == VLM_APPROVAL_EPISODES
                and evaluation_seeds == expected_approval_seeds
                and set(evaluation_seeds).isdisjoint(FINAL_VLA_ABLATION_SEEDS)
                and len(assignment_results) == VLM_APPROVAL_EPISODES
                and len(completion_results) == 4 * VLM_APPROVAL_EPISODES
            ),
            "evaluation_complete": True,
            "eligibility_policy": VLM_EVALUATION_ELIGIBILITY_POLICY,
            "accuracy_used_as_gate": False,
            "adapter": str(adapter),
            "dataset": str(dataset),
            "annotation": str((dataset / args.annotation).resolve()),
            "annotation_sha256": report["annotation_sha256"],
            "evaluation_seeds": evaluation_seeds,
            "evaluation_role": "vlm_approval_disjoint_from_vla_final_ablation",
            "vla_final_ablation_seeds": sorted(FINAL_VLA_ABLATION_SEEDS),
            "assignment_samples": len(assignment_results),
            "completion_samples": len(completion_results),
            "assignment_generation_exact_match": assignment_exact,
            "completion_generation_exact_match": completion_exact,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "generation_constraint": "finite_valid_json_candidates",
            "decision_rule": args.decision_rule,
            "prompt_serialization_contract": PROMPT_SERIALIZATION_CONTRACT,
            "assignment_model_output_contract": report[
                "assignment_model_output_contract"
            ],
            "completion_model_output_contract": report[
                "completion_model_output_contract"
            ],
            "assignment_http_output_contract": "chair_distance_rank_assignment_v2",
            "completion_http_output_contract": "chair_completion_v1",
            "camera_contract": camera_contract,
            "assignment_cameras": list(assignment_cameras),
            "completion_cameras": list(completion_cameras),
        }
        approval_path.parent.mkdir(parents=True, exist_ok=True)
        approval_temporary = approval_path.with_suffix(approval_path.suffix + ".tmp")
        approval_temporary.write_text(json.dumps(approval, indent=2) + "\n")
        approval_temporary.replace(approval_path)
    print(json.dumps({key: report[key] for key in (
        "samples", "exact_match", "assignment_generation_exact_match",
        "completion_generation_exact_match", "counts"
    )}, indent=2))


if __name__ == "__main__":
    main()
