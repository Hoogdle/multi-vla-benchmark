#!/usr/bin/env python3
"""Evaluate every Qwen epoch on held-out episodes and retain best plus last."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import shutil

from PIL import Image

from .paths import RUN_ROOT, artifact_path, configure_caches, require_server
from .qwen_coordinator import EVIDENCE_KEYS


CHECKPOINT = re.compile(r"checkpoint-(\d+)")


def json_document(text: str):
    value = text.strip()
    if value.startswith("```json") and value.endswith("```"):
        value = value[len("```json"): -len("```")].strip()
    return json.loads(value)


def score_answer(text: str, target: dict) -> dict:
    result = {
        "valid_json": False, "valid_schema": False, "decision": False,
        "stage_id": False, "shape": False, "evidence": False, "structured": False,
    }
    try:
        value = json_document(text)
    except Exception:
        return result
    result["valid_json"] = isinstance(value, dict)
    if not isinstance(value, dict):
        return result
    fields = {"schema", "stage_id", "decision", "object_shape", "cover_shape", "evidence", "reason"}
    result["valid_schema"] = (
        set(value) == fields and value.get("schema") == target["schema"]
        and isinstance(value.get("evidence"), dict) and set(value["evidence"]) == EVIDENCE_KEYS
        and isinstance(value.get("reason"), str) and bool(value["reason"].strip())
    )
    result["decision"] = value.get("decision") == target["decision"]
    result["stage_id"] = value.get("stage_id") == target["stage_id"]
    result["shape"] = (
        value.get("object_shape") == target["object_shape"]
        and value.get("cover_shape") == target["cover_shape"]
    )
    result["evidence"] = value.get("evidence") == target["evidence"]
    result["structured"] = all(result[key] for key in ("valid_schema", "decision", "stage_id", "shape", "evidence"))
    return result


def eval_loss(path: Path) -> float | None:
    state_path = path / "trainer_state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    losses = [float(item["eval_loss"]) for item in state.get("log_history", []) if "eval_loss" in item]
    return losses[-1] if losses else None


def model_epoch(path: Path, root: Path) -> float:
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    return float(state.get("epoch", 0.0))


def evaluate(model, processor, samples: list[dict], dataset: Path, torch) -> tuple[dict, list[dict]]:
    totals = Counter()
    groups = defaultdict(Counter)
    rows = []
    for index, sample in enumerate(samples):
        prompt = sample["conversations"][0]["value"]
        images = [Image.open(dataset / relative).convert("RGB") for relative in sample["image"]]
        content = []
        parts = prompt.split("<image>")
        for part_index, part in enumerate(parts):
            if part.strip():
                content.append({"type": "text", "text": part.strip()})
            if part_index < len(images):
                content.append({"type": "image", "image": images[part_index]})
        messages = [{"role": "user", "content": content}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[rendered], images=images, padding=True, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        text = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0].strip()
        target = json.loads(sample["conversations"][1]["value"])
        metrics = score_answer(text, target)
        totals.update(metrics)
        key = f"{sample['shape']}/{sample['phase']}/{sample['decision']}"
        groups[key].update(metrics)
        groups[key]["count"] += 1
        rows.append({"id": sample["id"], "target": target, "answer": text, "metrics": metrics})
        for image in images:
            image.close()
        if (index + 1) % 8 == 0:
            print(f"QWEN_GENERATION_EVAL {index + 1}/{len(samples)}", flush=True)
    count = len(samples)
    summary = {key: totals[key] / count for key in score_answer("", {}).keys()}
    summary["count"] = count
    summary["groups"] = {
        key: {metric: values[metric] / values["count"] for metric in score_answer("", {}).keys()} | {"count": values["count"]}
        for key, values in sorted(groups.items())
    }
    return summary, rows


def prune(checkpoint_root: Path, best_path: Path, report: dict) -> dict:
    final_root = checkpoint_root.resolve()
    candidates = [path for path in checkpoint_root.iterdir() if path.is_dir() and CHECKPOINT.fullmatch(path.name)]
    retained_best = final_root
    if best_path.resolve() != final_root:
        destination = checkpoint_root / "best"
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(best_path, destination)
        retained_best = destination
    removed = []
    for path in candidates:
        if not path.exists() or path.resolve() == retained_best.resolve():
            continue
        shutil.rmtree(path)
        removed.append(str(path))
    if retained_best != final_root:
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"):
            target = retained_best / name
            if target.exists():
                target.unlink()
    retention = {
        "schema": "coverobjects_qwen_retention_v1",
        "best": str(retained_best),
        "best_original": str(best_path),
        "last": str(final_root),
        "best_is_last": best_path.resolve() == final_root,
        "removed": removed,
        "selection": report["selection"],
    }
    (checkpoint_root / "retention.json").write_text(json.dumps(retention, indent=2) + "\n", encoding="utf-8")
    return retention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", default=str(RUN_ROOT / "checkpoints/qwen/qwen25vl7b_lora_v1"))
    parser.add_argument("--dataset", default=str(RUN_ROOT / "datasets/qwen/qwen25vl7b_sft_v1"))
    parser.add_argument("--output", default=str(RUN_ROOT / "evaluations/qwen_training_001/generation_eval_v1"))
    parser.add_argument("--gpu", type=int, choices=(4,), default=4)
    parser.add_argument("--retain_best_last", action="store_true")
    args = parser.parse_args()
    require_server()
    checkpoints = artifact_path(args.checkpoints)
    dataset = artifact_path(args.dataset)
    output = artifact_path(args.output)
    report_path = output / "report.json"
    if report_path.is_file():
        print(f"Qwen generation evaluation already complete: {report_path}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    samples = json.loads((dataset / "validation.json").read_text(encoding="utf-8"))
    if len(samples) != 56 or len({item["physical_episode_id"] for item in samples}) != 8:
        raise ValueError("Generation evaluation requires all 56 samples from eight held-out episodes")
    state = json.loads((checkpoints / "trainer_state.json").read_text(encoding="utf-8"))
    if float(state.get("epoch", 0.0)) < 5.0:
        raise ValueError("Qwen training is not complete through epoch 5")
    provenance = json.loads((checkpoints / "coverobjects_qwen_training.json").read_text(encoding="utf-8"))
    base_model = provenance["base_model"]
    saved_paths = sorted(
        (path for path in checkpoints.iterdir() if path.is_dir() and CHECKPOINT.fullmatch(path.name)),
        key=lambda path: int(CHECKPOINT.fullmatch(path.name).group(1)),
    )
    # The root adapter and the final checkpoint contain the same epoch-5 weights.
    epoch_paths = [path for path in saved_paths if model_epoch(path, checkpoints) < 5.0 - 1e-6]
    epoch_paths.append(checkpoints)
    epochs = [model_epoch(path, checkpoints) for path in epoch_paths]
    if len(epoch_paths) != 5 or [round(value) for value in epochs] != [1, 2, 3, 4, 5]:
        raise ValueError(f"Expected exactly five epoch adapters, got {list(zip(map(str, epoch_paths), epochs))}")

    configure_caches()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(base_model, min_pixels=224 * 224, max_pixels=448 * 448)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    evaluations = []
    for path, epoch in zip(epoch_paths, epochs, strict=True):
        epoch_file = output / f"epoch_{round(epoch):02d}.json"
        if epoch_file.is_file():
            saved = json.loads(epoch_file.read_text(encoding="utf-8"))
            summary = saved.get("summary", {})
            if summary.get("epoch") != epoch or summary.get("checkpoint") != str(path):
                raise ValueError(f"Stale partial Qwen evaluation: {epoch_file}")
            evaluations.append(summary)
            print(f"QWEN_EPOCH_EVAL_REUSED epoch={epoch:g} path={path}", flush=True)
            continue
        print(f"QWEN_EPOCH_EVAL_START epoch={epoch:g} path={path}", flush=True)
        model = PeftModel.from_pretrained(base, path).eval()
        summary, rows = evaluate(model, processor, samples, dataset, torch)
        summary.update(epoch=epoch, checkpoint=str(path), eval_loss=eval_loss(path))
        record = {"summary": summary, "rows": rows}
        temporary = epoch_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, epoch_file)
        evaluations.append(summary)
        base = model.unload().eval()
    def ranking(item):
        loss = item["eval_loss"] if item["eval_loss"] is not None else float("inf")
        return (item["structured"], item["decision"], item["evidence"], item["valid_schema"], -loss)
    best = max(evaluations, key=ranking)
    report = {
        "schema": "coverobjects_qwen_epoch_evaluation_v1",
        "held_out_physical_episodes": 8,
        "held_out_samples": 56,
        "epochs": evaluations,
        "selection": {"criterion": "structured,decision,evidence,schema,-eval_loss", "best": best},
    }
    if args.retain_best_last:
        best_path = Path(best["checkpoint"])
        report["retention"] = prune(checkpoints, best_path, report)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("COVEROBJECTS_QWEN_EVALUATION_COMPLETE " + json.dumps(report["selection"], separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
