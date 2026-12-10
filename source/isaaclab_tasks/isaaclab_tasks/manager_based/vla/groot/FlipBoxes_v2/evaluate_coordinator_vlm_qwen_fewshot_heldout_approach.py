#!/usr/bin/env python3
"""Base Qwen의 3-example few-shot ``plan_approach``를 held-out RGB에서 평가한다.

Fine-tuned checkpoint는 읽지 않는다. Training coordinator dataset에서 barcode 상태별
첫 physical episode 하나씩(side/down/up, 총 3개)을 실제 multi-image conversation
demonstration으로 구성하고, 별도 held-out physical evaluation의 20개 RGB를 질의한다.
Oracle은 점수 계산에만 쓰며 prompt/model input에는 넣지 않는다. 두 번째
``plan_flip`` 호출은 만들지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time


CAMERAS = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
FACE_AUDIT_PATTERN = re.compile(r"^\[flip-policy-face-audit\]\s+(.+)$", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demonstration_dataset_dir", type=Path, required=True)
    parser.add_argument("--evaluation_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--expected_episodes", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _camera_from_path(value: str) -> str:
    matches = [name for name in CAMERAS if f".{name}.jpg" in value]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify camera for {value!r}")
    return matches[0]


def _strip_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        if len(lines) >= 3:
            value = "\n".join(lines[1:-1]).strip()
    return value


def _expected_semantics(trial_root: Path) -> dict:
    text = (trial_root / "eval.log").read_text(encoding="utf-8", errors="replace")
    matches = FACE_AUDIT_PATTERN.findall(text)
    if len(matches) != 1:
        raise RuntimeError(f"{trial_root}: expected one oracle audit, got {len(matches)}")
    value = json.loads(matches[0])
    return {
        "barcode_status": value["expected_barcode_status"],
        "visible_face_labels": value["expected_labels"],
        "targets": value["expected_targets"],
    }


def _barcode_evidence_from_training_record(record: dict) -> dict[str, str]:
    """Demonstration answer용 oracle evidence를 만든다; test prompt에는 쓰지 않는다."""

    ground_truth = record["image_face_ground_truth"]
    evidence = {}
    for camera in CAMERAS:
        faces = ground_truth[camera]["faces"]
        barcode_faces = [value for key, value in faces.items() if "BARCODE" in str(key)]
        if len(barcode_faces) != 1:
            raise ValueError(f"{camera}: expected one physical barcode face")
        barcode = barcode_faces[0]
        if not bool(barcode.get("visible_in_rgb")):
            evidence[camera] = "absent"
        elif barcode.get("visual_key") == "TOP":
            evidence[camera] = "top_barcode"
        else:
            evidence[camera] = "side_barcode"
    return evidence


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import cv2
    from PIL import Image
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # Isaac package top-level import 없이 image/Qwen 전용 순수 Python module만 읽는다.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coordinator_image_preprocessing import (
        BOX_ROI_MODE,
        preprocess_pil_image,
        preprocessing_spec,
    )
    from external_vlm_planner import FACE_RULE_PROMPT, parse_approach_plan

    dataset_root = args.demonstration_dataset_dir.expanduser().resolve()
    evaluation_root = args.evaluation_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    training_rows = _read_jsonl(dataset_root / "approach.jsonl")
    demonstrations = {}
    for status in ("side_visible", "down_hidden", "up"):
        candidates = [
            row for row in training_rows if row["assistant_json"]["barcode_status"] == status
        ]
        if not candidates:
            raise ValueError(f"No training demonstration for {status}")
        demonstrations[status] = min(candidates, key=lambda row: int(row["episode_index"]))

    trials = sorted(path for path in evaluation_root.glob("trial_*_seed_*") if path.is_dir())
    if len(trials) != args.expected_episodes:
        raise RuntimeError(f"Expected {args.expected_episodes} trials, found {len(trials)}")

    spec = preprocessing_spec(BOX_ROI_MODE)
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        min_pixels=int(spec["processor_min_pixels"]),
        max_pixels=int(spec["processor_max_pixels"]),
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": 0},
    ).eval()

    suffix = (
        "First inspect each image independently. Before the other fields, include "
        "barcode_evidence_by_camera with exactly the four named cameras and one of "
        "side_barcode, top_barcode, or absent for each camera. Use a barcode value "
        "only when the barcode marking is visibly present in that RGB image. "
        "Return only one JSON object with schema flipboxes_vlm_approach_v2. "
        "Do not add Markdown fences or explanatory text."
    )
    prompt = f"{FACE_RULE_PROMPT.strip()}\n\n{suffix}"

    def _message(images: dict[str, Image.Image]) -> dict:
        content = []
        for index, camera in enumerate(CAMERAS, 1):
            content.append({"type": "text", "text": f"Image {index}: {camera}"})
            content.append({"type": "image", "image": images[camera]})
        content.append({"type": "text", "text": prompt})
        return {"role": "user", "content": content}

    def _training_images(record: dict) -> dict[str, Image.Image]:
        result = {}
        for relative in record["images"]:
            camera = _camera_from_path(str(relative))
            with Image.open(dataset_root / relative) as image:
                result[camera] = preprocess_pil_image(image.convert("RGB"), spec)
        if tuple(result) != CAMERAS:
            result = {camera: result[camera] for camera in CAMERAS}
        return result

    def _trial_images(trial: Path) -> dict[str, Image.Image]:
        event_root = trial / "coordinator_events"
        manifest = json.loads(
            (event_root / "coordinator_event_images.json").read_text(encoding="utf-8")
        )
        events = [item for item in manifest["events"] if item["event"] == "plan_approach"]
        if len(events) != 1:
            raise RuntimeError(f"{trial}: expected one plan_approach image event")
        raw = {}
        for item in events[0]["images"]:
            bgr = cv2.imread(str(event_root / item["file"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Could not decode {event_root / item['file']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            raw[item["camera"]] = preprocess_pil_image(Image.fromarray(rgb), spec)
        return {camera: raw[camera] for camera in CAMERAS}

    messages = []
    demonstration_ids = {}
    for status in ("side_visible", "down_hidden", "up"):
        record = demonstrations[status]
        demonstration_ids[status] = int(record["episode_index"])
        answer = dict(record["assistant_json"])
        answer["barcode_evidence_by_camera"] = _barcode_evidence_from_training_record(record)
        messages.extend(
            [
                _message(_training_images(record)),
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                answer, ensure_ascii=False, separators=(",", ":"), sort_keys=True
                            ),
                        }
                    ],
                },
            ]
        )

    rows = []
    torch.cuda.reset_peak_memory_stats()
    for ordinal, trial in enumerate(trials, 1):
        seed = int(trial.name.rsplit("_seed_", 1)[1])
        expected = _expected_semantics(trial)
        inputs = processor.apply_chat_template(
            messages + [_message(_trial_images(trial))],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda:0")
        input_tokens = int(inputs["input_ids"].shape[-1])
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        elapsed = time.monotonic() - started
        raw_text = processor.decode(generated[0, input_tokens:], skip_special_tokens=True)
        row = {
            "trial": trial.name,
            "seed": seed,
            "expected": expected,
            "raw_output": raw_text,
            "input_tokens": input_tokens,
            "output_tokens": int(generated.shape[-1]) - input_tokens,
            "generation_seconds": elapsed,
        }
        try:
            decoded = json.loads(_strip_fence(raw_text))
            predicted = parse_approach_plan(decoded)
            predicted_targets = {
                agent: value["target_key"] for agent, value in predicted["targets"].items()
            }
            row.update(
                {
                    "parser_valid": True,
                    "barcode_status_correct": predicted["barcode_status"]
                    == expected["barcode_status"],
                    "visible_face_labels_exact": predicted["visible_face_labels"]
                    == expected["visible_face_labels"],
                    "targets_exact": predicted_targets == expected["targets"],
                    "predicted": predicted,
                }
            )
            row["semantic_exact"] = all(
                row[key]
                for key in (
                    "barcode_status_correct",
                    "visible_face_labels_exact",
                    "targets_exact",
                )
            )
        except Exception as exc:
            row.update(
                {
                    "parser_valid": False,
                    "barcode_status_correct": False,
                    "visible_face_labels_exact": False,
                    "targets_exact": False,
                    "semantic_exact": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        rows.append(row)
        print(
            f"FEWSHOT_HELDOUT {ordinal:02d}/{len(trials)} seed={seed} "
            f"parser={row['parser_valid']} semantic={row['semantic_exact']} "
            f"seconds={elapsed:.2f}",
            flush=True,
        )

    report = {
        "schema": "flipboxes_qwen_base_fewshot3_heldout_approach_v1",
        "base_model": args.base_model,
        "uses_finetuned_weights": False,
        "fewshot_type": "three_multi_image_in_context_demonstrations",
        "demonstration_episode_ids": demonstration_ids,
        "demonstration_images": 3 * len(CAMERAS),
        "test_images_per_request": len(CAMERAS),
        "plan_flip_runtime_call": False,
        "evaluation_root": str(evaluation_root),
        "episodes": len(rows),
        "parser_valid": sum(row["parser_valid"] for row in rows),
        "barcode_status_correct": sum(row["barcode_status_correct"] for row in rows),
        "visible_face_labels_exact": sum(row["visible_face_labels_exact"] for row in rows),
        "targets_exact": sum(row["targets_exact"] for row in rows),
        "semantic_exact": sum(row["semantic_exact"] for row in rows),
        "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "episodes",
                    "parser_valid",
                    "barcode_status_correct",
                    "visible_face_labels_exact",
                    "targets_exact",
                    "semantic_exact",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

