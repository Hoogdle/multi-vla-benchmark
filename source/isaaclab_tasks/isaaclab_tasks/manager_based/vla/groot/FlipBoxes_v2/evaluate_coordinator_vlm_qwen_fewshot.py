#!/usr/bin/env python3
"""Base Qwen2.5-VL coordinator의 실제 multi-image few-shot baseline.

학습된 coordinator checkpoint를 전혀 읽지 않는다. 기존 reasoning40의 실제 RGB와
oracle-derived assistant JSON 중 status별 첫 episode를 in-context demonstration으로
사용하고, demonstration과 겹치지 않는 episode만 점수에 포함한다.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


CAMERAS = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--gpu", default="4")
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument(
        "--max_approach_tests",
        type=int,
        default=None,
        help="Smoke test용 제한. 생략하면 demonstration 제외 37개 전수 평가.",
    )
    parser.add_argument(
        "--max_flip_tests",
        type=int,
        default=None,
        help="Smoke test용 제한. 생략하면 demonstration 제외 33개 전수 평가.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def camera_from_path(value: str) -> str:
    matches = [name for name in CAMERAS if f".{name}.jpg" in value]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify camera for {value!r}")
    return matches[0]


def strip_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        if len(lines) >= 3:
            value = "\n".join(lines[1:-1]).strip()
    return value


def instruction_free_approach(plan: dict) -> dict:
    return {
        "schema": plan["schema"],
        "barcode_status": plan["barcode_status"],
        "requires_flip": plan["requires_flip"],
        "first_ready_agent": plan["first_ready_agent"],
        "visible_face_labels": plan["visible_face_labels"],
        "targets": {
            agent: {
                "target_key": target["target_key"],
                "coordination_role": target["coordination_role"],
            }
            for agent, target in plan.get("targets", {}).items()
        },
    }


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # isaaclab_tasks package __init__은 simulator/pxr까지 import한다. 이 benchmark는
    # 순수 RGB/JSON 평가이므로 현재 script directory의 독립 coordinator module만
    # 직접 import해 headless Python에서도 동일하게 실행한다.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from coordinator_image_preprocessing import (
        BOX_ROI_MODE,
        preprocess_pil_image,
        preprocessing_spec,
    )
    from external_vlm_planner import (
        FACE_RULE_PROMPT,
        canonical_flip_response,
        compact_approach_plan_for_flip,
        model_flip_semantics_from_approach,
        parse_approach_plan,
        parse_model_flip_semantics,
    )

    def barcode_evidence_from_record(record: dict) -> dict[str, str]:
        """SFT converter와 같은 oracle-to-label 변환(모델 입력에는 포함하지 않음)."""

        ground_truth = record.get("image_face_ground_truth")
        if not isinstance(ground_truth, dict):
            raise TypeError("record lacks image_face_ground_truth")
        evidence = {}
        for camera in CAMERAS:
            camera_record = ground_truth.get(camera)
            faces = camera_record.get("faces") if isinstance(camera_record, dict) else None
            barcode_faces = [
                value for face_id, value in faces.items() if "BARCODE" in str(face_id)
            ] if isinstance(faces, dict) else []
            if len(barcode_faces) != 1:
                raise ValueError(f"{camera} must have one barcode face label")
            barcode = barcode_faces[0]
            if not bool(barcode.get("visible_in_rgb")):
                evidence[camera] = "absent"
            elif barcode.get("visual_key") == "TOP":
                evidence[camera] = "top_barcode"
            else:
                evidence[camera] = "side_barcode"
        return evidence

    dataset_dir = args.dataset_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    approach_rows = read_jsonl(dataset_dir / "approach.jsonl")
    flip_rows = read_jsonl(dataset_dir / "flip.jsonl")
    approach_by_id = {int(row["episode_index"]): row for row in approach_rows}

    # 실제 physical episode의 첫 sample을 고정해 실행할 때마다 같은 benchmark가 된다.
    approach_demo_ids = {}
    for status in ("side_visible", "down_hidden", "up"):
        matching = [
            int(row["episode_index"])
            for row in approach_rows
            if row["assistant_json"]["barcode_status"] == status
        ]
        if not matching:
            raise ValueError(f"No demonstration candidate for {status}")
        approach_demo_ids[status] = min(matching)
    flip_demo_ids = {
        "side_visible": approach_demo_ids["side_visible"],
        "down_hidden": approach_demo_ids["down_hidden"],
    }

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

    def images_for(record: dict) -> dict[str, Image.Image]:
        raw = {}
        for relative in record["images"]:
            camera = camera_from_path(str(relative))
            with Image.open(dataset_dir / relative) as image:
                raw[camera] = preprocess_pil_image(image.convert("RGB"), spec)
        if set(raw) != set(CAMERAS):
            raise ValueError(f"Bad camera set: {sorted(raw)}")
        return {name: raw[name] for name in CAMERAS}

    approach_suffix = (
        "First inspect each image independently. Before the other fields, include "
        "barcode_evidence_by_camera with exactly the four named cameras and one of "
        "side_barcode, top_barcode, or absent for each camera. Use a barcode value "
        "only when the barcode marking is visibly present in that RGB image. "
        "Return only one JSON object with schema flipboxes_vlm_approach_v1. "
        "Do not add Markdown fences or explanatory text."
    )

    def approach_text(record: dict) -> str:
        return f"{str(record['prompt']).strip()}\n\n{approach_suffix}"

    def flip_text(record: dict, approach: dict) -> str:
        status = approach["barcode_status"]
        if status == "down_hidden":
            requirement = (
                "The prior image plan says barcode_status=down_hidden. In each agent "
                "instruction explicitly require the complete 180-degree two-stage "
                "motion: first 90-degree quarter-turn together, set down and "
                "re-approach, then the second 90-degree quarter-turn together until "
                "the barcode is upward. Explicitly say not to stop after the first "
                "quarter-turn."
            )
        elif status == "side_visible":
            requirement = (
                "The prior image plan says barcode_status=side_visible. In each agent "
                "instruction explicitly require one 90-degree quarter-turn together "
                "until the barcode is upward."
            )
        else:
            raise ValueError(f"flip has invalid barcode_status={status!r}")
        prompt = (
            "The shared READY memory is exactly (1,1). Send a new, separate "
            "cooperative flipping instruction to each VLA now. " + requirement
        )
        compact = compact_approach_plan_for_flip(approach)
        prior = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        return (
            f"{prompt}\n\nPrior approach plan: {prior}\n"
            "Return only one compact JSON object with schema "
            "flipboxes_vlm_flip_semantics_v2. For each agent emit only target_key, "
            "face_label=L, and motion=quarter_turn_90 or two_stage_180. "
            "Do not add Markdown fences or explanatory text."
        )

    def user_message(record: dict, text: str) -> dict:
        images = images_for(record)
        content = []
        for index, name in enumerate(CAMERAS, 1):
            content.append({"type": "text", "text": f"Image {index}: {name}"})
            content.append({"type": "image", "image": images[name]})
        content.append({"type": "text", "text": text})
        return {"role": "user", "content": content}

    def expected_approach_raw(record: dict) -> dict:
        value = dict(record["assistant_json"])
        value["barcode_evidence_by_camera"] = barcode_evidence_from_record(record)
        return value

    approach_demo_messages = []
    for status in ("side_visible", "down_hidden", "up"):
        record = approach_by_id[approach_demo_ids[status]]
        answer = json.dumps(
            expected_approach_raw(record),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        approach_demo_messages.extend(
            [
                user_message(record, approach_text(record)),
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
        )

    flip_by_id = {int(row["episode_index"]): row for row in flip_rows}
    flip_demo_messages = []
    for status in ("side_visible", "down_hidden"):
        index = flip_demo_ids[status]
        record = flip_by_id[index]
        expected_approach = parse_approach_plan(approach_by_id[index]["assistant_json"])
        answer = json.dumps(
            model_flip_semantics_from_approach(expected_approach),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        flip_demo_messages.extend(
            [
                user_message(record, flip_text(record, expected_approach)),
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
        )

    def generate(messages: list[dict]) -> tuple[str, int, int, float]:
        inputs = processor.apply_chat_template(
            messages,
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
        output_tokens = int(generated.shape[-1]) - input_tokens
        raw = processor.decode(generated[0, input_tokens:], skip_special_tokens=True)
        return raw, input_tokens, output_tokens, elapsed

    approach_tests = [
        row for row in approach_rows if int(row["episode_index"]) not in set(approach_demo_ids.values())
    ]
    if args.max_approach_tests is not None:
        approach_tests = approach_tests[: args.max_approach_tests]
    approach_results = []
    for ordinal, record in enumerate(approach_tests, 1):
        index = int(record["episode_index"])
        raw, input_tokens, output_tokens, elapsed = generate(
            approach_demo_messages + [user_message(record, approach_text(record))]
        )
        result = {
            "episode_index": index,
            "expected_barcode_status": record["assistant_json"]["barcode_status"],
            "raw_output": raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "generation_seconds": elapsed,
        }
        try:
            decoded = json.loads(strip_fence(raw))
            if not isinstance(decoded, dict):
                raise TypeError("generation is not a JSON object")
            evidence = decoded.get("barcode_evidence_by_camera")
            if not isinstance(evidence, dict) or set(evidence) != set(CAMERAS):
                raise ValueError("barcode_evidence_by_camera does not contain exactly four cameras")
            predicted = parse_approach_plan(decoded)
            expected = parse_approach_plan(record["assistant_json"])
            expected_full = dict(expected)
            expected_full["barcode_evidence_by_camera"] = barcode_evidence_from_record(record)
            predicted_full = dict(predicted)
            predicted_full["barcode_evidence_by_camera"] = evidence
            result.update(
                {
                    "parser_valid": True,
                    "barcode_status_correct": predicted["barcode_status"] == expected["barcode_status"],
                    "barcode_evidence_exact": evidence == expected_full["barcode_evidence_by_camera"],
                    "semantic_decision_exact": instruction_free_approach(predicted) == instruction_free_approach(expected),
                    "instruction_text_exact": predicted["instructions"] == expected["instructions"],
                    "full_normalized_exact": predicted_full == expected_full,
                    "predicted": predicted_full,
                }
            )
        except Exception as exc:
            result.update({"parser_valid": False, "error": f"{type(exc).__name__}: {exc}"})
        approach_results.append(result)
        print(
            f"FEWSHOT_APPROACH {ordinal}/{len(approach_tests)} episode={index} "
            f"status={result['expected_barcode_status']} valid={result['parser_valid']} "
            f"semantic_exact={result.get('semantic_decision_exact', False)} "
            f"seconds={elapsed:.2f}",
            flush=True,
        )

    flip_tests = [row for row in flip_rows if int(row["episode_index"]) not in set(flip_demo_ids.values())]
    if args.max_flip_tests is not None:
        flip_tests = flip_tests[: args.max_flip_tests]
    flip_results = []
    for ordinal, record in enumerate(flip_tests, 1):
        index = int(record["episode_index"])
        expected_approach = parse_approach_plan(approach_by_id[index]["assistant_json"])
        raw, input_tokens, output_tokens, elapsed = generate(
            flip_demo_messages + [user_message(record, flip_text(record, expected_approach))]
        )
        result = {
            "episode_index": index,
            "expected_barcode_status": expected_approach["barcode_status"],
            "raw_output": raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "generation_seconds": elapsed,
        }
        try:
            decoded = json.loads(strip_fence(raw))
            if not isinstance(decoded, dict):
                raise TypeError("generation is not a JSON object")
            predicted = parse_model_flip_semantics(decoded, expected_approach)
            expected = canonical_flip_response(expected_approach)
            result.update(
                {
                    "parser_valid": True,
                    "full_normalized_exact": predicted == expected,
                    "predicted": predicted,
                }
            )
        except Exception as exc:
            result.update({"parser_valid": False, "error": f"{type(exc).__name__}: {exc}"})
        flip_results.append(result)
        print(
            f"FEWSHOT_FLIP {ordinal}/{len(flip_tests)} episode={index} "
            f"status={result['expected_barcode_status']} valid={result['parser_valid']} "
            f"exact={result.get('full_normalized_exact', False)} seconds={elapsed:.2f}",
            flush=True,
        )

    def count(rows: list[dict], key: str) -> int:
        return sum(bool(row.get(key)) for row in rows)

    report = {
        "schema": "flipboxes_coordinator_qwen_base_multimodal_fewshot_eval_v1",
        "base_model": args.base_model,
        "uses_finetuned_weights": False,
        "fewshot_type": "multi_image_in_context_demonstrations",
        "dataset_dir": str(dataset_dir),
        "image_preprocessing": spec,
        "approach_demonstrations": approach_demo_ids,
        "flip_demonstrations": flip_demo_ids,
        "demonstrations_excluded_from_scoring": True,
        "flip_evaluation_prior": "oracle_expected_approach_plan_for_isolated_flip_baseline",
        "approach": {
            "count": len(approach_results),
            "parser_valid": count(approach_results, "parser_valid"),
            "barcode_status_correct": count(approach_results, "barcode_status_correct"),
            "barcode_evidence_exact": count(approach_results, "barcode_evidence_exact"),
            "semantic_decision_exact": count(approach_results, "semantic_decision_exact"),
            "instruction_text_exact": count(approach_results, "instruction_text_exact"),
            "full_normalized_exact": count(approach_results, "full_normalized_exact"),
        },
        "flip": {
            "count": len(flip_results),
            "parser_valid": count(flip_results, "parser_valid"),
            "full_normalized_exact": count(flip_results, "full_normalized_exact"),
        },
        "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "rows": {"approach": approach_results, "flip": flip_results},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps({"approach": report["approach"], "flip": report["flip"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
