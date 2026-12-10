#!/usr/bin/env python3
"""학습된 coordinator Qwen을 40개 physical episode의 실제 RGB로 검증한다.

loss나 JSON parser 통과만으로 image reasoning 성공을 주장하지 않는다. 모든
``plan_approach``를 실제 HTTP endpoint에 보내 barcode 상태, R/L/TOP, 두 agent target,
READY role과 instruction을 정답과 비교한다. flip-required episode는 예측한 approach
plan을 그대로 이어서 ``plan_flip``도 호출한다. 입력은 원본 네 RGB이며 server가 model
bundle에 기록된 동일 ROI 전처리를 적용한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

import cv2
import numpy as np

from .convert_coordinator_vlm_to_qwen import barcode_evidence_from_record

from .external_vlm_planner import (
    COORDINATOR_CAMERAS,
    ExternalVlmPlannerClient,
    parse_approach_plan,
    parse_flip_plan,
)


MAX_PHYSICAL_EPISODES = 60


def _health(endpoint: str) -> dict:
    """추론 결과가 어느 실제 model bundle에서 나왔는지 먼저 고정한다."""

    with urlopen(endpoint.rstrip("/") + "/health", timeout=30.0) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict) or value.get("status") != "ok":
        raise RuntimeError(f"Coordinator health check failed: {value!r}")
    return value


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _camera_for_path(relative: str) -> str:
    matches = [name for name in COORDINATOR_CAMERAS if f".{name}.jpg" in relative]
    if len(matches) != 1:
        raise ValueError(f"Could not identify one coordinator camera: {relative}")
    return matches[0]


def _load_images(root: Path, record: dict) -> dict[str, np.ndarray]:
    result = {}
    for relative_value in record["images"]:
        relative = str(relative_value)
        camera = _camera_for_path(relative)
        bgr = cv2.imread(str(root / relative), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(root / relative)
        result[camera] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if tuple(result) != COORDINATOR_CAMERAS:
        # JSONL image order가 바뀌어도 request는 명시된 canonical order로 다시 만든다.
        if set(result) != set(COORDINATOR_CAMERAS):
            raise ValueError(f"Coordinator camera set mismatch: {sorted(result)}")
        result = {camera: result[camera] for camera in COORDINATOR_CAMERAS}
    return result


def _instruction_free_approach(plan: dict) -> dict:
    """자유로운 문장 표현을 제외하고 task 결정에 영향을 주는 의미만 비교한다."""

    result = {
        "schema": plan["schema"],
        "barcode_status": plan["barcode_status"],
        "requires_flip": plan["requires_flip"],
        "first_ready_agent": plan["first_ready_agent"],
        "visible_face_labels": plan["visible_face_labels"],
        "targets": {},
    }
    for agent, target in plan.get("targets", {}).items():
        result["targets"][agent] = {
            "target_key": target["target_key"],
            "coordination_role": target["coordination_role"],
        }
    return result


def evaluate(
    dataset_dir: Path,
    manifest_path: Path,
    endpoint: str,
    *,
    expected_bundle: Path,
    timeout_s: float,
) -> dict:
    dataset_dir = dataset_dir.expanduser().resolve()
    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_bundle = expected_bundle.expanduser().resolve()
    if not expected_bundle.is_dir():
        raise FileNotFoundError(expected_bundle)
    health_before = _health(endpoint)
    bundle = health_before.get("bundle")
    if not isinstance(bundle, dict) or bundle.get("path") != str(expected_bundle):
        raise RuntimeError(
            "Coordinator endpoint loaded a different model bundle: "
            f"expected={expected_bundle}, health={health_before}"
        )
    expected_kind = (
        "lora" if (expected_bundle / "adapter_config.json").is_file() else "full_llm_merger"
    )
    if bundle.get("kind") != expected_kind:
        raise RuntimeError(
            f"Coordinator bundle kind mismatch: expected={expected_kind}, health={bundle}"
        )
    if bundle.get("training_provenance_sha256") is None:
        raise RuntimeError("Coordinator bundle lacks persisted training provenance")
    if health_before.get("image_preprocessing") != manifest.get("image_preprocessing"):
        raise RuntimeError(
            "Coordinator train/deploy image preprocessing differs: "
            f"health={health_before.get('image_preprocessing')}, "
            f"manifest={manifest.get('image_preprocessing')}"
        )
    expected_execution = {
        "plan_approach": "qwen_generate",
        "plan_flip": "qwen_generate",
    }
    if health_before.get("event_execution") != expected_execution:
        raise RuntimeError(
            "Coordinator endpoint does not prove model generation for both events: "
            f"{health_before.get('event_execution')!r}"
        )
    physical = int(manifest.get("num_physical_episodes", 0))
    if not 1 <= physical <= MAX_PHYSICAL_EPISODES:
        raise ValueError(
            f"Physical episode count must be in [1,{MAX_PHYSICAL_EPISODES}], got {physical}"
        )
    approach_rows = _read_jsonl(dataset_dir / "approach.jsonl")
    flip_rows = _read_jsonl(dataset_dir / "flip.jsonl")
    if len(approach_rows) != physical:
        raise ValueError("Every physical episode must have one approach row")
    if len(flip_rows) != int(manifest.get("num_flip_samples", len(flip_rows))):
        raise ValueError("Flip row count differs from manifest")

    client = ExternalVlmPlannerClient(endpoint, timeout_s=timeout_s)
    predictions = {}
    rows = []
    confusion: dict[str, dict[str, int]] = {}
    for record in approach_rows:
        index = int(record["episode_index"])
        expected = parse_approach_plan(record["assistant_json"])
        expected_evidence = barcode_evidence_from_record(record)
        expected_full = dict(expected)
        expected_full["barcode_evidence_by_camera"] = expected_evidence
        row = {
            "episode_index": index,
            "event": "plan_approach",
            "expected_barcode_status": expected["barcode_status"],
            "expected_barcode_evidence_by_camera": expected_evidence,
        }
        try:
            predicted = client.plan_approach(_load_images(dataset_dir, record))
            predictions[index] = predicted
            expected_status = expected["barcode_status"]
            predicted_status = predicted["barcode_status"]
            confusion.setdefault(expected_status, {}).setdefault(predicted_status, 0)
            confusion[expected_status][predicted_status] += 1
            row.update(
                {
                    "parser_valid": True,
                    "predicted_barcode_status": predicted_status,
                    "barcode_status_correct": predicted_status == expected_status,
                    "barcode_evidence_exact": (
                        predicted.get("barcode_evidence_by_camera")
                        == row["expected_barcode_evidence_by_camera"]
                    ),
                    "semantic_decision_exact": (
                        _instruction_free_approach(predicted)
                        == _instruction_free_approach(expected)
                    ),
                    "instruction_text_exact": (
                        predicted["instructions"] == expected["instructions"]
                    ),
                    "full_normalized_exact": predicted == expected_full,
                    "predicted": predicted,
                }
            )
        except Exception as exc:
            row.update({"parser_valid": False, "error": repr(exc)})
        rows.append(row)

    flip_by_episode = {int(row["episode_index"]): row for row in flip_rows}
    for index, record in sorted(flip_by_episode.items()):
        row = {"episode_index": index, "event": "plan_flip"}
        approach = predictions.get(index)
        if approach is None:
            row.update({"parser_valid": False, "error": "approach prediction unavailable"})
        else:
            try:
                predicted = client.plan_flip(
                    _load_images(dataset_dir, record), approach
                )
                expected = parse_flip_plan(record["assistant_json"])
                row.update(
                    {
                        "parser_valid": True,
                        "full_normalized_exact": predicted == expected,
                        "predicted": predicted,
                    }
                )
            except Exception as exc:
                row.update({"parser_valid": False, "error": repr(exc)})
        rows.append(row)

    health_after = _health(endpoint)
    if health_after.get("bundle") != health_before.get("bundle"):
        raise RuntimeError("Coordinator model bundle changed during inference evaluation")
    counts_before = health_before.get("generation_counts")
    counts_after = health_after.get("generation_counts")
    if not isinstance(counts_before, dict) or not isinstance(counts_after, dict):
        raise RuntimeError("Coordinator health lacks event generation counters")
    def counter_delta(kind: str) -> dict[str, int]:
        before = counts_before.get(kind)
        after = counts_after.get(kind)
        if not isinstance(before, dict) or not isinstance(after, dict):
            raise RuntimeError(f"Coordinator health lacks {kind} event counters")
        return {
            event: int(after.get(event, -1)) - int(before.get(event, -1))
            for event in ("plan_approach", "plan_flip")
        }

    generation_delta = counter_delta("generated")
    validated_delta = counter_delta("validated")

    approach_results = [row for row in rows if row["event"] == "plan_approach"]
    flip_results = [row for row in rows if row["event"] == "plan_flip"]
    expected_delta = {
        "plan_approach": len(approach_results),
        "plan_flip": len(flip_results),
    }
    if generation_delta != expected_delta:
        raise RuntimeError(
            "HTTP requests did not each execute Qwen generation: "
            f"delta={generation_delta}, expected={expected_delta}"
        )
    expected_validated = {
        "plan_approach": sum(bool(row.get("parser_valid")) for row in approach_results),
        "plan_flip": sum(bool(row.get("parser_valid")) for row in flip_results),
    }
    if validated_delta != expected_validated:
        raise RuntimeError(
            "Server semantic-validation counters differ from evaluator results: "
            f"delta={validated_delta}, expected={expected_validated}"
        )
    return {
        "schema": "flipboxes_coordinator_qwen_inference_eval_v5",
        "endpoint": endpoint,
        "server_health": health_before,
        "server_health_after": health_after,
        "generation_count_delta": generation_delta,
        "validated_generation_count_delta": validated_delta,
        "dataset_dir": str(dataset_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "num_physical_episodes": physical,
        "max_physical_demonstrations": MAX_PHYSICAL_EPISODES,
        "image_preprocessing": manifest.get("image_preprocessing"),
        "approach": {
            "count": len(approach_results),
            "parser_valid": sum(bool(row.get("parser_valid")) for row in approach_results),
            "barcode_status_correct": sum(
                bool(row.get("barcode_status_correct")) for row in approach_results
            ),
            "semantic_decision_exact": sum(
                bool(row.get("semantic_decision_exact")) for row in approach_results
            ),
            "barcode_evidence_exact": sum(
                bool(row.get("barcode_evidence_exact")) for row in approach_results
            ),
            "instruction_text_exact": sum(
                bool(row.get("instruction_text_exact")) for row in approach_results
            ),
            "full_normalized_exact": sum(
                bool(row.get("full_normalized_exact")) for row in approach_results
            ),
            "barcode_status_confusion": confusion,
        },
        "flip": {
            "count": len(flip_results),
            "parser_valid": sum(bool(row.get("parser_valid")) for row in flip_results),
            "full_normalized_exact": sum(
                bool(row.get("full_normalized_exact")) for row in flip_results
            ),
        },
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8088")
    parser.add_argument("--expected_bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout_s", type=float, default=180.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite coordinator evaluation: {output}")
    report = evaluate(
        args.dataset_dir,
        args.manifest,
        args.endpoint,
        expected_bundle=args.expected_bundle,
        timeout_s=args.timeout_s,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(output)
    print(json.dumps({key: report[key] for key in ("approach", "flip")}, indent=2))


if __name__ == "__main__":
    main()
