#!/usr/bin/env python3
"""저장된 held-out RGB에서 Qwen ``plan_approach`` 일반화만 평가한다.

이 평가는 GR00T/PI policy나 ``plan_flip``을 호출하지 않는다. 과거 held-out physical
rollout이 step 61에 저장한 네 coordinator RGB를 현재 Qwen endpoint에 보내고, 해당
rollout log에 VLM 응답 *이후* 기록된 simulator oracle audit과 다음 세 항목을 비교한다.

* barcode 상태(``side_visible``/``down_hidden``/``up``)
* world-key 기준 다섯 면의 R/L/TOP label
* north/south agent의 L target key

Oracle 값은 점수 계산에만 사용되며 HTTP request 또는 Qwen prompt에는 포함되지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

import cv2

from .external_vlm_planner import ExternalVlmPlannerClient


FACE_AUDIT_PATTERN = re.compile(r"^\[flip-policy-face-audit\]\s+(.+)$", re.MULTILINE)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation_root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected_episodes", type=int, default=20)
    parser.add_argument("--expected_bundle", type=Path, default=None)
    parser.add_argument("--timeout_s", type=float, default=120.0)
    return parser.parse_args()


def _health(endpoint: str) -> dict:
    with urlopen(endpoint.rstrip("/") + "/health", timeout=5.0) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict) or value.get("status") != "ok":
        raise RuntimeError(f"Coordinator health check failed: {value!r}")
    return value


def _expected_audit(trial_root: Path) -> dict:
    text = (trial_root / "eval.log").read_text(encoding="utf-8", errors="replace")
    matches = FACE_AUDIT_PATTERN.findall(text)
    if len(matches) != 1:
        raise RuntimeError(
            f"{trial_root}: expected one post-response oracle audit, got {len(matches)}"
        )
    value = json.loads(matches[0])
    return {
        "barcode_status": value["expected_barcode_status"],
        "visible_face_labels": value["expected_labels"],
        "targets": value["expected_targets"],
    }


def _approach_images(trial_root: Path) -> tuple[dict, dict[str, object]]:
    event_root = trial_root / "coordinator_events"
    manifest = json.loads(
        (event_root / "coordinator_event_images.json").read_text(encoding="utf-8")
    )
    events = [event for event in manifest["events"] if event["event"] == "plan_approach"]
    if len(events) != 1:
        raise RuntimeError(f"{trial_root}: expected one plan_approach image event")
    images = {}
    for item in events[0]["images"]:
        path = event_root / item["file"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not read held-out RGB: {path}")
        images[item["camera"]] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return images, events[0]


def _generated_count(health: dict, event: str) -> int:
    return int(health["generation_counts"]["generated"][event])


def main() -> None:
    args = _parse_args()
    # 평가 root에는 ``trial_13_seed_50012_montage.mp4``처럼 trial 이름을 포함한
    # 보존 영상도 있을 수 있으므로 실제 directory만 sample로 센다.
    trials = sorted(
        path for path in args.evaluation_root.glob("trial_*_seed_*") if path.is_dir()
    )
    if len(trials) != args.expected_episodes:
        raise RuntimeError(
            f"Expected {args.expected_episodes} held-out trials, found {len(trials)}"
        )

    client = ExternalVlmPlannerClient(args.endpoint, timeout_s=args.timeout_s)
    health_before = _health(args.endpoint)
    if args.expected_bundle is not None:
        actual = Path(health_before["bundle"]["path"]).resolve()
        expected = args.expected_bundle.resolve()
        if actual != expected:
            raise RuntimeError(f"Wrong Qwen bundle: actual={actual}, expected={expected}")

    rows = []
    for index, trial in enumerate(trials, start=1):
        seed = int(trial.name.rsplit("_seed_", 1)[1])
        expected = _expected_audit(trial)
        images, image_event = _approach_images(trial)
        started = time.perf_counter()
        row = {
            "trial": trial.name,
            "seed": seed,
            "image_event": image_event,
            "expected": expected,
        }
        try:
            predicted = client.plan_approach(images)
            predicted_targets = {
                agent: value["target_key"]
                for agent, value in predicted["targets"].items()
            }
            status_correct = predicted["barcode_status"] == expected["barcode_status"]
            labels_exact = predicted["visible_face_labels"] == expected["visible_face_labels"]
            targets_exact = predicted_targets == expected["targets"]
            row.update(
                {
                    "parser_valid": True,
                    "latency_s": time.perf_counter() - started,
                    "barcode_status_correct": status_correct,
                    "visible_face_labels_exact": labels_exact,
                    "targets_exact": targets_exact,
                    "semantic_exact": status_correct and labels_exact and targets_exact,
                    "predicted": {
                        "barcode_status": predicted["barcode_status"],
                        "requires_flip": predicted["requires_flip"],
                        "first_ready_agent": predicted["first_ready_agent"],
                        "barcode_evidence_by_camera": predicted.get(
                            "barcode_evidence_by_camera"
                        ),
                        "visible_face_labels": predicted["visible_face_labels"],
                        "targets": {
                            agent: {
                                "target_key": value["target_key"],
                                "coordination_role": value["coordination_role"],
                            }
                            for agent, value in predicted["targets"].items()
                        },
                    },
                }
            )
        except Exception as exc:
            row.update(
                {
                    "parser_valid": False,
                    "latency_s": time.perf_counter() - started,
                    "error": f"{type(exc).__name__}: {exc}",
                    "barcode_status_correct": False,
                    "visible_face_labels_exact": False,
                    "targets_exact": False,
                    "semantic_exact": False,
                }
            )
        rows.append(row)
        print(
            f"[{index:02d}/{len(trials)}] seed={seed} parser={row['parser_valid']} "
            f"barcode={row['barcode_status_correct']} labels={row['visible_face_labels_exact']} "
            f"targets={row['targets_exact']}",
            flush=True,
        )

    health_after = _health(args.endpoint)
    generation_delta = {
        event: _generated_count(health_after, event) - _generated_count(health_before, event)
        for event in ("plan_approach", "plan_flip")
    }
    if generation_delta != {"plan_approach": len(rows), "plan_flip": 0}:
        raise RuntimeError(f"Unexpected Qwen generation delta: {generation_delta}")

    summary = {
        "schema": "flipboxes_qwen_heldout_plan_approach_eval_v1",
        "evaluation_kind": "heldout plan_approach only; no plan_flip and no VLA rollout",
        "source_evaluation_root": str(args.evaluation_root.resolve()),
        "seeds": [row["seed"] for row in rows],
        "episodes": len(rows),
        "model_bundle": health_after["bundle"],
        "image_preprocessing": health_after["image_preprocessing"],
        "decoding": health_after.get("decoding", {"num_beams": 1, "do_sample": False}),
        "generation_counts_before": health_before["generation_counts"],
        "generation_counts_after": health_after["generation_counts"],
        "generation_delta": generation_delta,
        "parser_valid": sum(row["parser_valid"] for row in rows),
        "barcode_status_correct": sum(row["barcode_status_correct"] for row in rows),
        "visible_face_labels_exact": sum(row["visible_face_labels_exact"] for row in rows),
        "targets_exact": sum(row["targets_exact"] for row in rows),
        "semantic_exact": sum(row["semantic_exact"] for row in rows),
        "per_status": {},
        "rows": rows,
    }
    for status in ("side_visible", "down_hidden", "up"):
        selected = [row for row in rows if row["expected"]["barcode_status"] == status]
        summary["per_status"][status] = {
            "count": len(selected),
            "barcode_status_correct": sum(row["barcode_status_correct"] for row in selected),
            "visible_face_labels_exact": sum(row["visible_face_labels_exact"] for row in selected),
            "targets_exact": sum(row["targets_exact"] for row in selected),
            "semantic_exact": sum(row["semantic_exact"] for row in selected),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "RESULT "
        + json.dumps(
            {
                key: summary[key]
                for key in (
                    "episodes",
                    "parser_valid",
                    "barcode_status_correct",
                    "visible_face_labels_exact",
                    "targets_exact",
                    "semantic_exact",
                    "per_status",
                    "generation_delta",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    print(f"OUTPUT {args.output}", flush=True)


if __name__ == "__main__":
    main()
