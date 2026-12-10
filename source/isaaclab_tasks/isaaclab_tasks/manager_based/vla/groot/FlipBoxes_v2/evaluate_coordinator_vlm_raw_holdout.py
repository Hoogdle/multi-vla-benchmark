#!/usr/bin/env python3
"""새 raw episode에서 Qwen ``plan_approach`` 일반화만 분리 평가한다.

GR00T/PI, READY head, arm action, ``plan_flip``은 전혀 실행하지 않는다. 각 PT에서
``camera_face_labels_event == "approach"``인 한 frame의 coordinator RGB 네 장만 Qwen
HTTP client에 전달한다. Qwen 응답과 semantic parser 검증이 끝난 *뒤* 같은 PT의
simulator oracle을 읽어 다음 항목을 독립적으로 채점한다.

* barcode 상태와 camera별 barcode evidence
* 다섯 world face label
* north target, south target, 두 target pair
* coordination role과 전체 approach semantics

``--training_manifest``를 주면 train/eval seed 및 source가 겹치지 않는지 검사하고,
두 split의 target/yaw/position 분포도 결과 JSON에 남긴다. Oracle, pose, yaw, seed는
Qwen request나 prompt에 포함되지 않고 오직 사후 채점과 provenance에만 사용된다.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import torch

from .convert_coordinator_vlm_to_qwen import barcode_evidence_from_record
from .export_coordinator_vlm_dataset import (
    CAMERAS,
    _approach_response,
    _representative_frames,
)
from .external_vlm_planner import ExternalVlmPlannerClient, parse_approach_plan


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--pattern", default="flip_demo_*.pt")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--expected_bundle", type=Path, required=True)
    parser.add_argument("--training_manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_episodes", type=int, default=50)
    parser.add_argument("--timeout_s", type=float, default=180.0)
    args = parser.parse_args()
    if not 1 <= args.max_episodes <= 50:
        parser.error("--max_episodes must be in [1,50]")
    if args.timeout_s <= 0:
        parser.error("--timeout_s must be positive")
    return args


def _health(endpoint: str) -> dict:
    with urlopen(endpoint.rstrip("/") + "/health", timeout=30.0) as response:
        value = json.loads(response.read().decode("utf-8"))
    if not isinstance(value, dict) or value.get("status") != "ok":
        raise RuntimeError(f"Coordinator health check failed: {value!r}")
    return value


def _generated_count(health: dict, event: str) -> int:
    return int(health["generation_counts"]["generated"][event])


def _rgb_images_from_step(step: dict, *, source: str) -> dict[str, np.ndarray]:
    values = step.get("coordinator_camera_images")
    if not isinstance(values, dict) or set(values) != set(CAMERAS):
        raise ValueError(f"{source}: approach frame lacks the four coordinator RGB images")
    images = {}
    for camera in CAMERAS:
        image = values[camera]
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"{source}/{camera}: expected uint8 HxWx3 RGB, got {image.shape}/{image.dtype}"
            )
        images[camera] = np.ascontiguousarray(image)
    return images


def _target_pair(plan: dict) -> dict[str, str]:
    return {
        agent: value["target_key"]
        for agent, value in plan.get("targets", {}).items()
    }


def _roles(plan: dict) -> dict[str, str]:
    return {
        agent: value["coordination_role"]
        for agent, value in plan.get("targets", {}).items()
    }


def _expected_evidence(step: dict, expected: dict, episode_index: int) -> dict[str, str]:
    # 기존 converter의 유일한 label 생성 함수를 그대로 호출하여 train/eval에서
    # camera visibility -> barcode evidence 변환 규칙이 달라지지 않게 한다.
    record = {
        "episode_index": episode_index,
        "image_face_ground_truth": step["camera_face_labels"],
        "assistant_json": expected,
    }
    return barcode_evidence_from_record(record)


def _float_list(value: object, expected_length: int) -> list[float] | None:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value) if value is not None else np.asarray([])
    if array.size != expected_length:
        return None
    return [float(item) for item in array.reshape(-1)]


def _episode_provenance(path: Path, demo: dict, approach_step: dict) -> dict:
    metadata = demo.get("metadata", {})
    spawn = metadata.get("spawn", {})
    center = _float_list(approach_step.get("box_center_w"), 3)
    root_state = _float_list(approach_step.get("box_root_state_w"), 13)
    return {
        "source": str(path.resolve()),
        "source_name": path.name,
        "seed": int(metadata["seed"]),
        "barcode_mode": spawn.get("barcode_mode"),
        "spawn_yaw_deg": (
            None if spawn.get("yaw_deg") is None else float(spawn["yaw_deg"])
        ),
        "spawn_center_xy_m": [
            float(spawn["spawn_center_x_m"]),
            float(spawn["spawn_center_y_m"]),
        ],
        "approach_box_center_w_m": center,
        "approach_box_quaternion_wxyz": None if root_state is None else root_state[3:7],
        "approach_frame_index": int(approach_step.get("frame_index", -1)),
        "approach_env_step": int(approach_step.get("env_step", -1)),
        "record_every": int(metadata.get("record_every", -1)),
        "status": metadata.get("status"),
    }


def _distribution(records: list[dict]) -> dict:
    def compact_counter(values: list[object]) -> dict[str, int]:
        return dict(sorted(Counter(str(value) for value in values).items()))

    yaws = [row["spawn_yaw_deg"] for row in records if row.get("spawn_yaw_deg") is not None]
    positions = [
        row["approach_box_center_w_m"]
        for row in records
        if row.get("approach_box_center_w_m") is not None
    ]
    result = {
        "count": len(records),
        "seeds": sorted(row["seed"] for row in records),
        "barcode_modes": compact_counter([row.get("barcode_mode") for row in records]),
        "target_pairs": compact_counter(
            [
                f"north={row.get('north_target')},south={row.get('south_target')}"
                for row in records
            ]
        ),
    }
    if yaws:
        result["spawn_yaw_deg"] = {
            "min": min(yaws),
            "max": max(yaws),
            "unique_rounded_0p1deg": len({round(value, 1) for value in yaws}),
            "values": yaws,
        }
    if positions:
        array = np.asarray(positions, dtype=np.float64)
        result["approach_box_center_w_m"] = {
            "min_xyz": array.min(axis=0).tolist(),
            "max_xyz": array.max(axis=0).tolist(),
            "range_xyz": np.ptp(array, axis=0).tolist(),
        }
    return result


def _training_provenance(manifest_path: Path | None) -> tuple[dict | None, set[int], set[str]]:
    if manifest_path is None:
        return None, set(), set()
    manifest_path = manifest_path.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    sources = set()
    seeds = set()
    for episode in manifest.get("episodes", []):
        source = str(Path(episode["source"]).expanduser().resolve())
        sources.add(source)
        audit = episode.get("audit", {})
        seed = int(audit["seed"])
        seeds.add(seed)
        visual_targets = audit.get("visual_targets", {})
        records.append(
            {
                "source": source,
                "seed": seed,
                "barcode_mode": audit.get("barcode_status"),
                "spawn_yaw_deg": None,
                "approach_box_center_w_m": None,
                "north_target": visual_targets.get("north"),
                "south_target": visual_targets.get("south"),
            }
        )
    return {
        "manifest": str(manifest_path),
        "num_physical_episodes": int(manifest.get("num_physical_episodes", len(records))),
        "distribution_from_manifest": _distribution(records),
    }, seeds, sources


def _per_group(rows: list[dict], field: str) -> dict[str, dict[str, int]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["expected"][field])].append(row)
    return {
        key: {
            "count": len(values),
            "parser_valid": sum(bool(row["parser_valid"]) for row in values),
            "barcode_status_correct": sum(
                bool(row["barcode_status_correct"]) for row in values
            ),
            "north_target_correct": sum(
                bool(row["north_target_correct"]) for row in values
            ),
            "south_target_correct": sum(
                bool(row["south_target_correct"]) for row in values
            ),
            "target_pair_exact": sum(bool(row["target_pair_exact"]) for row in values),
            "semantic_exact": sum(bool(row["semantic_exact"]) for row in values),
        }
        for key, values in sorted(grouped.items())
    }


def main() -> None:
    args = _parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite held-out evaluation: {output}")
    paths = sorted(input_dir.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(input_dir / args.pattern)
    if len(paths) > args.max_episodes:
        raise RuntimeError(
            f"Found {len(paths)} episodes; refusing to truncate to {args.max_episodes}"
        )

    expected_bundle = args.expected_bundle.expanduser().resolve()
    health_before = _health(args.endpoint)
    actual_bundle = Path(health_before["bundle"]["path"]).resolve()
    if actual_bundle != expected_bundle:
        raise RuntimeError(
            f"Wrong Qwen bundle: actual={actual_bundle}, expected={expected_bundle}"
        )
    if health_before.get("image_preprocessing", {}).get("uses_simulator_pose") is not False:
        raise RuntimeError("Qwen endpoint preprocessing must explicitly exclude simulator pose")

    training, training_seeds, training_sources = _training_provenance(args.training_manifest)
    client = ExternalVlmPlannerClient(args.endpoint, timeout_s=args.timeout_s)
    rows = []
    eval_records = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for episode_index, path in enumerate(paths):
        demo = torch.load(path, map_location="cpu", weights_only=False)
        approach_index, _ = _representative_frames(demo)
        step = demo["steps"][approach_index]
        images = _rgb_images_from_step(step, source=path.name)

        # 이 call의 payload는 images 네 장뿐이다. 아래 oracle/pose 접근은 반드시
        # response 또는 exception을 받은 다음에 실행한다.
        started = time.perf_counter()
        predicted = None
        error = None
        try:
            predicted = client.plan_approach(images)
        except Exception as exc:  # parser rejection도 sample-level 실패로 보존한다.
            error = f"{type(exc).__name__}: {exc}"
        latency_s = time.perf_counter() - started

        assignment = demo["metadata"]["face_assignment_oracle"]
        expected = parse_approach_plan(_approach_response(assignment))
        expected_evidence = _expected_evidence(step, expected, episode_index)
        expected_targets = _target_pair(expected)
        expected_roles = _roles(expected)
        provenance = _episode_provenance(path, demo, step)
        provenance.update(
            {
                "north_target": expected_targets.get("north"),
                "south_target": expected_targets.get("south"),
            }
        )
        eval_records.append(provenance)

        parser_valid = predicted is not None
        predicted_targets = _target_pair(predicted) if parser_valid else {}
        predicted_roles = _roles(predicted) if parser_valid else {}
        requires_flip = bool(expected["requires_flip"])
        barcode_correct = bool(
            parser_valid and predicted["barcode_status"] == expected["barcode_status"]
        )
        if parser_valid:
            confusion[expected["barcode_status"]][predicted["barcode_status"]] += 1
        else:
            confusion[expected["barcode_status"]]["PARSER_REJECT"] += 1
        # up sample에는 두 target이 없어야 정확하다. Agent별 accuracy의 분모는
        # flip-required sample만으로 별도 집계하고, row 값은 empty-pair 일치로 둔다.
        north_correct = (
            predicted_targets.get("north") == expected_targets.get("north")
            if requires_flip
            else predicted_targets == {}
        )
        south_correct = (
            predicted_targets.get("south") == expected_targets.get("south")
            if requires_flip
            else predicted_targets == {}
        )
        target_pair_exact = bool(parser_valid and predicted_targets == expected_targets)
        labels_exact = bool(
            parser_valid
            and predicted["visible_face_labels"] == expected["visible_face_labels"]
        )
        evidence_exact = bool(
            parser_valid
            and predicted.get("barcode_evidence_by_camera") == expected_evidence
        )
        roles_exact = bool(parser_valid and predicted_roles == expected_roles)
        requires_flip_correct = bool(
            parser_valid and predicted["requires_flip"] == expected["requires_flip"]
        )
        first_ready_correct = bool(
            parser_valid
            and predicted["first_ready_agent"] == expected["first_ready_agent"]
        )
        semantic_exact = bool(
            barcode_correct
            and requires_flip_correct
            and first_ready_correct
            and evidence_exact
            and labels_exact
            and target_pair_exact
            and roles_exact
        )
        row = {
            "episode_index": episode_index,
            "source_name": path.name,
            "seed": provenance["seed"],
            "spawn_yaw_deg": provenance["spawn_yaw_deg"],
            "approach_box_center_w_m": provenance["approach_box_center_w_m"],
            "parser_valid": parser_valid,
            "latency_s": latency_s,
            "barcode_status_correct": barcode_correct,
            "barcode_evidence_exact": evidence_exact,
            "visible_face_labels_exact": labels_exact,
            "north_target_correct": bool(parser_valid and north_correct),
            "south_target_correct": bool(parser_valid and south_correct),
            "target_pair_exact": target_pair_exact,
            "coordination_roles_exact": roles_exact,
            "requires_flip_correct": requires_flip_correct,
            "first_ready_agent_correct": first_ready_correct,
            "semantic_exact": semantic_exact,
            "expected": {
                "barcode_status": expected["barcode_status"],
                "barcode_evidence_by_camera": expected_evidence,
                "visible_face_labels": expected["visible_face_labels"],
                "targets": expected_targets,
                "coordination_roles": expected_roles,
                "requires_flip": expected["requires_flip"],
                "first_ready_agent": expected["first_ready_agent"],
            },
            "predicted": predicted,
            "error": error,
        }
        rows.append(row)
        print(
            f"[{episode_index + 1:02d}/{len(paths)}] seed={row['seed']} "
            f"yaw={row['spawn_yaw_deg']:+.1f} parser={parser_valid} "
            f"barcode={barcode_correct} north={row['north_target_correct']} "
            f"south={row['south_target_correct']} pair={target_pair_exact}",
            flush=True,
        )

    eval_seeds = {row["seed"] for row in eval_records}
    eval_sources = {row["source"] for row in eval_records}
    seed_overlap = sorted(eval_seeds & training_seeds)
    source_overlap = sorted(eval_sources & training_sources)
    if training is not None and (seed_overlap or source_overlap):
        raise RuntimeError(
            f"Train/eval leakage detected: seeds={seed_overlap}, sources={source_overlap}"
        )

    health_after = _health(args.endpoint)
    generation_delta = {
        event: _generated_count(health_after, event) - _generated_count(health_before, event)
        for event in ("plan_approach", "plan_flip")
    }
    if generation_delta != {"plan_approach": len(rows), "plan_flip": 0}:
        raise RuntimeError(f"Unexpected Qwen generation delta: {generation_delta}")

    flip_required = [row for row in rows if row["expected"]["requires_flip"]]
    summary = {
        "schema": "flipboxes_qwen_raw_heldout_plan_approach_eval_v1",
        "evaluation_kind": (
            "held-out plan_approach image generalization only; no GR00T, no PI, "
            "no READY rollout, no plan_flip"
        ),
        "qwen_request_contract": {
            "input": list(CAMERAS),
            "input_type": "four synchronized uint8 RGB arrays",
            "simulator_oracle_in_request": False,
            "simulator_pose_in_request": False,
            "seed_in_request": False,
            "scoring_order": "Qwen response and parser first; oracle read afterward",
        },
        "input_dir": str(input_dir),
        "pattern": args.pattern,
        "episodes": len(rows),
        "flip_required_episodes": len(flip_required),
        "model_bundle": health_after["bundle"],
        "image_preprocessing": health_after["image_preprocessing"],
        "training_provenance": training,
        "heldout_provenance": {
            "seed_overlap_with_training": seed_overlap,
            "source_overlap_with_training": source_overlap,
            "distribution": _distribution(eval_records),
        },
        "generation_counts_before": health_before["generation_counts"],
        "generation_counts_after": health_after["generation_counts"],
        "generation_delta": generation_delta,
        "metrics": {
            "parser_valid": sum(bool(row["parser_valid"]) for row in rows),
            "barcode_status_correct": sum(
                bool(row["barcode_status_correct"]) for row in rows
            ),
            "barcode_evidence_exact": sum(
                bool(row["barcode_evidence_exact"]) for row in rows
            ),
            "visible_face_labels_exact": sum(
                bool(row["visible_face_labels_exact"]) for row in rows
            ),
            "north_target_correct_flip_required": sum(
                bool(row["north_target_correct"]) for row in flip_required
            ),
            "south_target_correct_flip_required": sum(
                bool(row["south_target_correct"]) for row in flip_required
            ),
            "target_pair_exact": sum(bool(row["target_pair_exact"]) for row in rows),
            "coordination_roles_exact": sum(
                bool(row["coordination_roles_exact"]) for row in rows
            ),
            "semantic_exact": sum(bool(row["semantic_exact"]) for row in rows),
            "barcode_status_confusion": {
                expected: dict(sorted(predicted.items()))
                for expected, predicted in sorted(confusion.items())
            },
        },
        "per_barcode_status": _per_group(rows, "barcode_status"),
        "per_expected_target_pair": _per_group(rows, "targets"),
        "rows": rows,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output.parent, delete=False
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(output)
    print("RESULT " + json.dumps(summary["metrics"], ensure_ascii=False), flush=True)
    print(f"OUTPUT {output}", flush=True)


if __name__ == "__main__":
    main()
