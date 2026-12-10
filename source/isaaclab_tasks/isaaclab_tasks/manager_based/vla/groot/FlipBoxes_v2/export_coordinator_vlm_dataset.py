#!/usr/bin/env python3
"""Reasoning raw demos에서 coordinator image-VLM용 approach JSONL을 만든다.

GR00T/PI dataset과 다른 산출물이다. 각 physical episode에서 VLM 전용 네 고정
대각선 camera의 대표 frame과
simulator oracle JSON을 뽑아 다음 supervision을 만든다.

* ``approach.jsonl``: 네 초기 RGB -> R/L 판정, agent별 고유 L면 접근 semantics

READY=(1,1) 뒤 flip language는 이 검증된 semantics에서 결정적으로 compile한다.
따라서 두 번째 RGB/Qwen 호출과 ``flip.jsonl``은 만들지 않는다.

특정 VLM trainer의 chat-template에 종속되지 않는 중간 포맷이며, 동일 physical episode를
복제해 demonstration 수를 부풀리지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .audit_reasoning_dataset import audit_demo
from .external_vlm_planner import (
    FACE_RULE_PROMPT,
    parse_approach_plan,
)


CAMERAS = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)


def _representative_frame(demo: dict) -> int:
    steps = demo["steps"]
    approach_index = next(
        (
            index
            for index, step in enumerate(steps)
            if step.get("camera_face_labels_event") == "approach"
        ),
        next(
            (
                index
                for index, step in enumerate(steps)
                if str(step.get("phase", "")).lower() not in {"wait_box", "settle"}
            ),
            len(steps) - 1,
        ),
    )
    return approach_index


def _coordinator_images_at_step(
    demo_path: Path,
    demo: dict,
    frame_index: int,
) -> dict[str, np.ndarray]:
    """PT에 보존한 동기식 VLM RGB를 OpenCV BGR로 바꾼다.

    전용 camera는 학습 event마다 한 번만 필요하므로 full-episode MP4를 만들지 않는다.
    따라서 이 함수는 VLA용 wrist/rear MP4를 대체 입력으로 사용하는 것을 허용하지
    않고, 정확한 simulation step에 저장된 네 원본 RGB가 모두 있어야만 성공한다.
    """

    import cv2

    images = demo["steps"][frame_index].get("coordinator_camera_images")
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError(
            f"{demo_path.name} step {frame_index}: missing dedicated coordinator images"
        )
    result = {}
    for camera in CAMERAS:
        rgb = images[camera]
        if isinstance(rgb, torch.Tensor):
            rgb = rgb.detach().cpu().numpy()
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(
                f"{demo_path.name} step {frame_index}/{camera}: "
                f"expected uint8 HxWx3 RGB, got {rgb.shape}/{rgb.dtype}"
            )
        result[camera] = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    return result


def _approach_response(assignment: dict) -> dict:
    status = assignment["barcode_status"]
    visible_labels = {
        face["visual_key"]: face["semantic_label"]
        for face in assignment["faces"].values()
        if face["image_label_enabled"]
    }
    if set(visible_labels) != {"NORTH", "SOUTH", "EAST", "WEST", "TOP"}:
        raise ValueError(
            "Coordinator supervision requires five unique world visual keys, got "
            f"{sorted(visible_labels)}"
        )
    if not assignment["requires_flip"]:
        return {
            "schema": "flipboxes_vlm_approach_v2",
            "barcode_status": status,
            "requires_flip": False,
            "visible_face_labels": visible_labels,
        }
    return {
        "schema": "flipboxes_vlm_approach_v2",
        "barcode_status": status,
        "requires_flip": True,
        "visible_face_labels": visible_labels,
        "targets": {
            agent: {
                "target_key": assignment["targets"][agent]["target_visual_key"],
            }
            for agent in ("north", "south")
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--pattern", default="flip_demo_*.pt")
    parser.add_argument("--max_episodes", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.max_episodes <= 50:
        parser.error("--max_episodes must be in [1,50]")
    return args


def main() -> None:
    import cv2

    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite coordinator dataset: {output_dir}")
    paths = sorted(input_dir.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"No raw demos matched {input_dir / args.pattern}")
    if len(paths) > args.max_episodes:
        raise RuntimeError(
            f"Found {len(paths)} episodes; refusing to silently truncate to {args.max_episodes}"
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=output_dir.name + ".tmp.", dir=output_dir.parent)
    )
    image_dir = temporary / "images"
    image_dir.mkdir()
    overlay_dir = temporary / "overlays"
    overlay_dir.mkdir()
    montage_dir = temporary / "montages"
    montage_dir.mkdir()
    approach_records = []
    episode_manifest = []
    try:
        for episode_index, path in enumerate(paths):
            demo = torch.load(path, map_location="cpu", weights_only=False)
            audit = audit_demo(path.name, demo)
            assignment = demo["metadata"]["face_assignment_oracle"]
            approach_index = _representative_frame(demo)
            decoded = {
                approach_index: _coordinator_images_at_step(path, demo, approach_index)
            }

            def save_views(
                event: str,
                frame_index: int,
                face_ground_truth: dict,
            ) -> tuple[list[str], list[str], str]:
                relative_paths = []
                overlay_paths = []
                labeled_views = {}
                for camera in CAMERAS:
                    bgr = decoded[frame_index][camera]
                    filename = f"episode_{episode_index:06d}.{event}.{camera}.jpg"
                    destination = image_dir / filename
                    if not cv2.imwrite(str(destination), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise RuntimeError(f"Could not write {destination}")
                    relative_paths.append(str(Path("images") / filename))
                    overlay = bgr.copy()
                    for face_id, face in face_ground_truth[camera]["faces"].items():
                        # 검토 overlay도 amodal/front-facing polygon이 아니라 rendered
                        # depth가 실제 box face와 일치한 면만 그린다.
                        if not face.get("visible_in_rgb"):
                            continue
                        polygon = np.rint(
                            np.asarray(face["clipped_polygon_uv"], dtype=np.float32)
                        ).astype(np.int32)
                        label = str(face["semantic_label"])
                        color = {
                            "R": (40, 40, 230),
                            "L": (230, 80, 40),
                            "TOP": (30, 210, 230),
                            "UNUSED": (160, 160, 160),
                        }.get(label, (255, 255, 255))
                        cv2.polylines(overlay, [polygon], True, color, 2, cv2.LINE_AA)
                        center = tuple(np.rint(polygon.mean(axis=0)).astype(int))
                        cv2.putText(
                            overlay,
                            f"{face['visual_key']}:{label}",
                            center,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35,
                            color,
                            1,
                            cv2.LINE_AA,
                        )
                    overlay_destination = overlay_dir / filename
                    if not cv2.imwrite(
                        str(overlay_destination), overlay, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    ):
                        raise RuntimeError(f"Could not write {overlay_destination}")
                    overlay_paths.append(str(Path("overlays") / filename))
                    labeled = bgr.copy()
                    cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 24), (0, 0, 0), -1)
                    cv2.putText(
                        labeled,
                        camera,
                        (5, 17),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    labeled_views[camera] = labeled
                montage = cv2.vconcat(
                    [
                        cv2.hconcat([labeled_views[CAMERAS[0]], labeled_views[CAMERAS[1]]]),
                        cv2.hconcat([labeled_views[CAMERAS[2]], labeled_views[CAMERAS[3]]]),
                    ]
                )
                montage_name = f"episode_{episode_index:06d}.{event}.montage.jpg"
                montage_path = montage_dir / montage_name
                if not cv2.imwrite(str(montage_path), montage, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"Could not write {montage_path}")
                return (
                    relative_paths,
                    overlay_paths,
                    str(Path("montages") / montage_name),
                )

            approach_response = _approach_response(assignment)
            parse_approach_plan(approach_response)
            approach_ground_truth = demo["steps"][approach_index]["camera_face_labels"]
            approach_images, approach_overlays, approach_montage = save_views(
                "approach", approach_index, approach_ground_truth
            )
            approach_records.append(
                {
                    "episode_index": episode_index,
                    "source_name": path.name,
                    "event": "plan_approach",
                    "frame_index": approach_index,
                    "images": approach_images,
                    "label_overlays": approach_overlays,
                    "input_montage": approach_montage,
                    "prompt": FACE_RULE_PROMPT,
                    "image_face_ground_truth": approach_ground_truth,
                    "assistant_json": approach_response,
                }
            )
            episode_manifest.append(
                {
                    "episode_index": episode_index,
                    "source": str(path),
                    "audit": audit,
                }
            )

        def write_jsonl(path: Path, records: list[dict]) -> None:
            path.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )

        write_jsonl(temporary / "approach.jsonl", approach_records)
        manifest = {
            "schema": "flipboxes_coordinator_vlm_dataset_v4",
            "num_physical_episodes": len(paths),
            "max_demonstrations": 50,
            "num_approach_samples": len(approach_records),
            "num_flip_samples": 0,
            "camera_order": list(CAMERAS),
            "camera_input": "four synchronized dedicated diagonal overhead RGB images",
            "vla_wrist_rear_images_used": False,
            "coordinator_events": ["plan_approach"],
            "plan_flip_runtime_call": False,
            "flip_language_source": (
                "deterministic compiler from validated approach plan after READY=(1,1)"
            ),
            "image_ground_truth": (
                "camera-wise physical-face polygons with rendered-depth-verified RGB visibility"
            ),
            "visual_face_key_contract": ["NORTH", "SOUTH", "EAST", "WEST", "TOP"],
            "physical_local_face_ids_are_model_targets": False,
            "first_ready_role_is_image_observable": False,
            "ready_arrival_order_source": "runtime geometry, robot kinematics, and learned actions",
            "human_review_overlays": "overlays/*.jpg",
            "human_review_input_montages": "montages/*.jpg (review only; not model input)",
            "episodes": episode_manifest,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
