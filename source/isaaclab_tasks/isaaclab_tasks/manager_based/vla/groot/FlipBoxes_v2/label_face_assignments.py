#!/usr/bin/env python3
"""기존 FlipBoxes raw PT에 episode별 R/L oracle sidecar label을 만든다.

원본 PT/MP4는 수정하지 않는다. SETTLE 이후 첫 frame의 box pose를 사용하고, 움직임이
필요 없는 barcode-up episode처럼 post-settle motion frame이 없으면 마지막 유효 box
frame을 사용한다. 출력 JSON은 source PT hash, label frame, 다섯 image-label face
(world bottom 제외), barcode 상태, agent별 유일한 L target과 language를 보존한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def _isaac_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "source/isaaclab_tasks").is_dir():
            return parent
    raise RuntimeError("Could not locate IsaacLab root from this script")


FACE_MODULE_DIR = (
    _isaac_root()
    / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/FlipBoxes_v2"
)
sys.path.insert(0, str(FACE_MODULE_DIR))

from face_reasoning import assign_task_faces  # noqa: E402


MAX_EPISODES = 60
DEFAULT_HALF_EXTENTS = (0.105, 0.105, 0.105)
DEFAULT_NORTH_ROOT = (-1.75, 0.95, 0.50)
DEFAULT_SOUTH_ROOT = (-1.75, -0.95, 0.50)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pattern", default="flip_demo_*.pt")
    parser.add_argument("--max_episodes", type=int, default=MAX_EPISODES)
    parser.add_argument(
        "--half_extents_b", type=float, nargs=3, default=DEFAULT_HALF_EXTENTS
    )
    parser.add_argument(
        "--north_root_w", type=float, nargs=3, default=DEFAULT_NORTH_ROOT
    )
    parser.add_argument(
        "--south_root_w", type=float, nargs=3, default=DEFAULT_SOUTH_ROOT
    )
    parser.add_argument("--upright_threshold", type=float, default=0.90)
    args = parser.parse_args()
    if not 1 <= args.max_episodes <= MAX_EPISODES:
        parser.error(f"--max_episodes must be in [1, {MAX_EPISODES}]")
    if any(value <= 0.0 for value in args.half_extents_b):
        parser.error("--half_extents_b values must be positive")
    if not 0.5 < args.upright_threshold <= 1.0:
        parser.error("--upright_threshold must be in (0.5, 1.0]")
    return args


def _numpy(value, *, name: str, size: int) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite ({size},) vector, got {array}")
    return array


def _label_step(steps: list[dict]) -> tuple[int, dict]:
    valid = [
        (index, step)
        for index, step in enumerate(steps)
        if step.get("box_center_w") is not None and step.get("box_root_state_w") is not None
    ]
    if not valid:
        raise ValueError("episode contains no valid box pose")
    post_settle = [
        item
        for item in valid
        if str(item[1].get("phase", "")).lower() not in {"wait_box", "settle"}
    ]
    return post_settle[0] if post_settle else valid[-1]


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite face-label manifest: {output}")

    paths = sorted(input_dir.glob(args.pattern))
    records = []
    rejected = []
    status_counts: dict[str, int] = {}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        metadata = payload.get("metadata", {})
        if metadata.get("status") != "success" or not payload.get("steps"):
            rejected.append(f"{path.name}:{metadata.get('status', 'missing')}")
            continue
        if len(records) >= args.max_episodes:
            rejected.append(f"{path.name}:success_beyond_limit")
            continue
        frame_index, step = _label_step(payload["steps"])
        root_state = _numpy(step["box_root_state_w"], name="box_root_state_w", size=13)
        center = _numpy(step["box_center_w"], name="box_center_w", size=3)
        assignment = assign_task_faces(
            box_center_w=center,
            box_quaternion_wxyz=root_state[3:7],
            half_extents_b=args.half_extents_b,
            agent_reference_positions_w={
                "north": args.north_root_w,
                "south": args.south_root_w,
            },
            upright_threshold=args.upright_threshold,
            source="oracle_raw_pt_after_settle",
        ).as_dict()
        status = assignment["barcode_status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        records.append(
            {
                "source": str(path),
                "source_name": path.name,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "seed": metadata.get("seed"),
                "label_frame_index": int(frame_index),
                "label_env_step": step.get("env_step"),
                "label_phase": step.get("phase"),
                "videos": metadata.get("videos", {}),
                "assignment": assignment,
            }
        )

    if not records:
        raise RuntimeError(f"No successful raw episodes below {input_dir}")
    manifest = {
        "schema": "flipboxes_face_label_manifest_v1",
        "source_dir": str(input_dir),
        "num_episodes": len(records),
        "max_episodes": MAX_EPISODES,
        "half_extents_b": list(args.half_extents_b),
        "upright_threshold": args.upright_threshold,
        "agent_reference_positions_w": {
            "north": list(args.north_root_w),
            "south": list(args.south_root_w),
        },
        "barcode_status_counts": status_counts,
        "episodes": records,
        "rejected_or_unused": rejected,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({key: manifest[key] for key in ("schema", "num_episodes", "barcode_status_counts")}, indent=2))
    print(f"saved={output}")


if __name__ == "__main__":
    main()
