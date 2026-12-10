#!/usr/bin/env python3
"""Convert FlipBoxes expert PT + MP4 episodes into a visual LeRobot dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


TASK_DESCRIPTION = "flip the box so the barcode face points upward"
CAMERA_FEATURES = {
    "north_wrist_camera": "north_wrist_rgb",
    "south_wrist_camera": "south_wrist_rgb",
    "north_rear_camera": "north_rear_rgb",
    "south_rear_camera": "south_rear_rgb",
}


def _vector(value, name: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"Missing required value: {name}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {name}")
    return array


def _load_demo(path: Path, success_only: bool) -> dict | None:
    demo = torch.load(path, map_location="cpu", weights_only=False)
    if success_only and demo.get("metadata", {}).get("status") != "success":
        return None
    if not demo.get("steps"):
        return None
    return demo


def _video_paths(demo_path: Path, demo: dict, camera_names: tuple[str, ...]) -> dict[str, Path]:
    videos = demo.get("metadata", {}).get("videos", {})
    result = {}
    for camera_name in camera_names:
        filename = videos.get(camera_name)
        if not filename:
            raise KeyError(f"{demo_path.name}: metadata.videos is missing {camera_name!r}")
        path = demo_path.parent / filename
        if not path.is_file():
            raise FileNotFoundError(f"{demo_path.name}: missing video {path}")
        result[camera_name] = path
    return result


def _open_captures(paths: dict[str, Path]) -> dict[str, cv2.VideoCapture]:
    captures = {name: cv2.VideoCapture(str(path)) for name, path in paths.items()}
    failed = [name for name, capture in captures.items() if not capture.isOpened()]
    if failed:
        for capture in captures.values():
            capture.release()
        raise RuntimeError(f"Could not open camera videos: {failed}")
    return captures


def _read_rgb(capture: cv2.VideoCapture, source: str) -> np.ndarray:
    ok, bgr = capture.read()
    if not ok or bgr is None:
        raise EOFError(f"Video {source} ended before its recorded state/action sequence.")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def convert(args: argparse.Namespace) -> Path:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output root is not empty: {output_root}. Use a new path to avoid overwriting a dataset."
        )

    demo_paths = sorted(input_dir.glob(args.pattern))
    loaded: list[tuple[Path, dict]] = []
    for path in demo_paths:
        demo = _load_demo(path, success_only=args.success_only)
        if demo is not None:
            loaded.append((path, demo))
    if not loaded:
        raise RuntimeError(f"No usable demos matched {input_dir / args.pattern}")

    requested_features = tuple(args.image_keys)
    feature_to_camera = {feature: camera for camera, feature in CAMERA_FEATURES.items()}
    unknown = sorted(set(requested_features) - set(feature_to_camera))
    if unknown:
        raise ValueError(f"Unknown image keys {unknown}; choices are {tuple(feature_to_camera)}")
    camera_names = tuple(feature_to_camera[feature] for feature in requested_features)

    first_path, first_demo = loaded[0]
    first_step = first_demo["steps"][0]
    state_dim = _vector(first_step["obs_policy"], "obs_policy").size
    action_dim = _vector(first_step["action"], "action").size
    first_video_paths = _video_paths(first_path, first_demo, camera_names)
    first_captures = _open_captures(first_video_paths)
    try:
        first_rgb = _read_rgb(first_captures[camera_names[0]], str(first_video_paths[camera_names[0]]))
    finally:
        for capture in first_captures.values():
            capture.release()
    image_height, image_width = first_rgb.shape[:2]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": [f"state_{index:03d}" for index in range(state_dim)],
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": [f"arm_action_{index:02d}" for index in range(action_dim)],
        },
    }
    for feature in requested_features:
        features[f"observation.images.{feature}"] = {
            "dtype": "video",
            "shape": (image_height, image_width, 3),
            "names": ["height", "width", "channels"],
        }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=output_root,
        fps=args.fps,
        robot_type="dual_franka_yellow_pad",
        use_videos=True,
        image_writer_threads=args.image_writer_threads,
        image_writer_processes=0,
        features=features,
    )

    converted_files: list[str] = []
    total_frames = 0
    for demo_path, demo in loaded:
        steps = demo["steps"]
        if args.max_steps_per_episode > 0:
            steps = steps[: args.max_steps_per_episode]
        paths = _video_paths(demo_path, demo, camera_names)
        captures = _open_captures(paths)
        try:
            for step in steps:
                frame = {
                    "observation.state": _vector(step["obs_policy"], "obs_policy"),
                    "action": _vector(step["action"], "action"),
                    "task": TASK_DESCRIPTION,
                }
                for feature in requested_features:
                    camera_name = feature_to_camera[feature]
                    frame[f"observation.images.{feature}"] = _read_rgb(
                        captures[camera_name], str(paths[camera_name])
                    )
                dataset.add_frame(frame)
                total_frames += 1
        finally:
            for capture in captures.values():
                capture.release()
        dataset.save_episode()
        converted_files.append(str(demo_path))
        print(f"[flip-convert] episode={len(converted_files)}/{len(loaded)}: {demo_path.name}")

    dataset.finalize()
    summary = {
        "source_dir": str(input_dir),
        "output_root": str(output_root),
        "repo_id": args.repo_id,
        "num_episodes": len(converted_files),
        "num_frames": total_frames,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "image_keys": list(requested_features),
        "image_shape_hwc": [image_height, image_width, 3],
        "fps": args.fps,
        "success_only": args.success_only,
        "source_files": converted_files,
    }
    summary_path = output_root / "meta" / "flip_conversion_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing flip_demo_*.pt and MP4 files.")
    parser.add_argument("--output_root", required=True, help="New LeRobot dataset directory.")
    parser.add_argument("--repo_id", default="flip_boxes_visual_dp_v1", help="Local LeRobot repo id.")
    parser.add_argument("--pattern", default="flip_demo_*.pt", help="Raw demo metadata glob.")
    parser.add_argument("--fps", type=int, default=50, help="Dataset FPS; match collection video FPS.")
    parser.add_argument(
        "--image_keys",
        nargs="+",
        default=list(CAMERA_FEATURES.values()),
        help="Visual streams to convert.",
    )
    parser.add_argument(
        "--success_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert only episodes whose metadata status is success.",
    )
    parser.add_argument("--skip_timeout", action="store_true", help="Compatibility alias for --success_only.")
    parser.add_argument("--max_steps_per_episode", type=int, default=0, help="0 keeps every recorded frame.")
    parser.add_argument("--image_writer_threads", type=int, default=8)
    args = parser.parse_args()
    if args.skip_timeout:
        args.success_only = True
    convert(args)


if __name__ == "__main__":
    main()
