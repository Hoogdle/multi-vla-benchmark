#!/usr/bin/env python3
"""Build a four-global-view Chair VLM dataset from approved recorded RGB.

No simulator rollout, action replay, new physical demonstration, or learned VLM
output is used. Assignment keeps the existing overhead/north/south/closeup RGB.
Completion adds the synchronized overhead frame decoded from each approved raw
episode, making the remaining loose-leg count directly visible.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import av
from PIL import Image

from .decision_token import ASSIGNMENT_TOKEN_PROMPT, COMPLETION_TOKEN_PROMPT


CAMERAS = ("overhead", "external_north", "external_south", "assembly_closeup")
SCHEMA = "chair_qwen_sft_four_global_decision_token_vision_v7"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def four_view_prompt(event: str) -> str:
    if event == "assignment":
        text = ASSIGNMENT_TOKEN_PROMPT.replace(
            "seven named current RGB views", "four fixed global current RGB views"
        )
    elif event == "completion":
        text = COMPLETION_TOKEN_PROMPT.replace(
            "three fresh post-assembly RGB views", "four fresh fixed-global post-assembly RGB views"
        )
    else:
        raise ValueError(f"Unexpected Chair VLM event: {event!r}")
    return text.strip() + "\n\n" + "\n".join(
        f"current {camera}\n<image>" for camera in CAMERAS
    )


def episode_name(row: dict) -> str:
    return f"episode_{int(row['physical_episode_index']):03d}"


def completion_stage(row: dict) -> str:
    value = row["conversations"][1]["value"].strip()
    if value not in "0123" or len(value) != 1:
        raise ValueError(f"Completion row has a non-token target: {value!r}")
    return value


def convert_row(row: dict) -> dict:
    converted = copy.deepcopy(row)
    event = converted.get("event")
    name = episode_name(converted)
    if event == "assignment":
        paths = [f"images/{name}/assignment_0_{camera}.jpg" for camera in CAMERAS]
    elif event == "completion":
        stage = completion_stage(converted)
        paths = [f"images/{name}/completion_{stage}_{camera}.jpg" for camera in CAMERAS]
    else:
        raise ValueError(f"Unexpected Chair VLM event: {event!r}")
    converted["image"] = paths
    converted["conversations"][0]["value"] = four_view_prompt(event)
    converted["camera_contract"] = "chair_vlm_four_fixed_global_views_v1"
    if len(paths) != 4 or converted["conversations"][0]["value"].count("<image>") != 4:
        raise AssertionError("Four-global Chair image/prompt arity changed")
    return converted


def extract_overhead_frames(
    raw_episode: Path, targets: dict[int, Path]
) -> None:
    missing = {index for index, path in targets.items() if not path.is_file()}
    if not missing:
        return
    video = raw_episode / "overhead.mp4"
    if not video.is_file():
        raise FileNotFoundError(video)
    container = av.open(str(video))
    try:
        for index, frame in enumerate(container.decode(video=0)):
            if index not in missing:
                continue
            path = targets[index]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(
                path, format="JPEG", quality=95, subsampling=0
            )
            missing.remove(index)
            if not missing:
                break
    finally:
        container.close()
    if missing:
        raise ValueError(f"Missing overhead frames {sorted(missing)} in {video}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != "chair_qwen_sft_balanced_decision_token_vision_v6"
        or manifest.get("physical_episodes") != 40
        or manifest.get("training_samples") != 800
        or manifest.get("same_seed_eval_samples") != 25
    ):
        raise ValueError("Four-global v7 requires the audited balanced v6 dataset")
    raw = Path(manifest["raw_dataset"]).expanduser().resolve()
    training = [convert_row(row) for row in json.loads((source / "train.json").read_text())]
    evaluation = [
        convert_row(row) for row in json.loads((source / "same_seed_eval.json").read_text())
    ]
    if len(training) != 800 or len(evaluation) != 25:
        raise ValueError("Four-global conversion changed sample counts")

    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, temporary, copy_function=os.link)
    try:
        by_episode: dict[int, dict[int, Path]] = {}
        for row in [*training, *evaluation]:
            if row["event"] != "completion":
                continue
            episode = int(row["physical_episode_index"])
            frame = int(row["source_camera_frame"])
            stage = completion_stage(row)
            path = temporary / f"images/episode_{episode:03d}/completion_{stage}_overhead.jpg"
            existing = by_episode.setdefault(episode, {}).get(frame)
            if existing is not None and existing != path:
                raise ValueError("One source camera frame maps to two completion stages")
            by_episode[episode][frame] = path
        if set(by_episode) != set(range(40)):
            raise ValueError("Completion overhead extraction lost a physical episode")
        for episode, targets in sorted(by_episode.items()):
            extract_overhead_frames(raw / "episodes" / f"episode_{episode:03d}", targets)

        atomic_text(temporary / "train.json", json.dumps(training, indent=2) + "\n")
        atomic_text(temporary / "same_seed_eval.json", json.dumps(evaluation, indent=2) + "\n")
        referenced = sorted(
            {path for row in [*training, *evaluation] for path in row["image"]}
        )
        image_records = []
        for relative in referenced:
            path = temporary / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            image_records.append({"path": relative, "sha256": sha256(path)})
        manifest.update(
            {
                "schema": SCHEMA,
                "source_dataset": str(source),
                "source_manifest_sha256": sha256(manifest_path),
                "source_train_sha256": sha256(source / "train.json"),
                "source_same_seed_eval_sha256": sha256(source / "same_seed_eval.json"),
                "assignment_cameras": list(CAMERAS),
                "completion_cameras": list(CAMERAS),
                "camera_contract": "chair_vlm_four_fixed_global_views_v1",
                "completion_overhead_source": "decoded_approved_raw_episode_video_at_oracle_event_frame",
                "new_physical_demonstrations": 0,
                "action_or_object_pose_replay": False,
                "learned_vlm_output_used_as_label": False,
                "target_source": "simulator_oracle_scene_state_not_learned_vlm_output",
                "unique_referenced_images": len(referenced),
                "images": image_records,
                "train_sha256": sha256(temporary / "train.json"),
                "same_seed_eval_sha256": sha256(temporary / "same_seed_eval.json"),
            }
        )
        atomic_text(temporary / "manifest.json", json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "output": str(output),
                "schema": SCHEMA,
                "training_samples": len(training),
                "same_seed_eval_samples": len(evaluation),
                "unique_referenced_images": len(referenced),
                "train_sha256": sha256(output / "train.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
