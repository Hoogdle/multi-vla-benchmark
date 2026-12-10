#!/usr/bin/env python3
"""Build Chair Qwen SFT data with non-constant assignment and completion negatives."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from .task_contract import AGENTS, BUTTON_AGENT, LEGS, SOCKETS, SPATIAL_LEGS, distance_rank_grounding
from .vlm_contract import (
    ASSIGNMENT_CAMERAS,
    ASSIGNMENT_PROMPT,
    COMPLETION_CAMERAS,
    COMPLETION_PROMPT,
    COMPLETION_SCHEMA,
    SPATIAL_ASSIGNMENT_SCHEMA,
    serialize_answer,
    validate_assignment,
    validate_completion,
)


CAMERA_VIDEO = {
    **{name: f"{name}.mp4" for name in ("overhead", "external_north", "external_south", "assembly_closeup")},
    **{agent + "_wrist": agent + "_wrist.mp4" for agent in AGENTS},
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or [row.get("frame") for row in rows] != list(range(len(rows))):
        raise ValueError(f"Non-contiguous Chair rows: {path}")
    return rows


def assignment_target(metadata: dict, rows: list[dict]) -> tuple[dict, dict[str, str]]:
    objects = rows[0]["objects"]
    grounding = distance_rank_grounding(
        objects["frame"], {leg: objects[leg] for leg in LEGS}
    )
    internal_to_spatial = {internal: spatial for spatial, internal in grounding.items()}
    plan = metadata["oracle_plan"]["assignments"]
    target = {
        "schema": SPATIAL_ASSIGNMENT_SCHEMA,
        "assignments": {
            agent: {
                "source_leg": internal_to_spatial[plan[agent]["source_leg"]],
                "target_socket": plan[agent]["target_socket"],
            }
            for agent in AGENTS
        },
    }
    validate_assignment(target)
    return target, grounding


def completion_target(snapshot: dict) -> dict:
    seated = {socket: bool(snapshot["inserted"][socket]) for socket in SOCKETS}
    all_clear = all(bool(snapshot["clear"][agent]) for agent in AGENTS)
    complete = all(seated.values()) and all_clear
    target = {
        "schema": COMPLETION_SCHEMA,
        "socket_seated": seated,
        "all_agents_clear": all_clear,
        "task_complete": complete,
        "button_agent": BUTTON_AGENT if complete else None,
        "hold_agents": [agent for agent in AGENTS if agent != BUTTON_AGENT] if complete else [],
    }
    validate_completion(target)
    return target


def completion_boundaries(rows: list[dict]) -> list[tuple[int, dict]]:
    selected = []
    for seated_count in range(3):
        candidates = []
        for row in rows:
            snapshot = row["memory_snapshot"]
            if (
                sum(bool(value) for value in snapshot["inserted"].values()) == seated_count
                and snapshot["owner"] is None
                and all(bool(value) for value in snapshot["clear"].values())
                and not snapshot["completion_approved"]
            ):
                candidates.append(row)
        if not candidates:
            raise ValueError(f"No stable {seated_count}-leg completion boundary")
        # The final clear frame before the next job has the strongest visual evidence.
        row = candidates[-1]
        selected.append((int(row["camera_frame"]), completion_target(row["memory_snapshot"])))
    final_candidates = []
    for row in rows:
        snapshot = row["memory_snapshot"]
        if all(bool(value) for value in snapshot["inserted"].values()) and all(
            bool(value) for value in snapshot["clear"].values()
        ):
            final_candidates.append(row)
    if not final_candidates:
        raise ValueError("No positive three-leg completion boundary")
    final = final_candidates[0]
    selected.append((int(final["camera_frame"]), completion_target(final["memory_snapshot"])))
    if [sum(target["socket_seated"].values()) for _, target in selected] != [0, 1, 2, 3]:
        raise AssertionError("Completion curriculum must contain 0/1/2/3 seated legs")
    return selected


def decode_frames(source: Path, requests: dict[str, set[int]]) -> dict[tuple[str, int], Image.Image]:
    import av

    decoded = {}
    for camera, indices in requests.items():
        maximum = max(indices)
        path = source / CAMERA_VIDEO[camera]
        with av.open(str(path), mode="r") as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            stream.thread_count = 1
            for index, frame in enumerate(container.decode(video=0)):
                if index in indices:
                    decoded[(camera, index)] = Image.fromarray(frame.to_ndarray(format="rgb24"))
                if index >= maximum:
                    break
    missing = {
        (camera, index) for camera, indices in requests.items() for index in indices
    } - set(decoded)
    if missing:
        raise ValueError(f"Missing Chair RGB frames: {sorted(missing)[:4]}")
    return decoded


def prompt(event: str, cameras: tuple[str, ...]) -> str:
    base = ASSIGNMENT_PROMPT if event == "assignment" else COMPLETION_PROMPT
    return base.strip() + "\n\n" + "\n".join(f"current {camera}\n<image>" for camera in cameras)


def sample(
    *, sample_id: str, event: str, cameras: tuple[str, ...], images: list[str], target: dict,
    episode_index: int, seed: int, source_frame: int,
) -> dict:
    result = {
        "id": sample_id,
        "image": images,
        "conversations": [
            {"from": "human", "value": prompt(event, cameras)},
            {"from": "gpt", "value": serialize_answer(target)},
        ],
        "event": event,
        "physical_episode_index": episode_index,
        "spawn_seed": seed,
        "source_camera_frame": source_frame,
        "target_source": "simulator_oracle_scene_state",
    }
    if len(images) != len(cameras) or result["conversations"][0]["value"].count("<image>") != len(images):
        raise AssertionError("Chair Qwen image placeholder contract changed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.raw_dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    episodes = manifest.get("successful_episodes", [])
    if manifest.get("successful_count") != 40 or len(episodes) != 40:
        raise ValueError("Chair Qwen SFT requires the verified 40-episode dataset")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".tmp.", dir=output.parent))
    try:
        samples, image_audit, assignments = [], [], Counter()
        for entry in episodes:
            episode_index = int(entry["index"])
            seed = int(entry["seed"])
            source = raw / entry["path"]
            metadata = json.loads((source / "episode.json").read_text())
            rows = read_rows(source / "frames.jsonl")
            if not metadata.get("success") or metadata.get("spawn_seed") != seed:
                raise ValueError(f"Unverified Chair episode: {source}")
            assignment, grounding = assignment_target(metadata, rows)
            assignment_frame = 0
            boundaries = completion_boundaries(rows)
            requests = {
                camera: ({assignment_frame} if camera in ASSIGNMENT_CAMERAS else set())
                | ({frame for frame, _ in boundaries} if camera in COMPLETION_CAMERAS else set())
                for camera in set(ASSIGNMENT_CAMERAS) | set(COMPLETION_CAMERAS)
            }
            decoded = decode_frames(source, requests)
            episode_dir = temporary / "images" / f"episode_{episode_index:03d}"
            episode_dir.mkdir(parents=True)

            def save_views(event_name: str, ordinal: int, cameras: tuple[str, ...], frame: int) -> list[str]:
                relatives = []
                for camera in cameras:
                    path = episode_dir / f"{event_name}_{ordinal}_{camera}.jpg"
                    decoded[(camera, frame)].save(path, format="JPEG", quality=95, subsampling=0)
                    relative = str(path.relative_to(temporary))
                    relatives.append(relative)
                    image_audit.append({
                        "path": relative, "sha256": sha256(path), "camera": camera,
                        "source_camera_frame": frame, "episode_index": episode_index,
                    })
                return relatives

            assignment_images = save_views("assignment", 0, ASSIGNMENT_CAMERAS, assignment_frame)
            samples.append(sample(
                sample_id=f"episode_{episode_index:03d}.assignment",
                event="assignment", cameras=ASSIGNMENT_CAMERAS, images=assignment_images,
                target=assignment, episode_index=episode_index, seed=seed,
                source_frame=assignment_frame,
            ))
            assignments[tuple(assignment["assignments"][agent]["source_leg"] for agent in AGENTS)] += 1
            for ordinal, (frame, target) in enumerate(boundaries):
                images = save_views("completion", ordinal, COMPLETION_CAMERAS, frame)
                samples.append(sample(
                    sample_id=f"episode_{episode_index:03d}.completion.{ordinal}",
                    event="completion", cameras=COMPLETION_CAMERAS, images=images,
                    target=target, episode_index=episode_index, seed=seed,
                    source_frame=frame,
                ))

        if len(samples) != 200 or len(assignments) != 6:
            raise ValueError("Chair Qwen curriculum must be 40 assignment + 160 completion samples")
        annotation = temporary / "train.json"
        annotation.write_text(json.dumps(samples, indent=2) + "\n")
        same_seed_eval = [sample for sample in samples if sample["spawn_seed"] in {1000, 1001, 1002, 1004, 1006}]
        (temporary / "same_seed_eval.json").write_text(json.dumps(same_seed_eval, indent=2) + "\n")
        result = {
            "schema": "chair_qwen_sft_distance_rank_completion_v1",
            "base_model": "Qwen/Qwen2.5-VL-7B-Instruct",
            "raw_dataset": str(raw),
            "raw_manifest_sha256": sha256(manifest_path),
            "physical_episodes": 40,
            "training_samples": 200,
            "sample_counts": {"assignment": 40, "completion_0": 40, "completion_1": 40, "completion_2": 40, "completion_3": 40},
            "assignment_label_scheme": "chair_planar_distance_rank_v1",
            "assignment_permutation_counts": [
                {"assignment": list(key), "count": value} for key, value in sorted(assignments.items())
            ],
            "assignment_cameras": list(ASSIGNMENT_CAMERAS),
            "completion_cameras": list(COMPLETION_CAMERAS),
            "same_seed_eval_seeds": [1000, 1001, 1002, 1004, 1006],
            "same_seed_eval_samples": len(same_seed_eval),
            "target_source": "simulator_oracle_scene_state_not_learned_vlm_output",
            "images": image_audit,
        }
        (temporary / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "samples": len(samples), "permutations": len(assignments)}, indent=2))


if __name__ == "__main__":
    main()
