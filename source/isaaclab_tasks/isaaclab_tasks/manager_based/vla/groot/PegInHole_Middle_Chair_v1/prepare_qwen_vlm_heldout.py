#!/usr/bin/env python3
"""Build the exact 20-seed Chair VLM approval panel from physical teacher runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .assignment_code import ASSIGNMENT_CODE_PROMPT, assignment_to_code
from .decision_token import (
    ASSIGNMENT_TOKEN_CONTRACT,
    ASSIGNMENT_TOKEN_PROMPT,
    COMPLETION_TOKEN_CONTRACT,
    COMPLETION_TOKEN_PROMPT,
    assignment_code_to_token,
    completion_to_token,
)
from .prepare_qwen_vlm_dataset import (
    assignment_target,
    completion_boundaries,
    decode_frames,
    read_rows,
    sample,
)
from .vlm_contract import (
    CAMERA_CONTRACTS,
    DEFAULT_CAMERA_CONTRACT,
    adapt_prompt_to_camera_contract,
    cameras_for_contract,
)


APPROVAL_SEED_START = 40000
FINAL_ABLATION_SEEDS = frozenset(range(50000, 50020))
EXPECTED_EPISODES = 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--compact-assignment-code", action="store_true")
    output_group.add_argument(
        "--decision-token",
        action="store_true",
        help="Use one-token assignment and completion targets for the v5 adapter",
    )
    parser.add_argument(
        "--camera-contract", choices=tuple(CAMERA_CONTRACTS),
        default=DEFAULT_CAMERA_CONTRACT,
    )
    args = parser.parse_args()
    raw = args.raw_dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    assignment_cameras = cameras_for_contract(args.camera_contract, "assignment")
    completion_cameras = cameras_for_contract(args.camera_contract, "completion")
    manifest_path = raw / "manifest.json"
    raw_manifest = json.loads(manifest_path.read_text())
    entries = raw_manifest.get("successful_episodes", [])
    seeds = tuple(int(entry["seed"]) for entry in entries)
    if (
        raw_manifest.get("complete") is not True
        or raw_manifest.get("successful_count") != EXPECTED_EPISODES
        or len(seeds) != EXPECTED_EPISODES
        or len(set(seeds)) != EXPECTED_EPISODES
        or tuple(sorted(seeds)) != seeds
        or any(seed < APPROVAL_SEED_START for seed in seeds)
        or not set(seeds).isdisjoint(FINAL_ABLATION_SEEDS)
    ):
        raise ValueError(
            "Held-out Chair VLM approval panel must contain the first 20 ordered "
            "successful seeds from 40000 and be disjoint from final VLA ablation; "
            f"found {seeds}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".tmp.", dir=output.parent))
    try:
        records = []
        image_audit = []
        for entry in entries:
            episode_index = int(entry["index"])
            seed = int(entry["seed"])
            source = raw / entry["path"]
            metadata = json.loads((source / "episode.json").read_text())
            rows = read_rows(source / "frames.jsonl")
            if metadata.get("success") is not True or metadata.get("spawn_seed") != seed:
                raise ValueError(f"Unverified held-out Chair episode: {source}")
            assignment, _ = assignment_target(metadata, rows)
            boundaries = completion_boundaries(rows)
            requests = {
                camera: ({0} if camera in assignment_cameras else set())
                | ({frame for frame, _ in boundaries} if camera in completion_cameras else set())
                for camera in set(assignment_cameras) | set(completion_cameras)
            }
            decoded = decode_frames(source, requests)
            episode_dir = temporary / "images" / f"seed_{seed}"
            episode_dir.mkdir(parents=True)

            def save(event: str, ordinal: int, cameras: tuple[str, ...], frame: int) -> list[str]:
                relatives = []
                for camera in cameras:
                    path = episode_dir / f"{event}_{ordinal}_{camera}.jpg"
                    decoded[(camera, frame)].save(
                        path, format="JPEG", quality=95, subsampling=0
                    )
                    relative = str(path.relative_to(temporary))
                    relatives.append(relative)
                    image_audit.append(
                        {
                            "path": relative,
                            "sha256": sha256(path),
                            "camera": camera,
                            "source_camera_frame": frame,
                            "spawn_seed": seed,
                        }
                    )
                return relatives

            assignment_record = sample(
                sample_id=f"seed_{seed}.assignment",
                event="assignment",
                cameras=assignment_cameras,
                images=save("assignment", 0, assignment_cameras, 0),
                target=(
                    assignment_to_code(assignment)
                    if args.compact_assignment_code
                    else assignment
                ),
                episode_index=episode_index,
                seed=seed,
                source_frame=0,
            )
            assignment_record["camera_contract"] = args.camera_contract
            if args.decision_token:
                code = assignment_to_code(assignment)
                assignment_record["conversations"][0]["value"] = (
                    adapt_prompt_to_camera_contract(
                        ASSIGNMENT_TOKEN_PROMPT, "assignment", args.camera_contract
                    ).strip()
                    + "\n\n"
                    + "\n".join(
                        f"current {camera}\n<image>" for camera in assignment_cameras
                    )
                )
                assignment_record["conversations"][1]["value"] = (
                    assignment_code_to_token(code)
                )
                assignment_record["model_output_contract"] = ASSIGNMENT_TOKEN_CONTRACT
                assignment_record["assignment_model_output_contract"] = ASSIGNMENT_TOKEN_CONTRACT
            elif args.compact_assignment_code:
                assignment_record["conversations"][0]["value"] = (
                    adapt_prompt_to_camera_contract(
                        ASSIGNMENT_CODE_PROMPT, "assignment", args.camera_contract
                    ).strip()
                    + "\n\n"
                    + "\n".join(
                        f"current {camera}\n<image>" for camera in assignment_cameras
                    )
                )
                assignment_record["assignment_model_output_contract"] = (
                    "chair_rank_code_v1"
                )
            records.append(assignment_record)
            for ordinal, (frame, target) in enumerate(boundaries):
                completion_record = sample(
                    sample_id=f"seed_{seed}.completion.{ordinal}",
                    event="completion",
                    cameras=completion_cameras,
                    images=save("completion", ordinal, completion_cameras, frame),
                    target=target,
                    episode_index=episode_index,
                    seed=seed,
                    source_frame=frame,
                )
                completion_record["camera_contract"] = args.camera_contract
                if args.decision_token:
                    completion_record["conversations"][0]["value"] = (
                        adapt_prompt_to_camera_contract(
                            COMPLETION_TOKEN_PROMPT, "completion", args.camera_contract
                        ).strip()
                        + "\n\n"
                        + "\n".join(
                            f"current {camera}\n<image>" for camera in completion_cameras
                        )
                    )
                    completion_record["conversations"][1]["value"] = (
                        completion_to_token(target)
                    )
                    completion_record["model_output_contract"] = COMPLETION_TOKEN_CONTRACT
                elif args.camera_contract != DEFAULT_CAMERA_CONTRACT:
                    completion_record["conversations"][0]["value"] = (
                        adapt_prompt_to_camera_contract(
                            completion_record["conversations"][0]["value"].split(
                                "\n\n", 1
                            )[0],
                            "completion",
                            args.camera_contract,
                        ).strip()
                        + "\n\n"
                        + "\n".join(
                            f"current {camera}\n<image>"
                            for camera in completion_cameras
                        )
                    )
                records.append(completion_record)

        assignment_count = sum(row["event"] == "assignment" for row in records)
        completion_count = sum(row["event"] == "completion" for row in records)
        if assignment_count != 20 or completion_count != 80:
            raise AssertionError("Held-out Chair panel must be 20 assignment + 80 completion")
        annotation = temporary / "heldout_eval.json"
        annotation.write_text(json.dumps(records, indent=2) + "\n")
        manifest = {
            "schema": "chair_qwen_heldout_distance_rank_eval_v1",
            "raw_dataset": str(raw),
            "raw_manifest_sha256": sha256(manifest_path),
            "training_excluded": True,
            "evaluation_role": "vlm_approval_disjoint_from_vla_final_ablation",
            "assignment_model_output_contract": (
                ASSIGNMENT_TOKEN_CONTRACT
                if args.decision_token
                else "chair_rank_code_v1"
                if args.compact_assignment_code
                else "chair_distance_rank_assignment_v2"
            ),
            "completion_model_output_contract": (
                COMPLETION_TOKEN_CONTRACT
                if args.decision_token
                else "chair_completion_v1"
            ),
            "assignment_http_output_contract": "chair_distance_rank_assignment_v2",
            "seed_selection": "first_20_physically_successful_teacher_episodes_from_40000",
            "evaluation_seeds": list(seeds),
            "vla_final_ablation_seeds": sorted(FINAL_ABLATION_SEEDS),
            "physical_episodes": EXPECTED_EPISODES,
            "samples": len(records),
            "assignment_samples": assignment_count,
            "completion_samples": completion_count,
            "camera_contract": args.camera_contract,
            "assignment_cameras": list(assignment_cameras),
            "completion_cameras": list(completion_cameras),
            "annotation": "heldout_eval.json",
            "annotation_sha256": sha256(annotation),
            "target_source": "simulator_oracle_scene_state_scoring_only",
            "images": image_audit,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "samples": len(records)}, indent=2))


if __name__ == "__main__":
    main()
