"""Export initial, pre-contact RGB and oracle plans for desk VLM fine-tuning."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

try:
    from .task_contract import AGENTS, TaskPlan
    from .vlm_contract import spatial_grounding, to_spatial_plan, validate_spatial_plan
except ImportError:
    from task_contract import AGENTS, TaskPlan  # type: ignore
    from vlm_contract import spatial_grounding, to_spatial_plan, validate_spatial_plan  # type: ignore


CAMERA_FILES = (
    "external_north.mp4",
    "external_south.mp4",
    "north_left_wrist.mp4",
    "south_left_wrist.mp4",
    "south_right_wrist.mp4",
)

PROMPT = """You coordinate three Franka robots assembling four randomly spawned desk legs.
Inspect the five synchronized initial RGB views. Refer to the four physically identical loose legs only by their visible position relative to the desk frame: west_south_leg, west_north_leg, east_south_leg, east_north_leg. Never emit private simulator IDs such as leg_00.
Use the validated mapping west_south_leg->hole_south_west, west_north_leg->hole_north_west, east_south_leg->hole_south_east, east_north_leg->hole_north_east. Assign each visible leg exactly once. south_left handles west_south_leg and may also handle west_north_leg; south_right handles east_south_leg and may also handle east_north_leg; north_left handles the remaining north leg(s). Exactly one robot receives two jobs. Use collision-safe insertion order [east_north_leg, east_south_leg, west_south_leg, west_north_leg]. Only north_left presses the completion button after all robots are clear.
Several allocations can be valid. Return one valid compact JSON object with keys schema, assignments, insertion_order, workload, button_agent. The schema must be desk_spatial_plan_v2. Do not add markdown or commentary."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _first_rgb(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        frame = next(container.decode(video=0), None)
    if frame is None or frame.time is None or abs(float(frame.time)) > 0.002:
        raise ValueError(f"{path}: missing synchronized frame zero")
    image = frame.to_ndarray(format="rgb24")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{path}: invalid RGB")
    return image


def _answer(plan: dict) -> str:
    return json.dumps(plan, separators=(",", ":"), sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=50)
    args = parser.parse_args()
    audit_path = args.audit.expanduser().resolve()
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("passed") is not True
        or audit.get("physical_episodes") != args.expected_episodes
        or audit.get("instruction_source") != "simulator_oracle_plan_compiler"
        or audit.get("vlm_output_in_vla_dataset") is not False
    ):
        raise ValueError(
            f"VLM export requires the passed {args.expected_episodes}-episode oracle source audit"
        )
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("Use a fresh immutable VLM dataset output")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".partial.", dir=output.parent))
    (temporary / "images").mkdir()
    try:
        samples = {}
        provenance = {}
        groups: dict[tuple[int, int, int], list[str]] = defaultdict(list)
        for episode in audit["episodes"]:
            source = Path(episode["source"])
            if _sha256(source / "episode.json") != episode["files"]["episode.json"]["sha256"]:
                raise ValueError(f"{source}: audited oracle metadata changed")
            metadata = json.loads((source / "episode.json").read_text())
            plan = TaskPlan.from_dict(metadata["oracle_plan"])
            first_row = json.loads(next(line for line in (source / "frames.jsonl").open() if line.strip()))
            public_grounding = spatial_grounding(first_row["objects"])
            spatial_plan = to_spatial_plan(plan, public_grounding)
            identity = metadata["episode_id"]
            media = []
            image_hashes = {}
            for camera_file in CAMERA_FILES:
                source_video = source / camera_file
                if _sha256(source_video) != episode["files"][camera_file]["sha256"]:
                    raise ValueError(f"{source_video}: audited video changed")
                relative = f"images/{identity}.{Path(camera_file).stem}.png"
                Image.fromarray(_first_rgb(source_video)).save(temporary / relative)
                media.append(relative)
                image_hashes[relative] = _sha256(temporary / relative)
            labels = [Path(name).stem.split(".", 1)[1] for name in media]
            human = "\n".join(
                f"Image {index + 1}: {label}\n<image>"
                for index, label in enumerate(labels)
            ) + "\n\n" + PROMPT
            answer = _answer(spatial_plan)
            # Parse the exact serialized target again: malformed assistant JSON
            # must never be discovered only after a long fine-tuning run.
            if validate_spatial_plan(json.loads(answer)) != spatial_plan:
                raise AssertionError("Oracle plan serialization changed")
            samples[identity] = {
                "id": identity,
                "image": media,
                "conversations": [
                    {"from": "human", "value": human},
                    {"from": "gpt", "value": answer},
                ],
            }
            provenance[identity] = {
                "id": identity,
                "source": str(source.resolve()),
                "spawn_seed": episode["spawn_seed"],
                "source_sha256": episode["source_sha256"],
                "frame_index": 0,
                "scope": "initial_precontact_visual_assignment_supervision",
                "assistant_label_source": "simulator_oracle_plan_compiler",
                "model_generated_label": False,
                "workload": list(plan.workload),
                "public_spatial_to_private_id": public_grounding,
                "assistant_json_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                "image_sha256": image_hashes,
            }
            groups[plan.workload].append(identity)
        if set(groups) != {(2, 1, 1), (1, 2, 1), (1, 1, 2)}:
            raise ValueError("All workload classes are required before VLM export")

        development = set()
        for workload, identities in sorted(groups.items()):
            count = max(1, round(len(identities) * 0.2))
            development.update(identities[-count:])
        split_reports = {}
        for split in ("train", "development"):
            identities = [
                identity
                for identity in samples
                if (identity in development) == (split == "development")
            ]
            values = [samples[identity] for identity in identities]
            (temporary / f"qwen_sft.{split}.json").write_text(
                json.dumps(values, indent=2) + "\n"
            )
            counts = Counter(tuple(provenance[identity]["workload"]) for identity in identities)
            if set(counts) != set(groups):
                raise ValueError(f"{split}: missing a workload class")
            split_reports[split] = {
                "samples": len(values),
                "workload_counts": {"-".join(map(str, key)): value for key, value in sorted(counts.items())},
                "source_ids": identities,
            }
        (temporary / "provenance.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in provenance.values())
        )
        manifest = {
            "passed": True,
            "schema": "desk_initial_visual_spatial_qwen_sft_v2",
            "physical_episodes": len(samples),
            "samples": len(samples),
            "views_per_sample": 5,
            "camera_order": [Path(name).stem for name in CAMERA_FILES],
            "observation_time": "frame_0_before_any_robot_motion_or_contact",
            "assistant_label_source": "simulator_oracle_plan_compiler",
            "model_generated_labels": False,
            "vla_instruction_contamination": False,
            "public_leg_identifiers": "frame_relative_spatial_relations_only",
            "private_simulator_ids_in_labels": False,
            "multiple_valid_answers": True,
            "evaluation_semantics": "schema_validity_then_paired_physical_task_success_not_exact_string_match",
            "allocation_source": "balanced_physically_valid_expert_plan",
            "source_audit": str(audit_path),
            "source_audit_sha256": _sha256(audit_path),
            "splits": split_reports,
            "annotation_sha256": {
                split: _sha256(temporary / f"qwen_sft.{split}.json")
                for split in ("train", "development")
            },
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    print(json.dumps({"dataset": str(output), "splits": split_reports}, indent=2))


if __name__ == "__main__":
    main()
