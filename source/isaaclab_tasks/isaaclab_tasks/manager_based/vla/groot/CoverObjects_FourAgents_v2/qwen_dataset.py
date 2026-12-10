#!/usr/bin/env python3
"""Build a task-specific Qwen-VL SFT dataset from the frozen CoverObjects split.

The exporter is deliberately server-only.  It reads the same 40/8 physical
episode split as VLA training, decodes the two external RGB recordings, and
creates completion and visibly incomplete boundary examples.  No simulator
state or hidden object pose is exposed to the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from .paths import RUN_ROOT, artifact_path, require_server
from .qwen_coordinator import EVIDENCE_KEYS, PHASE_PROMPTS, PROMPT
from .task_contract import SCHEMA


CAMERAS = ("external_north", "external_south")
PHASE_REQUIREMENTS = {
    "inspect": ["matching_shapes"],
    "verify_object": ["object_centered", "object_stable", "south_clear"],
    "verify_cover": ["cover_seated", "all_clear"],
}
STAGE_IDS = {"inspect": 0, "verify_object": 2, "verify_cover": 4}
ACTION_PHASE = {"verify_object": "object_transfer", "verify_cover": "cover_assembly"}
# Strong, visually distinct negatives without over-representing almost-complete frames.
WAIT_FRACTIONS = (0.30, 0.65)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or [row.get("frame") for row in rows] != list(range(len(rows))):
        raise ValueError(f"Non-contiguous recorded frames: {path}")
    return rows


def nearest_control_frame(rows: list[dict], control_step: int) -> int:
    """Map a teacher boundary step to its exact/nearest recorded video frame."""
    return min(range(len(rows)), key=lambda index: (abs(int(rows[index]["control_step"]) - control_step), index))


def phase_frame(rows: list[dict], phase: str, fraction: float) -> int:
    indices = [index for index, row in enumerate(rows) if row.get("phase") == phase]
    if len(indices) < 20:
        raise ValueError(f"Phase {phase!r} is too short for temporal supervision")
    position = round((len(indices) - 1) * fraction)
    return indices[position]


def boundary_memory(rows: list[dict], phase: str) -> list[float]:
    candidates = [row for row in rows if row.get("phase") == phase]
    if not candidates:
        raise ValueError(f"Missing boundary phase {phase!r}")
    memory = candidates[-1].get("memory")
    if not isinstance(memory, list) or len(memory) != 17:
        raise ValueError(f"Boundary phase {phase!r} lacks the 17D memory contract")
    result = [float(value) for value in memory]
    # The request phase and stage are protocol fields.  Do not let an action-phase
    # frame change the memory interface received by the VLA/coordinator.
    expected_index = {"inspect": 0, "verify_object": 2, "verify_cover": 4}[phase]
    if result[expected_index] != 1.0:
        raise ValueError(f"Invalid memory phase one-hot for {phase!r}")
    return result


def answer(*, phase: str, shape: str, decision: str) -> dict:
    evidence = dict.fromkeys(EVIDENCE_KEYS, "unknown")
    object_shape = cover_shape = "unknown"
    if phase == "inspect":
        object_shape = cover_shape = shape
        evidence["matching_shapes"] = True
    elif phase == "verify_object":
        if decision == "approve":
            evidence.update(object_centered=True, object_stable=True, south_clear=True)
        else:
            # The transfer is visibly still in progress.  Unknown is safer than
            # inventing a metric centering/stability judgment from simulator state.
            evidence["south_clear"] = False
    elif phase == "verify_cover":
        if decision == "approve":
            evidence.update(cover_seated=True, all_clear=True)
        else:
            evidence["all_clear"] = False
    else:
        raise ValueError(phase)
    reason = {
        ("inspect", "approve"): f"The visible object and cover outlines both match the {shape} footprint.",
        ("verify_object", "approve"): "The object is centered and unchanged across time, and both south grippers are clear.",
        ("verify_object", "wait"): "The south team is still manipulating the object, so clearance and stable handoff are not established.",
        ("verify_cover", "approve"): "The cover is visibly seated around the object and all grippers are clear.",
        ("verify_cover", "wait"): "Cover assembly is still in progress and the grippers have not all cleared the assembly.",
    }[(phase, decision)]
    return {
        "schema": SCHEMA,
        "stage_id": STAGE_IDS[phase],
        "decision": decision,
        "object_shape": object_shape,
        "cover_shape": cover_shape,
        "evidence": evidence,
        "reason": reason,
    }


def human_prompt(*, phase: str, memory: list[float]) -> str:
    labels = []
    for time_label in ("earlier (0.50 seconds before current)", "current"):
        for camera in CAMERAS:
            labels.append(f"{time_label} {camera}\n<image>")
    request = {
        "phase": phase,
        "stage_id": STAGE_IDS[phase],
        "memory": memory,
        "approval_requires_all_true": PHASE_REQUIREMENTS[phase],
    }
    return (
        PROMPT.strip() + "\n" + PHASE_PROMPTS[phase].strip() + "\n\n"
        + "\n".join(labels) + "\n\nRequest context: "
        + json.dumps(request, separators=(",", ":"))
    )


def validate_sample(sample: dict) -> None:
    images = sample.get("image")
    conversations = sample.get("conversations")
    if not isinstance(images, list) or len(images) != 4 or len(set(images)) != 4:
        raise ValueError("Every Qwen sample requires four distinct temporal multi-view images")
    if not isinstance(conversations, list) or [item.get("from") for item in conversations] != ["human", "gpt"]:
        raise ValueError("Qwen sample must contain one human and one assistant turn")
    if conversations[0]["value"].count("<image>") != 4:
        raise ValueError("Image placeholder count mismatch")
    result = json.loads(conversations[1]["value"])
    if set(result) != {"schema", "stage_id", "decision", "object_shape", "cover_shape", "evidence", "reason"}:
        raise ValueError("Assistant schema mismatch")
    if set(result["evidence"]) != EVIDENCE_KEYS:
        raise ValueError("Assistant evidence schema mismatch")


def decode_selected(source: Path, indices: set[int]) -> dict[tuple[str, int], Image.Image]:
    import av

    decoded: dict[tuple[str, int], Image.Image] = {}
    maximum = max(indices)
    for camera in CAMERAS:
        video = source / f"{camera}.mp4"
        with av.open(str(video), mode="r") as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            stream.thread_count = 1
            for index, frame in enumerate(container.decode(video=0)):
                if index in indices:
                    decoded[(camera, index)] = Image.fromarray(frame.to_ndarray(format="rgb24"))
                if index >= maximum:
                    break
    missing = {(camera, index) for camera in CAMERAS for index in indices} - set(decoded)
    if missing:
        raise ValueError(f"Missing decoded frames in {source}: {sorted(missing)[:4]}")
    return decoded


def episode_samples(entry: dict, split: str, destination: Path) -> tuple[list[dict], list[dict]]:
    source = Path(entry["origin_source"]).expanduser().resolve()
    raw_root = (RUN_ROOT / "datasets" / "raw").resolve()
    if not source.is_relative_to(raw_root):
        raise ValueError(f"Episode is outside the CoverObjects raw root: {source}")
    metadata_path = source / "episode.json"
    if sha256(metadata_path) != entry["metadata_sha256"]:
        raise ValueError(f"Frozen metadata hash changed: {source}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("source_sha256") != entry["source_sha256"]:
        raise ValueError(f"Frozen source hash changed: {source}")
    if not metadata.get("success") or not metadata.get("dispatch_verified"):
        raise ValueError(f"Qwen SFT requires a successful, dispatched physical episode: {source}")
    if metadata.get("shape") != entry["shape"] or entry["shape"] not in {"rectangle", "cylinder"}:
        raise ValueError(f"Shape mismatch or excluded shape: {source}")
    for relative, expected in metadata.get("files_sha256", {}).items():
        path = source / relative
        if sha256(path) != expected:
            raise ValueError(f"Raw episode file changed: {path}")

    rows = read_rows(source / "frames.jsonl")
    decisions = metadata.get("result", {}).get("qwen_decisions", [])
    approvals = {}
    for record in decisions:
        phase = record.get("phase")
        value = record.get("decision", {})
        if phase in PHASE_REQUIREMENTS and value.get("decision") == "approve":
            approvals[phase] = record
    if set(approvals) != set(PHASE_REQUIREMENTS):
        raise ValueError(f"Episode lacks one approved Qwen boundary per phase: {source}")

    specs = []
    for phase in ("inspect", "verify_object", "verify_cover"):
        current = nearest_control_frame(rows, int(approvals[phase]["frame"]))
        specs.append((phase, "approve", current))
        if phase in ACTION_PHASE:
            for fraction in WAIT_FRACTIONS:
                specs.append((phase, "wait", phase_frame(rows, ACTION_PHASE[phase], fraction)))
    needed = {index for _, _, current in specs for index in (current - 5, current)}
    if min(needed) < 0:
        raise ValueError(f"Not enough temporal history in {source}")
    decoded = decode_selected(source, needed)

    episode_id = int(entry["episode_id"])
    image_dir = destination / "images" / split / f"{episode_id}"
    image_dir.mkdir(parents=True, exist_ok=False)
    samples, image_audit = [], []
    for ordinal, (phase, decision, current) in enumerate(specs):
        relatives = []
        for time_name, index in (("earlier", current - 5), ("current", current)):
            for camera in CAMERAS:
                filename = f"{ordinal:02d}_{phase}_{decision}_{time_name}_{camera}.jpg"
                path = image_dir / filename
                decoded[(camera, index)].save(path, format="JPEG", quality=95, subsampling=0)
                relative = str(path.relative_to(destination))
                relatives.append(relative)
                image_audit.append({"path": relative, "sha256": sha256(path), "video_frame": index, "camera": camera})
        response = answer(phase=phase, shape=entry["shape"], decision=decision)
        sample = {
            "id": f"{split}.{episode_id}.{ordinal:02d}.{phase}.{decision}",
            "image": relatives,
            "conversations": [
                {"from": "human", "value": human_prompt(phase=phase, memory=boundary_memory(rows, phase))},
                {"from": "gpt", "value": json.dumps(response, ensure_ascii=False, separators=(",", ":"), sort_keys=True)},
            ],
            "physical_episode_id": episode_id,
            "shape": entry["shape"],
            "phase": phase,
            "decision": decision,
            "source_sha256": entry["source_sha256"],
        }
        validate_sample(sample)
        samples.append(sample)
    return samples, image_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    require_server()
    plan_path = artifact_path(args.plan)
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Qwen dataset: {output}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if len(plan.get("train", [])) != 40 or len(plan.get("validation", [])) != 8:
        raise ValueError("Expected the frozen 40-train/8-validation CoverObjects split")
    if {item["shape"] for item in plan["train"]} != {"rectangle", "cylinder"}:
        raise ValueError("Qwen training split must contain only rectangle and cylinder")
    train_ids = {int(item["episode_id"]) for item in plan["train"]}
    validation_ids = {int(item["episode_id"]) for item in plan["validation"]}
    if train_ids & validation_ids:
        raise ValueError("Physical episode leakage between train and validation")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".tmp.", dir=output.parent))
    try:
        all_samples, all_images = {}, {}
        for split, key in (("train", "train"), ("validation", "validation")):
            samples, images = [], []
            for entry in plan[key]:
                new_samples, new_images = episode_samples(entry, split, temporary)
                samples.extend(new_samples)
                images.extend(new_images)
            annotation = temporary / f"{split}.json"
            annotation.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            all_samples[split], all_images[split] = samples, images
        train_image_hashes = {item["sha256"] for item in all_images["train"]}
        validation_image_hashes = {item["sha256"] for item in all_images["validation"]}
        if train_image_hashes & validation_image_hashes:
            raise ValueError("Decoded RGB leakage between train and validation")
        manifest = {
            "schema": "coverobjects_qwen_sft_v1",
            "base_model": "Qwen/Qwen2.5-VL-7B-Instruct",
            "source_plan": str(plan_path),
            "source_plan_sha256": sha256(plan_path),
            "physical_episodes": {"train": 40, "validation": 8},
            "num_sft_samples": {split: len(values) for split, values in all_samples.items()},
            "sample_counts": {
                split: dict(sorted(Counter((item["shape"], item["phase"], item["decision"]) for item in values).items()))
                for split, values in all_samples.items()
            },
            "wait_fractions": list(WAIT_FRACTIONS),
            "temporal_gap_seconds": 0.5,
            "camera_order": list(CAMERAS),
            "image_order": ["earlier_external_north", "earlier_external_south", "current_external_north", "current_external_south"],
            "train_validation_episode_overlap": [],
            "train_validation_image_sha256_overlap": [],
            "images": all_images,
        }
        # JSON object keys cannot be tuples; make the compact count report explicit.
        manifest["sample_counts"] = {
            split: [
                {"shape": shape, "phase": phase, "decision": decision, "count": count}
                for (shape, phase, decision), count in sorted(Counter(
                    (item["shape"], item["phase"], item["decision"]) for item in values
                ).items())
            ] for split, values in all_samples.items()
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "train_samples": len(all_samples["train"]),
                      "validation_samples": len(all_samples["validation"]), "manifest": str(output / "manifest.json")},
                     separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
