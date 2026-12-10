"""Export fresh per-grasp RGB supervision and measured completion negatives.

Raw episodes and all exported training data stay on the execution server.
Simulator labels are used as targets/audit records, never as the human prompt.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from PIL import Image

from .convert_coordinator_vlm_to_qwen import barcode_evidence_from_record
from .completion_training_geometry import measured_completion_label
from .staged_coordination import completion_request, validate_completion
from .staged_vlm_contract import CAMERAS, STAGED_APPROACH_PROMPT, staged_approach_label, serialize_staged_answer
from .coordinator_image_preprocessing import EXPECTED_INPUT_SIZE, NO_PREPROCESSING, preprocessing_spec
from .completion_vlm_input import COMPLETION_VIEW_SPEC, completion_image_views, completion_model_prompt
from .staged_approach_input import (DETAIL_VIEW_SPEC, APPROACH_SOURCE_RESIZE,
    approach_image_views, approach_model_prompt, resize_staged_approach_rgb)


def export(input_dir: Path, output_dir: Path, *, additional_input_dirs=(), approach_details=False):
    directories = [Path(p).resolve() for p in (input_dir, *additional_input_dirs)]
    output_dir = output_dir.resolve()
    if any(not p.is_dir() for p in directories):
        raise ValueError("Every input directory must exist")
    paths = [p.resolve() for directory in directories for p in sorted(directory.glob("flip_demo_*.pt"))]
    if not 1 <= len(paths) <= 50:
        raise ValueError("Need between 1 and 50 physical episodes, without silent truncation")
    source_hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if len(set(paths)) != len(paths) or len(set(source_hashes.values())) != len(paths):
        raise ValueError("Duplicate physical episode across input directories")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output_dir.name + ".tmp.", dir=output_dir.parent))
    (temporary / "images").mkdir()
    records, samples, skipped, sources = [], [], [], []
    try:
        for episode, path in enumerate(paths):
            demo = torch.load(path, map_location="cpu", weights_only=False)
            meta = demo["metadata"]
            if meta.get("physics_mode") != "force_controlled_contact":
                raise ValueError(f"{path.name}: staged training requires force-controlled contact, without box-pose assistance")
            terminal = meta.get("staged_task_memory_at_terminal") or {}
            if meta.get("status") != "success" or terminal.get("phase") != "done" or not terminal.get("completion_approved"):
                raise ValueError(f"{path.name}: requires a verified staged successful task")
            events = [(i, row) for i, row in enumerate(demo["steps"]) if row.get("staged_coordinator_event")]
            if not events:
                raise ValueError(f"{path.name}: no current-frame staged events")
            seen = set()
            positive = 0
            for index, row in events:
                name = row["staged_coordinator_event"]
                if name in seen:
                    raise ValueError(f"{path.name}: duplicate event {name}")
                seen.add(name)
                truth = row.get("staged_visual_ground_truth")
                if not truth or truth.get("source") != "simulator_training_label_only":
                    raise ValueError(f"{path.name}/{name}: missing fresh projected labels; recollect with the staged recorder")
                images = row.get("coordinator_camera_images") or {}
                if set(images) != set(CAMERAS):
                    raise ValueError(f"{path.name}/{name}: missing synchronized RGB")
                relative, image_hashes, pil_images, source_sizes = [], {}, {}, {}
                for camera in CAMERAS:
                    rgb = images[camera]
                    rgb = rgb.cpu().numpy() if isinstance(rgb, torch.Tensor) else np.asarray(rgb)
                    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                        raise ValueError("Expected original uint8 HxWx3 RGB")
                    if min(rgb.shape[:2]) <= 0:
                        raise ValueError("Empty coordinator RGB")
                    source_sizes[camera] = [rgb.shape[1], rgb.shape[0]]
                    filename = f"images/episode_{episode:06d}.{name}.{camera}.png"
                    pil_images[camera] = Image.fromarray(rgb)
                    pil_images[camera].save(temporary / filename)
                    relative.append(filename)
                    image_hashes[camera] = hashlib.sha256(rgb.tobytes()).hexdigest()
                completion = measured_completion_label(**truth["completion_measurements"])
                validate_completion(completion)
                if completion != truth["completion"]:
                    raise ValueError(f"{path.name}/{name}: completion labels do not match measurements")
                positive += int(completion["task_complete"])
                completion_paths, completion_media = [], []
                for view_index, (label, image) in enumerate(completion_image_views(pil_images)):
                    if view_index % 2 == 0:
                        filename = relative[view_index // 2]
                    else:
                        filename = f"images/episode_{episode:06d}.{name}.{CAMERAS[view_index // 2]}.detail.png"
                        image.save(temporary / filename)
                    completion_paths.append(filename)
                    completion_media.append(f"{label}\n<image>")
                examples = [("plan_completion", completion_model_prompt(completion_request({})), completion,
                             completion_paths, "\n".join(completion_media))]
                if name.endswith(("_approach", "_vlm_replan")):
                    try:
                        evidence = barcode_evidence_from_record(truth)
                        response = staged_approach_label(truth["face_assignment"], evidence)
                    except ValueError as exc:
                        skipped.append({"episode": episode, "event": name, "sample": "plan_staged_approach",
                                        "reason": str(exc)})
                    else:
                        # Completion sees native full frames. Approach/replan
                        # uses the same aspect-preserving square input as the client.
                        # Keep original images and projected audit labels intact.
                        approach_paths = []
                        for camera, original_path in zip(CAMERAS, relative):
                            if pil_images[camera].size == EXPECTED_INPUT_SIZE:
                                approach_paths.append(original_path)
                            else:
                                filename = f"images/episode_{episode:06d}.{name}.{camera}.approach.png"
                                resized = resize_staged_approach_rgb(np.asarray(pil_images[camera]))
                                Image.fromarray(resized).save(temporary / filename)
                                approach_paths.append(filename)
                        # Use the same fixed crops, ordering and prompt as the
                        # serving bundle, after its 224x224 source resize.
                        approach_images = {}
                        for camera, filename in zip(CAMERAS, approach_paths):
                            with Image.open(temporary / filename) as image:
                                approach_images[camera] = image.convert("RGB")
                        view_spec = DETAIL_VIEW_SPEC if approach_details else None
                        model_paths, media = [], []
                        for view_index, (label, image) in enumerate(approach_image_views(approach_images, view_spec)):
                            source_index = view_index // 2 if approach_details else view_index
                            filename = approach_paths[source_index]
                            if approach_details and view_index % 2:
                                filename = str(Path(filename).with_stem(Path(filename).stem + ".approach_detail"))
                                image.save(temporary / filename)
                            model_paths.append(filename)
                            media.append(label + "\n<image>")
                        examples.append(("plan_staged_approach", approach_model_prompt(STAGED_APPROACH_PROMPT, view_spec),
                                         response, model_paths, "\n".join(media)))
                for event, prompt, answer, model_images, media in examples:
                    sample_id = f"episode_{episode:06d}.{name}.{event}"
                    samples.append({"id": sample_id, "image": model_images,
                                    "conversations": [{"from": "human", "value": media + "\n\n" + prompt},
                                                      {"from": "gpt", "value": serialize_staged_answer(answer)}]})
                    records.append({"id": sample_id, "physical_episode": episode, "source": str(path),
                                    "frame_index": index, "env_step": row["env_step"],
                                    "event": event, "capture_event": name, "images": model_images,
                                    "sha256_model_png": {p: hashlib.sha256((temporary / p).read_bytes()).hexdigest() for p in model_images},
                                    "sha256_rgb": image_hashes, "prompt": prompt, "assistant_json": answer,
                                    "source_size_wh": source_sizes,
                                    "training_only_ground_truth": truth})
            if not positive:
                raise ValueError(f"{path.name}: no measured released/on-belt/barcode-up completion positive")
            sources.append({"physical_episode": episode, "source": str(path),
                            "sha256": source_hashes[path],
                            "events": sorted(seen), "completion_positive_events": positive})
        (temporary / "qwen_sft.json").write_text(json.dumps(samples, indent=2) + "\n")
        (temporary / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        manifest = {"schema": "flipboxes_staged_coordinator_dataset_v1", "num_physical_episodes": len(paths),
                    "input_directories": [str(p) for p in directories],
                    "num_samples": len(samples), "num_sft_samples": len(samples),
                    "sample_count_is_not_demonstration_count": True,
                    "event_counts": dict(Counter(r["event"] for r in records)),
                    "completion_counts": dict(Counter(str(r["assistant_json"]["task_complete"]).lower()
                        for r in records if r["event"] == "plan_completion")),
                    "camera_order": CAMERAS, "image_preprocessing": preprocessing_spec(NO_PREPROCESSING),
                    "completion_view_spec": COMPLETION_VIEW_SPEC,
                    "completion_barcode_pass": False,
                    "completion_full_frame_size": "native_capture_resolution",
                    "approach_source_resize": dict(APPROACH_SOURCE_RESIZE),
                    "simulator_metadata_in_model_input": False, "sources": sources,
                    "skipped_ambiguous_approach_examples": skipped}
        if approach_details:
            manifest["approach_view_spec"] = DETAIL_VIEW_SPEC
        from .train_coordinator_vlm_qwen import validate_training_samples
        validate_training_samples(samples, manifest)
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(temporary)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--additional_input_dir", type=Path, action="append", default=[],
                        help="Another completed physical collection; repeated paths/content are rejected.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--approach_details", action="store_true",
                        help="Use serving-compatible full/fixed-detail pairs for approach and replan.")
    args = parser.parse_args()
    print(json.dumps(export(args.input_dir, args.output_dir,
                            additional_input_dirs=args.additional_input_dir,
                            approach_details=args.approach_details), indent=2))
