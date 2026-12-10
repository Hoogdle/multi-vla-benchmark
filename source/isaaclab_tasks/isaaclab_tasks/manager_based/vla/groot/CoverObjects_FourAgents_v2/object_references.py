"""Pinned historical examples for initial object outlines, never query labels."""
import base64
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from .convert_dataset import file_hash
from .paths import artifact_path, RUN_ROOT

SCHEMA = "coverobjects-fixed-outline-references-v1"
ORDER = ("rectangle", "cylinder", "triangle")
OUTLINES = dict(rectangle="rectangle", cylinder="circle", triangle="triangle")
QUESTION = ("Identify the 2D outline of the upper horizontal face of the solid white object. "
            "Ignore vertical side faces, robots and background. Is that outline a triangle, rectangle, "
            "circle, or unknown? Return only JSON with outline and a short explanation of the visible boundary.")
REFERENCE_TEXT = "Reference example from a fixed previously recorded scene."


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_manifest(raw, expected_sha256):
    if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("Fixed object reference manifest SHA256 mismatch")
    value = json.loads(raw)
    refs = value.get("references", [])
    if (value.get("schema") != SCHEMA or len(refs) != 3
            or tuple(value.get("reference_order", [])) != ORDER
            or tuple(r.get("shape_label") for r in refs) != ORDER
            or len({r["episode_id"] for r in refs}) != 3
            or len({r["source"] for r in refs}) != 3
            or len({r["source_sha256"] for r in refs}) != 3
            or value.get("question") != QUESTION or value.get("temperature") != 0
            or value.get("max_tokens") != 180 or value.get("query_privileged_information_sent") is not False
            or value.get("crop_visual_review") != "accepted"):
        raise ValueError("Expected three fixed, balanced, reviewed object-outline examples")
    for ref in refs:
        label = ref["shape_label"]
        annotation = value.get("reference_annotations", {}).get(label, {})
        if (set(annotation) != {"outline", "explanation"} or annotation["outline"] != OUTLINES[label]
                or not isinstance(annotation["explanation"], str) or not annotation["explanation"].strip()
                or ref.get("camera") != "external_north" or ref.get("crop") != [135, 120, 305, 252]
                or ref.get("phase") != "verify_object" or type(ref.get("raw_frame_index")) is not int
                or ref["raw_frame_index"] < 0):
            raise ValueError("Reference annotation/frame/fixed crop mismatch")
    return value


def reference_messages(manifest, pngs):
    """Only fixed historical RGB, question and annotation enter model messages."""
    messages = []
    for ref, png in zip(manifest["references"], pngs, strict=True):
        messages += [dict(role="user", content=[dict(type="text", text=REFERENCE_TEXT),
            dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(png).decode())),
            dict(type="text", text=QUESTION)]),
            dict(role="assistant", content=json.dumps(manifest["reference_annotations"][ref["shape_label"]]))]
    return messages


def verify_files(expected):
    for path, sha256 in expected.items():
        if file_hash(artifact_path(path)) != sha256:
            raise ValueError(f"Fixed object reference provenance changed: {path}")


def _decode_and_compare(ref):
    import av
    source = artifact_path(ref["source"])
    with av.open(str(source / (ref["camera"] + ".mp4"))) as stream:
        selected = None
        for index, frame in enumerate(stream.decode(video=0)):
            if index == ref["raw_frame_index"]:
                selected = frame.to_ndarray(format="rgb24")
                if frame.time is None or abs(frame.time - index / 10.) > .002:
                    raise ValueError("Reference video frame timestamp mismatch")
                break
    if selected is None or selected.shape != (448, 448, 3):
        raise ValueError("Missing fixed reference video frame")
    with Image.open(artifact_path(ref["image"])) as image:
        if image.mode != "RGB" or not np.array_equal(np.asarray(image), selected):
            raise ValueError("Reference image is not its declared raw video frame")
    cropped = ImageOps.pad(Image.fromarray(selected).crop(tuple(ref["crop"])), (448, 448))
    with Image.open(artifact_path(ref["output_image"])) as image:
        if image.mode != "RGB" or not np.array_equal(np.asarray(image), np.asarray(cropped)):
            raise ValueError("Reference output does not match the declared fixed crop")


class ObjectOutlineReferences:
    def __init__(self, manifest, expected_sha256):
        self.path = artifact_path(manifest)
        raw = self.path.read_bytes()
        self.manifest = parse_manifest(raw, expected_sha256)
        self.sha256 = expected_sha256
        self.expected = {str(self.path): expected_sha256}
        verified = []
        # Reuse the existing full-raw-audit cache; its key includes raw audit
        # implementation and all source files are rehashed on every cache read.
        from .final_coordinator import load_reference
        for ref in self.manifest["references"]:
            source = artifact_path(ref["source"])
            metadata = artifact_path(source / "episode.json")
            if not source.is_relative_to(RUN_ROOT / "datasets/raw") or not metadata.is_relative_to(source):
                raise ValueError("References must be historical server raw episodes")
            meta = json.loads(metadata.read_text())
            audit = ref["audit"]
            if (file_hash(metadata) != ref["metadata_sha256"] or meta.get("shape") != ref["shape_label"]
                    or meta.get("episode_id") != ref["episode_id"] or meta.get("source_sha256") != ref["source_sha256"]
                    or meta.get("success") is not True or meta.get("dispatch_verified") is not True
                    or meta.get("result", {}).get("task_success_measured") is not True
                    or audit.get("passed") is not True
                    or any(audit.get(k) != ref.get(k) for k in
                           ("source", "episode_id", "source_sha256", "metadata_sha256"))
                    or audit.get("shape") != ref["shape_label"] or audit.get("frames") != meta.get("frames")
                    or len(audit.get("videos", {})) != 6
                    or any(n != meta["frames"] for n in audit["videos"].values())):
                raise ValueError("Reference label or raw audit metadata provenance mismatch")
            decisions = meta.get("result", {}).get("qwen_decisions", [])
            if any((d.get("coordinator_audit") or {}).get("object_references") for d in decisions):
                raise ValueError("Historical baseline references must not recursively depend on fewshot examples")
            if not any(d["phase"] == "verify_object" and d["frame"] == ref["pre_cover_object_approval"]
                       and d["decision"]["decision"] == "approve" for d in decisions):
                raise ValueError("Reference is missing its pre-cover approval")
            self.expected[str(metadata)] = ref["metadata_sha256"]
            for name, sha in meta["files_sha256"].items():
                path = artifact_path(source / name)
                if not path.is_relative_to(source):
                    raise ValueError("Reference raw file escapes its episode")
                self.expected[str(path)] = sha
            video = artifact_path(source / (ref["camera"] + ".mp4"))
            if self.expected[str(video)] != ref["video_sha256"]:
                raise ValueError("Reference video digest differs from raw metadata")
            for name, sha in (("image", "image_sha256"), ("output_image", "output_sha256")):
                self.expected[str(artifact_path(ref[name]))] = ref[sha]
            with (source / "frames.jsonl").open() as stream:
                row = next((json.loads(line) for index, line in enumerate(stream)
                            if index == ref["raw_frame_index"]), None)
            if (row is None or row["frame"] != ref["raw_frame_index"] or row["phase"] != "verify_object"
                    or row["control_step"] != ref["control_step"]
                    or ref["control_step"] != ref["pre_cover_object_approval"] - 5):
                raise ValueError("Reference does not identify its final pre-cover raw frame")
            _, cache_audit = load_reference(source)
            if any(cache_audit[k] != ref[k] for k in ("source", "source_sha256", "episode_id")):
                raise ValueError("Audited reference cache identity mismatch")
            verified.append(dict(ref, verified_raw_cache=cache_audit))
        verify_files(self.expected)
        implementation = file_hash(Path(__file__))
        directory = artifact_path(RUN_ROOT / "cache/qwen_object_references" / digest([expected_sha256, implementation]))
        directory.mkdir(parents=True, exist_ok=True)
        marker = dict(manifest_sha256=expected_sha256, provenance_sha256=digest(self.expected),
                      implementation_sha256=implementation, video_frame_and_crop_verified=True)
        with (directory / "cache.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cached = directory / "validation.json"
            if cached.exists():
                if json.loads(cached.read_text()) != marker:
                    raise ValueError("Object reference crop-validation cache changed")
            else:
                for ref in self.manifest["references"]:
                    _decode_and_compare(ref)
                verify_files(self.expected)
                temporary = directory / "validation.tmp"
                temporary.write_text(json.dumps(marker))
                temporary.replace(cached)
        pngs = [artifact_path(ref["output_image"]).read_bytes() for ref in self.manifest["references"]]
        self.messages = reference_messages(self.manifest, pngs)
        verify_files(self.expected)
        self.audit = dict(manifest=str(self.path), manifest_sha256=self.sha256,
                          references=verified, reference_order=list(ORDER),
                          reference_messages_sha256=digest(self.messages),
                          query_privileged_information_sent=False, scope="initial-object-outline-only")

    def prefix(self, *, episode_id, model, question):
        if episode_id in {ref["episode_id"] for ref in self.manifest["references"]}:
            raise ValueError("Do not classify a reference episode using itself")
        if model != self.manifest["model"] or question != QUESTION:
            raise ValueError("Reference experiment model/question changed")
        verify_files(self.expected)
        if digest(self.messages) != self.audit["reference_messages_sha256"]:
            raise ValueError("In-memory fixed reference messages changed")
        return copy.deepcopy(self.messages)


def verify_recorded_reference_audit(record, *, episode_id):
    references = ObjectOutlineReferences(record["manifest"], record["manifest_sha256"])
    if episode_id in {ref["episode_id"] for ref in references.manifest["references"]} or record != references.audit:
        raise ValueError("Recorded object reference provenance changed or uses the current episode")
