"""Optional final visual reasoning from audited examples and independent supply inspection."""
import base64
import fcntl
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .handoff_coordinator import HandoffQwenCoordinator, json_document, visual_boolean
from .qwen_coordinator import EVIDENCE_KEYS, validate_decision
from .task_contract import SCHEMA

FINAL_PROMPT = """Inspect CoverObjects assembly using the labeled visual reference examples.
The hollow cover is an open-ended sleeve that encloses the solid object. A correctly
seated sleeve has a filled top with a thin enclosing rim and reaches down to the belt.
For each query inspect only its own current views. Reference examples show the task
concept, not the state of the query. Objects can have different footprint shapes.
Return only JSON with cover_seated (true/false/"unknown"), all_clear (true/false/"unknown"),
decision (approve/wait/reject), reason (brief visible evidence). Approve only if both
cover_seated and all_clear are visibly true. Use wait for ambiguity. A bare object,
raised or tilted sleeve, or touching grippers cannot be approved."""
SUPPLY_QUESTION = ("Does this image contain a white container with a dark hollow opening? "
                   "Answer only about visible geometry: a cup-like, box-like or triangular hollow container counts. "
                   "Robot fingers and flat robot panels do not count.")
# Exclude the parked grippers at the top/sides of the wider shape-inspection
# crop. Their cavities caused a false container report on uncompressed RGB.
SUPPLY_CROP = (198, 302, 250, 353)


def encode_views(views):
    import numpy as np
    content = []
    for camera in ("external_north", "external_south"):
        pixels = np.asarray(views[camera])
        if pixels.dtype != np.uint8 or pixels.shape != (448, 448, 3):
            raise ValueError("Final inspection requires the standard external RGB cameras")
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        content.extend([dict(type="text", text=camera), dict(type="image_url", image_url=dict(
            url="data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()))])
    return content


def _build_reference(source):
    """Fully audit and decode the fixed visual example recording."""
    import av
    from .audit_raw_episode import audit_episode
    from .paths import artifact_path
    audit = audit_episode(source)
    source = artifact_path(source)
    rows = [json.loads(line) for line in (source/"frames.jsonl").read_text().splitlines()]
    indices = {}
    for phase in ("verify_object", "verify_cover"):
        found = [i for i, row in enumerate(rows) if row["phase"] == phase]
        indices[phase] = found[min(5, len(found)-1)]
    views = {phase: {} for phase in indices}
    for camera in ("external_north", "external_south"):
        with av.open(str(source/(camera+".mp4"))) as stream:
            for i, frame in enumerate(stream.decode(video=0)):
                for phase, index in indices.items():
                    if i == index:
                        views[phase][camera] = frame.to_ndarray(format="rgb24")
                if i >= max(indices.values()):
                    break
    examples = []
    for phase, seated in (("verify_object", False), ("verify_cover", True)):
        examples.extend([dict(role="user", content=[dict(type="text", text="Labeled reference example.")]
                             +encode_views(views[phase])),
                         dict(role="assistant", content=json.dumps(dict(cover_seated=seated, all_clear=True,
                             decision="approve" if seated else "reject",
                             reason="The sleeve surrounds the solid object and the grippers are clear." if seated else
                                    "Only the bare object is on the center belt; its cover remains at the supply.")))])
    return examples, dict(source=str(source), source_sha256=audit["source_sha256"],
                          episode_id=audit["episode_id"], video_frames=indices)


def load_reference(source):
    """Reuse decoded fixed examples only while every audited source hash matches."""
    from .convert_dataset import file_hash
    from .paths import artifact_path, RUN_ROOT
    source = artifact_path(source)
    metadata_path = source / "episode.json"
    metadata_hash = file_hash(metadata_path)
    meta = json.loads(metadata_path.read_text())
    # A new recording, new metadata, or changed prompt/decoder implementation
    # always requires the original full media audit again.
    implementation = [file_hash(Path(__file__).with_name(name))
                      for name in ("final_coordinator.py", "audit_raw_episode.py", "task_contract.py")]
    key = hashlib.sha256(json.dumps([str(source), metadata_hash, implementation]).encode()).hexdigest()
    directory = artifact_path(RUN_ROOT / "cache/qwen_reference" / key)
    directory.mkdir(parents=True, exist_ok=True)
    inspection_images = {}
    for decision in meta.get("result", {}).get("qwen_decisions", []):
        pictures = list(decision.get("inspection_images", {}).values())
        if decision.get("inspection_image"):
            pictures.append(decision["inspection_image"])
        for picture in pictures:
            inspection_images[picture["path"]] = picture["sha256"]

    def verify_source():
        if file_hash(metadata_path) != metadata_hash:
            raise ValueError("Visual reference metadata changed during loading")
        for relative, digest in meta["files_sha256"].items():
            path = artifact_path(source / relative)
            if not path.is_relative_to(source) or file_hash(path) != digest:
                raise ValueError("Audited visual reference recording changed")
        for path, digest in inspection_images.items():
            if file_hash(artifact_path(path)) != digest:
                raise ValueError("Audited visual reference inspection image changed")

    with (directory / "cache.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        verify_source()
        path = directory / "reference.json"
        if path.exists():
            record = json.loads(path.read_text())
            payload = record["payload"]
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            if (digest != record["payload_sha256"] or payload["metadata_sha256"] != metadata_hash
                    or payload["audit"]["source"] != str(source)
                    or payload["audit"]["source_sha256"] != meta["source_sha256"]
                    or payload["audit"]["episode_id"] != meta["episode_id"]):
                raise ValueError("Fixed visual reference cache integrity check failed")
            examples, audit = payload["examples"], payload["audit"]
        else:
            examples, audit = _build_reference(source)
            payload = dict(examples=examples, audit=audit, metadata_sha256=metadata_hash)
            record = dict(payload=payload,
                payload_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest())
            temporary = directory / "reference.tmp"
            temporary.write_text(json.dumps(record))
            verify_source()
            temporary.replace(path)
        verify_source()
    return examples, audit


class FinalQwenCoordinator(HandoffQwenCoordinator):
    def __init__(self, *args, final_endpoint, final_model, final_reference, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_endpoint, self.final_model = final_endpoint, final_model
        self.reference_examples, self.reference_audit = load_reference(final_reference)
        self.assembly_history = None

    def decide(self, images, memory, *, frame, previous_images=None, elapsed_seconds=None):
        if memory.phase != "verify_cover":
            result = super().decide(images, memory, frame=frame, previous_images=previous_images,
                                    elapsed_seconds=elapsed_seconds)
            if memory.phase=="verify_object" and result["decision"]=="approve" and "assembly_inspection" in images:
                self.assembly_history = dict(episode_id=memory.episode_id,frame=frame,
                                             pixels=images["assembly_inspection"].copy())
            return result
        self.last_audit = None
        if frame <= self.last_frame:
            raise ValueError("Qwen needs a fresh post-manipulation image")
        identity = memory.episode_id, memory.stage_id, memory.phase
        if memory.episode_id == self.reference_audit["episode_id"]:
            raise ValueError("Do not evaluate an episode using itself as a labeled reference")
        closeups = []
        history_frame = None
        if "assembly_inspection" in images:
            if (self.assembly_history is None or self.assembly_history["episode_id"]!=memory.episode_id
                    or self.assembly_history["frame"]>=frame):
                raise ValueError("Assembly closeup requires earlier handoff imagery from this episode")
            history_frame = self.assembly_history["frame"]
            closeups = [dict(type="text",text="Earlier fixed center closeup after object transfer, before cover operation; history only."),
                self._image(self.assembly_history["pixels"],(0,0,448,448)),
                dict(type="text",text="Current fixed center closeup. Inspect the sleeve rim, enclosure and seating; use full views for gripper clearance."),
                self._image(images["assembly_inspection"],(0,0,448,448))]
        messages = [dict(role="system", content=FINAL_PROMPT), *self.reference_examples,
                    dict(role="user", content=[dict(type="text", text=
                         "Current query. Is this assembly complete and clear for dispatch?")]+encode_views(images)+closeups)]
        answer = self._request(messages, 350, endpoint=self.final_endpoint, model=self.final_model)
        assembly = json_document(answer)
        if not isinstance(assembly, dict) or set(assembly) != {"cover_seated", "all_clear", "decision", "reason"}:
            raise ValueError("Invalid Qwen assembly finding format")
        if any(type(assembly[k]) is not bool and assembly[k] != "unknown" for k in ("cover_seated", "all_clear")):
            raise ValueError("Assembly findings must be boolean or unknown")
        if assembly["decision"] not in ("approve", "wait", "reject") or not isinstance(assembly["reason"], str) or not assembly["reason"].strip():
            raise ValueError("Invalid Qwen assembly verdict")
        if assembly["decision"] == "approve" and not (assembly["cover_seated"] is True and assembly["all_clear"] is True):
            raise ValueError("Assembly approval contradicts visible evidence")
        supply_answer = self._request([dict(role="system", content=
            "Answer from visible evidence. Begin with yes, no, or unknown, then explain briefly."),
            dict(role="user", content=[self._image(images["external_north"], SUPPLY_CROP),
                                        dict(type="text", text=SUPPLY_QUESTION)])], 130)
        present = visual_boolean(supply_answer)
        empty = not present if type(present) is bool else "unknown"
        findings = dict(cover_seated=assembly["cover_seated"], all_clear=assembly["all_clear"],
                        cover_supply_empty=empty, assembly_verdict=assembly["decision"])
        reasoner = self._request([dict(role="system", content=
            "Decide whether to authorize dispatch from the supplied visual findings. Approve only when "
            "cover_seated, all_clear and cover_supply_empty are all true AND assembly_verdict is approve. "
            "A cover absent from supply alone does not prove seating. Use wait for unknown findings or a wait "
            "assembly verdict. Reject a failed requirement or a reject assembly verdict. "
            "Return only JSON with exactly decision (approve/wait/reject) and reason (brief visible evidence)."),
            dict(role="user", content=json.dumps(dict(phase="verify_cover", visual_findings=findings,
                 visual_explanations=dict(assembly=assembly["reason"], supply=supply_answer),
                 memory=dict(ready=memory.ready, clear=memory.clear, done=memory.done))))])
        proposal = json_document(reasoner)
        if not isinstance(proposal, dict) or set(proposal) != {"decision", "reason"}:
            raise ValueError("Invalid Qwen final decision format")
        if proposal["decision"] == "approve" and (empty is not True or assembly["decision"] != "approve"):
            raise ValueError("Final approval contradicts the supply finding or assembly verdict")
        if identity != (memory.episode_id, memory.stage_id, memory.phase):
            raise ValueError("Stale Qwen final response")
        evidence = dict.fromkeys(EVIDENCE_KEYS, "unknown")
        evidence.update(cover_seated=assembly["cover_seated"], all_clear=assembly["all_clear"])
        result = validate_decision(dict(schema=SCHEMA, stage_id=memory.stage_id, object_shape="unknown",
                                       cover_shape="unknown", evidence=evidence, **proposal), memory)
        self.last_frame = frame
        self.last_audit = dict(frame=frame, reference=self.reference_audit, visual_findings=findings,
            assembly_answer=answer, supply_answer=supply_answer, decision_answer=reasoner,
            models=dict(assembly=self.final_model, supply_and_decision=self.handoff_model),supply_crop=SUPPLY_CROP,
            visual_inputs=dict(assembly=dict(camera="assembly_inspection",history_frame=history_frame)) if closeups else {})
        return result
