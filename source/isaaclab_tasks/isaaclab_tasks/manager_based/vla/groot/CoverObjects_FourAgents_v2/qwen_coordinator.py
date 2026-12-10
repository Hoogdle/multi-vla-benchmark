"""Fresh multi-view Qwen decisions via an OpenAI-compatible local vision endpoint."""
import base64
import io
import json
import urllib.request

from .task_contract import SCHEMA, SHAPES

PROMPT = """Coordinate four CoverObjects robots from the supplied current RGB views.
South-left/right carry the object onto the middle stopped conveyor, release and retreat.
North-left/right then cooperatively grasp and fit the matching cover, release and retreat.
Only north_left presses the button after completed assembly. Never infer visual success
from a robot's DONE message. Inspect object/cover shape, stable placement, seating, and arm
clearance. Covered or invisible evidence is unknown, not true. Initial inspection requires
matching shapes; object handoff requires centered/stable object and both south arms clear;
dispatch requires seated cover and all arms clear. Judge stability only from a supplied
earlier/current frame pair; a single image cannot prove stability. If evidence is insufficient, wait.
Return only JSON: schema=coverobjects_four_v1, stage_id (copy request), decision
(approve/wait/reject), object_shape and cover_shape (rectangle/cylinder/triangle/unknown),
evidence with exactly matching_shapes, object_centered, object_stable, south_clear,
cover_seated, all_clear (each true/false/"unknown"), and a short reason.
No joint targets, hidden simulator coordinates, or invented observations.
"""
PHASE_PROMPTS = {
    "inspect": """CURRENT BOUNDARY: initial shape inspection, before any transfer.
The object and cover are still on their supply belts. The ONLY approval condition
now is visibly matching object/cover shapes. Centering, stability, arm clearance,
and seating belong to later boundaries; they do not gate this initial decision.
Classify the 3D footprint using top outlines and edges across both views: rectangle
(four corners), triangle (three corners), or cylinder (round). Rectangular side
faces alone can occur on differently shaped prisms.
If the outlines are occluded or uncertain, use unknown and wait. Do not guess.
Use unknown for evidence you cannot determine from these images.""",
    "verify_object": """CURRENT BOUNDARY: object handoff to the north team.
Approve only if the object is centered on the stopped middle conveyor, stable in
the earlier/current sequence, and both south arms have released and cleared it.
Cover seating is a later boundary and is not required for this handoff.""",
    "verify_cover": """CURRENT BOUNDARY: final assembly inspection before dispatch.
Approve only if the cover is visibly fully seated around the object and all four
arms have released and cleared the assembly. If the inner fit is not visible well
enough, wait rather than infer it from nearby hands or communication messages.""",
}
EVIDENCE_KEYS = {"matching_shapes", "object_centered", "object_stable", "south_clear", "cover_seated", "all_clear"}


def validate_decision(value, memory):
    fields = {"schema", "stage_id", "decision", "object_shape", "cover_shape", "evidence", "reason"}
    if not isinstance(value, dict) or set(value) != fields or value["schema"] != SCHEMA:
        raise ValueError("Invalid Qwen response schema")
    if type(value["stage_id"]) is not int or value["stage_id"] != memory.stage_id:
        raise ValueError("Stale Qwen response")
    if value["decision"] not in ("approve", "wait", "reject"):
        raise ValueError("Unknown Qwen decision")
    if any(value[k] not in (*SHAPES, "unknown") for k in ("object_shape", "cover_shape")):
        raise ValueError("Unknown shape label")
    evidence = value["evidence"]
    if not isinstance(evidence, dict) or set(evidence) != EVIDENCE_KEYS:
        raise ValueError("Incomplete visual evidence")
    # Vision models occasionally quote JSON booleans even when the prompt
    # requests native literals.  Preserve the raw response in the coordinator
    # audit, but canonicalize only these exact schema-equivalent spellings
    # before enforcing the decision contract.
    for key, item in tuple(evidence.items()):
        if isinstance(item, str) and item.lower() in ("true", "false"):
            evidence[key] = item.lower() == "true"
    if any(type(v) is not bool and v != "unknown" for v in evidence.values()):
        raise ValueError("Evidence must be boolean or unknown")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("Visual decision needs a brief evidence description")
    if value["decision"] == "approve":
        required = {"inspect": ("matching_shapes",),
                    "verify_object": ("object_centered", "object_stable", "south_clear"),
                    "verify_cover": ("cover_seated", "all_clear")}.get(memory.phase)
        if required is None or not all(evidence[k] is True for k in required):
            raise ValueError("Approval contradicts required visual evidence")
        if memory.phase == "inspect" and (value["object_shape"] == "unknown"
                                          or value["object_shape"] != value["cover_shape"]):
            raise ValueError("Initial approval requires visibly matching shapes")
    # Approval must be completely evidence-backed.  A conservative wait or
    # reject remains valid even when the component classifiers are positive:
    # the final visual reasoner may still see ambiguity that a binary subquery
    # did not express.  Preserving that answer is also required for a real VLM
    # on/off ablation; the runtime must not silently replace Qwen's decision.
    return value


class QwenCoordinator:
    def __init__(self, endpoint, model, timeout=120):
        self.endpoint, self.model, self.timeout = endpoint, model, timeout
        self.last_frame = -1

    def decide(self, images, memory, *, frame, previous_images=None, elapsed_seconds=None):
        from PIL import Image
        import numpy as np
        if frame <= self.last_frame:
            raise ValueError("Qwen needs a fresh post-manipulation image")
        required = {"inspect": ["matching_shapes"],
                    "verify_object": ["object_centered", "object_stable", "south_clear"],
                    "verify_cover": ["cover_seated", "all_clear"]}.get(memory.phase)
        if required is None:
            raise ValueError("Qwen is called only at an inspection boundary")
        if memory.phase == "verify_object" and previous_images is None:
            raise ValueError("Object stability verification requires two real observation times")
        # Match qwen_dataset.human_prompt() and generation evaluation exactly:
        # one user turn, task/phase text first, then the four temporal images,
        # and the compact request context last.  Moving the task prompt to a
        # system turn or placing context before images changes the adapter's
        # learned chat template and caused live evidence to become ``unknown``
        # despite perfect held-out generation.
        content = [{"type": "text", "text": PROMPT.strip()+"\n"+PHASE_PROMPTS[memory.phase].strip()}]
        pictures = [("current", images)]
        if previous_images is not None:
            if elapsed_seconds is None or elapsed_seconds <= 0:
                raise ValueError("Temporal visual evidence requires its actual elapsed time")
            pictures.insert(0,(f"earlier ({elapsed_seconds:.2f} seconds before current)", previous_images))
        for time_label, views in pictures:
            for camera in ("external_north", "external_south"):
                pixels = np.asarray(views[camera])
                if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                    raise ValueError("Qwen input must be RGB uint8")
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
                content.extend([{"type": "text", "text": time_label+" "+camera}, {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}])
        request_context = {"phase": memory.phase, "stage_id": memory.stage_id,
                           "memory": memory.observation(),
                           "approval_requires_all_true": required}
        content.append({"type":"text","text":"Request context: "+json.dumps(
            request_context,separators=(",",":"))})
        body = {"model": self.model, "temperature": 0, "max_tokens": 700,
                "messages": [{"role": "user", "content": content}]}
        for attempt in range(3):
            request = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = json.load(response)["choices"][0]["message"]["content"].strip()
            document = text
            if document.startswith("```json\n") and document.endswith("\n```"):
                document = document[len("```json\n"):-len("\n```")]
            try:
                value = json.loads(document)
                # Version is a client protocol constant, not a visual judgment. Preserve
                # every model decision/evidence field; an explicit wrong version still fails.
                if isinstance(value,dict) and "schema" not in value:
                    value = {"schema":SCHEMA,**value}
                value = validate_decision(value, memory)
                self.last_frame = frame
                return value
            except (ValueError, TypeError, KeyError) as error:
                # A semantic contradiction needs new observations, not pressure to approve.
                if attempt == 2 or "Approval contradicts" in str(error) or "visibly matching" in str(error):
                    raise
                repair = ("Schema validation failed: "+str(error)+
                          ". Reinspect the images. For this phase approve requires ALL of "+str(required)+
                          " to be visibly true. Otherwise return wait or reject; never change evidence merely to obtain approval.")
                if "satisfied visual evidence" in str(error):
                    repair = ("Your decision contradicts your visual evidence. You marked every required predicate "+
                              str(required)+" true, so decision must be approve. Preserve the observed evidence and return corrected JSON.")
                body["messages"].extend([{"role":"assistant","content":text},
                                           {"role":"user","content":repair}])
