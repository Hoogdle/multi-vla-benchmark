"""Image coordinator contract for neutral reveal and later L-face planning."""
from itertools import product
import json
import math
try:
    from .staged_coordination import OPPOSITE, validate_visible_l_pair
except ImportError:  # Direct execution of the coordinator server.
    from staged_coordination import OPPOSITE, validate_visible_l_pair

CAMERAS = ("vlm_northeast_camera", "vlm_northwest_camera",
           "vlm_southeast_camera", "vlm_southwest_camera")
STAGED_APPROACH_PROMPT = """Inspect these four current RGB views of the box and robots.
The camera names use world north=+Y, south=-Y, east=+X, west=-X. Each side receives
the compass key nearest its outward normal; assign four unique side keys.
Read each view independently and report barcode_evidence_by_camera using only
side_barcode, top_barcode, or absent. Trace the box edges to distinguish a label
on a vertical side from one on the horizontal top; its image pixel height is not
its physical face. If the barcode is on a side, that face and its opposite are R;
the other opposite pair is L. Assign the two robots the two distinct L faces.
If the barcode is hidden below, no R/L meaning is available: label all four
vertical faces SIDE and choose the opposing side pair with the least total
approach motion from the robots' current wrists to reveal it with a first 90-degree
turn. If already up, use SIDE for vertical faces and issue no approach targets.
TOP is always TOP. Minimize total movement for both assigned robots; do not
create a delay or offset to make one arrive first. Actual arrival publishes READY.
Return only JSON with schema flipboxes_vlm_approach_v3, barcode_evidence_by_camera,
barcode_status (down_hidden, side_visible, up), requires_flip, manipulation_stage
(reveal, final_flip, noop), visible_face_labels, and targets. Each target contains
only target_key; up uses an empty targets object. Do not generate prose instructions.
"""

STAGED_APPROACH_RESPONSE_SCHEMA = {
    "schema": "flipboxes_vlm_approach_v3",
    "barcode_evidence_by_camera": {camera: "side_barcode|top_barcode|absent" for camera in CAMERAS},
    "barcode_status": "down_hidden|side_visible|up",
    "requires_flip": "boolean",
    "manipulation_stage": "reveal|final_flip|noop",
    "visible_face_labels": {key: "L|R|SIDE" for key in OPPOSITE} | {"TOP": "TOP"},
    "targets": "north/south each with target_key, or empty for noop",
}


def serialize_staged_answer(answer):
    """Preserve the exact JSON token prefix used by existing staged SFT data."""
    return json.dumps(answer, sort_keys=True)


def staged_approach_request(encoded_images, *, image_encoding="jpeg"):
    if image_encoding not in {"jpeg", "png"}:
        raise ValueError("Image encoding must be jpeg or png")
    return {"event": "plan_staged_approach", "prompt": STAGED_APPROACH_PROMPT,
            "response_schema": STAGED_APPROACH_RESPONSE_SCHEMA,
            **({"images_jpeg_base64": encoded_images} if image_encoding == "jpeg" else
               {"images_base64": encoded_images, "image_encoding": "png"})}


def staged_approach_candidates():
    """All 79 contract-consistent answers, without images or expected labels.

    Generation still chooses camera evidence, the L pair, and each robot's face
    from image-conditioned logits. This constrains syntax and consistency only.
    """
    answers = []
    for status, marking in (("side_visible", "side_barcode"), ("up", "top_barcode"),
                            ("down_hidden", "absent")):
        patterns = [(False,)*4] if status == "down_hidden" else list(product((False, True), repeat=4))[1:]
        for pattern in patterns:
            evidence = {camera: marking if present else "absent" for camera, present in zip(CAMERAS, pattern)}
            for north_face in ([None] if status == "up" else OPPOSITE):
                labels = {face: "SIDE" for face in OPPOSITE} | {"TOP": "TOP"}
                targets = {}
                if north_face is not None:
                    south_face = OPPOSITE[north_face]
                    targets = {"north": {"target_key": north_face}, "south": {"target_key": south_face}}
                    if status == "side_visible":
                        labels = {face: "L" if face in (north_face, south_face) else "R" for face in OPPOSITE} | {"TOP": "TOP"}
                answers.append(validate_staged_approach({
                    "schema": "flipboxes_vlm_approach_v3", "barcode_evidence_by_camera": evidence,
                    "barcode_status": status, "requires_flip": status != "up",
                    "manipulation_stage": {"side_visible": "final_flip", "down_hidden": "reveal", "up": "noop"}[status],
                    "visible_face_labels": labels, "targets": targets,
                }))
    return answers


def staged_approach_model_prompt(payload):
    if (payload.get("event") != "plan_staged_approach"
            or payload.get("prompt", "").strip() != STAGED_APPROACH_PROMPT.strip()
            or payload.get("response_schema") != STAGED_APPROACH_RESPONSE_SCHEMA):
        raise ValueError("Staged approach requires the shared v3 prompt and response schema")
    return STAGED_APPROACH_PROMPT


def validate_staged_approach(value):
    required = {"schema", "barcode_evidence_by_camera", "barcode_status", "requires_flip",
                "manipulation_stage", "visible_face_labels", "targets"}
    if set(value) != required or value["schema"] != "flipboxes_vlm_approach_v3":
        raise ValueError("Malformed staged approach schema")
    status = value["barcode_status"]
    stages = {"down_hidden": "reveal", "side_visible": "final_flip", "up": "noop"}
    if status not in stages or value["manipulation_stage"] != stages[status]:
        raise ValueError("Barcode and manipulation stage disagree")
    if type(value["requires_flip"]) is not bool or value["requires_flip"] != (status != "up"):
        raise ValueError("Barcode and requires_flip disagree")
    evidence = value["barcode_evidence_by_camera"]
    if set(evidence) != set(CAMERAS) or any(e not in {"side_barcode", "top_barcode", "absent"} for e in evidence.values()):
        raise ValueError("Staged approach requires four camera observations")
    side, top = "side_barcode" in evidence.values(), "top_barcode" in evidence.values()
    if side and top or ("up" if top else "side_visible" if side else "down_hidden") != status:
        raise ValueError("Barcode status contradicts visible evidence")
    labels, targets = value["visible_face_labels"], value["targets"]
    if set(labels) != {*OPPOSITE, "TOP"} or labels["TOP"] != "TOP":
        raise ValueError("Expected four side keys and TOP")
    if status == "up":
        if targets or any(labels[key] != "SIDE" for key in OPPOSITE):
            raise ValueError("Upright barcode requires neutral faces and no grasp")
        return value
    if set(targets) != {"north", "south"} or any(set(t) != {"target_key"} for t in targets.values()):
        raise ValueError("Both agents need a compact unique target")
    keys = {a: t["target_key"] for a, t in targets.items()}
    if status == "side_visible":
        validate_visible_l_pair(labels, keys)
    elif (any(labels[key] != "SIDE" for key in OPPOSITE)
          or keys["north"] not in OPPOSITE or OPPOSITE[keys["north"]] != keys["south"]):
        raise ValueError("Hidden barcode needs neutral opposing sides, without R/L")
    return value


def assign_targets_by_minimum_cost(value, agent_face_costs):
    """Assign robots after visual semantics using measured planning costs.

    The VLM remains responsible for barcode status and the L-face set.  This
    function only chooses the one-to-one ordering of those faces for the two
    robots.  For a hidden barcode, where L/R is intentionally unavailable, it
    chooses the least-cost opposing side pair.  No image label or barcode
    ground truth is accepted as an input.
    """
    plan = validate_staged_approach(json.loads(json.dumps(value)))
    if plan["barcode_status"] == "up":
        return plan
    if set(agent_face_costs) != {"north", "south"}:
        raise ValueError("Minimum-cost assignment requires north and south costs")
    costs = {}
    for agent in ("north", "south"):
        values = agent_face_costs[agent]
        if set(values) != set(OPPOSITE):
            raise ValueError("Each agent requires costs for all four side keys")
        costs[agent] = {key: float(values[key]) for key in OPPOSITE}
        if any(not math.isfinite(v) or v < 0 for v in costs[agent].values()):
            raise ValueError("Face assignment costs must be finite and nonnegative")

    if plan["barcode_status"] == "side_visible":
        allowed = [key for key in OPPOSITE if plan["visible_face_labels"][key] == "L"]
        if len(allowed) != 2 or OPPOSITE[allowed[0]] != allowed[1]:
            raise ValueError("VLM must identify one opposing L-face pair")
        candidates = [(key, OPPOSITE[key]) for key in allowed]
    else:
        candidates = [(key, OPPOSITE[key]) for key in OPPOSITE]

    north_key, south_key = min(
        candidates,
        key=lambda pair: (
            costs["north"][pair[0]] + costs["south"][pair[1]],
            pair,
        ),
    )
    plan["targets"] = {
        "north": {"target_key": north_key},
        "south": {"target_key": south_key},
    }
    return validate_staged_approach(plan)


def staged_approach_label(assignment, evidence):
    status = assignment["barcode_status"]
    labels = {face["visual_key"]: face["semantic_label"]
              for face in assignment["faces"].values() if face["image_label_enabled"]}
    if status == "up":
        labels = {key: "SIDE" for key in OPPOSITE} | {"TOP": "TOP"}
    result = {
        "schema": "flipboxes_vlm_approach_v3", "barcode_evidence_by_camera": evidence,
        "barcode_status": status, "requires_flip": status != "up",
        "manipulation_stage": {"down_hidden": "reveal", "side_visible": "final_flip", "up": "noop"}[status],
        "visible_face_labels": labels,
        "targets": {a: {"target_key": target["target_visual_key"]}
                    for a, target in assignment["targets"].items()},
    }
    return validate_staged_approach(result)
