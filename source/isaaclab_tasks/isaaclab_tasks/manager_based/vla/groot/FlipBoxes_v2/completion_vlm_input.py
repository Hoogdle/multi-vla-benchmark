"""Shared image expansion and prompt for completion training and inference."""
import json

CAMERA_ORDER = ("vlm_northeast_camera", "vlm_northwest_camera",
                "vlm_southeast_camera", "vlm_southwest_camera")
COMPLETION_VIEW_SPEC = {
    "schema": "four_full_frames_plus_fixed_station_details_v1",
    "camera_order": list(CAMERA_ORDER), "order": "full_then_detail_per_camera",
    "crop_xyxy_reference_224": [72, 88, 156, 172], "detail_size_wh": [448, 448],
    "resize": "lanczos", "uses_simulator_pose": False,
}


def completion_model_prompt(payload):
    prompt = str(payload.get("prompt", "")).strip()
    schema = payload.get("response_schema")
    if payload.get("event") != "plan_completion" or not prompt or not isinstance(schema, dict):
        raise ValueError("Completion prompt requires its event, prompt and schema")
    return (prompt + "\nReturn only one JSON object with exactly these fields and types: "
            + json.dumps(schema)
            + '\nInclude the literal field "schema":"flipboxes_completion_v1". '
            'Inspect the visual conditions independently before deciding task_complete. '
            'If ANY visual condition is false or uncertain, task_complete MUST be false '
            'and button_agent and hold_agent MUST both be null. '
            'Do not add Markdown fences or explanatory text.')


def completion_image_views(images):
    """Eight ordered PIL views; crop bounds never depend on scene labels/pose."""
    from PIL import Image
    if set(images) != set(CAMERA_ORDER):
        raise ValueError("Completion requires exactly four named RGB views")
    result = []
    for index, name in enumerate(CAMERA_ORDER, 1):
        image = images[name]
        if image.mode != "RGB":
            raise ValueError("Completion input must be RGB")
        width, height = image.size
        bounds = tuple(round(value * (width if axis % 2 == 0 else height) / 224)
                       for axis, value in enumerate(COMPLETION_VIEW_SPEC["crop_xyxy_reference_224"]))
        detail = image.crop(bounds).resize(tuple(COMPLETION_VIEW_SPEC["detail_size_wh"]), Image.Resampling.LANCZOS)
        result.extend(((f"Image {index}: {name}", image),
                       (f"Detail from the same {name} image (fixed station crop)", detail)))
    return result
