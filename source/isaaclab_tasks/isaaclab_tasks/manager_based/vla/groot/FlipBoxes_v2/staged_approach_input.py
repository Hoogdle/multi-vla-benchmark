"""Versioned full/context and fixed-detail views for staged approach models."""
import json
from pathlib import Path

try:
    from .completion_vlm_input import CAMERA_ORDER, COMPLETION_VIEW_SPEC, completion_image_views
except ImportError:
    from completion_vlm_input import CAMERA_ORDER, COMPLETION_VIEW_SPEC, completion_image_views

CONFIG_NAME = 'flipboxes_staged_approach_input.json'
FULL_VIEW_SPEC = {'schema': 'four_full_approach_frames_v1', 'camera_order': list(CAMERA_ORDER)}
DETAIL_VIEW_SPEC = {**COMPLETION_VIEW_SPEC, 'schema': 'four_full_approach_frames_plus_fixed_details_v1'}
APPROACH_SOURCE_RESIZE = {'size_wh': [224, 224], 'method': 'opencv_inter_linear_letterbox',
                          'padding_rgb': [0, 0, 0], 'placement': 'center'}
DETAIL_INSTRUCTIONS = (
    '\nEach of the four cameras is shown as a full image followed by a magnified '
    'fixed crop of that same image. These are four viewpoints, not eight cameras. '
    'Use the detail to read the small barcode and its surrounding box edges. '
    'Use the full image to retain the robot wrists and world context for face assignment. '
    'Report one barcode observation per original camera.'
)


def resize_staged_approach_rgb(rgb):
    """Preserve face proportions when mapping a native capture to the square VLM input.

    The legacy initial observations were rendered natively at 224x224. Stretching
    the newer 640x480 frames changes both box-edge slopes and projected heights.
    Letterboxing keeps square pixels; padding does not invent the missing FOV.
    """
    import cv2
    import numpy as np
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) <= 0:
        raise ValueError('Approach RGB must be nonempty uint8 HxWx3')
    height, width = rgb.shape[:2]
    if (height, width) == (224, 224):
        return rgb.copy()
    scale = 224/max(height, width)
    out_width, out_height = max(1, round(width*scale)), max(1, round(height*scale))
    resized = cv2.resize(rgb, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    output = np.zeros((224, 224, 3), dtype=np.uint8)
    x, y = (224-out_width)//2, (224-out_height)//2
    output[y:y+out_height, x:x+out_width] = resized
    return output


def validate_approach_view_spec(spec=None):
    value = FULL_VIEW_SPEC if spec is None else spec
    if value not in (FULL_VIEW_SPEC, DETAIL_VIEW_SPEC):
        raise ValueError('Unknown or modified staged approach view specification')
    return dict(value)


def load_approach_view_spec(bundle):
    path = Path(bundle)/CONFIG_NAME
    provenance = Path(bundle)/'flipboxes_coordinator_training_provenance.json'
    expected = json.loads(provenance.read_text()).get('approach_view_spec') if provenance.exists() else None
    if expected is not None and not path.exists():
        raise ValueError('Trained approach view specification is missing from the model bundle')
    actual = validate_approach_view_spec(json.loads(path.read_text()) if path.exists() else None)
    if expected is not None and actual != validate_approach_view_spec(expected):
        raise ValueError('Approach view specification disagrees with training provenance')
    return actual


def approach_image_views(images, spec=None):
    spec = validate_approach_view_spec(spec)
    if set(images) != set(CAMERA_ORDER):
        raise ValueError('Approach requires exactly four camera images')
    if spec == DETAIL_VIEW_SPEC:
        return completion_image_views(images)
    return [(f'Image {i+1}: {camera}', images[camera]) for i,camera in enumerate(CAMERA_ORDER)]


def approach_model_prompt(base_prompt, spec=None):
    spec = validate_approach_view_spec(spec)
    return base_prompt.strip()+DETAIL_INSTRUCTIONS if spec == DETAIL_VIEW_SPEC else base_prompt
