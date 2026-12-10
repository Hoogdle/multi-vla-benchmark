"""Coordinator VLM의 학습/추론 image 전처리를 한 곳에서 정의한다.

VLM 전용 camera는 고정되어 있고 box는 station 중심에 spawn된다. 원본 224x224
frame에서는 box가 약 50x60 pixel에 불과해 작은 barcode가 Qwen visual patch 하나에
묻힐 수 있다. ``box_roi84_v1``은 simulator pose나 face label을 읽지 않고 모든
episode/camera에 동일한 고정 ROI를 적용한 뒤 224x224 JPEG로 확대한다. Qwen processor는
그 image를 448x448 token budget으로 읽어 작은 barcode가 둘 이상의 visual patch에
걸리게 한다. 저장 image 크기와 model token 해상도는 서로 다른 계약이다.

같은 함수와 JSON 계약을 dataset converter와 HTTP inference server가 함께 사용하므로
train/deploy 전처리가 달라지는 일을 막는다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


PREPROCESSING_CONFIG_NAME = "flipboxes_coordinator_image_preprocessing.json"
NO_PREPROCESSING = "none"
BOX_ROI_MODE = "box_roi84_v1"
SUPPORTED_MODES = (NO_PREPROCESSING, BOX_ROI_MODE)

# [left, top, right, bottom]은 네 고정 camera 모두에 동일하게 적용한다.
# reasoning40 전체 40 episode의 box 투영 범위는 대략 x=[85.6,137.2],
# y=[97.8,157.9]였으며, 아래 84x84 ROI는 사방에 10 pixel 이상의 여유를 둔다.
BOX_ROI_XYXY = (72, 88, 156, 172)
EXPECTED_INPUT_SIZE = (224, 224)
OUTPUT_SIZE = (224, 224)
# Qwen2.5-VL의 28-pixel spatial merge grid 배수다. 224x224 budget에서는 ROI 안의
# 작은 barcode가 사실상 visual token 하나에 묻혀 training image 1개를 top으로
# 오분류했다. 원본 simulator pose/label을 쓰지 않고 같은 RGB를 더 촘촘히 tokenize한다.
QWEN_PROCESSOR_SIZE = (448, 448)
QWEN_PROCESSOR_PIXELS = QWEN_PROCESSOR_SIZE[0] * QWEN_PROCESSOR_SIZE[1]


def preprocessing_spec(mode: str) -> dict:
    """manifest/model bundle에 기록할 재현 가능한 전처리 계약을 반환한다."""

    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported coordinator image preprocessing mode: {mode!r}")
    if mode == NO_PREPROCESSING:
        return {
            "schema": "flipboxes_coordinator_image_preprocessing_v1",
            "mode": NO_PREPROCESSING,
            "input_size_wh": list(EXPECTED_INPUT_SIZE),
            "output_size_wh": list(EXPECTED_INPUT_SIZE),
            "processor_min_pixels": QWEN_PROCESSOR_PIXELS,
            "processor_max_pixels": QWEN_PROCESSOR_PIXELS,
            "uses_simulator_pose": False,
            "uses_face_labels": False,
        }
    return {
        "schema": "flipboxes_coordinator_image_preprocessing_v1",
        "mode": BOX_ROI_MODE,
        "input_size_wh": list(EXPECTED_INPUT_SIZE),
        "crop_xyxy": list(BOX_ROI_XYXY),
        "output_size_wh": list(OUTPUT_SIZE),
        "processor_min_pixels": QWEN_PROCESSOR_PIXELS,
        "processor_max_pixels": QWEN_PROCESSOR_PIXELS,
        "resize": "lanczos",
        "uses_simulator_pose": False,
        "uses_face_labels": False,
    }


def validate_preprocessing_spec(value: Mapping[str, object]) -> dict:
    """임의 JSON을 허용하지 않고 현재 코드가 아는 정확한 spec만 허용한다."""

    if not isinstance(value, Mapping):
        raise TypeError("Coordinator image preprocessing spec must be a mapping")
    expected = preprocessing_spec(str(value.get("mode", "")))
    parsed = dict(value)
    if parsed != expected:
        raise ValueError(
            "Coordinator image preprocessing spec differs from the runtime contract: "
            f"expected={expected}, got={parsed}"
        )
    return expected


def preprocess_pil_image(image, spec: Mapping[str, object]):
    """PIL RGB image에 spec을 적용한다. 입력 객체를 직접 수정하지 않는다."""

    from PIL import Image

    parsed = validate_preprocessing_spec(spec)
    rgb = image.convert("RGB")
    if tuple(rgb.size) != EXPECTED_INPUT_SIZE:
        raise ValueError(
            f"Coordinator image must be {EXPECTED_INPUT_SIZE}, got {tuple(rgb.size)}"
        )
    if parsed["mode"] == NO_PREPROCESSING:
        return rgb.copy()
    return rgb.crop(BOX_ROI_XYXY).resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)


def load_preprocessing_spec(bundle: Path) -> dict:
    """model bundle의 spec을 읽는다. 옛 adapter는 호환을 위해 ``none``이다."""

    path = Path(bundle) / PREPROCESSING_CONFIG_NAME
    if not path.is_file():
        return preprocessing_spec(NO_PREPROCESSING)
    return validate_preprocessing_spec(json.loads(path.read_text(encoding="utf-8")))
