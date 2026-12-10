#!/usr/bin/env python3
"""coordinator 중간 JSONL을 공식 Qwen-VL multi-image SFT JSON으로 변환한다.

``export_coordinator_vlm_dataset.py``가 만든 원본 RGB와 정답 JSON을 재사용한다.
새 simulation trajectory를 만들거나 한 event를 demonstration으로 다시 세지 않는다.
현재 coordinator는 최초 ``plan_approach``만 학습한다. READY=(1,1) 뒤의 flip
문장은 검증된 approach semantics에서 결정적으로 compile되므로 두 번째 Qwen
sample이나 새 RGB를 만들지 않는다. ``num_physical_episodes``는 항상 원본
manifest의 값(최대 50)이다.

공식 Qwen-VL trainer 계약은 다음과 같다.

* ``image`` 배열의 파일 하나마다 human prompt 안에 ``<image>``가 정확히 하나
* multi-image 순서는 camera 이름을 적은 prompt 순서와 동일
* assistant 답에는 media token 없이 strict JSON text만 포함
"""

from __future__ import annotations

import argparse
import copy
from io import BytesIO
import json
import itertools
from pathlib import Path
import tempfile

from .coordinator_image_preprocessing import (
    BOX_ROI_MODE,
    NO_PREPROCESSING,
    SUPPORTED_MODES,
    preprocess_pil_image,
    preprocessing_spec,
)
MAX_PHYSICAL_EPISODES = 50
EXPECTED_CAMERA_ORDER = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
BARCODE_EVIDENCE_VALUES = ("side_barcode", "top_barcode", "absent")


def barcode_evidence_from_record(record: dict) -> dict[str, str]:
    """원본 RGB에 실제로 보이는 barcode 위치를 camera별 supervision으로 만든다.

    이 metadata는 label 생성에만 사용된다. Qwen 입력은 계속 글자/overlay가 없는 RGB이며
    runtime에는 face ID, depth, simulator pose가 전달되지 않는다.
    """

    camera_ground_truth = record.get("image_face_ground_truth")
    if not isinstance(camera_ground_truth, dict):
        raise TypeError("Coordinator record lacks image_face_ground_truth")
    evidence = {}
    for camera in EXPECTED_CAMERA_ORDER:
        camera_record = camera_ground_truth.get(camera)
        if not isinstance(camera_record, dict):
            raise ValueError(f"Missing image ground truth for {camera}")
        faces = camera_record.get("faces")
        barcode_faces = [
            value
            for face_id, value in faces.items()
            if "BARCODE" in str(face_id)
        ] if isinstance(faces, dict) else []
        if len(barcode_faces) != 1:
            raise ValueError(f"{camera} must contain exactly one barcode physical face")
        barcode = barcode_faces[0]
        if not bool(barcode.get("visible_in_rgb")):
            evidence[camera] = "absent"
        elif barcode.get("visual_key") == "TOP":
            evidence[camera] = "top_barcode"
        else:
            evidence[camera] = "side_barcode"
    return evidence


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError(f"{path}:{line_number} must contain a JSON object")
        records.append(value)
    return records


def _camera_name_from_path(relative_path: str) -> str:
    filename = Path(relative_path).name
    matches = [name for name in EXPECTED_CAMERA_ORDER if f".{name}.jpg" in filename]
    if len(matches) != 1:
        raise ValueError(f"Could not identify one camera from image path: {relative_path}")
    return matches[0]


def _validate_images(root: Path, record: dict) -> list[str]:
    images = record.get("images")
    if not isinstance(images, list) or len(images) != len(EXPECTED_CAMERA_ORDER):
        raise ValueError(
            f"{record.get('source_name')}: expected four image paths, got {images!r}"
        )
    by_camera = {}
    for value in images:
        relative = str(value)
        camera = _camera_name_from_path(relative)
        if camera in by_camera:
            raise ValueError(f"Duplicate {camera} image in {record.get('source_name')}")
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        by_camera[camera] = relative
    if set(by_camera) != set(EXPECTED_CAMERA_ORDER):
        raise ValueError(f"Camera set mismatch: {sorted(by_camera)}")
    return [by_camera[name] for name in EXPECTED_CAMERA_ORDER]


def _human_prompt(record: dict) -> str:
    event = record.get("event")
    # Runtime Qwen server도 camera 이름 text 뒤에 해당 image content를 넣는다.
    # 학습/추론 순서를 동일하게 해야 네 compass view의 의미가 뒤바뀌지 않는다.
    media = "\n".join(
        f"Image {index + 1}: {camera}\n<image>"
        for index, camera in enumerate(EXPECTED_CAMERA_ORDER)
    )
    base_prompt = str(record.get("prompt", "")).strip()
    if not base_prompt:
        raise ValueError(f"{record.get('source_name')}: empty coordinator prompt")
    if event != "plan_approach":
        raise ValueError(f"Unknown coordinator event: {event!r}")
    suffix = (
        "First inspect each image independently. Before the other fields, include "
        "barcode_evidence_by_camera with exactly the four named cameras and one of "
        "side_barcode, top_barcode, or absent for each camera. Use a barcode value "
        "only when the barcode marking is visibly present in that RGB image. "
        "Return only one JSON object with schema flipboxes_vlm_approach_v2. "
        "Do not add Markdown fences or explanatory text."
    )
    return f"{media}\n\n{base_prompt}\n\n{suffix}"


def _preprocessed_images(root: Path, images: list[str], mode: str) -> list[str]:
    """같은 physical image에서 파생한 고정 ROI JPEG를 재현 가능하게 만든다."""

    if mode == NO_PREPROCESSING:
        return images
    from PIL import Image

    destination_dir = root / f"images_{mode}"
    destination_dir.mkdir(parents=True, exist_ok=True)
    result = []
    spec = preprocessing_spec(mode)
    for relative in images:
        source = root / relative
        destination = destination_dir / Path(relative).name
        with Image.open(source) as image:
            processed = preprocess_pil_image(image, spec)
        buffer = BytesIO()
        processed.save(buffer, format="JPEG", quality=95, subsampling=0)
        encoded = buffer.getvalue()
        if destination.exists():
            if destination.read_bytes() != encoded:
                raise FileExistsError(
                    f"Existing derived image differs; refusing overwrite: {destination}"
                )
        else:
            # 같은 directory 안에서 atomic rename하여 중간 JPEG를 dataset으로
            # 읽지 않게 한다.
            with tempfile.NamedTemporaryFile(
                "wb", dir=destination_dir, delete=False
            ) as handle:
                handle.write(encoded)
                temporary = Path(handle.name)
            temporary.replace(destination)
        result.append(str(destination.relative_to(root)))
    return result


def _qwen_sample(root: Path, record: dict, *, image_preprocessing: str) -> dict:
    images = _validate_images(root, record)
    images = _preprocessed_images(root, images, image_preprocessing)
    assistant = record.get("assistant_json")
    if not isinstance(assistant, dict):
        raise TypeError(f"{record.get('source_name')}: assistant_json must be an object")
    assistant = dict(assistant)
    if record.get("event") != "plan_approach":
        raise ValueError("Only plan_approach is a Qwen training event")
    assistant["barcode_evidence_by_camera"] = barcode_evidence_from_record(record)
    # compact JSON은 token 수를 줄이고 inference parser가 받는 형태와 완전히 같다.
    assistant_text = json.dumps(
        assistant, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )
    prompt = _human_prompt(record)
    if prompt.count("<image>") != len(images):
        raise RuntimeError("Qwen image-placeholder count does not match image list")
    return {
        "id": f"{int(record['episode_index']):06d}.{record['event']}",
        "image": images,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": assistant_text},
        ],
        # 공식 loader는 모르는 key를 무시한다. 아래 두 값은 split/audit에서 같은
        # physical trajectory의 두 event를 구분하는 provenance다.
        "physical_episode_index": int(record["episode_index"]),
        "event": str(record["event"]),
    }


def _balance_approach_samples(
    samples: list[dict], records: list[dict]
) -> tuple[list[dict], dict[str, int], dict[str, int]]:
    """새 episode 없이 barcode status별 SFT sampling 횟수만 균형화한다."""

    if len(samples) != len(records):
        raise ValueError("Approach samples/records must have equal length")
    grouped: dict[str, list[dict]] = {}
    for sample, record in zip(samples, records, strict=True):
        status = str(record.get("assistant_json", {}).get("barcode_status", ""))
        if status not in {"side_visible", "down_hidden", "up"}:
            raise ValueError(f"Invalid approach barcode status: {status!r}")
        grouped.setdefault(status, []).append(sample)
    if set(grouped) != {"side_visible", "down_hidden", "up"}:
        raise ValueError(f"Cannot balance missing barcode class: {sorted(grouped)}")
    before = {status: len(values) for status, values in grouped.items()}
    target = max(before.values())
    balanced = list(samples)
    for status in ("side_visible", "down_hidden", "up"):
        values = grouped[status]
        for repeat_index in range(target - len(values)):
            source = values[repeat_index % len(values)]
            duplicate = copy.deepcopy(source)
            duplicate["sampling_repeat_of"] = source["id"]
            duplicate["id"] = (
                f"{source['id']}.balance_{status}_{repeat_index:03d}"
            )
            balanced.append(duplicate)
    after = {status: target for status in grouped}
    return balanced, before, after


def _augment_camera_orders(samples: list[dict]) -> list[dict]:
    """Permute image/name pairs together; preserve all physical labels and RGB.

    Only the presentation order changes. No world-frame rotation, synthesized
    view, new physical episode, or evaluation image is introduced.
    """
    canonical_prefix = "\n".join(
        f"Image {i + 1}: {name}\n<image>" for i, name in enumerate(EXPECTED_CAMERA_ORDER)
    )
    augmented = []
    for sample in samples:
        human = sample["conversations"][0]["value"]
        if not human.startswith(canonical_prefix + "\n\n"):
            raise ValueError("Camera augmentation requires the canonical labeled image prefix")
        for order in itertools.permutations(range(4)):
            variant = copy.deepcopy(sample)
            variant["id"] += ".camera_order_" + "".join(map(str, order))
            variant["image"] = [sample["image"][i] for i in order]
            variant["camera_order"] = [EXPECTED_CAMERA_ORDER[i] for i in order]
            prefix = "\n".join(
                f"Image {i + 1}: {name}\n<image>" for i, name in enumerate(variant["camera_order"])
            )
            variant["conversations"][0]["value"] = prefix + human[len(canonical_prefix):]
            augmented.append(variant)
    return augmented


def convert(
    input_dir: Path,
    output_json: Path,
    output_manifest: Path,
    *,
    image_preprocessing: str = NO_PREPROCESSING,
    balance_barcode_status: bool = False,
    augment_camera_order: bool = False,
) -> dict:
    input_dir = input_dir.expanduser().resolve()
    source_manifest_path = input_dir / "manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(source_manifest_path)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("schema") != "flipboxes_coordinator_vlm_dataset_v4":
        raise ValueError("Coordinator dataset must use observable world visual face keys")
    visual_keys = ["NORTH", "SOUTH", "EAST", "WEST", "TOP"]
    if source_manifest.get("visual_face_key_contract") != visual_keys:
        raise ValueError("Coordinator visual face-key contract is missing or reordered")
    if source_manifest.get("physical_local_face_ids_are_model_targets") is not False:
        raise ValueError("Hidden local face IDs must not be Qwen prediction targets")
    if source_manifest.get("first_ready_role_is_image_observable") is not False:
        raise ValueError("READY arrival order must not be a Qwen image target")
    if source_manifest.get("plan_flip_runtime_call") is not False:
        raise ValueError("Coordinator dataset still declares a second Qwen call")
    physical_episodes = int(source_manifest.get("num_physical_episodes", 0))
    if not 1 <= physical_episodes <= MAX_PHYSICAL_EPISODES:
        raise ValueError(
            f"num_physical_episodes must be in [1,{MAX_PHYSICAL_EPISODES}], "
            f"got {physical_episodes}"
        )
    if tuple(source_manifest.get("camera_order", ())) != EXPECTED_CAMERA_ORDER:
        raise ValueError("Coordinator camera order differs from the runtime contract")

    approach = _read_jsonl(input_dir / "approach.jsonl")
    if len(approach) != physical_episodes:
        raise ValueError(
            f"Every physical episode needs one approach sample: "
            f"episodes={physical_episodes}, approach={len(approach)}"
        )
    image_spec = preprocessing_spec(image_preprocessing)
    approach_samples = [
        _qwen_sample(
            input_dir, record, image_preprocessing=image_preprocessing
        )
        for record in approach
    ]
    barcode_counts_before = {
        status: sum(
            record["assistant_json"]["barcode_status"] == status
            for record in approach
        )
        for status in ("side_visible", "down_hidden", "up")
    }
    barcode_counts_after = dict(barcode_counts_before)
    if balance_barcode_status:
        approach_samples, barcode_counts_before, barcode_counts_after = (
            _balance_approach_samples(approach_samples, approach)
        )
    samples = list(approach_samples)
    if augment_camera_order:
        samples = _augment_camera_orders(samples)
        barcode_counts_after = {key: value * 24 for key, value in barcode_counts_after.items()}
    ids = [sample["id"] for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Qwen sample IDs are not unique")

    output_json = output_json.expanduser().resolve()
    output_manifest = output_manifest.expanduser().resolve()
    if output_json.exists() or output_manifest.exists():
        raise FileExistsError(
            f"Refusing to overwrite Qwen artifacts: {output_json}, {output_manifest}"
        )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "flipboxes_qwen_vlm_sft_v2",
        "source": str(input_dir),
        "num_physical_episodes": physical_episodes,
        "max_physical_demonstrations": MAX_PHYSICAL_EPISODES,
        "num_approach_samples": len(approach),
        "num_approach_training_instances": len(samples),
        "num_flip_samples": 0,
        "num_sft_samples": len(samples),
        "barcode_status_unique_episode_counts": barcode_counts_before,
        "barcode_status_training_instance_counts": barcode_counts_after,
        "class_balancing_repeats_are_new_demonstrations": False,
        "camera_order": list(EXPECTED_CAMERA_ORDER),
        "camera_order_augmentation": "all_24_named_permutations" if augment_camera_order else "none",
        "visual_face_key_contract": visual_keys,
        "physical_local_face_ids_are_model_targets": False,
        "first_ready_role_is_image_observable": False,
        "sample_count_is_not_demonstration_count": True,
        "plan_flip_runtime_call": False,
        "flip_language_source": "deterministic compiler from validated approach plan after READY=(1,1)",
        "annotation_json": str(output_json),
        "data_path": str(input_dir),
        "image_preprocessing": image_spec,
        "barcode_evidence_supervision": {
            "camera_order": list(EXPECTED_CAMERA_ORDER),
            "allowed_values": list(BARCODE_EVIDENCE_VALUES),
            "input_contains_label_overlay": False,
        },
    }
    # 같은 filesystem 안에서 temporary file을 rename해 중간 JSON을 완성본으로
    # 오인하지 않게 한다.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_json.parent, delete=False
    ) as handle:
        json.dump(samples, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary_json = Path(handle.name)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_manifest.parent, delete=False
    ) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary_manifest = Path(handle.name)
    try:
        temporary_json.replace(output_json)
        temporary_manifest.replace(output_manifest)
    except Exception:
        temporary_json.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
        raise
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--output_manifest", type=Path, required=True)
    parser.add_argument("--augment_camera_order", action="store_true",
                        help="Present each training sample in all 24 orders with camera names kept attached to RGB.")
    parser.add_argument(
        "--image_preprocessing",
        choices=SUPPORTED_MODES,
        default=NO_PREPROCESSING,
        help=(
            f"{BOX_ROI_MODE}: 모든 고정 camera에 같은 84x84 box ROI를 적용하고 "
            "224x224로 확대한다. 새 physical demonstration은 만들지 않는다."
        ),
    )
    parser.add_argument(
        "--balance_barcode_status",
        action="store_true",
        help=(
            "side/down/up의 approach sampling 횟수를 가장 큰 class에 맞춘다. "
            "같은 RGB/episode를 loss에서 반복할 뿐 physical data 수는 늘지 않는다."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = convert(
        args.input_dir,
        args.output_json,
        args.output_manifest,
        image_preprocessing=args.image_preprocessing,
        balance_barcode_status=args.balance_barcode_status,
        augment_camera_order=args.augment_camera_order,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
