#!/usr/bin/env python3
"""FlipBoxes reasoning raw dataset의 면·READY·contact 시간축을 엄격히 감사한다.

영상 학습 포맷으로 변환하기 전에 ``flip_demo_*.pt``만 읽는다. 단순히 key 존재만
확인하지 않고, 각 성공 episode에서 다음 불변조건을 검사한다.

* world bottom 한 면만 image label에서 제외되고 나머지 다섯 면은 label 대상이다.
* flip episode의 두 L면이 north/south에 정확히 하나씩 배정된다.
* memory는 ``memory_t -> READY_t -> memory_(t+1)`` 순서로만 latch된다.
* 모든 flip episode에 00과 11이 있고, 11 전에는 contact가 시작되지 않는다.
* 비대칭 pose에서 자연스럽게 생긴 10/01 구간에는 먼저 도착한 arm이 정지한다.
  대칭 pose의 00->11도 정상이며 episode별 최소 대기 길이를 강제하지 않는다.

이 검사는 VLA 성능 평가가 아니다. teacher가 reasoning/communication supervision을
실제로 만들었는지 증명하는 dataset 입구 검사다.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


AGENTS = ("north", "south")
CAMERAS = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
VISIBLE_FACE_KEYS = {"NORTH", "SOUTH", "EAST", "WEST", "TOP"}
FACE_IDS = {
    "POS_X",
    "NEG_X",
    "POS_Y_BARCODE",
    "NEG_Y_OPPOSITE",
    "POS_Z",
    "NEG_Z",
}
BARCODE_FACE_ID = "POS_Y_BARCODE"
BARCODE_OPPOSITE_FACE_ID = "NEG_Y_OPPOSITE"
OPPOSITE_FACE_ID = {
    "POS_X": "NEG_X",
    "NEG_X": "POS_X",
    BARCODE_FACE_ID: BARCODE_OPPOSITE_FACE_ID,
    BARCODE_OPPOSITE_FACE_ID: BARCODE_FACE_ID,
    "POS_Z": "NEG_Z",
    "NEG_Z": "POS_Z",
}
CONTACT_OR_LATER_PHASES = {
    "contact",
    "lift",
    "grasp_close",
    "grasp_lift",
    "grasp_flip",
    "grasp_release",
    "grasp_release_escape",
    "yaw_push",
    "roll_push",
    "release",
    "retract_contact",
    "secure_top",
    "clear_support",
    "set_down",
    "clear_top",
    "retreat_up",
    "replan_inside",
    "retreat_out",
    "post_settle",
    "verify",
    "return_home",
    "button_approach",
    "button_press",
    "done",
}


def validate_aggregate_role_coverage(
    episodes: list[dict], *, require_both_first_arrival_roles: bool = True
) -> dict[str, int]:
    """전체 flip dataset에 north-first와 south-first가 모두 있는지 검증한다."""

    aggregate = {
        key: sum(int(episode["memory_frame_counts"][key]) for episode in episodes)
        for key in ("00", "10", "01", "11")
    }
    if require_both_first_arrival_roles and any(
        episode["requires_flip"] for episode in episodes
    ) and (
        aggregate["10"] == 0 or aggregate["01"] == 0
    ):
        raise RuntimeError(
            "Reasoning dataset must contain both north-first (10) and south-first "
            f"(01) peer-wait trajectories; got {aggregate}"
        )
    return aggregate


def validate_unique_episode_seeds(episodes: list[dict]) -> list[int]:
    """물리 episode마다 서로 다른 spawn seed를 사용했는지 검증한다."""

    seeds = [int(episode["seed"]) for episode in episodes]
    duplicates = sorted({seed for seed in seeds if seeds.count(seed) > 1})
    if duplicates:
        raise RuntimeError(
            "Reasoning dataset contains duplicate physical spawn seeds: "
            f"{duplicates}"
        )
    return seeds


def _vector(value, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite shape ({size},), got {array.shape}")
    return array


def _bit_key(value, *, name: str) -> tuple[str, np.ndarray]:
    array = _vector(value, name=name, size=2)
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{name} must lie in [0,1], got {array}")
    bits = (array >= 0.5).astype(np.int64)
    return "".join(str(int(bit)) for bit in bits), bits


def _validate_face_assignment(assignment: dict, *, source: str) -> dict:
    if assignment.get("schema") != "flipboxes_face_assignment_v5":
        raise ValueError(f"{source}: missing flipboxes_face_assignment_v5 metadata")
    faces = assignment.get("faces")
    if not isinstance(faces, dict) or set(faces) != FACE_IDS:
        raise ValueError(f"{source}: face assignment must contain six physical faces")
    enabled = [
        face_id
        for face_id, face in faces.items()
        if isinstance(face, dict) and face.get("image_label_enabled") is True
    ]
    excluded = [
        face_id
        for face_id, face in faces.items()
        if isinstance(face, dict) and face.get("image_label_enabled") is False
    ]
    bottom = assignment.get("face_semantics", {}).get("excluded_bottom")
    if len(enabled) != 5 or excluded != [bottom]:
        raise ValueError(
            f"{source}: exactly five faces must be image-labeled and only bottom excluded; "
            f"enabled={enabled}, excluded={excluded}, bottom={bottom}"
        )
    visual_keys = [faces[face_id].get("visual_key") for face_id in enabled]
    if set(visual_keys) != VISIBLE_FACE_KEYS or len(set(visual_keys)) != 5:
        raise ValueError(
            f"{source}: visible faces need unique world visual keys; got {visual_keys}"
        )
    if faces[bottom].get("visual_key") != "BOTTOM":
        raise ValueError(f"{source}: excluded bottom face must use visual key BOTTOM")
    top = assignment.get("face_semantics", {}).get("TOP")
    if top not in FACE_IDS or bottom not in FACE_IDS or OPPOSITE_FACE_ID[top] != bottom:
        raise ValueError(f"{source}: TOP and excluded bottom must be opposite faces")

    distance_matrix = assignment.get("agent_face_distances_m")
    if not isinstance(distance_matrix, dict) or set(distance_matrix) != set(AGENTS):
        raise ValueError(f"{source}: missing north/south agent-face distance matrix")
    parsed_distances: dict[str, dict[str, float]] = {}
    for agent in AGENTS:
        values = distance_matrix[agent]
        if not isinstance(values, dict) or set(values) != FACE_IDS:
            raise ValueError(f"{source}: {agent} distance matrix must contain six faces")
        parsed = {face_id: float(values[face_id]) for face_id in FACE_IDS}
        if any(not math.isfinite(value) or value < 0.0 for value in parsed.values()):
            raise ValueError(f"{source}: invalid {agent} face distance matrix")
        parsed_distances[agent] = parsed

    requires_flip = assignment.get("requires_flip")
    if type(requires_flip) is not bool:
        raise ValueError(f"{source}: requires_flip must be a JSON boolean")
    targets = assignment.get("targets", {})
    if not requires_flip:
        if (
            assignment.get("barcode_status") != "up"
            or assignment.get("first_ready_agent") is not None
            or targets
            or set(assignment.get("face_semantics", {}).get("R", ()))
            != {BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID}
        ):
            raise ValueError(f"{source}: barcode-up no-op must have no agent targets")
        return {
            "requires_flip": False,
            "first_ready_agent": None,
            "targets": {},
            "visual_targets": {},
            "assignment_cost_m": None,
            "alternate_assignment_cost_m": None,
            "assignment_cost_margin_m": None,
            "agent_closest_l_margin_m": {},
            "face_label_rule_reverified": True,
            "minimum_cost_l_assignment_reverified": True,
        }

    if assignment.get("first_ready_agent") is not None:
        raise ValueError(
            f"{source}: first_ready_agent must be null; actual arrival is runtime-emergent"
        )

    semantics = assignment.get("face_semantics", {})
    r_faces = tuple(semantics.get("R", ()))
    l_faces = tuple(semantics.get("L", ()))
    if (
        len(r_faces) != 2
        or len(l_faces) != 2
        or any(face_id not in FACE_IDS for face_id in (*r_faces, *l_faces))
        or OPPOSITE_FACE_ID[r_faces[0]] != r_faces[1]
        or OPPOSITE_FACE_ID[l_faces[0]] != l_faces[1]
        or set(r_faces) & set(l_faces)
    ):
        raise ValueError(f"{source}: expected disjoint R-pair and L-pair")
    side_faces = FACE_IDS - {top, bottom}
    if set(r_faces) | set(l_faces) != side_faces:
        raise ValueError(f"{source}: R/L pairs must partition the four world-side faces")
    barcode_status = assignment.get("barcode_status")
    if barcode_status == "side_visible":
        if set(r_faces) != {BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID}:
            raise ValueError(f"{source}: visible barcode and its opposite must be R")
    elif barcode_status == "down_hidden":
        if bottom != BARCODE_FACE_ID:
            raise ValueError(f"{source}: down-hidden barcode face must be world bottom")
        north_nearest_side = min(
            side_faces,
            key=lambda face_id: (parsed_distances["north"][face_id], face_id),
        )
        expected_r = {north_nearest_side, OPPOSITE_FACE_ID[north_nearest_side]}
        if set(r_faces) != expected_r:
            raise ValueError(
                f"{source}: down-hidden R pair must start at north-nearest side; "
                f"expected={sorted(expected_r)}, got={sorted(r_faces)}"
            )
    else:
        raise ValueError(f"{source}: invalid flip barcode status {barcode_status!r}")
    for face_id in side_faces:
        expected_semantic = "R" if face_id in r_faces else "L"
        if faces[face_id].get("semantic_label") != expected_semantic:
            raise ValueError(
                f"{source}: {face_id} semantic label does not match {expected_semantic}"
            )
    if not isinstance(targets, dict) or set(targets) != set(AGENTS):
        raise ValueError(f"{source}: targets must contain exactly north/south")
    selected = [targets[agent].get("target_face_id") for agent in AGENTS]
    if set(selected) != set(l_faces) or selected[0] == selected[1]:
        raise ValueError(
            f"{source}: agents must receive the two L faces exactly once; "
            f"L={l_faces}, selected={selected}"
        )
    selected_visual = [targets[agent].get("target_visual_key") for agent in AGENTS]
    expected_visual = {faces[face_id]["visual_key"] for face_id in l_faces}
    if set(selected_visual) != expected_visual or len(set(selected_visual)) != 2:
        raise ValueError(
            f"{source}: agents must receive the two visual L keys exactly once; "
            f"expected={sorted(expected_visual)}, selected={selected_visual}"
        )
    for agent in AGENTS:
        expected_role = "dynamic_ready_sync"
        if targets[agent].get("coordination_role") != expected_role:
            raise ValueError(
                f"{source}: {agent} coordination role must be {expected_role}"
            )
        instructions = targets[agent].get("instructions")
        if not isinstance(instructions, dict) or set(instructions) != {"approach", "flip"}:
            raise ValueError(f"{source}: {agent} needs separate approach/flip instructions")
        if any(not str(instructions[stage]).strip() for stage in ("approach", "flip")):
            raise ValueError(f"{source}: {agent} instruction is empty")
    distance_sum = sum(float(targets[agent]["distance_m"]) for agent in AGENTS)
    for agent in AGENTS:
        target_face_id = targets[agent]["target_face_id"]
        expected_distance = parsed_distances[agent][target_face_id]
        if not math.isclose(
            float(targets[agent]["distance_m"]),
            expected_distance,
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError(
                f"{source}: {agent} target distance does not match stored distance matrix"
            )
    first_l, second_l = l_faces
    direct = (
        parsed_distances["north"][first_l]
        + parsed_distances["south"][second_l]
    )
    swapped = (
        parsed_distances["north"][second_l]
        + parsed_distances["south"][first_l]
    )
    if not math.isclose(
        distance_sum,
        float(assignment["assignment_cost_m"]),
        rel_tol=0.0,
        abs_tol=1.0e-6,
    ):
        raise ValueError(f"{source}: assignment cost does not equal selected target distances")
    if not math.isclose(
        float(assignment["assignment_cost_m"]),
        min(direct, swapped),
        rel_tol=0.0,
        abs_tol=1.0e-6,
    ):
        raise ValueError(f"{source}: agents were not assigned the minimum-cost L-face pairing")
    selected_cost = float(assignment["assignment_cost_m"])
    alternate_cost = max(direct, swapped)
    closest_l_margins = {}
    for agent in AGENTS:
        selected_face = targets[agent]["target_face_id"]
        other_face = next(face_id for face_id in l_faces if face_id != selected_face)
        closest_l_margins[agent] = (
            parsed_distances[agent][other_face]
            - parsed_distances[agent][selected_face]
        )
    return {
        "requires_flip": True,
        "first_ready_agent": None,
        "targets": dict(zip(AGENTS, selected, strict=True)),
        "visual_targets": dict(zip(AGENTS, selected_visual, strict=True)),
        "assignment_cost_m": selected_cost,
        "alternate_assignment_cost_m": alternate_cost,
        "assignment_cost_margin_m": alternate_cost - selected_cost,
        "agent_closest_l_margin_m": closest_l_margins,
        "face_label_rule_reverified": True,
        "minimum_cost_l_assignment_reverified": True,
    }


def _validate_camera_face_labels(
    *, source: str, steps: list[dict], assignment: dict, requires_flip: bool
) -> dict:
    """대표 RGB의 polygon label이 다섯 enabled face를 실제로 덮는지 검사한다."""

    expected_faces = {
        face_id
        for face_id, face in assignment["faces"].items()
        if face.get("image_label_enabled") is True
    }
    # Qwen is called exactly once, before approach. READY=(1,1) activates a
    # deterministic language compiler and must not create a second RGB event.
    expected_events = {"approach"}
    labeled_steps = [
        step for step in steps if step.get("camera_face_labels_event") is not None
    ]
    event_steps = {step.get("camera_face_labels_event"): step for step in labeled_steps}
    if len(event_steps) != len(labeled_steps):
        raise ValueError(f"{source}: duplicate camera-face projection event")
    if set(event_steps) != expected_events:
        raise ValueError(
            f"{source}: camera-face events={sorted(event_steps)}, "
            f"expected={sorted(expected_events)}"
        )
    event_reports = {}
    for event, step in event_steps.items():
        cameras = step.get("camera_face_labels")
        if not isinstance(cameras, dict) or set(cameras) != set(CAMERAS):
            raise ValueError(f"{source}: {event} must contain four camera label records")
        images = step.get("coordinator_camera_images")
        if not isinstance(images, dict) or set(images) != set(CAMERAS):
            raise ValueError(
                f"{source}: {event} must contain the four dedicated coordinator RGB images"
            )
        visible_union = set()
        camera_reports = {}
        for camera_name, camera in cameras.items():
            width = int(camera.get("image_width", 0))
            height = int(camera.get("image_height", 0))
            faces = camera.get("faces")
            if width <= 0 or height <= 0 or not isinstance(faces, dict):
                raise ValueError(f"{source}: malformed camera labels for {camera_name}")
            image = images[camera_name]
            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().numpy()
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.shape != (height, width, 3):
                raise ValueError(
                    f"{source}: {event}/{camera_name} RGB must be uint8 "
                    f"({height},{width},3), got {image.shape}/{image.dtype}"
                )
            if set(faces) != set(assignment["faces"]):
                raise ValueError(f"{source}: {camera_name} does not contain six face records")
            rgb_visible_faces = []
            visible_fractions = {}
            for face_id, face in faces.items():
                if bool(face.get("image_label_enabled")) != (face_id in expected_faces):
                    raise ValueError(f"{source}: {camera_name}/{face_id} enabled flag mismatch")
                if face.get("visual_key") != assignment["faces"][face_id].get("visual_key"):
                    raise ValueError(
                        f"{source}: {camera_name}/{face_id} visual key mismatch"
                    )
                visible_in_camera = face.get("visible_in_camera")
                visible_in_rgb = face.get("visible_in_rgb")
                if type(visible_in_camera) is not bool or type(visible_in_rgb) is not bool:
                    raise ValueError(
                        f"{source}: {camera_name}/{face_id} lacks boolean RGB visibility"
                    )
                if not visible_in_camera:
                    if visible_in_rgb:
                        raise ValueError(
                            f"{source}: {camera_name}/{face_id} cannot be RGB-visible "
                            "without a geometric polygon"
                        )
                    continue
                polygon = np.asarray(face.get("clipped_polygon_uv"), dtype=np.float64)
                if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
                    raise ValueError(f"{source}: invalid visible polygon {camera_name}/{face_id}")
                if not np.isfinite(polygon).all():
                    raise ValueError(f"{source}: non-finite polygon {camera_name}/{face_id}")
                if (
                    np.any(polygon[:, 0] < -1.0e-6)
                    or np.any(polygon[:, 0] > width - 1 + 1.0e-6)
                    or np.any(polygon[:, 1] < -1.0e-6)
                    or np.any(polygon[:, 1] > height - 1 + 1.0e-6)
                ):
                    raise ValueError(f"{source}: clipped polygon is outside {camera_name}")
                geometric_pixels = int(face.get("geometric_polygon_pixel_count", -1))
                visible_pixels = int(face.get("depth_visible_pixel_count", -1))
                visible_fraction = float(face.get("depth_visible_pixel_fraction", -1.0))
                if (
                    face.get("depth_occlusion_checked") is not True
                    or geometric_pixels <= 0
                    or not 0 <= visible_pixels <= geometric_pixels
                    or not 0.0 <= visible_fraction <= 1.0
                    or not math.isclose(
                        visible_fraction,
                        visible_pixels / geometric_pixels,
                        rel_tol=0.0,
                        abs_tol=1.0e-6,
                    )
                ):
                    raise ValueError(
                        f"{source}: malformed depth visibility {camera_name}/{face_id}"
                    )
                expected_rgb_visible = visible_pixels >= 64 and visible_fraction >= 0.25
                if visible_in_rgb != expected_rgb_visible:
                    raise ValueError(
                        f"{source}: inconsistent RGB visibility {camera_name}/{face_id}"
                    )
                if visible_in_rgb:
                    visible_union.add(face_id)
                    rgb_visible_faces.append(face_id)
                    visible_fractions[face_id] = visible_fraction
            camera_reports[camera_name] = {
                "rgb_visible_faces": sorted(rgb_visible_faces),
                "depth_visible_pixel_fractions": {
                    face_id: visible_fractions[face_id]
                    for face_id in sorted(visible_fractions)
                },
            }
        missing = expected_faces - visible_union
        if missing:
            raise ValueError(
                f"{source}: {event} four-camera union cannot see labeled faces {sorted(missing)}"
            )
        event_reports[event] = {
            "visible_face_union": sorted(visible_union),
            "all_five_label_faces_covered": True,
            "all_four_coordinator_rgb_images_present": True,
            "per_camera_depth_visibility": camera_reports,
        }
    return event_reports


def audit_demo(
    source: str,
    demo: dict,
    *,
    max_wait_translation_m: float = 0.010,
    max_wait_rotation_deg: float = 3.0,
) -> dict:
    """한 raw episode를 검사하고 요약을 반환한다. 실패 시 즉시 예외를 낸다."""

    metadata = demo.get("metadata", {})
    if metadata.get("status") != "success":
        raise ValueError(f"{source}: only successful episodes may enter reasoning training")
    if metadata.get("contact_tool") != "pad":
        raise ValueError(
            f"{source}: reasoning demonstrations must be physical yellow-pad episodes; "
            f"contact_tool={metadata.get('contact_tool')!r}"
        )
    seed = metadata.get("seed")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"{source}: metadata seed must be a non-negative integer")
    if int(metadata.get("record_every", -1)) != 1:
        raise ValueError(f"{source}: communication audit requires record_every=1")
    schema = metadata.get("communication_schema", {})
    if schema.get("runtime_contact_gate") is not False or schema.get("latching") is not True:
        raise ValueError(f"{source}: READY must latch without a runtime contact gate")
    arrival_timing = schema.get("arrival_timing", {})
    if (
        arrival_timing.get("mode") != "emergent_equal_cartesian_speed"
        or arrival_timing.get("barcode_class_preassignment") is not False
        or int(arrival_timing.get("forced_token_delay_frames", -1)) != 0
        or not math.isclose(
            float(arrival_timing.get("forced_precontact_offset_m", -1.0)),
            0.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or arrival_timing.get("model_observation_feature") is not False
    ):
        raise ValueError(f"{source}: missing/incompatible natural READY timing schema")
    completion_button = metadata.get("completion_button", {})
    face_summary = _validate_face_assignment(
        metadata.get("face_assignment_oracle", {}), source=source
    )
    steps = demo.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{source}: episode has no steps")
    projection_schema = schema.get("image_face_projection", {})
    if projection_schema.get("schema") != "flipboxes_camera_face_labels_v3":
        raise ValueError(f"{source}: missing camera face-polygon projection schema")
    if (
        projection_schema.get("camera_set") != "dedicated_four_diagonal_overhead_views"
        or tuple(projection_schema.get("camera_names", ())) != CAMERAS
        or tuple(metadata.get("coordinator_camera_names", ())) != CAMERAS
        or set(projection_schema.get("visual_face_keys", ())) != VISIBLE_FACE_KEYS
        or not math.isclose(
            float(projection_schema.get("absolute_depth_tolerance_m", -1.0)),
            0.012,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or not math.isclose(
            float(projection_schema.get("relative_depth_tolerance", -1.0)),
            0.005,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        or projection_schema.get("minimum_depth_visible_pixel_count") != 64
        or not math.isclose(
            float(projection_schema.get("minimum_depth_visible_pixel_fraction", -1.0)),
            0.25,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    ):
        raise ValueError(f"{source}: coordinator camera contract does not match {CAMERAS}")
    projection_report = _validate_camera_face_labels(
        source=source,
        steps=steps,
        assignment=metadata["face_assignment_oracle"],
        requires_flip=face_summary["requires_flip"],
    )
    early_contact_schema = schema.get("early_contact_audit", {})
    early_contact_threshold = float(early_contact_schema.get("force_threshold_n", 0.0))
    if (
        early_contact_threshold <= 0.0
        or early_contact_schema.get("allowed_only_when_memory") != [1, 1]
        or early_contact_schema.get("runtime_action_gate") is not False
    ):
        raise ValueError(f"{source}: missing/incompatible physical early-contact audit schema")

    memory_keys: list[str] = []
    ready_keys: list[str] = []
    memories: list[np.ndarray] = []
    readies: list[np.ndarray] = []
    max_force_before_both = 0.0
    for index, step in enumerate(steps):
        memory_key, memory = _bit_key(
            step.get("communication_memory_bank"),
            name=f"{source} step {index} memory",
        )
        ready_key, ready = _bit_key(
            step.get("communication_ready_tokens"),
            name=f"{source} step {index} READY",
        )
        memory_keys.append(memory_key)
        ready_keys.append(ready_key)
        memories.append(memory)
        readies.append(ready)
        contact_forces = _vector(
            step.get("pad_box_contact_forces_n"),
            name=f"{source} step {index} pad contact forces",
            size=2,
        )
        if np.any(contact_forces < 0.0):
            raise ValueError(f"{source} step {index}: contact force magnitude is negative")
        if memory_key != "11":
            max_force_before_both = max(max_force_before_both, float(contact_forces.max()))
            if np.any(contact_forces >= early_contact_threshold):
                raise ValueError(
                    f"{source} step {index}: physical early contact before memory 11; "
                    f"forces={contact_forces.tolist()}, threshold={early_contact_threshold}"
                )
        if index:
            expected = np.maximum(memories[index - 1], readies[index - 1])
            if not np.array_equal(memory, expected):
                raise ValueError(
                    f"{source} step {index}: broken causal latch; "
                    f"expected={expected.tolist()}, actual={memory.tolist()}"
                )

    counts = {key: memory_keys.count(key) for key in ("00", "10", "01", "11")}
    ready_action_counts = {
        key: ready_keys.count(key) for key in ("00", "10", "01", "11")
    }
    longest_single_ready_run = 0
    current_single_ready_run = 0
    for key in memory_keys:
        if key in {"10", "01"}:
            current_single_ready_run += 1
            longest_single_ready_run = max(
                longest_single_ready_run, current_single_ready_run
            )
        else:
            current_single_ready_run = 0
    if face_summary["requires_flip"]:
        if counts["00"] == 0 or counts["11"] == 0:
            raise ValueError(
                f"{source}: flip episode needs both 00 and 11 supervision; counts={counts}"
            )
        if (
            completion_button.get("required_after_physical_flip") is not True
            or completion_button.get("pressing_agent") != "south"
            or completion_button.get("success_requires_button_press") is not True
            or float(completion_button.get("measured_press_depth_m_at_terminal", 0.0))
            < float(completion_button.get("required_press_depth_m", math.inf))
        ):
            raise ValueError(f"{source}: successful flip lacks a physical south-button press")
        first_both = memory_keys.index("11")
        contact_before_both = [
            index
            for index, step in enumerate(steps[:first_both])
            if str(step.get("phase", "")).lower() in CONTACT_OR_LATER_PHASES
        ]
        if contact_before_both:
            raise ValueError(
                f"{source}: contact phase began before memory 11 at step {contact_before_both[0]}"
            )

        single_indices = [
            index for index, key in enumerate(memory_keys[: first_both + 1]) if key in {"10", "01"}
        ]
        single_keys = {memory_keys[index] for index in single_indices}
        if len(single_keys) > 1:
            raise ValueError(f"{source}: first READY identity changed before memory 11")
        single_key = next(iter(single_keys)) if single_keys else None
        first_agent = (
            "north" if single_key == "10" else "south" if single_key == "01" else None
        )
        delayed_agent = (
            "south" if first_agent == "north" else "north" if first_agent == "south" else None
        )
        controlled_positions = {agent: [] for agent in AGENTS}
        for index in single_indices:
            value = steps[index].get("agent_controlled_positions_w")
            if not isinstance(value, dict) or set(value) != set(AGENTS):
                raise ValueError(
                    f"{source} step {index}: missing controlled positions for natural READY wait"
                )
            for agent in AGENTS:
                controlled_positions[agent].append(
                    _vector(
                        value[agent],
                        name=f"{source} step {index} {agent} controlled position",
                        size=3,
                    )
                )
        if first_agent is not None:
            first_origin = controlled_positions[first_agent][0]
            first_wait_motion = max(
                float(np.linalg.norm(position - first_origin))
                for position in controlled_positions[first_agent]
            )
            delayed_wait_progress = float(
                np.linalg.norm(
                    controlled_positions[delayed_agent][-1]
                    - controlled_positions[delayed_agent][0]
                )
            )
            if first_wait_motion > 0.020:
                raise ValueError(
                    f"{source}: READY arm moved {first_wait_motion:.6f} m while waiting; "
                    "limit=0.020000 m"
                )
        else:
            first_wait_motion = 0.0
            delayed_wait_progress = 0.0
        if single_indices:
            centers = [
                _vector(steps[index].get("box_center_w"), name=f"{source} box center", size=3)
                for index in single_indices
            ]
            normals = [
                _vector(
                    steps[index].get("barcode_normal_w"),
                    name=f"{source} barcode normal",
                    size=3,
                )
                for index in single_indices
            ]
            origin_center = centers[0]
            origin_normal = normals[0] / np.linalg.norm(normals[0])
            max_translation = max(float(np.linalg.norm(center - origin_center)) for center in centers)
            max_rotation = max(
                math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                np.dot(origin_normal, normal / np.linalg.norm(normal)),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
                for normal in normals
            )
        else:
            max_translation = 0.0
            max_rotation = 0.0
        if max_translation > max_wait_translation_m or max_rotation > max_wait_rotation_deg:
            raise ValueError(
                f"{source}: box moved during single-ready waiting; "
                f"translation={max_translation:.6f}m, rotation={max_rotation:.3f}deg"
            )
    else:
        first_both = None
        max_translation = 0.0
        max_rotation = 0.0
        first_agent = None
        delayed_agent = None
        first_wait_motion = 0.0
        delayed_wait_progress = 0.0
        # Barcode-up은 두 agent가 approach/contact를 전혀 하지 않는 명시적인
        # no-op episode다. 따라서 shared bank뿐 아니라 현재 step에서 publish할
        # READY action도 전체 frame에서 00이어야 한다. 과거 VERIFY 한 frame의
        # 가짜 11 label처럼 observation memory에는 아직 반영되지 않은 오류도
        # 여기서 converter보다 먼저 차단한다.
        expected_no_op_counts = {
            "00": len(steps),
            "10": 0,
            "01": 0,
            "11": 0,
        }
        if counts != expected_no_op_counts:
            raise ValueError(
                f"{source}: barcode-up no-op memory must remain 00; counts={counts}"
            )
        if ready_action_counts != expected_no_op_counts:
            raise ValueError(
                f"{source}: barcode-up no-op READY action must remain 00; "
                f"counts={ready_action_counts}"
            )
        if completion_button.get("success_requires_button_press") is not False:
            raise ValueError(f"{source}: barcode-up no-op must not require button press")

    return {
        "source": source,
        "seed": seed,
        "contact_tool": "pad",
        "frames": len(steps),
        "barcode_status": metadata["face_assignment_oracle"]["barcode_status"],
        "requires_flip": face_summary["requires_flip"],
        "targets": face_summary["targets"],
        "visual_targets": face_summary["visual_targets"],
        "assignment_cost_m": face_summary["assignment_cost_m"],
        "alternate_assignment_cost_m": face_summary[
            "alternate_assignment_cost_m"
        ],
        "assignment_cost_margin_m": face_summary["assignment_cost_margin_m"],
        "agent_closest_l_margin_m": face_summary["agent_closest_l_margin_m"],
        "face_label_rule_reverified": face_summary["face_label_rule_reverified"],
        "minimum_cost_l_assignment_reverified": face_summary[
            "minimum_cost_l_assignment_reverified"
        ],
        "camera_face_projection_events": projection_report,
        "memory_frame_counts": counts,
        "ready_action_frame_counts": ready_action_counts,
        "first_memory_11_frame": first_both,
        "longest_single_ready_hold_frames": longest_single_ready_run,
        "natural_arrival": {
            "first_ready_agent": first_agent,
            "delayed_agent": delayed_agent,
            "first_arm_max_wait_motion_m": first_wait_motion,
            "delayed_arm_wait_progress_m": delayed_wait_progress,
        },
        "max_pad_contact_force_before_memory_11_n": max_force_before_both,
        "single_ready_wait_max_translation_m": max_translation,
        "single_ready_wait_max_rotation_deg": max_rotation,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--pattern", default="flip_demo_*.pt")
    parser.add_argument("--max_episodes", type=int, default=50)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--max_wait_translation_m", type=float, default=0.010)
    parser.add_argument("--max_wait_rotation_deg", type=float, default=3.0)
    parser.add_argument(
        "--require_both_first_arrival_roles",
        action="store_true",
        help=(
            "Require aggregate north-first memory=10 and south-first memory=01 coverage. "
            "Use this for the completed dataset, not a one-episode camera preflight."
        ),
    )
    args = parser.parse_args()
    if not 1 <= args.max_episodes <= 50:
        parser.error("--max_episodes must be in [1,50]")
    if args.max_wait_translation_m <= 0 or args.max_wait_rotation_deg <= 0:
        parser.error("wait-motion tolerances must be positive")
    return args


def main() -> None:
    args = parse_args()
    paths = sorted(args.input_dir.expanduser().resolve().glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"No dataset files matched {args.input_dir / args.pattern}")
    if len(paths) > args.max_episodes:
        raise RuntimeError(
            f"Found {len(paths)} physical episodes, exceeding requested maximum "
            f"{args.max_episodes}; do not silently truncate reasoning data"
        )
    episodes = []
    for path in paths:
        demo = torch.load(path, map_location="cpu", weights_only=False)
        episodes.append(
            audit_demo(
                path.name,
                demo,
                max_wait_translation_m=args.max_wait_translation_m,
                max_wait_rotation_deg=args.max_wait_rotation_deg,
            )
        )
    aggregate_memory_counts = validate_aggregate_role_coverage(
        episodes,
        require_both_first_arrival_roles=args.require_both_first_arrival_roles,
    )
    episode_seeds = validate_unique_episode_seeds(episodes)
    flip_assignment_margins = [
        float(episode["assignment_cost_margin_m"])
        for episode in episodes
        if episode["requires_flip"]
    ]
    result = {
        "schema": "flipboxes_reasoning_dataset_audit_v1",
        "passed": True,
        "num_physical_episodes": len(episodes),
        "max_demonstrations": 50,
        "barcode_status_counts": {
            status: sum(episode["barcode_status"] == status for episode in episodes)
            for status in ("up", "down_hidden", "side_visible")
        },
        "contact_tool_counts": {
            "pad": sum(episode["contact_tool"] == "pad" for episode in episodes)
        },
        "unique_episode_seeds": True,
        "episode_seeds": episode_seeds,
        "aggregate_memory_frame_counts": aggregate_memory_counts,
        "both_first_arrival_roles_required": bool(
            args.require_both_first_arrival_roles
        ),
        "minimum_cost_l_assignment_margin_m": (
            {
                "min": min(flip_assignment_margins),
                "median": float(np.median(flip_assignment_margins)),
                "max": max(flip_assignment_margins),
            }
            if flip_assignment_margins
            else None
        ),
        "episodes": episodes,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.output_json is not None:
        output = args.output_json.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite audit report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
