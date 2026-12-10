"""별도 image VLM과 두 단계 instruction을 교환하는 JSON/HTTP client.

이 client는 특정 VLM vendor SDK에 종속되지 않는다. 외부 process는 아래 두 event를
받는 단일 HTTP endpoint를 제공하면 된다.

* ``plan_approach``: 네 RGB와 면 규칙을 보고 agent별 접근 instruction 반환
* ``plan_completion``: 착지·후퇴 후 새 RGB로 완료 및 south-button/north-hold 판단
* ``plan_flip``: 과거 artifact 호환용 endpoint. 현재 runtime은 호출하지 않고
  검증된 approach semantics에서 flip 문장을 결정적으로 compile한다.

arm action을 생성하거나 멈추는 기능은 없으며 language만 반환한다.
"""

from __future__ import annotations

import base64
import json
from typing import Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np


AGENTS = ("north", "south")
COORDINATOR_CAMERAS = (
    "vlm_northeast_camera",
    "vlm_northwest_camera",
    "vlm_southeast_camera",
    "vlm_southwest_camera",
)
VISIBLE_FACE_KEYS = ("NORTH", "SOUTH", "EAST", "WEST", "TOP")
SIDE_FACE_KEYS = VISIBLE_FACE_KEYS[:-1]

APPROACH_RESPONSE_SCHEMA = {
    "schema": "flipboxes_vlm_approach_v2",
    "barcode_status": "up|down_hidden|side_visible",
    # JSON boolean이어야 한다. 문자열/항상 true 예시를 주면 barcode-up no-op에서도
    # model이 억지 target을 만들 수 있으므로 두 조건부 branch를 모두 적는다.
    "requires_flip": "boolean",
    "barcode_evidence_by_camera": {
        camera: "side_barcode|top_barcode|absent" for camera in COORDINATOR_CAMERAS
    },
    "visible_face_labels": {
        "NORTH": "R|L|UNUSED",
        "SOUTH": "R|L|UNUSED",
        "EAST": "R|L|UNUSED",
        "WEST": "R|L|UNUSED",
        "TOP": "R|TOP",
    },
    "when_requires_flip_is_true": {
        "targets": {
            "north": {
                "target_key": "unique L face key",
            },
            "south": {
                "target_key": "other unique L face key",
            },
        },
        "required_label_counts": {"R": 2, "L": 2, "TOP": 1},
    },
    "when_requires_flip_is_false": {
        "condition": "barcode_status must be up",
        "targets": {},
    },
}

# Qwen의 두 번째 event는 긴 자유 문장을 외우는 대신 아래 compact semantics를
# 생성한다. HTTP client가 받는 최종 응답은 기존 flipboxes_vlm_flip_v1 language
# schema를 유지하며, server가 이 semantic JSON을 검증한 뒤 canonical 문장으로
# compile한다.
MODEL_FLIP_RESPONSE_SCHEMA = {
    "schema": "flipboxes_vlm_flip_semantics_v2",
    "memory": [1, 1],
    "barcode_status": "side_visible|down_hidden",
    "commands": {
        agent: {
            "target_key": "assigned unique L face key",
            "face_label": "L",
            "motion": "quarter_turn_90|continuous_half_turn_180",
        }
        for agent in AGENTS
    },
}

FACE_RULE_PROMPT = """You are the external coordinator for two Franka VLA agents.
Use all four synchronized dedicated diagonal views: vlm_northeast_camera,
vlm_northwest_camera, vlm_southeast_camera, and vlm_southwest_camera. Their union
covers the current top and all four vertical faces; reason across all views rather
than treating any one image as complete. Camera compass words are in the fixed world
frame: north is +Y, south is -Y, east is +X, and west is -X. The north robot is on
the +Y side and the south robot is on the -Y side of the shared station. Use these
fixed directions as the only visible face keys: NORTH, SOUTH, EAST, WEST, TOP. A
rotated side face receives the compass key closest to its outward world normal; the
four side keys are a one-to-one assignment. Never emit hidden local-coordinate names
such as POS_X or NEG_Z. Assign the two distinct L faces by minimum total robot-to-face
distance; never assign both robots to the same face. The barcode physical face and its opposite are R when
the barcode is side-visible. The other vertical opposite pair is L. If the barcode is
hidden on the bottom, the current vertical face closest to the north robot and its
opposite are R; the remaining vertical opposite pair is L. If the barcode is already
on top, command no motion. Assign two distinct target faces, one per robot, minimizing
the total robot-to-face distance. Do not predict which robot arrives first and do not emit
first_ready_agent or coordination_role. Both robots approach their assigned faces at the
same nominal Cartesian speed. Their actual arrival order is an emergent runtime result of
the randomized box position, yaw, robot kinematics, and learned actions. Each robot publishes
READY only after it actually reaches pre-contact, then holds without touching the box while
the peer READY token is 0. Contact begins only after shared READY memory becomes (1,1).
Classify the physical 3D face carrying the barcode, not the barcode pixel position in
an image. A barcode printed on a vertical face is side_barcode even when perspective
places it high in a diagonal view and the horizontal top face is visible too. Trace the
surrounding box edges to decide whether the marked face is horizontal TOP or vertical;
absence in another view is absence, not evidence that the barcode is on top.
In these cameras a small barcode near the lower image edge of the box is still on a
vertical side whenever it lies below the visible horizontal top-face boundary. Do not
call that top_barcode merely because the horizontal top face is also visible.
Do not ask either robot to flip yet.
Label exactly NORTH, SOUTH, EAST, WEST, TOP (exclude only the current world-bottom
face), and use the same world visual keys in the two agent targets.
Return only the compact semantic fields in the schema. Do not generate prose robot
instructions: the validated semantic plan is compiled into fixed VLA language after
parsing so wording cannot drift from the VLA training labels.
Return only JSON matching the requested schema."""


def canonical_agent_instructions(
    agent: str,
    visual_key: str,
    *,
    first_ready_agent: str | None,
    barcode_status: str,
) -> tuple[str, str, str]:
    """VLA dataset과 external coordinator가 공유하는 canonical 두 단계 문장.

    Isaac task 쪽 ``face_reasoning.agent_instructions``와 의도적으로 같은 순수 문자열
    계약이다. VLA 변환기는 Isaac Sim package를 import하지 않아도 실행돼야 하므로
    이 작은 helper를 VLA package 안에도 두고 unit test에서 두 결과를 대조한다.
    """

    if agent not in AGENTS:
        raise ValueError(f"unknown agent: {agent!r}")
    if visual_key not in SIDE_FACE_KEYS:
        raise ValueError(f"target must be a world side key, got {visual_key!r}")
    if first_ready_agent is not None:
        raise ValueError(
            "first_ready_agent must be None; READY order is geometry-emergent"
        )
    if barcode_status not in {"side_visible", "down_hidden"}:
        raise ValueError(f"invalid flip barcode_status: {barcode_status!r}")
    peer = "south" if agent == "north" else "north"
    role = "dynamic_ready_sync"
    approach = (
        f"{agent.capitalize()} robot: independently follow one collision-safe pre-contact route for your "
        f"assigned L face that is initially world-{visual_key} from the minimum-total-distance "
        f"one-to-one pairing, at the same nominal Cartesian speed as the {peer} robot. "
        "Approach that assigned face directly without first rotating the box or re-approaching it. "
        "Publish READY only after reaching the actual no-contact pose for that face. If "
        "your READY is 1 while the peer READY token is 0, hold the pose without touching the "
        "box. Do not make contact until the shared READY memory is (1,1)."
    )
    prefix = (
        f"{agent.capitalize()} robot: the shared READY memory is now (1,1). "
        f"Cooperate with the {peer} robot. Make bilateral contact on your assigned L face "
        f"that was initially world-{visual_key}, using the same direct approach pose. "
    )
    if barcode_status == "down_hidden":
        flip = (
            prefix
            + "Maintain the same bilateral grasp and perform one continuous "
            "180-degree half-turn together until the barcode face points upward. "
            "Do not release, set the box down, or re-approach midway."
        )
    else:
        flip = (
            prefix
            + "Perform one 90-degree quarter-turn together so the barcode face "
            "points upward."
        )
    if agent == "south":
        flip += (
            " After the barcode is stably upward and both tools are clear of the box, "
            "move to the red completion button and press it downward once to terminate "
            "the episode."
        )
    else:
        flip += (
            " After the barcode is stably upward, retreat clear and hold while the south "
            "robot presses the red completion button."
        )
    return role, approach, flip


def _nonempty_text(value, *, name: str) -> str:
    if value is None:
        raise ValueError(f"{name} is missing")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} is empty")
    return text


def parse_approach_plan(payload: Mapping[str, object]) -> dict:
    if payload.get("schema") != "flipboxes_vlm_approach_v2":
        raise ValueError(f"Unexpected approach schema: {payload.get('schema')}")
    requires_flip_value = payload.get("requires_flip")
    if not isinstance(requires_flip_value, bool):
        raise ValueError("requires_flip must be a JSON boolean")
    requires_flip = requires_flip_value
    barcode_status = payload.get("barcode_status")
    if barcode_status not in {"up", "down_hidden", "side_visible"}:
        raise ValueError(f"Invalid barcode_status={barcode_status!r}")
    barcode_evidence = payload.get("barcode_evidence_by_camera")
    parsed_evidence = None
    if barcode_evidence is not None:
        if not isinstance(barcode_evidence, Mapping) or set(barcode_evidence) != set(
            COORDINATOR_CAMERAS
        ):
            raise ValueError(
                "barcode_evidence_by_camera must contain exactly four named cameras"
            )
        allowed_evidence = {"side_barcode", "top_barcode", "absent"}
        parsed_evidence = {
            camera: _nonempty_text(
                barcode_evidence[camera], name=f"{camera} barcode evidence"
            )
            for camera in COORDINATOR_CAMERAS
        }
        if any(value not in allowed_evidence for value in parsed_evidence.values()):
            raise ValueError(
                f"barcode evidence must be one of {sorted(allowed_evidence)}"
            )
        has_side = "side_barcode" in parsed_evidence.values()
        has_top = "top_barcode" in parsed_evidence.values()
        if has_side and has_top:
            raise ValueError("barcode cannot be visible on top and side simultaneously")
        evidence_status = "up" if has_top else ("side_visible" if has_side else "down_hidden")
        if evidence_status != barcode_status:
            raise ValueError(
                f"barcode evidence implies {evidence_status}, got status={barcode_status}"
            )
    visible_labels = payload.get("visible_face_labels")
    if not isinstance(visible_labels, Mapping) or set(visible_labels) != set(VISIBLE_FACE_KEYS):
        raise ValueError(
            "approach plan must label exactly NORTH/SOUTH/EAST/WEST/TOP"
        )
    parsed_labels = {
        _nonempty_text(key, name="visible face key"): _nonempty_text(
            value, name=f"visible face {key} label"
        ).upper()
        for key, value in visible_labels.items()
    }
    allowed_labels = {"R", "L", "TOP", "UNUSED"}
    if any(label not in allowed_labels for label in parsed_labels.values()):
        raise ValueError(f"visible face labels must be one of {sorted(allowed_labels)}")
    if not requires_flip:
        if barcode_status != "up":
            raise ValueError("Only barcode-up may return requires_flip=false")
        if parsed_labels["TOP"] != "R" or any(
            parsed_labels[key] != "UNUSED" for key in SIDE_FACE_KEYS
        ):
            raise ValueError(
                "barcode-up labels must be TOP=R and four side faces=UNUSED"
            )
        # VLM은 image reasoning에 필요한 compact semantics만 출력한다. 자유 생성
        # 문장을 그대로 VLA에 전달하면 같은 의미의 paraphrase가 학습 label과 달라질
        # 수 있으므로, no-op language도 parser 경계에서 canonical 문장으로 만든다.
        no_op = {
            agent: (
                f"{agent.capitalize()} robot: the barcode face is already pointing "
                "upward. Do not approach or contact the box; hold the current pose."
            )
            for agent in AGENTS
        }
        result = {
            "schema": payload["schema"],
            "barcode_status": barcode_status,
            "requires_flip": False,
            "first_ready_agent": None,
            "visible_face_labels": parsed_labels,
            "instructions": no_op,
            "targets": {},
        }
        if parsed_evidence is not None:
            result["barcode_evidence_by_camera"] = parsed_evidence
        return result
    targets = payload.get("targets")
    if not isinstance(targets, Mapping) or set(targets) != set(AGENTS):
        raise ValueError("approach targets must contain exactly north and south")
    parsed_targets = {}
    for agent in AGENTS:
        target = targets[agent]
        if not isinstance(target, Mapping):
            raise ValueError(f"{agent} target must be an object")
        if set(target) != {"target_key"}:
            raise ValueError(
                f"{agent} target must contain only target_key; arrival role is runtime-emergent"
            )
        target_key = _nonempty_text(
            target.get("target_key"), name=f"{agent} target_key"
        )
        canonical_role, approach_instruction, _ = canonical_agent_instructions(
            agent,
            target_key,
            first_ready_agent=None,
            barcode_status=barcode_status,
        )
        parsed_targets[agent] = {
            "target_key": target_key,
            "coordination_role": canonical_role,
            "instruction": approach_instruction,
        }
        target_key = parsed_targets[agent]["target_key"]
        if parsed_labels.get(target_key) != "L":
            raise ValueError(f"{agent} target {target_key!r} is not labeled L")
    if parsed_targets["north"]["target_key"] == parsed_targets["south"]["target_key"]:
        raise ValueError("external VLM assigned the same face to both agents")
    if parsed_labels["TOP"] != "TOP":
        raise ValueError("flip-required plan must label world TOP as TOP")
    counts = {
        label: [parsed_labels[key] for key in SIDE_FACE_KEYS].count(label)
        for label in ("R", "L")
    }
    if counts != {"R": 2, "L": 2}:
        raise ValueError(f"flip plan side labels must contain 2 R and 2 L; got {counts}")
    # NORTH/SOUTH와 EAST/WEST만 현재 world frame에서 서로 반대인 side pair다.
    # 단순히 R/L이 두 개씩인지 검사하면 NORTH+EAST 같은 인접 면을 R로 내놓은
    # malformed VLM 응답도 통과한다. 물리 규칙은 R과 L 모두 한 opposite pair여야
    # 하므로 parser 경계에서 바로 거부한다.
    opposite_pairs = {
        frozenset(("NORTH", "SOUTH")),
        frozenset(("EAST", "WEST")),
    }
    r_keys = frozenset(key for key in SIDE_FACE_KEYS if parsed_labels[key] == "R")
    l_keys = frozenset(key for key in SIDE_FACE_KEYS if parsed_labels[key] == "L")
    if r_keys not in opposite_pairs or l_keys not in opposite_pairs:
        raise ValueError(
            "R and L side labels must each form one world-opposite pair; "
            f"R={sorted(r_keys)}, L={sorted(l_keys)}"
        )
    result = {
        "schema": payload["schema"],
        "barcode_status": barcode_status,
        "requires_flip": True,
        "first_ready_agent": None,
        "visible_face_labels": parsed_labels,
        "targets": parsed_targets,
        "instructions": {
            agent: parsed_targets[agent]["instruction"] for agent in AGENTS
        },
    }
    if parsed_evidence is not None:
        result["barcode_evidence_by_camera"] = parsed_evidence
    return result


def parse_flip_plan(payload: Mapping[str, object]) -> dict[str, str]:
    if payload.get("schema") != "flipboxes_vlm_flip_v1":
        raise ValueError(f"Unexpected flip schema: {payload.get('schema')}")
    memory_value = payload.get("memory")
    if not isinstance(memory_value, list) or len(memory_value) != 2:
        raise ValueError("flip plan memory must be the JSON array [1,1]")
    if any(type(value) is not int for value in memory_value):
        raise ValueError("flip plan memory values must be JSON integers")
    memory = tuple(memory_value)
    if memory != (1, 1):
        raise ValueError(f"flip instruction requires memory=(1,1), got {memory}")
    instructions = payload.get("instructions")
    if not isinstance(instructions, Mapping) or set(instructions) != set(AGENTS):
        raise ValueError("flip plan must contain north/south instructions")
    return {
        agent: _nonempty_text(instructions[agent], name=f"{agent} flip instruction")
        for agent in AGENTS
    }


def canonical_flip_response(approach_plan: Mapping[str, object]) -> dict:
    """검증된 approach semantics와 memory=(1,1)에서 고정 flip language를 만든다.

    두 번째 event에는 새로운 시각 추론이 필요하지 않다. 첫 VLM 응답이 이미 정한
    barcode status와 서로 다른 L target을 그대로 유지하고, shared memory가 (1,1)이
    된 순간에만 이 함수를 호출한다. 이렇게 하면 생성형 모델의 동의어·문장 누락이
    GR00T가 학습한 task string을 바꾸지 않는다.
    """

    status = approach_plan.get("barcode_status")
    if status not in {"side_visible", "down_hidden"} or not bool(
        approach_plan.get("requires_flip")
    ):
        raise ValueError(
            "canonical flip response requires a validated flip-capable approach plan"
        )
    targets = approach_plan.get("targets")
    if not isinstance(targets, Mapping) or set(targets) != set(AGENTS):
        raise ValueError("canonical flip response requires north/south targets")
    result = {}
    for agent in AGENTS:
        target = targets[agent]
        if not isinstance(target, Mapping):
            raise ValueError(f"{agent} target must be an object")
        role, _, flip = canonical_agent_instructions(
            agent,
            _nonempty_text(target.get("target_key"), name=f"{agent} target_key"),
            first_ready_agent=None,
            barcode_status=str(status),
        )
        if role != target.get("coordination_role"):
            raise ValueError(
                f"{agent} target role differs from canonical role: "
                f"{target.get('coordination_role')!r} != {role!r}"
            )
        result[agent] = flip
    return {
        "schema": "flipboxes_vlm_flip_v1",
        "memory": [1, 1],
        "instructions": result,
    }


def compact_approach_plan_for_flip(approach_plan: Mapping[str, object]) -> dict:
    """parser가 덧붙인 문장을 제거해 flip SFT와 같은 prior JSON을 만든다.

    ``parse_approach_plan``은 VLA에 전달할 canonical ``instructions``를 top-level과
    각 target에 추가하고, Qwen approach output에는 camera별 barcode evidence도 있다.
    반면 flip SFT의 prior plan은 image reasoning에 필요한 compact semantics만 담는다.
    runtime에서 확장 객체를 그대로 보내면 plan_flip prompt distribution이 학습과
    달라지므로 이 경계에서 정확히 같은 field 집합으로 축약한다.
    """

    normalized = parse_approach_plan(approach_plan)
    if not normalized["requires_flip"]:
        raise ValueError("plan_flip requires a flip-capable approach plan")
    return {
        "schema": normalized["schema"],
        "barcode_status": normalized["barcode_status"],
        "requires_flip": True,
        "visible_face_labels": dict(normalized["visible_face_labels"]),
        "targets": {
            agent: {
                "target_key": normalized["targets"][agent]["target_key"],
            }
            for agent in AGENTS
        },
    }


def model_flip_semantics_from_approach(approach_plan: Mapping[str, object]) -> dict:
    """검증된 approach plan에서 Qwen plan_flip SFT 정답을 만든다."""

    compact = compact_approach_plan_for_flip(approach_plan)
    status = compact["barcode_status"]
    motion = (
        "continuous_half_turn_180"
        if status == "down_hidden"
        else "quarter_turn_90"
    )
    return {
        "schema": "flipboxes_vlm_flip_semantics_v2",
        "memory": [1, 1],
        "barcode_status": status,
        "commands": {
            agent: {
                "target_key": compact["targets"][agent]["target_key"],
                "face_label": "L",
                "motion": motion,
            }
            for agent in AGENTS
        },
    }


def parse_model_flip_semantics(
    payload: Mapping[str, object],
    approach_plan: Mapping[str, object],
) -> dict:
    """Qwen의 compact flip semantics를 검증하고 VLA용 language로 compile한다."""

    expected = model_flip_semantics_from_approach(approach_plan)
    expected_top_keys = {"schema", "memory", "barcode_status", "commands"}
    if set(payload) != expected_top_keys:
        raise ValueError(
            "model flip semantics must contain exactly "
            f"{sorted(expected_top_keys)}, got {sorted(payload)}"
        )
    if payload.get("schema") != expected["schema"]:
        raise ValueError(f"Unexpected model flip schema: {payload.get('schema')}")
    if payload.get("memory") != [1, 1]:
        raise ValueError("model flip semantics require memory=[1,1]")
    if payload.get("barcode_status") != expected["barcode_status"]:
        raise ValueError(
            "model flip barcode_status differs from the validated approach plan"
        )
    commands = payload.get("commands")
    if not isinstance(commands, Mapping) or set(commands) != set(AGENTS):
        raise ValueError("model flip commands must contain exactly north and south")
    normalized_commands = {}
    for agent in AGENTS:
        command = commands[agent]
        if not isinstance(command, Mapping):
            raise ValueError(f"model flip command for {agent} must be an object")
        expected_command_keys = {"target_key", "face_label", "motion"}
        if set(command) != expected_command_keys:
            raise ValueError(
                f"model flip command for {agent} must contain exactly "
                f"{sorted(expected_command_keys)}, got {sorted(command)}"
            )
        normalized = {
            "target_key": _nonempty_text(
                command.get("target_key"), name=f"{agent} flip target_key"
            ),
            "face_label": _nonempty_text(
                command.get("face_label"), name=f"{agent} flip face_label"
            ).upper(),
            "motion": _nonempty_text(
                command.get("motion"), name=f"{agent} flip motion"
            ),
        }
        if normalized != expected["commands"][agent]:
            raise ValueError(
                f"model flip command for {agent} differs from approach semantics: "
                f"actual={normalized}, expected={expected['commands'][agent]}"
            )
        normalized_commands[agent] = normalized
    if normalized_commands["north"]["target_key"] == normalized_commands["south"]["target_key"]:
        raise ValueError("model flip assigned the same L face to both agents")
    # 반환값은 모델의 자유 문장이 아니라 VLA가 학습한 exact canonical language다.
    # 이 compile은 Qwen generation/semantic validation이 성공한 뒤에만 실행된다.
    return canonical_flip_response(approach_plan)


class ExternalVlmPlannerClient:
    def __init__(self, endpoint: str, *, timeout_s: float = 120.0, bearer_token: str | None = None):
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("external VLM endpoint must be http:// or https://")
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self.bearer_token = bearer_token

    @staticmethod
    def _encode_images(images: Mapping[str, np.ndarray], *, image_encoding: str = "jpeg") -> dict[str, str]:
        # JSON schema parser/unit test는 OpenCV에 의존하지 않는다. 실제 VLM request를
        # 보낼 때만 import해 Isaac Lab runtime의 cv2를 사용한다.
        import cv2

        if image_encoding not in {"jpeg", "png"}:
            raise ValueError("Image encoding must be jpeg or png")

        required = set(COORDINATOR_CAMERAS)
        if set(images) != required:
            raise ValueError(
                f"external VLM requires exactly four named images: {sorted(required)}"
            )
        encoded = {}
        for name, rgb in images.items():
            array = np.asarray(rgb)
            if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
                raise ValueError(f"{name} must be uint8 HxWx3 RGB, got {array.shape}/{array.dtype}")
            ok, jpeg = cv2.imencode(".png" if image_encoding == "png" else ".jpg", cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError(f"Could not {image_encoding}-encode {name}")
            encoded[name] = base64.b64encode(jpeg.tobytes()).decode("ascii")
        return encoded

    def _post(self, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read(2048).decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
        if not isinstance(result, dict):
            raise TypeError(f"external VLM response must be a JSON object, got {type(result)}")
        return result

    def plan_approach(self, images: Mapping[str, np.ndarray]) -> dict:
        response = self._post(
            {
                "event": "plan_approach",
                "prompt": FACE_RULE_PROMPT,
                "images_jpeg_base64": self._encode_images(images),
                "response_schema": APPROACH_RESPONSE_SCHEMA,
            }
        )
        return parse_approach_plan(response)

    def plan_flip(
        self,
        images: Mapping[str, np.ndarray],
        approach_plan: Mapping[str, object],
    ) -> dict[str, str]:
        del images, approach_plan
        raise RuntimeError(
            "plan_flip is disabled: after READY=(1,1), call "
            "canonical_flip_response(validated_approach_plan) without a second "
            "Qwen request or new RGB."
        )

    def plan_staged_approach(self, images: Mapping[str, np.ndarray]) -> dict:
        """Read current RGB using neutral reveal / visible L-face semantics."""
        try:
            from .staged_vlm_contract import staged_approach_request, validate_staged_approach
            from .staged_approach_input import resize_staged_approach_rgb
        except ImportError:
            from staged_vlm_contract import staged_approach_request, validate_staged_approach
            from staged_approach_input import resize_staged_approach_rgb
        if set(images) != set(COORDINATOR_CAMERAS):
            raise ValueError("Staged approach requires exactly four named RGB images")
        resized = {}
        for name, image in images.items():
            rgb = np.asarray(image)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) <= 0:
                raise ValueError(f"{name} must be nonempty uint8 HxWx3 RGB")
            resized[name] = resize_staged_approach_rgb(rgb)
        # PNG preserves the exact RGB used by staged SFT. Negotiate support so
        # existing loaded endpoints keep their explicit legacy JPEG behavior.
        with urlopen(self.endpoint.rstrip("/") + "/health", timeout=5.0) as health_response:
            health = json.loads(health_response.read().decode("utf-8"))
        encoding = "png" if "png" in health.get("image_encodings", []) else "jpeg"
        response = self._post(staged_approach_request(
            self._encode_images(resized, image_encoding=encoding), image_encoding=encoding))
        return validate_staged_approach(response)

    def plan_completion(self, images: Mapping[str, np.ndarray]) -> dict:
        from .staged_coordination import completion_request, validate_completion
        with urlopen(self.endpoint.rstrip("/") + "/health", timeout=5.0) as health_response:
            health = json.loads(health_response.read().decode("utf-8"))
        if health.get("event_execution", {}).get("plan_completion") != "qwen_generate_full_frame":
            raise RuntimeError("Endpoint does not advertise FlipBoxes visual completion support")
        encoding = ("png" if health.get("staged_approach") and "png" in health.get("image_encodings", []) else "jpeg")
        response = self._post(completion_request(
            self._encode_images(images, image_encoding=encoding), image_encoding=encoding))
        validate_completion(response)
        return response
