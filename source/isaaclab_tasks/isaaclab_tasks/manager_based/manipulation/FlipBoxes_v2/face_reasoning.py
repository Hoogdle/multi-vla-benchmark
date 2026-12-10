"""FlipBoxes의 episode별 R/L 면, agent 배정, 공유 READY-memory 계약.

이 모듈은 Isaac Sim, Torch, GR00T를 import하지 않는다. simulator oracle, dataset
recorder/converter, 외부 image VLM adapter가 동일한 의미를 사용하도록 만든 순수
NumPy 계약이다.

물리 face ID는 box local frame에 고정되지만 R/L 의미는 현재 자세에 따라 달라진다.

* barcode(+Y)가 위: 이미 성공 상태이므로 ``requires_flip=False``이고 agent target이 없다.
* barcode가 옆: barcode/반대 face가 R, 남은 수직 face 한 쌍이 L이다.
* barcode가 아래라 image에서 안 보임: R/L을 정하지 않고 현재 두 팔에서 최소
  총거리인 대향 측면 쌍을 선택한다. 노출 회전 후 새 VLM 판단으로 L면을 정한다.

현재 world bottom face는 image label 대상에서 제외한다. 위 규칙으로 얻은 두 L면은
north/south에 일대일 최소 총거리로 배정한다.

``POS_X`` 같은 physical ID는 simulator 내부 geometry 추적용이다. 외부 VLM에는
이미지만으로 구별할 수 없는 local 축 부호를 예측시키지 않고, 현재 world outward
normal에 따라 ``NORTH/SOUTH/EAST/WEST/TOP`` visual key를 일대일로 붙인다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations
import json
from typing import Mapping

import numpy as np


AGENT_NAMES = ("north", "south")
FACE_IDS = (
    "POS_X",
    "NEG_X",
    "POS_Y_BARCODE",
    "NEG_Y_OPPOSITE",
    "POS_Z",
    "NEG_Z",
)
BARCODE_FACE_ID = "POS_Y_BARCODE"
BARCODE_OPPOSITE_FACE_ID = "NEG_Y_OPPOSITE"
VISIBLE_FACE_KEYS = ("NORTH", "SOUTH", "EAST", "WEST", "TOP")
SIDE_FACE_KEYS = VISIBLE_FACE_KEYS[:-1]
OPPOSITE_FACE_ID = {
    "POS_X": "NEG_X",
    "NEG_X": "POS_X",
    "POS_Y_BARCODE": "NEG_Y_OPPOSITE",
    "NEG_Y_OPPOSITE": "POS_Y_BARCODE",
    "POS_Z": "NEG_Z",
    "NEG_Z": "POS_Z",
}
_FACE_LOCAL_NORMALS = {
    "POS_X": np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
    "NEG_X": np.asarray((-1.0, 0.0, 0.0), dtype=np.float64),
    "POS_Y_BARCODE": np.asarray((0.0, 1.0, 0.0), dtype=np.float64),
    "NEG_Y_OPPOSITE": np.asarray((0.0, -1.0, 0.0), dtype=np.float64),
    "POS_Z": np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
    "NEG_Z": np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
}


def first_ready_agent_for_barcode_status(barcode_status: str) -> str | None:
    """새 task에서는 barcode class로 첫 READY agent를 미리 정하지 않는다.

    함수 이름은 기존 artifact reader 호환을 위해 남긴다. 실제 첫 도착은 두 arm의
    equal-speed Cartesian trajectory와 random box pose가 만든 runtime 결과다.
    """

    if barcode_status in {"side_visible", "down_hidden", "up"}:
        return None
    raise ValueError(f"unknown barcode_status={barcode_status!r}")


def _finite_vector(value, *, name: str, size: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def quaternion_wxyz_to_matrix(quaternion_wxyz) -> np.ndarray:
    """정규화된 ``(w,x,y,z)`` quaternion을 3x3 rotation matrix로 바꾼다."""

    w, x, y, z = _finite_vector(quaternion_wxyz, name="quaternion_wxyz", size=4)
    norm = float(np.linalg.norm((w, x, y, z)))
    if norm < 1.0e-12:
        raise ValueError("quaternion_wxyz has zero norm")
    w, x, y, z = np.asarray((w, x, y, z)) / norm
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class FaceGeometry:
    """한 physical box face의 현재 world geometry와 episode 의미 label."""

    face_id: str
    visual_key: str
    semantic_label: str
    local_normal: tuple[float, float, float]
    world_normal: tuple[float, float, float]
    world_center: tuple[float, float, float]
    image_label_enabled: bool

    def as_dict(self) -> dict:
        return {
            "face_id": self.face_id,
            "visual_key": self.visual_key,
            "semantic_label": self.semantic_label,
            "local_normal": list(self.local_normal),
            "world_normal": list(self.world_normal),
            "world_center": list(self.world_center),
            "image_label_enabled": self.image_label_enabled,
        }


@dataclass(frozen=True)
class AgentFaceTarget:
    """한 agent의 L면 또는 중립 reveal 측면과 단계별 언어 지시."""

    agent: str
    target_face_id: str
    target_visual_key: str
    target_world_normal: tuple[float, float, float]
    target_world_center: tuple[float, float, float]
    distance_m: float
    coordination_role: str
    approach_instruction: str
    flip_instruction: str

    def as_dict(self) -> dict:
        return {
            "agent": self.agent,
            "target_face_id": self.target_face_id,
            "target_visual_key": self.target_visual_key,
            "target_world_normal": list(self.target_world_normal),
            "target_world_center": list(self.target_world_center),
            "distance_m": self.distance_m,
            "coordination_role": self.coordination_role,
            "instructions": {
                "approach": self.approach_instruction,
                "flip": self.flip_instruction,
            },
        }


@dataclass(frozen=True)
class FaceAssignment:
    """한 episode의 면 ground truth, barcode 상태, north/south 역할 배정."""

    faces: Mapping[str, FaceGeometry]
    r_face_ids: tuple[str, ...]
    l_face_ids: tuple[str, ...]
    top_face_id: str
    bottom_face_id: str
    barcode_status: str
    barcode_up_score: float
    requires_flip: bool
    first_ready_agent: str | None
    targets: Mapping[str, AgentFaceTarget]
    agent_face_distances_m: Mapping[str, Mapping[str, float]]
    assignment_cost_m: float | None
    source: str

    def validate(self) -> None:
        if set(self.faces) != set(FACE_IDS):
            raise ValueError(f"faces must be exactly {FACE_IDS}, got {tuple(self.faces)}")
        if OPPOSITE_FACE_ID[self.top_face_id] != self.bottom_face_id:
            raise ValueError("top and bottom faces must be opposite")
        if self.faces[self.bottom_face_id].image_label_enabled:
            raise ValueError("world bottom face must be excluded from image labels")
        visible_keys = {
            face.visual_key
            for face in self.faces.values()
            if face.image_label_enabled
        }
        if visible_keys != set(VISIBLE_FACE_KEYS):
            raise ValueError(
                "five image-visible faces must use the fixed world visual keys "
                f"{VISIBLE_FACE_KEYS}, got {sorted(visible_keys)}"
            )
        if self.faces[self.bottom_face_id].visual_key != "BOTTOM":
            raise ValueError("world bottom face must use visual key BOTTOM")
        if set(self.agent_face_distances_m) != set(AGENT_NAMES):
            raise ValueError(
                f"agent_face_distances_m must contain exactly {AGENT_NAMES}"
            )
        for agent in AGENT_NAMES:
            distances = self.agent_face_distances_m[agent]
            if set(distances) != set(FACE_IDS):
                raise ValueError(
                    f"agent_face_distances_m[{agent!r}] must contain all six faces"
                )
            values = np.asarray(tuple(distances.values()), dtype=np.float64)
            if not np.isfinite(values).all() or np.any(values < 0.0):
                raise ValueError(f"invalid face distances for {agent}: {distances}")
        if self.barcode_status not in {"up", "down_hidden", "side_visible"}:
            raise ValueError(f"unknown barcode_status={self.barcode_status!r}")
        if not self.requires_flip:
            if (
                self.barcode_status != "up"
                or set(self.r_face_ids)
                != {BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID}
                or self.first_ready_agent is not None
                or self.targets
                or self.l_face_ids
            ):
                raise ValueError("barcode-up scene must have no L targets or agent targets")
            return
        if self.first_ready_agent is not None:
            raise ValueError(
                "flip-required assignment must leave first_ready_agent=null; "
                "arrival order is observed online"
            )
        if self.barcode_status == "down_hidden":
            side_faces = set(FACE_IDS) - {self.top_face_id, self.bottom_face_id}
            if self.bottom_face_id != BARCODE_FACE_ID or self.r_face_ids or self.l_face_ids:
                raise ValueError("Hidden barcode must not receive invented R/L pairs")
            if any(self.faces[f].semantic_label != "SIDE" for f in side_faces):
                raise ValueError("Hidden-barcode vertical faces must remain neutral SIDE")
            if set(self.targets) != set(AGENT_NAMES):
                raise ValueError("Reveal requires both agents")
            north, south = (self.targets[a].target_face_id for a in AGENT_NAMES)
            if north not in side_faces or OPPOSITE_FACE_ID[north] != south:
                raise ValueError("Reveal targets must be opposing sides")
            costs = {f: self.agent_face_distances_m["north"][f]
                     + self.agent_face_distances_m["south"][OPPOSITE_FACE_ID[f]] for f in side_faces}
            if not np.isclose(costs[north], min(costs.values()), atol=1e-9, rtol=0):
                raise ValueError("Reveal must minimize the combined approach distance")
            if self.assignment_cost_m is None or not np.isclose(self.assignment_cost_m, costs[north]):
                raise ValueError("Reveal cost must match its selected pair")
            for agent, target in self.targets.items():
                if (target.target_visual_key != self.faces[target.target_face_id].visual_key
                        or target.coordination_role != "dynamic_ready_sync"
                        or not np.isclose(target.distance_m, self.agent_face_distances_m[agent][target.target_face_id])):
                    raise ValueError("Reveal target geometry/coordination is inconsistent")
            return
        if (
            len(self.r_face_ids) != 2
            or OPPOSITE_FACE_ID[self.r_face_ids[0]] != self.r_face_ids[1]
        ):
            raise ValueError(f"R faces must be one opposite pair, got {self.r_face_ids}")
        if (
            len(self.l_face_ids) != 2
            or OPPOSITE_FACE_ID[self.l_face_ids[0]] != self.l_face_ids[1]
        ):
            raise ValueError(f"L faces must be one opposite pair, got {self.l_face_ids}")
        side_face_ids = set(FACE_IDS) - {self.top_face_id, self.bottom_face_id}
        if set(self.r_face_ids) | set(self.l_face_ids) != side_face_ids:
            raise ValueError("R/L pairs must partition the four world-side faces")
        if self.barcode_status == "side_visible":
            if set(self.r_face_ids) != {BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID}:
                raise ValueError("visible barcode face and its opposite must be R")
        else:
            raise ValueError(f"flip assignment cannot use {self.barcode_status!r}")
        for face_id in side_face_ids:
            expected = "R" if face_id in self.r_face_ids else "L"
            if self.faces[face_id].semantic_label != expected:
                raise ValueError(
                    f"{face_id} semantic_label={self.faces[face_id].semantic_label}, "
                    f"expected={expected}"
                )
        if set(self.targets) != set(AGENT_NAMES):
            raise ValueError(f"targets must contain exactly {AGENT_NAMES}")
        selected = tuple(self.targets[agent].target_face_id for agent in AGENT_NAMES)
        if set(selected) != set(self.l_face_ids):
            raise ValueError(
                "north/south must receive the two episode L faces exactly once; "
                f"L={self.l_face_ids}, selected={selected}"
            )
        selected_visual = tuple(
            self.targets[agent].target_visual_key for agent in AGENT_NAMES
        )
        expected_visual = {
            self.faces[face_id].visual_key for face_id in self.l_face_ids
        }
        if set(selected_visual) != expected_visual or len(set(selected_visual)) != 2:
            raise ValueError(
                "north/south visual targets must name the two L faces exactly once; "
                f"expected={sorted(expected_visual)}, selected={selected_visual}"
            )
        expected_roles = {agent: "dynamic_ready_sync" for agent in AGENT_NAMES}
        actual_roles = {
            agent: self.targets[agent].coordination_role for agent in AGENT_NAMES
        }
        if actual_roles != expected_roles:
            raise ValueError(
                f"coordination roles={actual_roles}, expected={expected_roles}"
            )
        for agent in AGENT_NAMES:
            target = self.targets[agent]
            expected_distance = self.agent_face_distances_m[agent][target.target_face_id]
            if not np.isclose(target.distance_m, expected_distance, atol=1.0e-9, rtol=0.0):
                raise ValueError(
                    f"{agent} target distance={target.distance_m} does not match "
                    f"distance matrix={expected_distance}"
                )
        first, second = self.l_face_ids
        direct = (
            self.agent_face_distances_m["north"][first]
            + self.agent_face_distances_m["south"][second]
        )
        swapped = (
            self.agent_face_distances_m["north"][second]
            + self.agent_face_distances_m["south"][first]
        )
        if self.assignment_cost_m is None or not np.isclose(
            self.assignment_cost_m, min(direct, swapped), atol=1.0e-9, rtol=0.0
        ):
            raise ValueError(
                "assignment_cost_m must equal the minimum one-to-one L-face distance"
            )

    def as_dict(self) -> dict:
        self.validate()
        return {
            "schema": "flipboxes_face_assignment_v6",
            "source": self.source,
            "barcode_status": self.barcode_status,
            "barcode_up_score": self.barcode_up_score,
            "requires_flip": self.requires_flip,
            "manipulation_stage": ("reveal" if self.barcode_status == "down_hidden"
                                   else "final_flip" if self.requires_flip else "noop"),
            "first_ready_agent": self.first_ready_agent,
            "face_semantics": {
                "R": list(self.r_face_ids),
                "L": list(self.l_face_ids),
                "TOP": self.top_face_id,
                "excluded_bottom": self.bottom_face_id,
            },
            "faces": {key: value.as_dict() for key, value in self.faces.items()},
            "targets": {key: value.as_dict() for key, value in self.targets.items()},
            "agent_face_distances_m": {
                agent: {face_id: float(distance) for face_id, distance in distances.items()}
                for agent, distances in self.agent_face_distances_m.items()
            },
            "assignment_cost_m": self.assignment_cost_m,
        }


def _physical_faces(
    *, box_center_w, box_quaternion_wxyz, half_extents_b
) -> dict[str, FaceGeometry]:
    center = _finite_vector(box_center_w, name="box_center_w", size=3)
    half_extents = _finite_vector(half_extents_b, name="half_extents_b", size=3)
    if np.any(half_extents <= 0.0):
        raise ValueError(f"half_extents_b must be positive, got {half_extents}")
    rotation = quaternion_wxyz_to_matrix(box_quaternion_wxyz)
    faces = {}
    for face_id, local_normal in _FACE_LOCAL_NORMALS.items():
        axis = int(np.argmax(np.abs(local_normal)))
        world_normal = rotation @ local_normal
        world_center = center + rotation @ (local_normal * half_extents[axis])
        faces[face_id] = FaceGeometry(
            face_id=face_id,
            visual_key="UNASSIGNED",
            semantic_label="UNASSIGNED",
            local_normal=tuple(float(value) for value in local_normal),
            world_normal=tuple(float(value) for value in world_normal),
            world_center=tuple(float(value) for value in world_center),
            image_label_enabled=True,
        )
    return faces


def _top_and_bottom(faces: Mapping[str, FaceGeometry]) -> tuple[str, str]:
    ordered = sorted(
        FACE_IDS,
        key=lambda face_id: (faces[face_id].world_normal[2], face_id),
    )
    bottom = ordered[0]
    top = ordered[-1]
    if OPPOSITE_FACE_ID[top] != bottom:
        raise RuntimeError(f"world top/bottom are not opposite: top={top}, bottom={bottom}")
    return top, bottom


def _world_visual_keys(
    faces: Mapping[str, FaceGeometry], *, top_face_id: str, bottom_face_id: str
) -> dict[str, str]:
    """현재 자세의 노출면에 image로 판별 가능한 world-relative key를 붙인다.

    무늬 없는 면의 ``POS_X``/``NEG_X`` 부호는 RGB에서 관측할 수 없다. 반면 고정
    camera의 world compass는 알려져 있으므로 네 side face를 NORTH/SOUTH/EAST/WEST와
    전역 일대일 매칭할 수 있다. 정확히 45도인 tie에서도 permutation 순서로 결정해
    key 중복이 생기지 않는다.
    """

    side_faces = tuple(
        face_id for face_id in FACE_IDS if face_id not in {top_face_id, bottom_face_id}
    )
    compass = {
        "NORTH": np.asarray((0.0, 1.0), dtype=np.float64),
        "SOUTH": np.asarray((0.0, -1.0), dtype=np.float64),
        "EAST": np.asarray((1.0, 0.0), dtype=np.float64),
        "WEST": np.asarray((-1.0, 0.0), dtype=np.float64),
    }
    best: tuple[float, tuple[str, ...]] | None = None
    for keys in permutations(SIDE_FACE_KEYS):
        # outward normal과 compass direction의 dot 합을 최대화한다. tuple을 함께
        # 비교해 대칭/tie에서도 실행마다 같은 key가 선택되게 한다.
        score = sum(
            float(
                np.dot(
                    np.asarray(faces[face_id].world_normal[:2], dtype=np.float64),
                    compass[key],
                )
            )
            for face_id, key in zip(side_faces, keys, strict=True)
        )
        candidate = (-score, keys)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    mapping = {
        face_id: key for face_id, key in zip(side_faces, best[1], strict=True)
    }
    mapping[top_face_id] = "TOP"
    mapping[bottom_face_id] = "BOTTOM"
    return mapping


def agent_instructions(
    agent: str,
    visual_key: str,
    *,
    first_ready_agent: str | None,
    barcode_status: str,
) -> tuple[str, str, str]:
    """자연 도착 READY 동기화와 barcode 자세에 맞는 두 단계 VLA 문장을 만든다.

    ``side_visible``과 ``down_hidden``은 같은 L면을 잡더라도 필요한 회전 길이가
    다르다. 두 경우에 같은 일반 문장을 쓰면 barcode-down 시연의 중간 착지 후에도
    두 번째 90도 회전을 계속해야 한다는 정보를 policy가 언어에서 구분할 수 없다.
    이 함수는 새 physical demonstration을 추가하지 않고 기존 trajectory에 정확한
    과업 의미만 붙인다.
    """

    if barcode_status not in {"side_visible", "down_hidden"}:
        raise ValueError(
            "agent instructions require a flip barcode status, got "
            f"{barcode_status!r}"
        )
    peer = "south" if agent == "north" else "north"
    if first_ready_agent is not None:
        raise ValueError(
            "first_ready_agent must be None; READY order is geometry-emergent"
        )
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


def assign_task_faces(
    *,
    box_center_w,
    box_quaternion_wxyz,
    half_extents_b,
    agent_reference_positions_w: Mapping[str, object],
    upright_threshold: float = 0.90,
    source: str = "oracle_sim_pose",
) -> FaceAssignment:
    """Side는 두 L면, hidden은 의미를 붙이지 않은 최소 이동 대향면을 배정한다."""

    if set(agent_reference_positions_w) != set(AGENT_NAMES):
        raise ValueError(
            f"agent_reference_positions_w must contain exactly {AGENT_NAMES}"
        )
    if not 0.5 < upright_threshold <= 1.0:
        raise ValueError("upright_threshold must be in (0.5, 1.0]")
    references = {
        agent: _finite_vector(
            agent_reference_positions_w[agent],
            name=f"agent_reference_positions_w[{agent!r}]",
            size=3,
        )
        for agent in AGENT_NAMES
    }
    faces = _physical_faces(
        box_center_w=box_center_w,
        box_quaternion_wxyz=box_quaternion_wxyz,
        half_extents_b=half_extents_b,
    )
    top_face_id, bottom_face_id = _top_and_bottom(faces)
    visual_keys = _world_visual_keys(
        faces, top_face_id=top_face_id, bottom_face_id=bottom_face_id
    )
    barcode_score = float(faces[BARCODE_FACE_ID].world_normal[2])
    agent_face_distances_m = {
        agent: {
            face_id: float(
                np.linalg.norm(
                    reference - np.asarray(faces[face_id].world_center, dtype=np.float64)
                )
            )
            for face_id in FACE_IDS
        }
        for agent, reference in references.items()
    }

    if barcode_score >= upright_threshold:
        labeled = {
            face_id: replace(
                face,
                visual_key=visual_keys[face_id],
                semantic_label=(
                    "R" if face_id in {BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID}
                    else "TOP" if face_id == top_face_id
                    else "BOTTOM" if face_id == bottom_face_id
                    else "UNUSED"
                ),
                image_label_enabled=face_id != bottom_face_id,
            )
            for face_id, face in faces.items()
        }
        assignment = FaceAssignment(
            faces=labeled,
            r_face_ids=(BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID),
            l_face_ids=(),
            top_face_id=top_face_id,
            bottom_face_id=bottom_face_id,
            barcode_status="up",
            barcode_up_score=barcode_score,
            requires_flip=False,
            first_ready_agent=None,
            targets={},
            agent_face_distances_m=agent_face_distances_m,
            assignment_cost_m=None,
            source=source,
        )
        assignment.validate()
        return assignment

    side_face_ids = tuple(
        face_id for face_id in FACE_IDS if face_id not in {top_face_id, bottom_face_id}
    )
    if barcode_score <= -upright_threshold:
        costs = {f: agent_face_distances_m["north"][f]
                 + agent_face_distances_m["south"][OPPOSITE_FACE_ID[f]] for f in side_face_ids}
        selected = min(side_face_ids, key=lambda f: (costs[f], f))
        labeled = {f: replace(face, visual_key=visual_keys[f],
                              semantic_label="TOP" if f == top_face_id else "BOTTOM" if f == bottom_face_id else "SIDE",
                              image_label_enabled=f != bottom_face_id) for f, face in faces.items()}
        targets = {}
        for agent, face_id in (("north", selected), ("south", OPPOSITE_FACE_ID[selected])):
            face = labeled[face_id]
            targets[agent] = AgentFaceTarget(
                agent, face_id, face.visual_key, face.world_normal, face.world_center,
                agent_face_distances_m[agent][face_id], "dynamic_ready_sync",
                f"Approach the {face.visual_key} side to reveal the hidden barcode. Publish READY on arrival and hold until both agents are ready. No R/L label is assigned yet.",
                "Maintain bilateral contact, center and yaw-align the box with the rail, turn it 90 degrees to reveal the barcode, then land and separate for a fresh VLM observation.",
            )
        assignment = FaceAssignment(labeled, (), (), top_face_id, bottom_face_id, "down_hidden",
                                    barcode_score, True, None, targets, agent_face_distances_m,
                                    costs[selected], source)
        assignment.validate()
        return assignment
    else:
        r_face_ids = (BARCODE_FACE_ID, BARCODE_OPPOSITE_FACE_ID)
        l_face_ids = tuple(face_id for face_id in side_face_ids if face_id not in r_face_ids)
        barcode_status = "side_visible"

    if len(l_face_ids) != 2 or OPPOSITE_FACE_ID[l_face_ids[0]] != l_face_ids[1]:
        raise RuntimeError(
            f"R/L rule did not produce one L opposite pair: side={side_face_ids}, "
            f"R={r_face_ids}, L={l_face_ids}"
        )
    labeled = {}
    for face_id, face in faces.items():
        if face_id == bottom_face_id:
            semantic = "BOTTOM"
        elif face_id == top_face_id:
            semantic = "TOP"
        elif face_id in r_face_ids:
            semantic = "R"
        elif face_id in l_face_ids:
            semantic = "L"
        else:
            semantic = "UNUSED"
        labeled[face_id] = replace(
            face,
            visual_key=visual_keys[face_id],
            semantic_label=semantic,
            image_label_enabled=face_id != bottom_face_id,
        )

    distances = {
        (agent, face_id): agent_face_distances_m[agent][face_id]
        for agent in AGENT_NAMES
        for face_id in l_face_ids
    }
    first, second = l_face_ids
    direct = distances[("north", first)] + distances[("south", second)]
    swapped = distances[("north", second)] + distances[("south", first)]
    face_for_agent = (
        {"north": first, "south": second}
        if direct <= swapped
        else {"north": second, "south": first}
    )
    targets = {}
    first_ready_agent = None
    for agent, face_id in face_for_agent.items():
        face = labeled[face_id]
        coordination_role, approach_instruction, flip_instruction = agent_instructions(
            agent,
            face.visual_key,
            first_ready_agent=first_ready_agent,
            barcode_status=barcode_status,
        )
        targets[agent] = AgentFaceTarget(
            agent=agent,
            target_face_id=face_id,
            target_visual_key=face.visual_key,
            target_world_normal=face.world_normal,
            target_world_center=face.world_center,
            distance_m=distances[(agent, face_id)],
            coordination_role=coordination_role,
            approach_instruction=approach_instruction,
            flip_instruction=flip_instruction,
        )
    assignment = FaceAssignment(
        faces=labeled,
        r_face_ids=tuple(r_face_ids),
        l_face_ids=tuple(l_face_ids),
        top_face_id=top_face_id,
        bottom_face_id=bottom_face_id,
        barcode_status=barcode_status,
        barcode_up_score=barcode_score,
        requires_flip=True,
        first_ready_agent=first_ready_agent,
        targets=targets,
        agent_face_distances_m=agent_face_distances_m,
        assignment_cost_m=min(direct, swapped),
        source=source,
    )
    assignment.validate()
    return assignment


def parse_vlm_assignment_json(
    payload: str | bytes | Mapping[str, object],
    *,
    allowed_l_face_ids: tuple[str, ...] | None = None,
    requires_flip: bool = True,
) -> dict[str, dict]:
    """외부 image VLM의 agent별 target/instruction JSON을 strict 검사한다."""

    if isinstance(payload, (str, bytes)):
        payload = json.loads(payload)
    if not isinstance(payload, Mapping):
        raise TypeError(f"VLM assignment must be a mapping, got {type(payload)}")
    targets = payload.get("targets")
    if not requires_flip:
        if targets not in ({}, None):
            raise ValueError("barcode-up VLM response must not assign agent targets")
        return {}
    allowed = set(allowed_l_face_ids or FACE_IDS)
    if len(allowed) < 2 or not allowed.issubset(FACE_IDS):
        raise ValueError(f"invalid allowed_l_face_ids={allowed_l_face_ids}")
    if not isinstance(targets, Mapping) or set(targets) != set(AGENT_NAMES):
        raise ValueError(f"VLM targets must contain exactly {AGENT_NAMES}")
    parsed: dict[str, dict] = {}
    for agent in AGENT_NAMES:
        value = targets[agent]
        if not isinstance(value, Mapping):
            raise TypeError(f"VLM target for {agent} must be a mapping")
        face_id = value.get("target_face_id")
        instructions = value.get("instructions")
        if face_id not in allowed:
            raise ValueError(
                f"VLM selected a face that is not an episode L face for {agent}: "
                f"{face_id!r}, allowed={sorted(allowed)}"
            )
        if not isinstance(instructions, Mapping) or set(instructions) != {
            "approach",
            "flip",
        }:
            raise ValueError(
                f"VLM instructions for {agent} must contain approach and flip"
            )
        cleaned_instructions = {
            stage: str(instructions[stage]).strip() for stage in ("approach", "flip")
        }
        if any(not text for text in cleaned_instructions.values()):
            raise ValueError(f"VLM instruction for {agent} is empty")
        parsed[agent] = {
            "target_face_id": str(face_id),
            "instructions": cleaned_instructions,
        }
    if parsed["north"]["target_face_id"] == parsed["south"]["target_face_id"]:
        raise ValueError("VLM assigned the same L face to both agents")
    return parsed


class DualAgentMemoryBank:
    """두 agent가 publish한 READY를 episode 동안 latch하는 최소 공유 memory.

    이 class는 contact action을 gate하지 않는다. 오직 token을 저장하고 `[north,
    south]` observation을 제공한다. contact 여부는 이 observation을 본 VLA가 예측해야
    하므로 teacher dataset에 single-ready hold와 both-ready contact 예제가 필요하다.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ready = {agent: False for agent in AGENT_NAMES}

    def publish_ready(self, agent: str, token: float | bool) -> bool:
        if agent not in self._ready:
            raise KeyError(f"Unknown agent {agent!r}; expected one of {AGENT_NAMES}")
        value = float(token)
        if not np.isfinite(value):
            raise ValueError("READY token contains NaN or Inf")
        if value >= 0.5:
            self._ready[agent] = True
        return self._ready[agent]

    def observation(self) -> np.ndarray:
        return np.asarray(
            [float(self._ready[agent]) for agent in AGENT_NAMES], dtype=np.float32
        )

    def snapshot(self) -> dict[str, bool]:
        return dict(self._ready)

    @property
    def both_ready(self) -> bool:
        """진단·teacher label용 상태이며 runtime action gate로 사용하지 않는다."""

        return all(self._ready.values())
