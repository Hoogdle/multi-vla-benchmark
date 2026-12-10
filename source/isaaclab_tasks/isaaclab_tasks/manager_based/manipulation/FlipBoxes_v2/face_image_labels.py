"""FlipBoxes physical face를 camera image의 amodal polygon으로 투영하는 순수 NumPy 도구.

camera RGB를 수정하지 않는다. 각 physical face의 3-D 네 꼭짓점을 pinhole camera로
투영해, VLM supervision과 사람이 검토할 overlay에 사용할 image-space ground truth를
만든다. 현재 world-bottom face는 입력 assignment의 ``image_label_enabled=False``로
제외된다.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

try:
    from .face_reasoning import FACE_IDS, quaternion_wxyz_to_matrix
except ImportError:  # Isaac runtime 없는 standalone unit test 경로
    from face_reasoning import FACE_IDS, quaternion_wxyz_to_matrix


_FACE_AXIS_SIGN = {
    "POS_X": (0, 1.0),
    "NEG_X": (0, -1.0),
    "POS_Y_BARCODE": (1, 1.0),
    "NEG_Y_OPPOSITE": (1, -1.0),
    "POS_Z": (2, 1.0),
    "NEG_Z": (2, -1.0),
}


def _vector(value, *, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite shape ({size},), got {array.shape}")
    return array


def _face_corners_local(face_id: str, half_extents_b: np.ndarray) -> np.ndarray:
    axis, sign = _FACE_AXIS_SIGN[face_id]
    other = [value for value in range(3) if value != axis]
    corners = []
    for first_sign, second_sign in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        point = np.zeros(3, dtype=np.float64)
        point[axis] = sign * half_extents_b[axis]
        point[other[0]] = first_sign * half_extents_b[other[0]]
        point[other[1]] = second_sign * half_extents_b[other[1]]
        corners.append(point)
    return np.asarray(corners)


def _clip_polygon_axis(
    polygon: list[np.ndarray], *, axis: int, boundary: float, keep_greater: bool
) -> list[np.ndarray]:
    if not polygon:
        return []

    def inside(point: np.ndarray) -> bool:
        return point[axis] >= boundary if keep_greater else point[axis] <= boundary

    result = []
    previous = polygon[-1]
    previous_inside = inside(previous)
    for current in polygon:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = current[axis] - previous[axis]
            if abs(float(denominator)) > 1.0e-12:
                alpha = (boundary - previous[axis]) / denominator
                result.append(previous + alpha * (current - previous))
        if current_inside:
            result.append(current)
        previous = current
        previous_inside = current_inside
    return result


def clip_polygon_to_image(polygon_uv, *, width: int, height: int) -> np.ndarray:
    """Convex polygon을 pixel rectangle에 Sutherland-Hodgman 방식으로 clip한다."""

    polygon = [np.asarray(point, dtype=np.float64) for point in polygon_uv]
    for axis, boundary, keep_greater in (
        (0, 0.0, True),
        (0, float(width - 1), False),
        (1, 0.0, True),
        (1, float(height - 1), False),
    ):
        polygon = _clip_polygon_axis(
            polygon, axis=axis, boundary=boundary, keep_greater=keep_greater
        )
    return np.asarray(polygon, dtype=np.float64).reshape(-1, 2)


def project_face_assignment_to_cameras(
    *,
    assignment: Mapping[str, object],
    box_center_w,
    box_quaternion_wxyz,
    half_extents_b,
    cameras: Mapping[str, Mapping[str, object]],
    near_plane_m: float = 1.0e-4,
) -> dict[str, dict]:
    """다섯 label-enabled face의 camera별 amodal polygon과 가시성 flag를 만든다.

    각 camera quaternion은 ROS optical convention(camera +Z forward, +X right,
    +Y down)의 camera-to-world ``(w,x,y,z)``여야 한다.
    """

    faces = assignment.get("faces")
    if not isinstance(faces, Mapping) or set(faces) != set(FACE_IDS):
        raise ValueError("assignment must contain all six physical faces")
    center = _vector(box_center_w, size=3, name="box_center_w")
    half_extents = _vector(half_extents_b, size=3, name="half_extents_b")
    if np.any(half_extents <= 0.0):
        raise ValueError("half_extents_b must be positive")
    box_rotation = quaternion_wxyz_to_matrix(box_quaternion_wxyz)

    corners_w = {
        face_id: center + _face_corners_local(face_id, half_extents) @ box_rotation.T
        for face_id in FACE_IDS
    }
    result = {}
    for camera_name, calibration in cameras.items():
        camera_position = _vector(
            calibration.get("position_w"), size=3, name=f"{camera_name}.position_w"
        )
        camera_rotation = quaternion_wxyz_to_matrix(
            calibration.get("quaternion_wxyz_ros")
        )
        intrinsics = np.asarray(calibration.get("intrinsics"), dtype=np.float64)
        if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
            raise ValueError(f"{camera_name}.intrinsics must be finite 3x3")
        width = int(calibration.get("image_width", 0))
        height = int(calibration.get("image_height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"{camera_name} image size must be positive")

        camera_faces = {}
        for face_id in FACE_IDS:
            face = faces[face_id]
            enabled = bool(face.get("image_label_enabled"))
            # R/L 의미는 episode 시작 assignment에 고정하지만, polygon geometry는
            # 현재 timestep의 box pose로 다시 계산한다.
            local_normal = _vector(
                face.get("local_normal"), size=3, name=f"{face_id}.local_normal"
            )
            world_normal = box_rotation @ local_normal
            world_face_center = corners_w[face_id].mean(axis=0)
            front_facing = float(np.dot(world_normal, camera_position - world_face_center)) > 0.0
            points_camera = (corners_w[face_id] - camera_position) @ camera_rotation
            all_in_front = bool(np.all(points_camera[:, 2] > near_plane_m))
            clipped = np.empty((0, 2), dtype=np.float64)
            raw_uv = np.empty((0, 2), dtype=np.float64)
            if enabled and front_facing and all_in_front:
                homogeneous = points_camera @ intrinsics.T
                raw_uv = homogeneous[:, :2] / homogeneous[:, 2:3]
                clipped = clip_polygon_to_image(raw_uv, width=width, height=height)
            visible = bool(enabled and front_facing and all_in_front and len(clipped) >= 3)
            camera_faces[face_id] = {
                # physical local ID와 별도로, VLM이 RGB에서 식별할 수 있는 고정 world
                # compass key(NORTH/SOUTH/EAST/WEST/TOP)를 함께 보존한다.
                "visual_key": str(face.get("visual_key")),
                "semantic_label": str(face.get("semantic_label")),
                "image_label_enabled": enabled,
                "front_facing": front_facing,
                "all_corners_in_front": all_in_front,
                "visible_in_camera": visible,
                "amodal_polygon_uv": raw_uv.tolist() if visible else [],
                "clipped_polygon_uv": clipped.tolist() if visible else [],
            }
        result[camera_name] = {
            "image_width": width,
            "image_height": height,
            "intrinsics": intrinsics.tolist(),
            "position_w": camera_position.tolist(),
            "quaternion_wxyz_ros": _vector(
                calibration.get("quaternion_wxyz_ros"),
                size=4,
                name=f"{camera_name}.quaternion_wxyz_ros",
            ).tolist(),
            "faces": camera_faces,
        }
    return result


def visible_face_union(camera_labels: Mapping[str, Mapping[str, object]]) -> set[str]:
    """여러 camera 중 하나 이상에서 polygon이 있는 physical face ID 집합."""

    return {
        face_id
        for camera in camera_labels.values()
        for face_id, face in camera.get("faces", {}).items()
        if face.get("visible_in_camera") is True
    }


def verify_polygon_depth_visibility(
    *,
    polygon_uv,
    depth_image,
    intrinsics,
    camera_position_w,
    camera_quaternion_wxyz_ros,
    face_center_w,
    face_normal_w,
    absolute_tolerance_m: float = 0.012,
    relative_tolerance: float = 0.005,
    minimum_visible_pixel_count: int = 64,
    minimum_visible_pixel_fraction: float = 0.25,
) -> dict:
    """face polygon 내부의 rendered depth가 실제 face plane과 맞는지 검사한다.

    ``visible_in_camera`` 같은 back-face/polygon 검사는 물체 가림을 알 수 없다. 이
    함수는 각 pixel의 ROS optical ray(+Z forward)를 world face plane과 교차시켜
    예상 optical-Z를 얻고, 렌더된 ``distance_to_image_plane``과 비교한다. 로봇 link가
    앞을 가리면 측정 depth가 더 짧아지므로 visible pixel에서 제외된다.
    """

    polygon = np.asarray(polygon_uv, dtype=np.float64)
    depth = np.asarray(depth_image, dtype=np.float64).squeeze()
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"depth_image must be 2D after squeeze, got {depth.shape}")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsics must be finite 3x3")
    if polygon.ndim != 2 or polygon.shape[1:] != (2,):
        raise ValueError(f"polygon_uv must be Nx2, got {polygon.shape}")
    if polygon.size and not np.isfinite(polygon).all():
        raise ValueError("polygon_uv contains NaN or Inf")
    if absolute_tolerance_m <= 0.0 or relative_tolerance < 0.0:
        raise ValueError("depth tolerances must be positive/non-negative")
    if minimum_visible_pixel_count <= 0 or not 0.0 < minimum_visible_pixel_fraction <= 1.0:
        raise ValueError("minimum RGB visibility thresholds are invalid")

    checked = polygon.shape[0] >= 3
    if not checked:
        return {
            "depth_occlusion_checked": False,
            "geometric_polygon_pixel_count": 0,
            "depth_visible_pixel_count": 0,
            "depth_visible_pixel_fraction": 0.0,
            "visible_in_rgb": False,
        }
    height, width = depth.shape
    # OpenCV 없이 convex polygon 내부의 integer pixel center를 구한다. 이 유틸은
    # Isaac/GR00T가 없는 label-audit 환경에서도 동일하게 테스트할 수 있어야 한다.
    u_min = max(0, int(np.floor(np.min(polygon[:, 0]))))
    u_max = min(width - 1, int(np.ceil(np.max(polygon[:, 0]))))
    v_min = max(0, int(np.floor(np.min(polygon[:, 1]))))
    v_max = min(height - 1, int(np.ceil(np.max(polygon[:, 1]))))
    if u_min > u_max or v_min > v_max:
        v_pixels = np.empty(0, dtype=np.int64)
        u_pixels = np.empty(0, dtype=np.int64)
    else:
        grid_u, grid_v = np.meshgrid(
            np.arange(u_min, u_max + 1, dtype=np.float64),
            np.arange(v_min, v_max + 1, dtype=np.float64),
        )
        points = np.stack((grid_u.reshape(-1), grid_v.reshape(-1)), axis=-1)
        edge_start = polygon
        edge_end = np.roll(polygon, -1, axis=0)
        edges = edge_end - edge_start
        relative = points[:, None, :] - edge_start[None, :, :]
        cross = (
            edges[None, :, 0] * relative[:, :, 1]
            - edges[None, :, 1] * relative[:, :, 0]
        )
        inside = np.all(cross >= -1.0e-7, axis=1) | np.all(
            cross <= 1.0e-7, axis=1
        )
        selected = points[inside].astype(np.int64)
        u_pixels = selected[:, 0] if len(selected) else np.empty(0, dtype=np.int64)
        v_pixels = selected[:, 1] if len(selected) else np.empty(0, dtype=np.int64)
    geometric_pixels = int(len(u_pixels))
    if geometric_pixels == 0:
        return {
            "depth_occlusion_checked": True,
            "geometric_polygon_pixel_count": 0,
            "depth_visible_pixel_count": 0,
            "depth_visible_pixel_fraction": 0.0,
            "visible_in_rgb": False,
        }

    homogeneous = np.stack(
        (
            u_pixels.astype(np.float64),
            v_pixels.astype(np.float64),
            np.ones(geometric_pixels, dtype=np.float64),
        ),
        axis=-1,
    )
    rays_camera = homogeneous @ np.linalg.inv(matrix).T
    camera_rotation = quaternion_wxyz_to_matrix(camera_quaternion_wxyz_ros)
    rays_world = rays_camera @ camera_rotation.T
    camera_position = _vector(camera_position_w, size=3, name="camera_position_w")
    face_center = _vector(face_center_w, size=3, name="face_center_w")
    face_normal = _vector(face_normal_w, size=3, name="face_normal_w")
    face_normal_norm = float(np.linalg.norm(face_normal))
    if face_normal_norm < 1.0e-12:
        raise ValueError("face_normal_w has zero norm")
    face_normal /= face_normal_norm
    numerator = float(np.dot(face_normal, face_center - camera_position))
    denominator = rays_world @ face_normal
    expected_depth = np.divide(
        numerator,
        denominator,
        out=np.full_like(denominator, np.nan),
        where=np.abs(denominator) > 1.0e-9,
    )
    measured_depth = depth[v_pixels, u_pixels]
    tolerance = np.maximum(
        float(absolute_tolerance_m),
        float(relative_tolerance) * np.abs(expected_depth),
    )
    matches = (
        np.isfinite(measured_depth)
        & np.isfinite(expected_depth)
        & (expected_depth > 0.0)
        & (np.abs(measured_depth - expected_depth) <= tolerance)
    )
    visible_pixels = int(np.count_nonzero(matches))
    visible_fraction = visible_pixels / geometric_pixels
    return {
        "depth_occlusion_checked": True,
        "geometric_polygon_pixel_count": geometric_pixels,
        "depth_visible_pixel_count": visible_pixels,
        "depth_visible_pixel_fraction": float(visible_fraction),
        "visible_in_rgb": bool(
            visible_pixels >= minimum_visible_pixel_count
            and visible_fraction >= minimum_visible_pixel_fraction
        ),
    }
