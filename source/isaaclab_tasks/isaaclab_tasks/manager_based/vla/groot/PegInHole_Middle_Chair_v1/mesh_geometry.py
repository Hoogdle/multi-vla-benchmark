"""Dependency-light extraction of the authored chair socket geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .task_contract import SOCKET_FOR_AGENT


@dataclass(frozen=True)
class SocketGeometry:
    root_xz: np.ndarray
    leg_to_frame: np.ndarray
    outward_xz: np.ndarray
    socket_span_m: float
    connector_depth_m: float
    fit_angle_deg: float
    fit_rms_m: float


def read_obj_vertices(path: str | Path) -> np.ndarray:
    path = Path(path)
    return np.asarray(
        [
            [float(value) for value in line.split()[1:4]]
            for line in path.read_text().splitlines()
            if line.startswith("v ")
        ],
        dtype=np.float64,
    )


def leg_section_vertices(path: str | Path, section_y: float) -> np.ndarray:
    """Intersect the triangle mesh with one local-Y grasp plane."""

    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append(
                [int(value.split("/")[0]) - 1 for value in line.split()[1:]]
            )
    vertices = np.asarray(vertices, dtype=np.float64)
    points = []
    for face in faces:
        triangle = vertices[face]
        for first, second in ((0, 1), (1, 2), (2, 0)):
            y0, y1 = triangle[first, 1], triangle[second, 1]
            if (y0 - section_y) * (y1 - section_y) <= 0.0 and abs(y1 - y0) > 1e-9:
                fraction = (section_y - y0) / (y1 - y0)
                if 0.0 <= fraction <= 1.0:
                    points.append(
                        triangle[first] + fraction * (triangle[second] - triangle[first])
                    )
    if not points:
        raise ValueError(f"No mesh intersection at leg section y={section_y}")
    return np.unique(np.round(np.asarray(points), 8), axis=0)


def leg_grasp_center(path: str | Path, section_y: float) -> np.ndarray:
    """Return the local center of the complete shaft cross-section."""

    section = leg_section_vertices(path, section_y)
    if len(section) < 4:
        raise RuntimeError(
            f"Chair leg grasp section at y={section_y} has only {len(section)} points"
        )
    return 0.5 * (section.min(axis=0) + section.max(axis=0))


def _chamfer_fit(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    reflected = source * np.array([1.0, -1.0])
    source_centered = reflected - reflected.mean(axis=0)
    target_center = target.mean(axis=0)
    best = None
    for angle in np.linspace(-math.pi, math.pi, 7201):
        cosine, sine = math.cos(angle), math.sin(angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        transformed = source_centered @ rotation.T + target_center
        distances = np.sum((transformed[:, None] - target[None]) ** 2, axis=2)
        score = math.sqrt(
            0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean())
        )
        if best is None or score < best[0]:
            best = (score, angle, rotation)
    _, angle, rotation = best
    mapping = rotation @ np.diag([1.0, -1.0])
    translation = target_center - mapping @ source.mean(axis=0)
    return mapping, translation, angle


def extract_socket_geometry(
    chair_asset_dir: str | Path, *, asset_scale: float
) -> dict[str, SocketGeometry]:
    """Return geometry keyed by the fixed agent/socket service assignment."""

    chair_dir = Path(chair_asset_dir)
    frame = read_obj_vertices(chair_dir / "TriangleChair_Frame.obj")
    leg = read_obj_vertices(chair_dir / "TriangleChair_Leg.obj")
    shoulder = leg[np.isclose(leg[:, 1], 0.4), :][:, [0, 2]]
    connector_depth_m = float((0.4 - leg[:, 1].min()) * asset_scale)
    cap = frame[(frame[:, 1] > 0.29) & (frame[:, 1] < 0.31)]
    groups = {
        "south_left": cap[cap[:, 0] < -1.0][:, [0, 2]],
        "south_right": cap[cap[:, 0] > 1.0][:, [0, 2]],
        "north_left": cap[cap[:, 2] < 0.0][:, [0, 2]],
    }
    result = {}
    for agent, target in groups.items():
        if len(shoulder) != 9 or len(target) != 9:
            raise RuntimeError(
                f"Unexpected chair mesh section for {agent}: {len(shoulder)} -> {len(target)}"
            )
        mapping, root_xz, angle = _chamfer_fit(shoulder, target)
        transformed = shoulder @ mapping.T + root_xz
        nearest = np.linalg.norm(
            transformed[:, None] - target[None], axis=2
        ).min(axis=1)
        outward_xz = target.mean(axis=0)
        outward_xz /= np.linalg.norm(outward_xz)
        socket_projection = target @ outward_xz
        result[agent] = SocketGeometry(
            root_xz=root_xz,
            leg_to_frame=np.array(
                [
                    [mapping[0, 0], 0.0, mapping[0, 1]],
                    [0.0, -1.0, 0.0],
                    [mapping[1, 0], 0.0, mapping[1, 1]],
                ]
            ),
            outward_xz=outward_xz,
            socket_span_m=float(np.ptp(socket_projection) * asset_scale),
            connector_depth_m=connector_depth_m,
            fit_angle_deg=math.degrees(angle),
            fit_rms_m=float(np.sqrt(np.mean(nearest**2)) * asset_scale),
        )
    if set(result) != set(SOCKET_FOR_AGENT):
        raise AssertionError("Mesh extraction and chair task agents disagree")
    return result
