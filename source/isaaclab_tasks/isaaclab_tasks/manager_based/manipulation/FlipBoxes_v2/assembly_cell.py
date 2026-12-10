# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural modular assembly-cell background for IsaacLab.

The cell is deliberately built from lightweight USD primitives.  It therefore
has no Nucleus dependency and can be cloned into vectorized training scenes.
The useful manipulation volume above the centre of the workbench is kept clear.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.utils import configclass
from pxr import Usd


Color = tuple[float, float, float]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class CameraPreset:
    """Camera pose expressed as eye and target points in world coordinates."""

    eye: Vec3
    target: Vec3


@dataclass
class AssemblyCellCfg:
    """Configuration for :func:`spawn_assembly_cell`.

    ``detail="training"`` omits small visual props and most transparent fence
    panels.  Structural collisions are limited to the floor, workbench, robot
    mount, supply rack, and conveyor; decorative objects never participate in
    physics.
    """

    prim_path: str = "/World/AssemblyCell"
    origin: Vec3 = (0.0, 0.0, 0.0)
    layout: Literal["cell", "hybrid"] = "cell"
    detail: Literal["paper", "training"] = "paper"
    enable_collisions: bool = True
    include_lights: bool = True
    include_safety_fence: bool = True
    include_floor_markings: bool = True
    include_floor_slab: bool = True
    include_process_equipment: bool = True
    include_semantics: bool = False


# The palette is intentionally restrained so that task objects remain salient.
PALETTE: dict[str, Color] = {
    "floor": (0.17, 0.19, 0.21),
    "floor_inset": (0.235, 0.255, 0.27),
    "charcoal": (0.075, 0.09, 0.105),
    "steel": (0.36, 0.40, 0.43),
    "aluminum": (0.58, 0.62, 0.65),
    "panel": (0.78, 0.81, 0.82),
    "blue": (0.035, 0.34, 0.63),
    "blue_dark": (0.025, 0.16, 0.30),
    "orange": (0.96, 0.33, 0.055),
    "yellow": (1.00, 0.70, 0.025),
    "green": (0.04, 0.78, 0.30),
    "red": (0.93, 0.06, 0.045),
    "screen": (0.025, 0.17, 0.22),
    "glass": (0.19, 0.42, 0.50),
    "belt": (0.055, 0.065, 0.072),
}


def _material(
    color: Color,
    *,
    metallic: float = 0.0,
    roughness: float = 0.55,
    opacity: float = 1.0,
    emissive: Color = (0.0, 0.0, 0.0),
) -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(
        diffuse_color=color,
        metallic=metallic,
        roughness=roughness,
        opacity=opacity,
        emissive_color=emissive,
    )


class _CellBuilder:
    def __init__(self, cfg: AssemblyCellCfg):
        self.cfg = cfg
        self.root = cfg.prim_path.rstrip("/")
        self.paths: list[str] = []

    def _path(self, relative_path: str) -> str:
        return f"{self.root}/{relative_path.strip('/')}"

    def cuboid(
        self,
        relative_path: str,
        size: Vec3,
        position: Vec3,
        color: Color,
        *,
        collision: bool = False,
        metallic: float = 0.0,
        roughness: float = 0.55,
        opacity: float = 1.0,
        emissive: Color = (0.0, 0.0, 0.0),
        semantic: str | None = None,
    ) -> str:
        path = self._path(relative_path)
        shape = sim_utils.CuboidCfg(
            size=size,
            collision_props=(
                sim_utils.CollisionPropertiesCfg() if collision and self.cfg.enable_collisions else None
            ),
            visual_material=_material(
                color,
                metallic=metallic,
                roughness=roughness,
                opacity=opacity,
                emissive=emissive,
            ),
            semantic_tags=([("class", semantic)] if semantic and self.cfg.include_semantics else None),
        )
        shape.func(path, shape, translation=position)
        self.paths.append(path)
        return path

    def cylinder(
        self,
        relative_path: str,
        radius: float,
        height: float,
        position: Vec3,
        color: Color,
        *,
        axis: Literal["X", "Y", "Z"] = "Z",
        collision: bool = False,
        metallic: float = 0.0,
        emissive: Color = (0.0, 0.0, 0.0),
        semantic: str | None = None,
    ) -> str:
        path = self._path(relative_path)
        shape = sim_utils.CylinderCfg(
            radius=radius,
            height=height,
            axis=axis,
            collision_props=(
                sim_utils.CollisionPropertiesCfg() if collision and self.cfg.enable_collisions else None
            ),
            visual_material=_material(color, metallic=metallic, roughness=0.4, emissive=emissive),
            semantic_tags=([("class", semantic)] if semantic and self.cfg.include_semantics else None),
        )
        shape.func(path, shape, translation=position)
        self.paths.append(path)
        return path


def _spawn_floor(builder: _CellBuilder) -> None:
    if builder.cfg.include_floor_slab:
        builder.cuboid(
            "Floor/Slab", (6.4, 6.0, 0.10), (0.0, 0.15, -0.055), PALETTE["floor"], collision=True
        )
        builder.cuboid("Floor/CellInset", (5.15, 4.15, 0.012), (0.0, 0.34, 0.006), PALETTE["floor_inset"])

    if not builder.cfg.include_floor_markings:
        return
    # Cell boundary and a clear operator aisle.  Thin raised geometry avoids a
    # texture dependency while remaining essentially free in a paper render.
    for name, size, pos in (
        ("BoundaryFront", (5.25, 0.055, 0.014), (0.0, -1.76, 0.015)),
        ("BoundaryBack", (5.25, 0.055, 0.014), (0.0, 2.42, 0.015)),
        ("BoundaryLeft", (0.055, 4.20, 0.014), (-2.60, 0.33, 0.015)),
        ("BoundaryRight", (0.055, 4.20, 0.014), (2.60, 0.33, 0.015)),
        ("AisleFront", (5.15, 0.07, 0.015), (0.0, -1.28, 0.016)),
    ):
        builder.cuboid(f"Floor/Markings/{name}", size, pos, PALETTE["yellow"], roughness=0.75)

    # Short dashed centre line keeps the lower half of the frame visually alive.
    for index, x_pos in enumerate((-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8)):
        builder.cuboid(
            f"Floor/Markings/AisleDash_{index:02d}",
            (0.34, 0.055, 0.015),
            (x_pos, -2.02, 0.016),
            PALETTE["yellow"],
            roughness=0.75,
        )


def _spawn_workbench(builder: _CellBuilder) -> None:
    # 900 mm working surface with a clear 1.0 x 0.75 m manipulation region.
    builder.cuboid("Workbench/Top", (1.85, 1.05, 0.09), (0.0, 0.0, 0.855), PALETTE["panel"], collision=True)
    builder.cuboid("Workbench/TopTrimFront", (1.88, 0.055, 0.13), (0.0, -0.52, 0.84), PALETTE["blue_dark"])
    builder.cuboid(
        "Workbench/LowerShelf",
        (1.58, 0.76, 0.055),
        (0.0, 0.03, 0.27),
        PALETTE["steel"],
        collision=True,
        metallic=0.45,
    )
    for index, (x_pos, y_pos) in enumerate(((-0.78, -0.40), (0.78, -0.40), (-0.78, 0.40), (0.78, 0.40))):
        builder.cuboid(
            f"Workbench/Frame/Leg_{index:02d}",
            (0.075, 0.075, 0.80),
            (x_pos, y_pos, 0.43),
            PALETTE["charcoal"],
            collision=True,
            metallic=0.4,
        )
    builder.cuboid(
        "Workbench/Frame/FrontRail",
        (1.62, 0.07, 0.09),
        (0.0, -0.40, 0.61),
        PALETTE["charcoal"],
        metallic=0.4,
    )
    builder.cuboid("Workbench/Frame/BackRail", (1.62, 0.07, 0.09), (0.0, 0.40, 0.61), PALETTE["charcoal"], metallic=0.4)

    # Standardized interfaces: the robot goes on the rear disc; task fixtures
    # should be placed in the blue assembly zone in front of it.
    builder.cylinder(
        "Workbench/RobotMount",
        radius=0.20,
        height=0.025,
        position=(0.0, 0.31, 0.918),
        color=PALETTE["charcoal"],
        collision=True,
        metallic=0.6,
        semantic="robot_mount",
    )
    builder.cuboid(
        "Workbench/AssemblyZone",
        (0.74, 0.40, 0.012),
        (0.0, -0.21, 0.912),
        PALETTE["blue"],
        roughness=0.65,
        semantic="assembly_zone",
    )
    # Fixture rails make the purpose legible without prescribing one task.
    for index, x_pos in enumerate((-0.31, 0.31)):
        builder.cuboid(
            f"Workbench/FixtureRail_{index:02d}",
            (0.035, 0.34, 0.025),
            (x_pos, -0.21, 0.932),
            PALETTE["aluminum"],
            metallic=0.8,
        )


def _spawn_supply_rack(builder: _CellBuilder) -> None:
    x_center, y_center = -1.68, 0.18
    for index, x_pos in enumerate((x_center - 0.47, x_center + 0.47)):
        builder.cuboid(
            f"PartSupply/Frame/Post_{index:02d}",
            (0.075, 0.075, 1.85),
            (x_pos, y_center + 0.22, 0.94),
            PALETTE["charcoal"],
            collision=True,
            metallic=0.45,
        )
    for level, z_pos in enumerate((0.32, 0.86, 1.40, 1.82)):
        builder.cuboid(
            f"PartSupply/Frame/Shelf_{level:02d}",
            (1.05, 0.55, 0.065),
            (x_center, y_center + 0.20, z_pos),
            PALETTE["steel"],
            collision=True,
            metallic=0.4,
        )
    # Six color-coded bins form a clear part-supply area in the teaser image.
    bin_colors = (
        PALETTE["blue"],
        PALETTE["orange"],
        PALETTE["blue"],
        PALETTE["orange"],
        PALETTE["blue"],
        PALETTE["orange"],
    )
    for index, (z_pos, color) in enumerate(zip((0.58, 0.58, 1.12, 1.12, 1.66, 1.66), bin_colors)):
        x_pos = x_center + (-0.25 if index % 2 == 0 else 0.25)
        builder.cuboid(
            f"PartSupply/Bins/Bin_{index:02d}",
            (0.43, 0.42, 0.22),
            (x_pos, y_center - 0.02, z_pos),
            color,
            collision=builder.cfg.detail == "paper",
            roughness=0.7,
            semantic="part_bin",
        )
        if builder.cfg.detail == "paper":
            builder.cuboid(
                f"PartSupply/Bins/Label_{index:02d}",
                (0.16, 0.012, 0.055),
                (x_pos, y_center - 0.238, z_pos + 0.01),
                PALETTE["panel"],
                roughness=0.8,
            )


def _spawn_conveyor(builder: _CellBuilder) -> None:
    x_center, y_center = 1.62, 0.03
    builder.cuboid("Conveyor/Belt", (1.22, 0.72, 0.075), (x_center, y_center, 0.78), PALETTE["belt"], collision=True)
    for index, y_pos in enumerate((-0.36, 0.42)):
        builder.cuboid(
            f"Conveyor/SideRail_{index:02d}",
            (1.30, 0.045, 0.19),
            (x_center, y_pos, 0.86),
            PALETTE["aluminum"],
            collision=True,
            metallic=0.75,
        )
    for index, x_pos in enumerate((1.10, 2.14)):
        for side, y_pos in enumerate((-0.27, 0.33)):
            builder.cuboid(
                f"Conveyor/Leg_{index:02d}_{side:02d}",
                (0.07, 0.07, 0.76),
                (x_pos, y_pos, 0.38),
                PALETTE["charcoal"],
                collision=True,
                metallic=0.45,
            )
    if builder.cfg.detail == "paper":
        for index, x_pos in enumerate((1.18, 1.40, 1.62, 1.84, 2.06)):
            builder.cylinder(
                f"Conveyor/Rollers/Roller_{index:02d}",
                radius=0.034,
                height=0.64,
                position=(x_pos, y_center, 0.835),
                color=PALETTE["steel"],
                axis="Y",
                metallic=0.75,
            )
        builder.cuboid(
            "Conveyor/InspectionPad",
            (0.38, 0.42, 0.018),
            (1.70, y_center, 0.842),
            PALETTE["green"],
            semantic="inspection_zone",
        )


def _spawn_safety_and_controls(builder: _CellBuilder) -> None:
    if builder.cfg.include_safety_fence:
        post_positions = (
            (-2.50, 2.18), (-1.25, 2.18), (0.0, 2.18), (1.25, 2.18), (2.50, 2.18),
            (-2.50, 1.15), (-2.50, 0.10), (2.50, 1.15), (2.50, 0.10),
        )
        for index, (x_pos, y_pos) in enumerate(post_positions):
            builder.cuboid(
                f"SafetyFence/Posts/Post_{index:02d}",
                (0.075, 0.075, 2.05),
                (x_pos, y_pos, 1.03),
                PALETTE["orange"],
                collision=True,
                metallic=0.3,
            )
        for index, x_pos in enumerate((-1.875, -0.625, 0.625, 1.875)):
            builder.cuboid(
                f"SafetyFence/Panels/Back_{index:02d}",
                (1.17, 0.018, 1.68),
                (x_pos, 2.18, 1.09),
                PALETTE["glass"],
                opacity=0.22 if builder.cfg.detail == "paper" else 0.08,
            )
        if builder.cfg.detail == "paper":
            for side, x_pos in enumerate((-2.50, 2.50)):
                for index, y_pos in enumerate((0.63, 1.66)):
                    builder.cuboid(
                        f"SafetyFence/Panels/Side_{side:02d}_{index:02d}",
                        (0.018, 0.96, 1.68),
                        (x_pos, y_pos, 1.09),
                        PALETTE["glass"],
                        opacity=0.19,
                    )

    # Rear-right electrical cabinet, HMI, and an unmistakable emergency stop.
    builder.cuboid(
        "Controls/Cabinet",
        (0.68, 0.42, 1.55),
        (1.80, 1.68, 0.78),
        PALETTE["panel"],
        collision=True,
        metallic=0.25,
    )
    builder.cuboid("Controls/CabinetDoor", (0.54, 0.018, 1.34), (1.80, 1.455, 0.79), PALETTE["steel"], metallic=0.25)
    builder.cuboid("Controls/HMI/Arm", (0.07, 0.48, 0.07), (1.20, 1.34, 1.43), PALETTE["charcoal"], metallic=0.5)
    builder.cuboid("Controls/HMI/Body", (0.62, 0.12, 0.46), (1.20, 1.08, 1.42), PALETTE["charcoal"], metallic=0.3)
    builder.cuboid(
        "Controls/HMI/Screen",
        (0.49, 0.012, 0.32),
        (1.20, 1.013, 1.43),
        PALETTE["screen"],
        emissive=(0.0, 0.28, 0.42),
        semantic="hmi_screen",
    )
    builder.cuboid("Controls/EStop/Box", (0.20, 0.13, 0.20), (2.18, 1.42, 1.28), PALETTE["yellow"])
    builder.cylinder(
        "Controls/EStop/Button",
        0.062,
        0.06,
        (2.18, 1.335, 1.29),
        PALETTE["red"],
        axis="Y",
        emissive=(0.20, 0.0, 0.0),
        semantic="emergency_stop",
    )

    # Three-state stack light on the cabinet.
    builder.cuboid(
        "Controls/StackLight/Pole",
        (0.035, 0.035, 0.30),
        (1.80, 1.68, 1.70),
        PALETTE["charcoal"],
        metallic=0.5,
    )
    for index, (z_pos, color, emission) in enumerate((
        (1.89, PALETTE["green"], (0.0, 0.32, 0.06)),
        (1.99, PALETTE["yellow"], (0.18, 0.09, 0.0)),
        (2.09, PALETTE["red"], (0.28, 0.0, 0.0)),
    )):
        builder.cylinder(
            f"Controls/StackLight/Segment_{index:02d}",
            0.055,
            0.09,
            (1.80, 1.68, z_pos),
            color,
            emissive=emission,
        )


def _spawn_overhead(builder: _CellBuilder) -> None:
    for index, x_pos in enumerate((-2.32, 2.32)):
        builder.cuboid(
            f"Overhead/Post_{index:02d}",
            (0.09, 0.09, 2.95),
            (x_pos, 1.10, 1.48),
            PALETTE["charcoal"],
            metallic=0.5,
        )
    builder.cuboid("Overhead/CrossBeam", (4.75, 0.10, 0.10), (0.0, 1.10, 2.91), PALETTE["charcoal"], metallic=0.5)
    builder.cuboid("Overhead/SensorRail", (2.20, 0.055, 0.055), (0.0, 0.47, 2.57), PALETTE["aluminum"], metallic=0.75)
    builder.cuboid(
        "Overhead/CameraBody",
        (0.16, 0.13, 0.12),
        (0.0, 0.47, 2.46),
        PALETTE["charcoal"],
        metallic=0.35,
        semantic="overhead_camera",
    )
    builder.cylinder(
        "Overhead/CameraLens",
        0.036,
        0.05,
        (0.0, 0.47, 2.38),
        PALETTE["screen"],
        emissive=(0.0, 0.05, 0.08),
        semantic="overhead_camera",
    )
    if builder.cfg.detail == "paper":
        for index, x_pos in enumerate((-1.15, 1.15)):
            builder.cuboid(
                f"Overhead/LightHousing_{index:02d}",
                (1.30, 0.30, 0.055),
                (x_pos, 0.62, 2.75),
                PALETTE["panel"],
                metallic=0.2,
            )
            builder.cuboid(
                f"Overhead/LightPanel_{index:02d}",
                (1.15, 0.22, 0.012),
                (x_pos, 0.62, 2.715),
                (0.92, 0.95, 1.0),
                emissive=(0.80, 0.88, 1.0),
                semantic="factory_light",
            )

    if builder.cfg.include_lights:
        dome = sim_utils.DomeLightCfg(
            intensity=700.0,
            color=(0.80, 0.86, 0.95),
            visible_in_primary_ray=False,
        )
        dome_path = builder._path("Lighting/Ambient")
        dome.func(dome_path, dome)
        builder.paths.append(dome_path)
        key = sim_utils.DistantLightCfg(
            intensity=1800.0,
            color=(0.92, 0.96, 1.0),
            angle=18.0,
        )
        key_path = builder._path("Lighting/Key")
        key.func(key_path, key, translation=(1.0, -2.0, 5.0))
        builder.paths.append(key_path)


def _spawn_hybrid_floor(builder: _CellBuilder) -> None:
    """Floor and task zoning for a six-robot tabletop/conveyor line."""
    if builder.cfg.include_floor_slab:
        builder.cuboid(
            "Floor/Slab", (8.95, 6.5, 0.10), (-1.275, 0.0, -0.055), PALETTE["floor"], collision=True
        )
        builder.cuboid("Floor/LineInset", (8.20, 5.75, 0.012), (-1.275, 0.0, 0.006), PALETTE["floor_inset"])

    if not builder.cfg.include_floor_markings:
        return

    for name, size, pos, color in (
        ("BoundaryFront", (8.30, 0.06, 0.014), (-1.25, -2.85, 0.015), PALETTE["yellow"]),
        ("BoundaryBack", (8.30, 0.06, 0.014), (-1.25, 2.85, 0.015), PALETTE["yellow"]),
        ("BoundaryLeft", (0.06, 5.75, 0.014), (-5.40, 0.0, 0.015), PALETTE["yellow"]),
        ("BoundaryRight", (0.06, 5.75, 0.014), (2.90, 0.0, 0.015), PALETTE["yellow"]),
        ("ConveyorNorth", (7.20, 0.045, 0.014), (-1.80, 0.47, 0.016), PALETTE["orange"]),
        ("ConveyorSouth", (7.20, 0.045, 0.014), (-1.80, -0.47, 0.016), PALETTE["orange"]),
        ("CrossConveyorWest", (0.045, 5.40, 0.014), (-2.27, 0.0, 0.016), PALETTE["orange"]),
        ("CrossConveyorEast", (0.045, 5.40, 0.014), (-1.33, 0.0, 0.016), PALETTE["orange"]),
    ):
        builder.cuboid(f"Floor/Markings/{name}", size, pos, color, roughness=0.75)

    station_positions = (
        (-2.75, 0.95),
        (-0.85, 0.95),
        (-2.75, -0.95),
        (-0.85, -0.95),
        (0.85, 0.95),
        (0.85, -0.95),
    )
    for index, (x_pos, y_pos) in enumerate(station_positions):
        # L-shaped station corners keep the robot footprint legible without
        # putting raised geometry under the pedestal collision.
        builder.cuboid(
            f"Floor/Markings/Station_{index:02d}_X",
            (0.92, 0.045, 0.014),
            (x_pos, y_pos + (0.47 if y_pos > 0 else -0.47), 0.016),
            PALETTE["blue"],
            roughness=0.75,
        )
        builder.cuboid(
            f"Floor/Markings/Station_{index:02d}_Y",
            (0.045, 0.92, 0.014),
            (x_pos + (0.47 if x_pos > 0 else -0.47), y_pos, 0.016),
            PALETTE["blue"],
            roughness=0.75,
        )


def _spawn_hybrid_process_equipment(builder: _CellBuilder) -> None:
    """Optional preview geometry for the physical equipment owned by a task."""
    if not builder.cfg.include_process_equipment:
        return

    # Crossed conveyors. The north/south copy is lower so the east/west copy
    # forms an unambiguous bridge through the center of the + layout.
    builder.cuboid(
        "Process/ConveyorEastWest/Belt", (7.0, 0.72, 0.09), (-1.80, 0.0, 0.50), PALETTE["belt"], collision=True
    )
    for index, y_pos in enumerate((-0.39, 0.39)):
        builder.cuboid(
            f"Process/ConveyorEastWest/Rail_{index:02d}",
            (7.15, 0.05, 0.18),
            (-1.80, y_pos, 0.57),
            PALETTE["aluminum"],
            collision=True,
            metallic=0.75,
        )
    builder.cuboid(
        "Process/ConveyorNorthSouth/Belt", (0.72, 5.2, 0.09), (-1.80, 0.0, 0.30), PALETTE["belt"], collision=True
    )
    for index, x_pos in enumerate((-0.39, 0.39)):
        builder.cuboid(
            f"Process/ConveyorNorthSouth/Rail_{index:02d}",
            (0.05, 5.35, 0.18),
            (x_pos - 1.80, 0.0, 0.37),
            PALETTE["aluminum"],
            collision=True,
            metallic=0.75,
        )
    if builder.cfg.detail == "paper":
        for index, x_pos in enumerate((-3.0, -2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25, 3.0)):
            builder.cylinder(
                f"Process/ConveyorEastWest/Rollers/Roller_{index:02d}",
                0.035,
                0.66,
                (x_pos - 1.80, 0.0, 0.555),
                PALETTE["steel"],
                axis="Y",
                metallic=0.75,
            )
        for index, y_pos in enumerate((-2.2, -1.45, -0.70, 0.0, 0.70, 1.45, 2.2)):
            builder.cylinder(
                f"Process/ConveyorNorthSouth/Rollers/Roller_{index:02d}",
                0.035,
                0.66,
                (-1.80, y_pos, 0.355),
                PALETTE["steel"],
                axis="X",
                metallic=0.75,
            )

    # Four conveyor robots occupy the quadrants. Two more robots share the
    # dedicated tabletop south of the conveyor cell.
    stations = (
        (-2.75, 0.95),
        (-0.85, 0.95),
        (-2.75, -0.95),
        (-0.85, -0.95),
        (0.85, 0.95),
        (0.85, -0.95),
    )
    for index, (x_pos, y_pos) in enumerate(stations):
        builder.cuboid(
            f"Process/RobotStations/Pedestal_{index:02d}",
            (0.65, 0.65, 0.50),
            (x_pos, y_pos, 0.25),
            PALETTE["charcoal"],
            collision=True,
            metallic=0.35,
            semantic="robot_pedestal",
        )
        builder.cylinder(
            f"Process/RobotStations/Mount_{index:02d}",
            0.19,
            0.025,
            (x_pos, y_pos, 0.515),
            PALETTE["steel"],
            collision=True,
            metallic=0.7,
            semantic="robot_mount",
        )

    for table_id, y_pos in enumerate((0.95, -0.95)):
        builder.cuboid(
            f"Process/Tabletop/Table_{table_id:02d}",
            (0.95, 0.70, 0.52),
            (0.0, y_pos, 0.26),
            PALETTE["steel"],
            collision=True,
            metallic=0.25,
            semantic="tabletop_station",
        )
        builder.cuboid(
            f"Process/Tabletop/TaskZone_{table_id:02d}",
            (0.78, 0.52, 0.014),
            (0.0, y_pos, 0.528),
            PALETTE["blue"],
            roughness=0.7,
            semantic="assembly_zone",
        )


def _spawn_hybrid_factory_shell(builder: _CellBuilder) -> None:
    """Perimeter storage, safety equipment, controls, and overhead truss."""
    # Raw part rack at line entry and finished-goods rack at line exit.
    for side_name, x_center, accent in (("Input", -4.75, PALETTE["blue"]), ("Output", 2.25, PALETTE["green"])):
        for post, x_pos in enumerate((x_center - 0.42, x_center + 0.42)):
            builder.cuboid(
                f"Logistics/{side_name}/Post_{post:02d}",
                (0.07, 0.07, 1.80),
                (x_pos, 2.35, 0.90),
                PALETTE["charcoal"],
                collision=True,
                metallic=0.45,
            )
        for level, z_pos in enumerate((0.35, 0.88, 1.41, 1.78)):
            builder.cuboid(
                f"Logistics/{side_name}/Shelf_{level:02d}",
                (0.95, 0.48, 0.06),
                (x_center, 2.35, z_pos),
                PALETTE["steel"],
                collision=True,
                metallic=0.4,
            )
        for bin_id, z_pos in enumerate((0.61, 1.14, 1.66)):
            builder.cuboid(
                f"Logistics/{side_name}/Bin_{bin_id:02d}",
                (0.70, 0.34, 0.20),
                (x_center, 2.17, z_pos),
                accent,
                collision=builder.cfg.detail == "paper",
                roughness=0.7,
                semantic="part_bin" if side_name == "Input" else "finished_bin",
            )

    builder.cuboid(
        "Controls/Cabinet", (0.72, 0.42, 1.55), (2.48, -2.30, 0.78), PALETTE["panel"], collision=True, metallic=0.25
    )
    builder.cuboid("Controls/HMI/Body", (0.60, 0.13, 0.44), (1.68, -2.26, 1.35), PALETTE["charcoal"], metallic=0.3)
    builder.cuboid(
        "Controls/HMI/Screen",
        (0.48, 0.014, 0.31),
        (1.68, -2.185, 1.36),
        PALETTE["screen"],
        emissive=(0.0, 0.28, 0.42),
        semantic="hmi_screen",
    )
    builder.cuboid("Controls/EStop/Box", (0.20, 0.13, 0.20), (2.10, -2.14, 1.18), PALETTE["yellow"])
    builder.cylinder(
        "Controls/EStop/Button",
        0.062,
        0.06,
        (2.10, -2.055, 1.19),
        PALETTE["red"],
        axis="Y",
        emissive=(0.20, 0.0, 0.0),
        semantic="emergency_stop",
    )

    if builder.cfg.include_safety_fence:
        posts = (
            (-5.35, 2.85),
            (-3.2875, 2.85),
            (-1.225, 2.85),
            (0.8375, 2.85),
            (2.90, 2.85),
            (-5.35, 0.0),
            (2.90, 0.0),
            (-5.35, -2.85),
            (2.90, -2.85),
        )
        for index, (x_pos, y_pos) in enumerate(posts):
            builder.cuboid(
                f"SafetyFence/Post_{index:02d}",
                (0.075, 0.075, 2.0),
                (x_pos, y_pos, 1.0),
                PALETTE["orange"],
                collision=True,
                metallic=0.3,
            )
        if builder.cfg.detail == "paper":
            for index, x_pos in enumerate((-4.32, -2.26, -0.19, 1.87)):
                builder.cuboid(
                    f"SafetyFence/BackPanel_{index:02d}",
                    (1.95, 0.018, 1.65),
                    (x_pos, 2.85, 1.08),
                    PALETTE["glass"],
                    opacity=0.18,
                )

    # Three transverse gantries make the long production direction obvious.
    for gantry, x_pos in enumerate((-4.50, -1.80, 1.20, 2.55)):
        for side, y_pos in enumerate((-2.65, 2.65)):
            builder.cuboid(
                f"Overhead/Gantry_{gantry:02d}/Post_{side:02d}",
                (0.09, 0.09, 2.95),
                (x_pos, y_pos, 1.48),
                PALETTE["charcoal"],
                metallic=0.5,
            )
        builder.cuboid(
            f"Overhead/Gantry_{gantry:02d}/CrossBeam",
            (0.10, 5.38, 0.10),
            (x_pos, 0.0, 2.91),
            PALETTE["charcoal"],
            metallic=0.5,
        )
        if builder.cfg.detail == "paper":
            builder.cuboid(
                f"Overhead/Gantry_{gantry:02d}/LightPanel",
                (0.32, 1.35, 0.025),
                (x_pos, 0.0, 2.82),
                (0.92, 0.95, 1.0),
                emissive=(0.80, 0.88, 1.0),
                semantic="factory_light",
            )

    builder.cuboid("Overhead/SensorRail", (8.0, 0.055, 0.055), (-1.10, 0.0, 2.62), PALETTE["aluminum"], metallic=0.75)
    for camera_id, x_pos in enumerate((-3.20, -1.80, 1.40)):
        builder.cuboid(
            f"Overhead/Cameras/Body_{camera_id:02d}",
            (0.15, 0.12, 0.11),
            (x_pos, 0.0, 2.52),
            PALETTE["charcoal"],
            metallic=0.35,
            semantic="overhead_camera",
        )

    if builder.cfg.include_lights:
        dome = sim_utils.DomeLightCfg(intensity=700.0, color=(0.80, 0.86, 0.95), visible_in_primary_ray=False)
        dome_path = builder._path("Lighting/Ambient")
        dome.func(dome_path, dome)
        builder.paths.append(dome_path)
        key = sim_utils.DistantLightCfg(intensity=1900.0, color=(0.92, 0.96, 1.0), angle=18.0)
        key_path = builder._path("Lighting/Key")
        key.func(key_path, key, translation=(1.0, -2.0, 5.0))
        builder.paths.append(key_path)


def _spawn_hybrid_detail_layer(builder: _CellBuilder) -> None:
    """Add paper-facing architectural detail without changing task physics."""
    # A segmented rear wall gives the open cell a visual horizon and makes the
    # scene read as a factory bay instead of equipment floating on a floor.
    for panel_id, x_pos in enumerate((-4.65, -2.95, -1.25, 0.45, 2.15)):
        panel_color = PALETTE["panel"] if panel_id % 2 == 0 else (0.70, 0.74, 0.76)
        builder.cuboid(
            f"Architecture/RearWall/Panel_{panel_id:02d}",
            (1.60, 0.10, 2.55),
            (x_pos, 3.08, 1.275),
            panel_color,
            roughness=0.72,
            semantic="factory_wall",
        )
    for column_id, x_pos in enumerate((-5.50, -3.80, -2.10, -0.40, 1.30, 3.00)):
        builder.cuboid(
            f"Architecture/RearWall/Column_{column_id:02d}",
            (0.09, 0.17, 2.75),
            (x_pos, 3.02, 1.375),
            PALETTE["charcoal"],
            metallic=0.45,
        )
    builder.cuboid(
        "Architecture/RearWall/KickPlate",
        (8.40, 0.055, 0.24),
        (-1.25, 2.995, 0.12),
        PALETTE["steel"],
        metallic=0.55,
    )
    builder.cuboid(
        "Architecture/RearWall/IdentityStripe",
        (8.40, 0.035, 0.16),
        (-1.25, 2.970, 1.28),
        PALETTE["blue"],
        roughness=0.42,
    )

    if builder.cfg.detail == "paper":
        # High windows and two graphic station headers remain legible in both
        # hero and evaluation views without introducing text/font assets.
        for window_id, x_pos in enumerate((-4.60, -2.90, 0.40, 2.10)):
            builder.cuboid(
                f"Architecture/RearWall/Window_{window_id:02d}",
                (1.22, 0.025, 0.48),
                (x_pos, 2.945, 1.88),
                PALETTE["glass"],
                opacity=0.34,
                roughness=0.22,
                semantic="factory_window",
            )

        for name, x_pos, width, accent in (
            ("ConveyorCell", -1.85, 1.90, PALETTE["orange"]),
            ("TabletopCell", 0.55, 1.55, PALETTE["blue"]),
        ):
            builder.cuboid(
                f"Architecture/StationHeaders/{name}/Board",
                (width, 0.055, 0.38),
                (x_pos, 2.925, 2.32),
                PALETTE["blue_dark"],
                metallic=0.20,
                roughness=0.38,
            )
            builder.cuboid(
                f"Architecture/StationHeaders/{name}/Accent",
                (width - 0.16, 0.018, 0.055),
                (x_pos, 2.890, 2.18),
                accent,
                emissive=tuple(0.25 * channel for channel in accent),
            )

        # Simple geometric pictograms communicate the two benchmark families:
        # a plus for conveyor routing and paired blocks for tabletop assembly.
        builder.cuboid(
            "Architecture/StationHeaders/ConveyorCell/IconHorizontal",
            (0.50, 0.018, 0.055),
            (-1.85, 2.888, 2.35),
            PALETTE["panel"],
            emissive=(0.18, 0.20, 0.22),
        )
        builder.cuboid(
            "Architecture/StationHeaders/ConveyorCell/IconVertical",
            (0.055, 0.018, 0.25),
            (-1.85, 2.887, 2.35),
            PALETTE["panel"],
            emissive=(0.18, 0.20, 0.22),
        )
        for block_id, x_pos in enumerate((0.34, 0.76)):
            builder.cuboid(
                f"Architecture/StationHeaders/TabletopCell/Icon_{block_id:02d}",
                (0.28, 0.018, 0.19),
                (x_pos, 2.887, 2.35),
                PALETTE["panel"],
                emissive=(0.18, 0.20, 0.22),
            )

    # Subtle floor fields visually group the four conveyor quadrants and the
    # two dual-arm tables. They are non-colliding and sit below existing lines.
    if builder.cfg.include_floor_markings:
        builder.cuboid(
            "Floor/ZoneFields/ConveyorCell",
            (4.25, 2.82, 0.006),
            (-1.80, 0.0, 0.010),
            (0.205, 0.225, 0.240),
            roughness=0.82,
        )
        for zone_id, y_pos in enumerate((0.95, -0.95)):
            builder.cuboid(
                f"Floor/ZoneFields/Tabletop_{zone_id:02d}",
                (1.90, 0.82, 0.007),
                (0.0, y_pos, 0.014),
                PALETTE["blue_dark"],
                opacity=0.30,
                roughness=0.78,
            )

    # Overhead cable tray and color-coded service lines tie the gantries into
    # one coherent production bay.
    builder.cuboid(
        "Architecture/Utilities/CableTray",
        (8.0, 0.22, 0.075),
        (-1.10, 2.60, 2.68),
        PALETTE["charcoal"],
        metallic=0.58,
    )
    for service_id, (y_pos, color) in enumerate(((2.55, PALETTE["blue"]), (2.65, PALETTE["orange"]))):
        builder.cuboid(
            f"Architecture/Utilities/ServiceLine_{service_id:02d}",
            (7.7, 0.035, 0.035),
            (-1.10, y_pos, 2.735),
            color,
            metallic=0.25,
        )

    # Low safety bollards occupy otherwise empty corners, adding scale cues
    # while staying well outside every robot workspace.
    for bollard_id, (x_pos, y_pos) in enumerate(((-4.75, -2.20), (-4.75, 2.05), (2.15, -2.20), (2.15, 2.05))):
        builder.cylinder(
            f"Safety/Bollards/Bollard_{bollard_id:02d}",
            0.075,
            0.78,
            (x_pos, y_pos, 0.39),
            PALETTE["yellow"],
            metallic=0.35,
            semantic="safety_bollard",
        )
        builder.cylinder(
            f"Safety/Bollards/Stripe_{bollard_id:02d}",
            0.077,
            0.10,
            (x_pos, y_pos, 0.48),
            PALETTE["charcoal"],
            metallic=0.35,
        )


def _spawn_hybrid_factory(builder: _CellBuilder) -> None:
    _spawn_hybrid_floor(builder)
    _spawn_hybrid_process_equipment(builder)
    _spawn_hybrid_factory_shell(builder)
    _spawn_hybrid_detail_layer(builder)


def spawn_assembly_cell(cfg: AssemblyCellCfg | None = None) -> dict[str, object]:
    """Spawn a paper-ready modular assembly-cell background.

    Returns a small metadata dictionary containing the authored prim paths,
    standardized robot/fixture anchors, and recommended paper/evaluation camera
    poses.  Anchor positions are in world coordinates and include ``cfg.origin``.
    """

    cfg = cfg or AssemblyCellCfg()
    root = cfg.prim_path.rstrip("/")
    sim_utils.create_prim(root, "Xform", translation=cfg.origin)
    builder = _CellBuilder(cfg)

    if cfg.layout == "cell":
        _spawn_floor(builder)
        _spawn_workbench(builder)
        _spawn_supply_rack(builder)
        _spawn_conveyor(builder)
        _spawn_safety_and_controls(builder)
        _spawn_overhead(builder)
    elif cfg.layout == "hybrid":
        _spawn_hybrid_factory(builder)
    else:
        raise ValueError(f"Unsupported assembly-cell layout: {cfg.layout}")

    ox, oy, oz = cfg.origin

    def world(point: Vec3) -> Vec3:
        return (point[0] + ox, point[1] + oy, point[2] + oz)

    if cfg.layout == "hybrid":
        robot_mounts = tuple(
            world(point)
            for point in (
                (-2.75, 0.95, 0.53),
                (-0.85, 0.95, 0.53),
                (-2.75, -0.95, 0.53),
                (-0.85, -0.95, 0.53),
                (0.85, 0.95, 0.53),
                (0.85, -0.95, 0.53),
            )
        )
        robot_rotations = (
            (0.92387953, 0.0, 0.0, -0.38268343),
            (1.0, 0.0, 0.0, 0.0),
            (0.92387953, 0.0, 0.0, 0.38268343),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        cameras = {
            "hero": CameraPreset(eye=world((9.50, -10.50, 6.40)), target=world((-0.25, 0.0, 0.82))),
            "evaluation": CameraPreset(eye=world((-0.25, -0.80, 11.50)), target=world((-0.25, 0.0, 0.0))),
            "side": CameraPreset(eye=world((-9.0, -6.5, 5.1)), target=world((-0.25, 0.0, 0.82))),
        }
        fixture_anchors = (world((0.0, 0.95, 0.56)), world((0.0, -0.95, 0.56)))
        conveyor_anchor = world((-1.80, 0.0, 0.56))
        conveyor_anchors = (world((-1.80, 0.0, 0.56)), world((-1.80, 0.0, 0.36)))
    else:
        robot_mounts = (world((0.0, 0.31, 0.935)),)
        robot_rotations = ((1.0, 0.0, 0.0, 0.0),)
        cameras = {
            "hero": CameraPreset(eye=world((4.55, -5.35, 3.35)), target=world((0.0, 0.25, 1.12))),
            "evaluation": CameraPreset(eye=world((3.35, -4.05, 2.65)), target=world((0.0, 0.05, 1.03))),
            "side": CameraPreset(eye=world((-4.45, -2.65, 2.75)), target=world((0.0, 0.18, 1.04))),
        }
        fixture_anchors = (world((0.0, -0.21, 0.94)),)
        conveyor_anchor = world((1.70, 0.03, 0.87))
        conveyor_anchors = (conveyor_anchor,)

    return {
        "root_prim": root,
        "prim_paths": tuple(builder.paths),
        "layout": cfg.layout,
        "robot_mount": robot_mounts[0],
        "robot_mounts": robot_mounts,
        "robot_rotations": robot_rotations,
        "fixture_anchor": fixture_anchors[0],
        "fixture_anchors": fixture_anchors,
        "conveyor_anchor": conveyor_anchor,
        "conveyor_anchors": conveyor_anchors,
        "supply_anchor": world((-1.68, -0.10, 0.95)),
        "output_anchor": world((1.70, 0.03, 0.87)),
        "cameras": cameras,
    }



def spawn_hybrid_factory_background(
    prim_path: str,
    cfg: "HybridFactoryBackgroundCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Procedurally spawn the non-physical factory shell used by the task."""
    del orientation, kwargs
    spawn_assembly_cell(
        AssemblyCellCfg(
            prim_path=prim_path,
            origin=translation or (0.0, 0.0, 0.0),
            layout="hybrid",
            detail=cfg.detail,
            enable_collisions=False,
            include_lights=False,
            include_safety_fence=True,
            include_floor_markings=True,
            include_floor_slab=False,
            include_process_equipment=False,
        )
    )
    return sim_utils.get_current_stage().GetPrimAtPath(prim_path)


@configclass
class HybridFactoryBackgroundCfg(SpawnerCfg):
    """Spawner config for the compact hybrid factory background."""

    func: Callable = spawn_hybrid_factory_background
    detail: Literal["paper", "training"] = "paper"
