"""Portable compatibility layer for the original per-task training entrypoints."""
from __future__ import annotations
import os
from pathlib import Path
from mavla_paths import resolve_path, configure_caches, selected_gpu

PLATFORM = "portable"
HOST = "configured-workstation"
BASE = Path(resolve_path("home"))
REPO = Path(resolve_path("isaaclab"))
TASK = Path(__file__).resolve().parent
GROOT_REPO = Path(resolve_path("groot"))
OPENPI_REPO = Path(resolve_path("openpi"))
RUNS = REPO / ("chair_runs" if TASK.name == "PegInHole_Middle_Chair_v1" else "logs/flipboxes_v2/a100_runs")
PRETRAINED = Path(resolve_path("cache"))
GROOT_BASE = Path(os.environ.get("MAVLA_GROOT_BASE", str(PRETRAINED / "groot_base")))
PI_BASE = Path(os.environ.get("MAVLA_PI_BASE", str(PRETRAINED / "pi05_base/params")))
PI05_BASE = PI_BASE
GROOT_ALLOWED_GPUS = tuple(int(x) for x in os.environ.get("MAVLA_ALLOWED_GPUS", "0").split(","))
PI05_ALLOWED_GPUS = GROOT_ALLOWED_GPUS
GPU_ASSIGNMENTS = {
    backend: {agent: int(selected_gpu(backend, agent)) for agent in ("north", "south", "north_left", "north_right", "south_left", "south_right")}
    for backend in ("groot", "pi05")
}


def inside(path):
    path = Path(path).expanduser().resolve()
    allowed = (REPO.resolve(), BASE.resolve(), PRETRAINED.resolve())
    if os.environ.get("MAVLA_ARTIFACT_ROOT"):
        allowed = (*allowed, Path(os.environ["MAVLA_ARTIFACT_ROOT"]).expanduser().resolve())
    if os.environ.get("MAVLA_RELEASE_ROOT"):
        allowed = (*allowed, Path(os.environ["MAVLA_RELEASE_ROOT"]).expanduser().resolve())
    if not any(path.is_relative_to(root) for root in allowed):
        raise ValueError(f"Artifact path is outside configured workspace roots: {path}")
    return path


def configure(*args, backend="groot", agent=None):
    # FlipBoxes originally uses configure(backend, agent); Chair uses configure(agent, backend=...).
    if len(args) == 2:
        backend, agent = args
    elif len(args) == 1:
        agent = args[0]
    elif len(args) > 2:
        raise TypeError("Expected configure(agent) or configure(backend, agent)")
    configure_caches(RUNS)
    if agent is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = selected_gpu(backend, agent)
    return RUNS
