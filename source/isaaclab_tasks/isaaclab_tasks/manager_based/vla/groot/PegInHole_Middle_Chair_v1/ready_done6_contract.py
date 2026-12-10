"""Six-dimensional VLA-visible coordination contract for Chair assembly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .training_contract import AGENTS, digest


MEMORY_CONTRACT = "ready_done_latches_6d_v1"
MEMORY_DIM = 6
STATE_DIM = 15
READY_MEMORY_SLICE = slice(16, 19)
DONE_MEMORY_SLICE = slice(25, 28)
SOURCE_STATE_DIM = 41
SOURCE_MEMORY_DIM = 32
PREDECESSOR = {
    "north_left": None,
    "south_left": "north_left",
    "south_right": "south_left",
}


def project_memory(memory: list[float] | np.ndarray) -> np.ndarray:
    value = np.asarray(memory, dtype=np.float32)
    if value.shape != (SOURCE_MEMORY_DIM,) or not np.isfinite(value).all():
        raise ValueError("Chair source memory must be a finite 32D vector")
    projected = np.r_[value[READY_MEMORY_SLICE], value[DONE_MEMORY_SLICE]]
    if projected.shape != (MEMORY_DIM,):
        raise AssertionError("Chair READY/DONE memory projection changed")
    return projected.astype(np.float32)


def project_state(state: list[float] | np.ndarray) -> np.ndarray:
    value = np.asarray(state, dtype=np.float32)
    if value.shape != (SOURCE_STATE_DIM,) or not np.isfinite(value).all():
        raise ValueError("Chair source state must be a finite 41D vector")
    return np.r_[value[:9], project_memory(value[9:])].astype(np.float32)


def static_instruction(agent: str, spatial_leg: str, socket: str) -> str:
    if agent not in AGENTS:
        raise ValueError(f"Unknown Chair agent: {agent}")
    predecessor = PREDECESSOR[agent]
    gate = (
        "You may begin immediately."
        if predecessor is None
        else f"Do not enter the shared workspace until DONE_{predecessor} is 1."
    )
    button = (
        " After all three DONE bits are 1, press the red completion button and return home."
        if agent == "north_left"
        else ""
    )
    return (
        f"You are robot {agent}. Assemble {spatial_leg} into {socket}. {gate} "
        "Request access when eligible, grasp the leg by its shaft, carry it to the "
        "no-contact pre-insertion pose, publish READY_INSERT, insert along the socket "
        "axis, release it, retreat to your episode-start home pose, and publish DONE."
        f"{button}"
    )


def validate_dataset(root: Path) -> dict:
    root = root.expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("schema") != "chair_groot_ready_done6_v1"
        or manifest.get("memory_contract") != MEMORY_CONTRACT
        or manifest.get("memory_dim") != MEMORY_DIM
        or manifest.get("state_dim") != STATE_DIM
        or manifest.get("physical_episodes") != 40
        or manifest.get("dataset_fps") != 50
        or manifest.get("source_camera_fps") != 10
        or manifest.get("instruction_contract")
        != "episode_static_assignment_and_predecessor_v1"
        or set(manifest.get("agents", {})) != set(AGENTS)
        or manifest.get("training_ready") is not True
    ):
        raise ValueError("Chair READY/DONE-6D dataset contract failed")
    audit = json.loads((root / "audit.json").read_text())
    if audit.get("passed") is not True or audit.get("schema") != "chair_ready_done6_audit_v1":
        raise ValueError("Chair READY/DONE-6D dataset audit is absent")
    for relative, expected in audit.get("files_sha256", {}).items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Chair READY/DONE-6D artifact changed: {relative}")
    for agent, report in manifest["agents"].items():
        info = json.loads((root / "groot" / agent / "meta/info.json").read_text())
        if (
            info.get("total_episodes") != 40
            or info.get("total_frames") != report.get("frames")
            or info.get("features", {}).get("observation.state", {}).get("shape") != [STATE_DIM]
        ):
            raise ValueError(f"Chair READY/DONE-6D metadata failed for {agent}")
    return manifest
