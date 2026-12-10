"""Portable CoverObjects artifact and dependency locations."""
import argparse
import json
import os
from pathlib import Path
from mavla_paths import resolve_path, configure_caches as _configure_caches

TASK = "CoverObjects_FourAgents_v2"
SERVER_PROFILE = "portable"
SERVER_HOST = "configured-workstation"
SERVER_BASE = Path(resolve_path("home"))
SERVER_REPO = Path(resolve_path("isaaclab"))
RUN_ROOT = Path(os.environ.get("MAVLA_COVEROBJECTS_RUN_ROOT", str(SERVER_REPO / "coverobjects_runs"))).expanduser().resolve()
ISAAC_PYTHON = Path(resolve_path("isaac_python"))
GROOT_PYTHON = Path(resolve_path("groot_python"))
PI_PYTHON = Path(resolve_path("pi_python"))
GROOT_REPO = Path(resolve_path("groot"))
OPENPI_REPO = Path(resolve_path("openpi"))
ALLOWED_GPUS = tuple(int(x) for x in os.environ.get("MAVLA_ALLOWED_GPUS", "0").split(","))
SUBDIRECTORIES = (
    "datasets/raw", "datasets/lerobot", "datasets/groot", "datasets/pi05", "datasets/qwen",
    "checkpoints/groot", "checkpoints/pi05", "checkpoints/qwen", "evaluations", "logs", "cache",
)


def checkout_root():
    if not (SERVER_REPO / "isaaclab.sh").is_file():
        raise RuntimeError(f"ISAACLAB_ROOT is not an IsaacLab checkout: {SERVER_REPO}")
    return SERVER_REPO


def require_server():
    """Keep the original interface while allowing any configured workstation."""
    checkout_root()


def artifact_path(path):
    require_server()
    path = Path(path).expanduser().resolve()
    allowed = [RUN_ROOT]
    for variable in ("MAVLA_ARTIFACT_ROOT", "MAVLA_RELEASE_ROOT"):
        value = os.environ.get(variable)
        if value:
            allowed.extend((Path(value).expanduser().resolve() / category / "CoverObjects")
                           for category in ("datasets", "checkpoints"))
    if not any(path.is_relative_to(root) and path != root for root in allowed):
        raise ValueError(f"Artifacts must be BELOW {RUN_ROOT}: {path}")
    return path


def configure_caches():
    require_server()
    _configure_caches(RUN_ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true")
    args = parser.parse_args()
    if args.initialize:
        for name in SUBDIRECTORIES:
            artifact_path(RUN_ROOT / name).mkdir(parents=True, exist_ok=True)
    print(json.dumps({"task": TASK, "code_root": str(checkout_root()), "artifact_root": str(RUN_ROOT), "directories": SUBDIRECTORIES}, indent=2))


if __name__ == "__main__":
    main()
