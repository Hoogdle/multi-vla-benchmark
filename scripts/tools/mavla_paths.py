"""Configurable filesystem locations shared by the released benchmark code.

This module intentionally imports no simulator or model framework.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys


def isaaclab_root() -> Path:
    value = os.environ.get("ISAACLAB_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "isaaclab.sh").is_file():
            return parent
    raise RuntimeError("Set ISAACLAB_ROOT and source scripts/env.sh before running the benchmark")


def resolve_path(kind: str, suffix: str = "") -> str:
    """Resolve a portable replacement for an archived machine-specific path."""
    repo = isaaclab_root()
    workspace = Path(os.environ.get("MAVLA_WORK_ROOT", str(repo.parent))).expanduser()
    cache = Path(os.environ.get("MAVLA_CACHE_ROOT", str(repo / ".cache/multiagent_vla"))).expanduser()
    roots = {
        "isaaclab": repo,
        "home": workspace,
        "cache": cache,
        "groot": Path(os.environ.get("MAVLA_GROOT_REPO", str(workspace / "Isaac-GR00T"))),
        "openpi": Path(os.environ.get("MAVLA_OPENPI_REPO", str(workspace / "openpi"))),
        "qwen": Path(os.environ.get("MAVLA_QWEN_REPO", str(workspace / "Qwen2.5-VL"))),
        "isaac_python": Path(os.environ.get("MAVLA_ISAAC_PYTHON", sys.executable)),
        "groot_python": Path(os.environ.get("MAVLA_GROOT_PYTHON", sys.executable)),
        "pi_python": Path(os.environ.get("MAVLA_PI_PYTHON", sys.executable)),
    }
    if kind not in roots:
        raise ValueError(f"Unknown benchmark path kind: {kind}")
    return str((roots[kind].expanduser() / suffix) if suffix else roots[kind].expanduser())


def configure_caches(run_root: Path) -> None:
    locations = {
        "HF_HOME": "huggingface", "HF_DATASETS_CACHE": "huggingface/datasets",
        "HF_LEROBOT_HOME": "lerobot", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
        "OPENPI_DATA_HOME": "openpi", "TMPDIR": "tmp", "JAX_COMPILATION_CACHE_DIR": "jax",
        "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib",
        "WANDB_DIR": "wandb",
    }
    for name, suffix in locations.items():
        path = run_root / "cache" / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(path))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def selected_gpu(backend: str, agent: str) -> str:
    """Allow separate devices without imposing the original eight-GPU layout."""
    key = f"MAVLA_{backend}_{agent}_GPU".upper()
    return os.environ.get(key, os.environ.get("MAVLA_GPU", "0"))
