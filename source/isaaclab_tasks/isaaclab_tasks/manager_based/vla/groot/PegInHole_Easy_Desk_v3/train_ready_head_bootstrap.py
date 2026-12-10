#!/usr/bin/env python3
"""Run the official GR00T fine-tuner with the Desk-specific READY head."""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import importlib.util
import math
import os
from pathlib import Path
import sys

import torch
import tyro

from gr00t.model.gr00t_n1 import GR00T_N1_5

from .ready_head_model import install_from_pretrained_patch


def main() -> None:
    official_repo = Path(
        os.environ.get("GROOT_OFFICIAL_REPO", str(Path(_mavla_path('groot', ''))))
    ).expanduser().resolve()
    script = official_repo / "scripts" / "gr00t_finetune.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    spec = importlib.util.spec_from_file_location("official_gr00t_finetune", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {script}")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)

    raw_weight = os.environ.get("GROOT_READY_POSITIVE_SAMPLE_WEIGHT")
    if raw_weight is None:
        raise RuntimeError("GROOT_READY_POSITIVE_SAMPLE_WEIGHT is required")
    positive_weight = float(raw_weight)
    if not math.isfinite(positive_weight) or positive_weight <= 0.0:
        raise ValueError("Desk READY positive sample weight must be finite and positive")

    install_from_pretrained_patch(
        GR00T_N1_5, positive_sample_weight=positive_weight
    )
    config = tyro.cli(official.ArgsConfig)
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if config.num_gpus != 1 or available_gpus < 1:
        raise ValueError("Desk READY training supports exactly one visible GPU")
    official.main(config)


if __name__ == "__main__":
    main()
