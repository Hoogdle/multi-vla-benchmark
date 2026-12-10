#!/usr/bin/env python3
"""Fine-tune only the existing GR00T discrete head with dense causal DONE labels."""
from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import tyro

from gr00t.model.gr00t_n1 import GR00T_N1_5

from .discrete_head_model import install_from_pretrained_patch


def main():
    official_repo = Path(os.environ.get("TAKINGBALLS_GROOT_REPO", str(Path(_mavla_path('groot', '')))))
    script = official_repo / "scripts" / "gr00t_finetune.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    raw = os.environ.get("TAKINGBALLS_DISCRETE_POSITIVE_WEIGHTS")
    if raw is None:
        raise RuntimeError("TAKINGBALLS_DISCRETE_POSITIVE_WEIGHTS is required")
    weights = [float(value) for value in json.loads(raw)]
    if len(weights) != 3:
        raise ValueError("three discrete positive weights are required")

    spec = importlib.util.spec_from_file_location("official_gr00t_dense_done", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {script}")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)
    install_from_pretrained_patch(
        GR00T_N1_5,
        positive_weights=weights,
        load_local_discrete_head=True,
    )
    config = tyro.cli(official.ArgsConfig)
    if config.num_gpus != 1 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("dense-DONE correction requires exactly one visible GPU")
    if config.tune_llm or config.tune_visual or config.tune_projector or config.tune_diffusion_model:
        raise ValueError(
            "dense-DONE correction must freeze LLM, vision, projector, and diffusion motion"
        )
    if not Path(config.base_model_path).expanduser().is_dir():
        raise ValueError("dense-DONE correction requires a local selected checkpoint")
    if "DenseDoneDataConfig" not in config.data_config:
        raise ValueError("dense-DONE correction requires a DenseDoneDataConfig")
    official.main(config)


if __name__ == "__main__":
    main()
