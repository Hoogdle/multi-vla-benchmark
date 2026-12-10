#!/usr/bin/env python3
"""공식 ``gr00t_finetune.py``를 READY-head patch와 함께 실행한다."""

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
        os.environ.get(
            "FLIPBOXES_GROOT_REPO",
            str(Path(_mavla_path('groot', ''))),
        )
    )
    script = official_repo / "scripts" / "gr00t_finetune.py"
    if not script.is_file():
        raise FileNotFoundError(script)
    spec = importlib.util.spec_from_file_location("official_gr00t_finetune", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {script}")
    official = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = official
    spec.loader.exec_module(official)

    raw_positive_weight = os.environ.get("FLIPBOXES_READY_POSITIVE_SAMPLE_WEIGHT")
    if raw_positive_weight is None:
        raise RuntimeError(
            "FLIPBOXES_READY_POSITIVE_SAMPLE_WEIGHT must be supplied by the "
            "dataset-aware training wrapper"
        )
    positive_weight = float(raw_positive_weight)
    if not math.isfinite(positive_weight) or positive_weight <= 0.0:
        raise ValueError(
            "FLIPBOXES_READY_POSITIVE_SAMPLE_WEIGHT must be finite and positive"
        )
    install_from_pretrained_patch(
        GR00T_N1_5, positive_sample_weight=positive_weight
    )
    # official module은 같은 class object를 import하므로 위 classmethod patch가 적용된다.
    config = tyro.cli(official.ArgsConfig)
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if config.num_gpus != 1 or available_gpus < 1:
        raise ValueError("FlipBoxes READY-head bootstrap currently supports exactly one GPU")
    # 물리 GPU 선택은 바깥 train_groot_official.py가 실행 전에 설정한
    # CUDA_VISIBLE_DEVICES만 따른다. 여기서 "0"으로 다시 쓰면 CUDA가 아직 초기화되지
    # 않은 경우 사용자가 요청한 물리 GPU 4가 아니라 물리 GPU 0을 열 수 있다. 공식
    # trainer에는 이미 하나의 visible device만 보이며 그 장치의 논리 index가 0이다.
    official.main(config)


if __name__ == "__main__":
    main()
