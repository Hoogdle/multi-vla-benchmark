"""외부 task config object로 공식 OpenPI JAX trainer를 실행한다.

upstream ``/home/delee/openpi/scripts/train.py``의 optimizer/checkpoint loop는 복사하거나
수정하지 않고 그대로 호출한다. 이 wrapper는 GPU0 고정, dataset 50개 상한,
실험 directory와 overwrite/resume 선택만 검사한다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

OPENPI_ROOT = Path(os.environ.get("OPENPI_ROOT", _mavla_path('openpi', ''))).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", required=True, help="task PI0.5 config module")
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch_size", type=int, default=32)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true")
    return parser.parse_args()


def load_official_train_module():
    """공식 script 파일을 module로 load하여 그 ``main(config)``만 호출한다."""

    path = OPENPI_ROOT / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location("openpi_official_train_script", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official OpenPI trainer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("--steps and --batch_size must be positive")
    # CUDA_VISIBLE_DEVICES=0 뒤 JAX 안에서는 그 물리 GPU가 논리 device 0 하나로 보인다.
    # 값이 없거나 다른 GPU를 포함하면 사용자 작업 중인 GPU1~4를 건드릴 수 있어 거부한다.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=0; no other GPU is allowed")

    task_config = importlib.import_module(args.task_config)
    expected_episodes = int(task_config.EXPECTED_EPISODES)
    expected_frames = int(task_config.EXPECTED_FRAMES)
    if not 1 <= expected_episodes <= 60:
        raise RuntimeError(f"Dataset episode count must be in [1, 60], got {expected_episodes}")
    metadata = LeRobotDatasetMetadata(task_config.DATASET_REPO_ID)
    if metadata.total_episodes > 60:
        raise RuntimeError(f"Dataset has {metadata.total_episodes} episodes; hard maximum is 60")
    if metadata.total_episodes != expected_episodes or metadata.total_frames != expected_frames:
        raise RuntimeError(
            f"Unexpected dataset counts: {metadata.total_episodes}/{metadata.total_frames}"
        )

    config = task_config.make_train_config(
        exp_name=args.exp_name,
        num_train_steps=args.steps,
        batch_size=args.batch_size,
    )
    # norm_stats는 action transform 뒤의 좌표계에 대해 계산되어야 한다. 과거
    # delta 설정에서 만든 통계를 absolute 설정에 재사용하는 조용한 오염을 막기
    # 위해 compute script가 남긴 표현/개수/hash를 학습 직전에 모두 검증한다.
    data_config = config.data.create(config.assets_dirs, config.model)
    stats_dir = config.assets_dirs / data_config.repo_id
    stats_path = stats_dir / "norm_stats.json"
    manifest_path = stats_dir / task_config.NORM_STATS_MANIFEST
    if not stats_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing verified normalization assets in {stats_dir}; "
            "run compute_norm_stats_pi05.py first"
        )
    manifest = json.loads(manifest_path.read_text())
    expected_manifest = task_config.make_norm_manifest(
        norm_stats_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        action_horizon=config.model.action_horizon,
    )
    if manifest != expected_manifest:
        raise RuntimeError(
            f"Stale or incompatible normalization manifest: actual={manifest}, "
            f"expected={expected_manifest}"
        )
    config = dataclasses.replace(config, overwrite=args.overwrite, resume=args.resume)
    load_official_train_module().main(config)


if __name__ == "__main__":
    main()
