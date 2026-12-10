"""GR00T v2 dataset을 OpenPI pinned LeRobot에서 읽히게 재포장한다.

GR00T 변환본의 row/video/action 값은 바꾸지 않는다. 일부 parquet에 들어 있는
Hugging Face Arrow schema metadata가 OpenPI의 ``datasets==3.6``에서 더 이상
지원하지 않는 ``List`` type 문자열을 포함하므로, 그 부가 metadata만 제거하여
Arrow가 실제 column schema에서 feature를 다시 추론하게 한다.

출력은 별도 directory다. GR00T 학습에 사용한 원본을 수정하지 않으며 episode를
복제/보간하지 않는다. 기대 episode/frame/shape는 task config에서 읽는다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil

import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="기존 GR00T LeRobot v2 dataset")
    parser.add_argument("--output", type=Path, required=True, help="PI0.5 전용 변환본")
    parser.add_argument(
        "--task_config",
        required=True,
        help="task 폴더의 PI0.5 config module",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="이미 존재하는 output을 지우고 다시 만듭니다. 명시했을 때만 삭제합니다.",
    )
    return parser.parse_args()


def read_info(root: Path) -> dict:
    path = root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"LeRobot info.json not found: {path}")
    return json.loads(path.read_text())


def validate_counts(root: Path, expected_episodes: int, expected_frames: int) -> dict:
    info = read_info(root)
    episodes = int(info["total_episodes"])
    frames = int(info["total_frames"])
    if episodes != expected_episodes or frames != expected_frames:
        raise RuntimeError(
            f"Dataset count changed: episodes={episodes}, frames={frames}; "
            f"expected {expected_episodes}/{expected_frames}"
        )
    return info


def strip_arrow_schema_metadata(root: Path) -> int:
    """모든 parquet의 값은 보존하고 schema-level metadata만 제거한다."""

    paths = sorted(root.glob("data/**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files below {root / 'data'}")
    for path in paths:
        table = pq.read_table(path)
        clean_table = table.replace_schema_metadata(None)
        temporary = path.with_suffix(path.suffix + ".tmp")
        pq.write_table(clean_table, temporary, compression="zstd")
        # 같은 directory 안에서 atomic replace하므로 중간 실패 시 원본 output
        # parquet가 반쯤 기록된 상태로 보이는 것을 피한다.
        temporary.replace(path)
    return len(paths)


def install_cache_link(output: Path, dataset_repo_id: str) -> Path:
    """OpenPI data loader가 repo_id로 찾는 HF_LEROBOT_HOME에 symlink를 만든다."""

    cache_root = Path(os.environ.get("HF_LEROBOT_HOME", Path(_mavla_path('cache', 'huggingface/lerobot'))))
    link = cache_root / dataset_repo_id
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != output.resolve():
            raise RuntimeError(f"Existing cache symlink points elsewhere: {link} -> {link.resolve()}")
    elif link.exists():
        raise FileExistsError(f"Refusing to replace existing non-symlink cache path: {link}")
    else:
        link.symlink_to(output.resolve(), target_is_directory=True)
    return link


def validate_with_openpi_lerobot(
    dataset_repo_id: str,
    expected_episodes: int,
    expected_frames: int,
    action_horizon: int,
    expected_shapes: dict[str, tuple[int, ...]],
) -> None:
    """OpenPI lockfile의 LeRobot loader로 16-step 실제 sample을 끝까지 decode한다."""

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    metadata = LeRobotDatasetMetadata(dataset_repo_id)
    if metadata.total_episodes != expected_episodes or metadata.total_frames != expected_frames:
        raise RuntimeError("Pinned LeRobot metadata count differs after conversion")
    dataset = LeRobotDataset(
        dataset_repo_id,
        delta_timestamps={"action": [i / metadata.fps for i in range(action_horizon)]},
    )
    sample = dataset[0]
    for key, shape in expected_shapes.items():
        actual = tuple(sample[key].shape)
        if actual != shape:
            raise RuntimeError(f"Unexpected {key} shape: {actual}, expected {shape}")


def main() -> None:
    args = parse_args()
    task_config = importlib.import_module(args.task_config)
    dataset_repo_id = str(task_config.DATASET_REPO_ID)
    expected_episodes = int(task_config.EXPECTED_EPISODES)
    expected_frames = int(task_config.EXPECTED_FRAMES)
    action_horizon = int(task_config.MODEL_ACTION_HORIZON)
    expected_shapes = dict(task_config.DATASET_SAMPLE_SHAPES)
    if not 1 <= expected_episodes <= 60:
        raise RuntimeError(f"Dataset episode count must be in [1, 60], got {expected_episodes}")
    source = args.source.resolve()
    output = args.output.resolve()
    validate_counts(source, expected_episodes, expected_frames)

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists; use --overwrite explicitly: {output}")
        # 사용자가 --overwrite를 명시했을 때만 정확한 output directory 하나를 지운다.
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, output)
    parquet_files = strip_arrow_schema_metadata(output)
    validate_counts(output, expected_episodes, expected_frames)
    cache_link = install_cache_link(output, dataset_repo_id)
    validate_with_openpi_lerobot(
        dataset_repo_id,
        expected_episodes,
        expected_frames,
        action_horizon,
        expected_shapes,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "source": str(source),
                "output": str(output),
                "repo_id": dataset_repo_id,
                "cache_link": str(cache_link),
                "episodes": expected_episodes,
                "frames": expected_frames,
                "parquet_files_rewritten": parquet_files,
                "demonstrations_added": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
