"""task PI0.5 config의 state/action normalization 통계를 계산한다.

공식 ``scripts/compute_norm_stats.py``와 같은 순서로 task config의 repack/input
transform을 적용한 뒤 state/actions 통계를 저장한다. model tokenize/image resize는
통계에 필요하지 않다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os

import numpy as np
import tqdm

import openpi.shared.normalize as normalize
import openpi.training.data_loader as data_loader_api
import openpi.transforms as transforms

class RemoveStrings(transforms.DataTransformFn):
    """JAX normalization에 필요 없는 prompt 문자열 column을 제거한다."""

    def __call__(self, sample: dict) -> dict:
        return {k: v for k, v in sample.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_config", required=True, help="task PI0.5 config module")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Torch loader가 최종 batch를 JAX array로 옮기므로 통계 계산도 JAX가 보이는
    # device mesh의 영향을 받는다. GPU1~4를 열거하거나 batch를 5-way shard하지
    # 않도록 학습 wrapper와 똑같이 물리 GPU0 하나만 허용한다.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=0; no other GPU is allowed")
    task_config = importlib.import_module(args.task_config)
    expected_episodes = int(task_config.EXPECTED_EPISODES)
    expected_frames = int(task_config.EXPECTED_FRAMES)
    if not 1 <= expected_episodes <= 60:
        raise RuntimeError(f"Dataset episode count must be in [1, 60], got {expected_episodes}")
    config = task_config.make_train_config(batch_size=args.batch_size)
    data_config = config.data.create(config.assets_dirs, config.model)
    source_dataset = data_loader_api.create_torch_dataset(
        data_config, config.model.action_horizon, config.model
    )
    dataset = data_loader_api.TransformedDataset(
        source_dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )
    # 이 pipeline은 absolute action을 그대로 정규화해야 한다. 누군가 config에
    # DeltaActions를 다시 넣거나 key를 잘못 연결하면 긴 학습 전에 여기서 막는다.
    raw_action = np.asarray(source_dataset[0]["action"], dtype=np.float32)
    transformed_action = np.asarray(dataset[0]["actions"], dtype=np.float32)
    task_config.validate_normalization_action(raw_action, transformed_action)
    if len(dataset) != expected_frames:
        raise RuntimeError(f"Expected {expected_frames} frames, got {len(dataset)}")
    loader = data_loader_api.TorchDataLoader(
        dataset,
        local_batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        num_batches=len(dataset) // args.batch_size,
    )

    running = {key: normalize.RunningStats() for key in ("state", "actions")}
    for batch in tqdm.tqdm(loader, total=len(dataset) // args.batch_size, desc="PI0.5 norm stats"):
        for key in running:
            running[key].update(np.asarray(batch[key]))
    stats = {key: value.get_statistics() for key, value in running.items()}

    output = config.assets_dirs / data_config.repo_id
    normalize.save(output, stats)
    stats_path = output / "norm_stats.json"
    stats_sha256 = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    manifest = task_config.make_norm_manifest(
        norm_stats_sha256=stats_sha256,
        action_horizon=config.model.action_horizon,
    )
    (output / task_config.NORM_STATS_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"saved={output} samples={len(dataset)} action_horizon={config.model.action_horizon} "
        f"representation={task_config.ACTION_REPRESENTATION} sha256={stats_sha256}"
    )


if __name__ == "__main__":
    main()
