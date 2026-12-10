"""공식 Isaac-GR00T N1.5 checkpoint의 파일과 action 차원을 검사한다.

모델 전체를 GPU에 올리지 않고 JSON index/metadata/trainer state를 읽는다. 따라서
학습을 일시정지하지 않아도 저장이 끝난 checkpoint인지 빠르게 판별할 수 있다.

기본 모드는 optimizer/scheduler/RNG까지 검사하는 **학습 재개용 checkpoint**
검사다. 학습이 끝난 output root에는 GR00T server에 필요한 model/config/metadata만
남길 수 있으므로, 그때는 ``--inference_only``를 사용한다. 이 구분 덕분에 배포에
필요 없는 약 8.5 GB optimizer state를 보존하지 않아도 모델 무결성을 검사할 수 있다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


MAX_DATASET_EPISODES = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--embodiment_tag", default="new_embodiment")
    parser.add_argument(
        "--inference_only",
        action="store_true",
        help="optimizer/scheduler/RNG가 없는 최종 배포용 output root를 검사합니다.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.resolve()
    dataset_root = args.dataset_root.resolve()
    # 아래 네 항목은 학습 재개 여부와 무관하게 공식 Gr00tPolicy가 model과
    # normalization 정보를 복원하는 데 필요하다.
    required = [
        checkpoint / "config.json",
        checkpoint / "model.safetensors.index.json",
        checkpoint / "experiment_cfg" / "metadata.json",
        checkpoint / "trainer_state.json",
    ]
    # 중간 checkpoint에서 이어 학습하려면 model weight만으로는 부족하다.
    # Adam moment, LR schedule 위치, 난수 상태까지 있어야 같은 trajectory를 잇는다.
    if not args.inference_only:
        required.extend(
            [
                checkpoint / "optimizer.pt",
                checkpoint / "scheduler.pt",
                checkpoint / "rng_state.pth",
            ]
        )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete official checkpoint, missing: {missing}")

    config = json.loads((checkpoint / "config.json").read_text())
    action_horizon = int(config.get("action_horizon", config["action_head_cfg"]["action_horizon"]))
    action_dim = int(config.get("action_dim", config["action_head_cfg"]["action_dim"]))
    if action_horizon != 16 or action_dim != 32:
        raise RuntimeError(
            f"Unexpected GR00T model action shape: horizon={action_horizon}, dim={action_dim}"
        )

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shard_names = sorted(set(index["weight_map"].values()))
    shard_paths = [checkpoint / name for name in shard_names]
    missing_shards = [str(path) for path in shard_paths if not path.is_file()]
    if missing_shards:
        raise FileNotFoundError(f"Missing model shards: {missing_shards}")
    model_bytes = sum(path.stat().st_size for path in shard_paths)
    if model_bytes < 1_000_000_000:
        raise RuntimeError(f"Model shards are implausibly small: {model_bytes}")

    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    global_step = int(trainer_state["global_step"])
    if not args.inference_only:
        # Hugging Face Trainer의 중간 저장 경로는 checkpoint-<global_step> 규약이다.
        # 반면 최종 배포 model은 사용자가 정한 output root 이름이므로 이 검사를
        # inference-only mode에는 적용하면 안 된다.
        try:
            path_step = int(checkpoint.name.rsplit("-", 1)[1])
        except (IndexError, ValueError) as exc:
            raise RuntimeError(f"Checkpoint directory must end in -<step>: {checkpoint}") from exc
        if global_step != path_step:
            raise RuntimeError(f"Directory step {path_step} != trainer global_step {global_step}")

    metadata = json.loads((checkpoint / "experiment_cfg" / "metadata.json").read_text())
    if args.embodiment_tag not in metadata:
        raise RuntimeError(
            f"Normalization metadata has no {args.embodiment_tag!r} entry"
        )
    embodiment_metadata = metadata[args.embodiment_tag]
    state_modalities = sorted(embodiment_metadata["modalities"]["state"])
    action_modalities = sorted(embodiment_metadata["modalities"]["action"])

    dataset_info = json.loads((dataset_root / "meta" / "info.json").read_text())
    dataset_modality = json.loads((dataset_root / "meta" / "modality.json").read_text())
    dataset_state_modalities = sorted(dataset_modality["state"])
    dataset_action_modalities = sorted(dataset_modality["action"])
    if state_modalities != dataset_state_modalities:
        raise RuntimeError(
            f"Checkpoint state modalities {state_modalities} != dataset {dataset_state_modalities}"
        )
    if action_modalities != dataset_action_modalities:
        raise RuntimeError(
            f"Checkpoint action modalities {action_modalities} != dataset {dataset_action_modalities}"
        )
    dataset_action_dim = max(
        int(spec["end"]) for spec in dataset_modality["action"].values()
    )
    episodes = int(dataset_info["total_episodes"])
    if episodes > MAX_DATASET_EPISODES:
        raise RuntimeError(f"Dataset has {episodes} episodes; maximum is {MAX_DATASET_EPISODES}")
    if dataset_info.get("codebase_version") != "v2.0":
        raise RuntimeError("Checkpoint must be paired with the official GR00T LeRobot v2 dataset")

    result = {
        "status": "ok",
        "checkpoint_kind": "inference_only" if args.inference_only else "resumable_training",
        "checkpoint": str(checkpoint),
        "global_step": global_step,
        "model_shards": shard_names,
        "model_bytes": model_bytes,
        "model_tensor_entries": len(index["weight_map"]),
        "optimizer_bytes": None
        if args.inference_only
        else (checkpoint / "optimizer.pt").stat().st_size,
        "action_horizon": action_horizon,
        "model_action_dim": action_dim,
        "dataset_action_dim": dataset_action_dim,
        "state_modalities": state_modalities,
        "action_modalities": action_modalities,
        "dataset_episodes": episodes,
        "dataset_frames": int(dataset_info["total_frames"]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
