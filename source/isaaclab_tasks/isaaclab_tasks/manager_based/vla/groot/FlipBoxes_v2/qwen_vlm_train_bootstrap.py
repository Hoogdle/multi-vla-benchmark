#!/usr/bin/env python3
"""공식 Qwen-VL trainer에 FlipBoxes dataset과 선택적 class sampling을 연결한다.

Qwen repository 파일을 직접 수정하지 않는다. task wrapper가 환경변수로 넘긴 annotation
경로를 공식 ``qwenvl.data.data_dict``에 등록한 뒤 공식 ``train_qwen.train``을 그대로
호출한다. optimizer, LoRA, image processor, label masking은 모두 공식 구현을 사용한다.
명시적 balanced 옵션에서는 현재 process의 training sampler만 역클래스빈도로 바꾼다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys


DATASET_KEY = "flipboxes_coordinator"
MAX_PHYSICAL_EPISODES = 50


def _required_path(variable: str, *, directory: bool = False) -> Path:
    raw = os.environ.get(variable)
    if not raw:
        raise RuntimeError(f"Missing required environment variable: {variable}")
    path = Path(raw).expanduser().resolve()
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        raise FileNotFoundError(path)
    return path


def main() -> None:
    repository = _required_path("FLIPBOXES_QWEN_REPO", directory=True)
    annotation = _required_path("FLIPBOXES_QWEN_ANNOTATION")
    data_path = _required_path("FLIPBOXES_QWEN_DATA_PATH", directory=True)
    manifest_path = _required_path("FLIPBOXES_QWEN_MANIFEST")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    physical_episodes = int(manifest.get("num_physical_episodes", 0))
    if not 1 <= physical_episodes <= MAX_PHYSICAL_EPISODES:
        raise ValueError(
            f"Coordinator VLM training has {physical_episodes} physical episodes; "
            f"allowed range is [1,{MAX_PHYSICAL_EPISODES}]"
        )
    if manifest.get("sample_count_is_not_demonstration_count") is not True:
        raise ValueError("Qwen manifest does not preserve physical demonstration semantics")

    framework = repository / "qwen-vl-finetune"
    train_module_dir = framework / "qwenvl" / "train"
    if not (train_module_dir / "train_qwen.py").is_file():
        raise FileNotFoundError(train_module_dir / "train_qwen.py")
    # 공식 train_qwen.py 안의 ``from trainer import ...``도 찾을 수 있도록 두
    # 디렉터리를 모두 넣는다. task code를 Qwen repository로 복사하지 않는다.
    sys.path.insert(0, str(train_module_dir))
    sys.path.insert(0, str(framework))

    import qwenvl.data

    qwenvl.data.data_dict[DATASET_KEY] = {
        "annotation_path": str(annotation),
        "data_path": str(data_path),
    }
    from qwenvl.train.train_qwen import train

    # 공식 trainer의 non-LoRA branch는 single-process 실행에서도 곧바로
    # ``torch.distributed.get_rank()``를 호출한다. process group이 없는 정상적인
    # 단일-GPU 실행에서는 ValueError가 나므로 이 process 안에서만 rank=0으로
    # 해석한다. distributed가 초기화된 경우에는 원래 get_rank를 그대로 사용한다.
    import torch

    original_get_rank = torch.distributed.get_rank

    def initialized_rank(*args, **kwargs):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return 0
        return original_get_rank(*args, **kwargs)

    torch.distributed.get_rank = initialized_rank
    sampler_original = None
    if os.environ.get('FLIPBOXES_QWEN_BALANCED_SAMPLING') == '1':
        from transformers import Trainer
        from qwen_balanced_sampling import install_balanced_sampler
        sampler_original = install_balanced_sampler(
            Trainer,
            power=float(os.environ.get('FLIPBOXES_QWEN_BALANCE_POWER', '1.0')),
        )

    print(
        "FLIPBOXES_QWEN_DATASET "
        f"physical_episodes={physical_episodes}/{MAX_PHYSICAL_EPISODES} "
        f"sft_samples={manifest['num_sft_samples']} annotation={annotation}",
        flush=True,
    )
    try:
        train(attn_implementation="flash_attention_2")
    finally:
        torch.distributed.get_rank = original_get_rank
        if sampler_original is not None:
            Trainer._get_train_sampler = sampler_original


if __name__ == "__main__":
    main()
