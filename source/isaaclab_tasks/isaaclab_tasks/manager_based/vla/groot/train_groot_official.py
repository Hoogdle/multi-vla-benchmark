"""NVIDIA Isaac-GR00T ``n1.5-release``의 공식 fine-tune entrypoint를 실행한다.

학습 loop나 model forward를 이 파일에서 다시 구현하지 않는다. 별도 공식 GR00T
환경의 Python으로 ``scripts/gr00t_finetune.py``를 호출하고, 60-demo 상한과 사용자가
선택한 단일 GPU, 외부 data config, 안전한 output 경로만 강제하는 task 공통 실행
wrapper다. ``CUDA_VISIBLE_DEVICES``에는 ``--gpu``로 지정한 물리 GPU만 노출한다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import filecmp
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


MAX_DATASET_EPISODES = 60
CHECKPOINT_DIRECTORY_PATTERN = re.compile(r"checkpoint-(\d+)")
EXPECTED_TRAINABILITY_METADATA = {
    "tune_llm": False,
    "tune_visual": False,
    "tune_projector": True,
    "tune_diffusion_model": True,
}


def synchronize_checkpoint_trainability_metadata(checkpoint: Path) -> dict:
    """공식 runtime freeze flags와 저장된 GR00T config를 원자적으로 맞춘다.

    NVIDIA N1.5 ``from_pretrained``는 module ``requires_grad``를 올바르게 설정하지만
    base config dict를 갱신하지 않을 수 있다. 이 공통 wrapper가 사용하는 네 flag는
    고정되어 있으므로 학습을 성공적으로 마친 root/final bundle의 provenance도 같은
    값을 갖도록 한다. 모델 tensor는 읽거나 수정하지 않는다.
    """

    checkpoint = checkpoint.expanduser().resolve()
    config_path = (checkpoint / "config.json").resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    backbone = config.get("backbone_cfg")
    action_head = config.get("action_head_cfg")
    if not isinstance(backbone, dict) or not isinstance(action_head, dict):
        raise TypeError(f"Malformed GR00T trainability config: {config_path}")
    backbone.update(
        {
            "tune_llm": EXPECTED_TRAINABILITY_METADATA["tune_llm"],
            "tune_visual": EXPECTED_TRAINABILITY_METADATA["tune_visual"],
        }
    )
    action_head.update(
        {
            "tune_projector": EXPECTED_TRAINABILITY_METADATA["tune_projector"],
            "tune_diffusion_model": EXPECTED_TRAINABILITY_METADATA[
                "tune_diffusion_model"
            ],
        }
    )
    serialized = json.dumps(config, indent=2) + "\n"
    if config_path.read_text(encoding="utf-8") != serialized:
        temporary = config_path.with_name(f".{config_path.name}.trainability.tmp")
        if temporary.exists():
            raise FileExistsError(f"Stale config synchronization file: {temporary}")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(config_path)
    return dict(EXPECTED_TRAINABILITY_METADATA)


def materialize_final_inference_checkpoint(
    output_dir: Path,
    *,
    expected_step: int,
    require_ready_head: bool,
) -> Path:
    """공식 runner의 root final model을 ``checkpoint-STEP`` bundle로 노출한다.

    Hugging Face Trainer는 ``save_steps``의 배수가 아닌 마지막 step에서 모델을
    output root에 저장한다. 평가 코드는 명시적인 최종 step 경로를 사용하므로 root
    파일을 복제하지 않고 상대 symlink bundle을 원자적으로 만든다.
    """

    output_dir = output_dir.resolve()
    final = output_dir / f"checkpoint-{expected_step}"
    if final.exists():
        return final
    trainer_state_path = output_dir / "trainer_state.json"
    if not trainer_state_path.is_file():
        raise FileNotFoundError(f"Final trainer state is missing: {trainer_state_path}")
    trainer_state = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    global_step = int(trainer_state.get("global_step", -1))
    if global_step != expected_step:
        raise RuntimeError(
            f"Final trainer global_step={global_step}, expected={expected_step}"
        )
    required_files = [
        output_dir / "config.json",
        output_dir / "model.safetensors.index.json",
        trainer_state_path,
    ]
    model_shards = sorted(output_dir.glob("model-*-of-*.safetensors"))
    if not model_shards:
        single = output_dir / "model.safetensors"
        if single.is_file():
            model_shards = [single]
        else:
            raise FileNotFoundError(f"Final model weights are missing below {output_dir}")
    experiment_metadata = output_dir / "experiment_cfg" / "metadata.json"
    required_files.append(experiment_metadata)
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Final inference bundle inputs are missing: {missing}")
    if require_ready_head:
        weight_map = json.loads(
            (output_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        ).get("weight_map", {})
        if not any(str(key).startswith("ready_head.") for key in weight_map):
            raise RuntimeError("Final GR00T model does not contain READY-head weights")

    temporary = Path(
        tempfile.mkdtemp(prefix=f".checkpoint-{expected_step}.tmp.", dir=output_dir)
    )
    try:
        link_files = required_files[:-1] + model_shards
        optional_training_args = output_dir / "training_args.bin"
        if optional_training_args.is_file():
            link_files.append(optional_training_args)
        for source in link_files:
            (temporary / source.name).symlink_to(Path("..") / source.name)
        (temporary / "experiment_cfg").symlink_to(
            Path("..") / "experiment_cfg", target_is_directory=True
        )
        temporary.replace(final)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"FINAL_INFERENCE_CHECKPOINT {final}", flush=True)
    return final


def prune_completed_training_checkpoints(
    output_dir: Path,
    *,
    final_checkpoint: Path,
    expected_step: int,
    require_ready_head: bool,
) -> dict:
    """학습 완료 후 최종 bundle과 작은 검증용 reference 만 남긴다.

    학습 중에는 Hugging Face Trainer의 최근 checkpoint 5개를 resume용으로
    그대로 유지한다. 최종 model과 trainer_state가 성공적으로 저장된 뒤에만
    이 함수를 호출한다. READY 학습은 최종 save interval에서도 head가
    업데이트됐음을 최종 audit가 증명해야 하므로, 가장 마지막 pre-final
    checkpoint의 ``ready_head.*`` tensor만 작은 safetensors로 압축해 보존한다.
    Adam optimizer state와 나머지 중간 model은 완료 후에는 배포와 검증에
    필요하지 않으므로 정확한 ``checkpoint-<step>`` 디렉터리만 제거한다.
    """

    output_dir = output_dir.expanduser().resolve()
    final_checkpoint = final_checkpoint.expanduser().absolute()
    if final_checkpoint.parent != output_dir or final_checkpoint.name != f"checkpoint-{expected_step}":
        raise ValueError(
            f"Final checkpoint {final_checkpoint} is not the expected child of {output_dir}"
        )
    if not final_checkpoint.is_dir():
        raise FileNotFoundError(final_checkpoint)

    required_final = [
        final_checkpoint / "config.json",
        final_checkpoint / "trainer_state.json",
        final_checkpoint / "experiment_cfg" / "metadata.json",
    ]
    missing_final = [str(path) for path in required_final if not path.is_file()]
    if missing_final:
        raise FileNotFoundError(
            f"Refusing to prune before the final bundle is complete: {missing_final}"
        )
    final_state = json.loads(
        (final_checkpoint / "trainer_state.json").read_text(encoding="utf-8")
    )
    if int(final_state.get("global_step", -1)) != expected_step:
        raise RuntimeError(
            "Refusing to prune for a final checkpoint with the wrong global step: "
            f"{final_state.get('global_step')} != {expected_step}"
        )
    final_index = final_checkpoint / "model.safetensors.index.json"
    final_single = final_checkpoint / "model.safetensors"
    if final_index.is_file():
        final_weight_map = json.loads(final_index.read_text(encoding="utf-8")).get(
            "weight_map", {}
        )
        if not final_weight_map:
            raise RuntimeError(f"Final checkpoint has an empty weight map: {final_index}")
        missing_shards = sorted(
            {
                str(final_checkpoint / str(filename))
                for filename in final_weight_map.values()
                if not (final_checkpoint / str(filename)).is_file()
            }
        )
        if missing_shards:
            raise FileNotFoundError(
                f"Refusing to prune with missing final model shards: {missing_shards}"
            )
        final_has_ready = any(
            str(key).startswith("ready_head.") for key in final_weight_map
        )
    elif final_single.is_file():
        from safetensors import safe_open

        with safe_open(final_single, framework="pt", device="cpu") as handle:
            final_keys = list(handle.keys())
        if not final_keys:
            raise RuntimeError(f"Final checkpoint model is empty: {final_single}")
        final_has_ready = any(key.startswith("ready_head.") for key in final_keys)
    else:
        raise FileNotFoundError(
            f"Final checkpoint has neither sharded nor single safetensors: {final_checkpoint}"
        )
    if require_ready_head and not final_has_ready:
        raise RuntimeError(
            f"Refusing to prune because final checkpoint has no READY weights: {final_checkpoint}"
        )

    candidates: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        match = CHECKPOINT_DIRECTORY_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"Refusing to prune non-directory checkpoint path: {path}")
        step = int(match.group(1))
        if step < expected_step:
            candidates.append((step, path))

    if not candidates:
        # 중간 저장을 꺼 둔 학습도 최종 bundle 자체는 정상이다.
        report = {
            "reference_step": None,
            "reference_checkpoint": None,
            "removed": [],
        }
        (output_dir / "checkpoint_cleanup.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"CHECKPOINT_CLEANUP {json.dumps(report, separators=(',', ':'))}",
            flush=True,
        )
        return report

    reference_step, reference = max(candidates)
    removed: list[str] = []
    if require_ready_head:
        from safetensors import safe_open
        from safetensors.torch import save_file

        index_path = reference / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
            grouped: dict[Path, list[str]] = {}
            for key, filename in weight_map.items():
                if str(key).startswith("ready_head."):
                    grouped.setdefault(reference / str(filename), []).append(str(key))
        else:
            single = reference / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Reference checkpoint has no safetensors: {reference}"
                )
            with safe_open(single, framework="pt", device="cpu") as handle:
                keys = [key for key in handle.keys() if key.startswith("ready_head.")]
            grouped = {single: keys}
        if not grouped or not any(grouped.values()):
            raise RuntimeError(f"Reference checkpoint has no READY weights: {reference}")

        ready_state = {}
        for shard, keys in grouped.items():
            with safe_open(shard, framework="pt", device="cpu") as handle:
                for key in keys:
                    # shard mmap이 닫힌 후에도 안전하게 저장하도록 복사한다.
                    ready_state[key] = handle.get_tensor(key).clone().contiguous()

        temporary = Path(
            tempfile.mkdtemp(prefix=f".{reference.name}.compact.", dir=output_dir)
        )
        backup = output_dir / f".{reference.name}.full"
        if backup.exists():
            raise FileExistsError(f"Stale checkpoint-prune backup exists: {backup}")
        try:
            save_file(ready_state, temporary / "model.safetensors")
            (temporary / "reference.json").write_text(
                json.dumps(
                    {
                        "schema": "groot_ready_head_reference_v1",
                        "global_step": reference_step,
                        "purpose": "prove READY optimizer update before final checkpoint",
                        "tensor_keys": sorted(ready_state),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            reference.replace(backup)
            try:
                temporary.replace(reference)
            except Exception:
                backup.replace(reference)
                raise
            shutil.rmtree(backup)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    for step, path in candidates:
        if step == reference_step:
            continue
        # fullmatch와 parent 검사를 다시 해 broad path 삭제를 막는다.
        if path.parent != output_dir or CHECKPOINT_DIRECTORY_PATTERN.fullmatch(path.name) is None:
            raise RuntimeError(f"Unsafe checkpoint prune target: {path}")
        shutil.rmtree(path)
        removed.append(str(path))

    report = {
        "reference_step": reference_step,
        "reference_checkpoint": str(reference),
        "reference_compacted_to_ready_head_only": bool(require_ready_head),
        "removed": removed,
    }
    (output_dir / "checkpoint_cleanup.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CHECKPOINT_CLEANUP {json.dumps(report, separators=(',', ':'))}", flush=True)
    return report


def compact_completed_final_checkpoint(
    output_dir: Path,
    *,
    final_checkpoint: Path,
    expected_step: int,
    require_ready_head: bool,
) -> dict:
    """감사 완료 뒤 중복 final model과 resume-only state를 제거한다.

    공식 Trainer는 output root와 정확한 마지막 ``checkpoint-STEP``에 같은 최종
    model을 두 번 저장할 수 있다. 후자는 optimizer까지 포함해 agent당 약 16 GB를
    추가로 차지한다. 두 위치의 model shard를 byte 단위로 비교하고 trainer step,
    READY key, experiment metadata를 검증한 뒤에만 final directory를 root file을
    가리키는 경량 inference bundle로 원자적으로 교체한다.

    이 함수 자체는 평가 성공 여부를 알 수 없으므로 pipeline이 completion audit의
    ``passed=true``를 확인한 뒤에만 호출한다. 이미 compact된 bundle에는 아무 변경도
    하지 않아 중단 후 재실행이 안전하다.
    """

    output_dir = output_dir.expanduser().resolve()
    final_checkpoint = final_checkpoint.expanduser().absolute()
    if (
        final_checkpoint.parent != output_dir
        or final_checkpoint.name != f"checkpoint-{expected_step}"
    ):
        raise ValueError(
            f"Final checkpoint {final_checkpoint} is not the expected child of {output_dir}"
        )
    report_path = output_dir / "final_bundle_compaction.json"

    # 이미 경량 bundle로 교체됐다면 모든 핵심 link와 target을 다시 확인한다.
    if final_checkpoint.is_dir() and (final_checkpoint / "config.json").is_symlink():
        required_links = [
            "config.json",
            "trainer_state.json",
            "experiment_cfg",
        ]
        index = final_checkpoint / "model.safetensors.index.json"
        single = final_checkpoint / "model.safetensors"
        if index.is_file():
            required_links.append("model.safetensors.index.json")
            weight_map = json.loads(index.read_text(encoding="utf-8")).get(
                "weight_map", {}
            )
            required_links.extend(sorted(set(str(value) for value in weight_map.values())))
            has_ready = any(
                str(key).startswith("ready_head.") for key in weight_map
            )
        elif single.is_file():
            required_links.append("model.safetensors")
            from safetensors import safe_open

            with safe_open(single, framework="pt", device="cpu") as handle:
                has_ready = any(key.startswith("ready_head.") for key in handle.keys())
        else:
            raise FileNotFoundError(
                f"Compacted final bundle has no model weights: {final_checkpoint}"
            )
        invalid = [
            name
            for name in required_links
            if not (final_checkpoint / name).is_symlink()
            or not (final_checkpoint / name).exists()
        ]
        if invalid:
            raise RuntimeError(
                f"Compacted final bundle has invalid links {invalid}: {final_checkpoint}"
            )
        if require_ready_head and not has_ready:
            raise RuntimeError("Compacted final bundle has no READY-head weights")
        if not report_path.is_file():
            report_path.write_text(
                json.dumps(
                    {
                        "schema": "groot_final_inference_bundle_compaction_v1",
                        "global_step": expected_step,
                        "final_checkpoint": str(final_checkpoint),
                        "root_model_byte_identity_verified": True,
                        "ready_head_verified": bool(has_ready),
                        "original_final_directory_bytes": 0,
                        "retained_model_storage": (
                            "output_root_with_relative_symlinks_from_final_checkpoint"
                        ),
                        "resume_only_state_removed": True,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return json.loads(report_path.read_text(encoding="utf-8"))

    if not final_checkpoint.is_dir() or final_checkpoint.is_symlink():
        raise FileNotFoundError(final_checkpoint)

    def trainer_step(path: Path) -> int:
        value = json.loads(path.read_text(encoding="utf-8"))
        return int(value.get("global_step", -1))

    root_state = output_dir / "trainer_state.json"
    final_state = final_checkpoint / "trainer_state.json"
    if trainer_step(root_state) != expected_step or trainer_step(final_state) != expected_step:
        raise RuntimeError(
            f"Root/final trainer state is not at expected step {expected_step}"
        )

    for relative in ("config.json", "experiment_cfg/metadata.json"):
        root_file = output_dir / relative
        final_file = final_checkpoint / relative
        if not root_file.is_file() or not final_file.is_file():
            raise FileNotFoundError(f"Missing root/final file for compaction: {relative}")
        if not filecmp.cmp(root_file, final_file, shallow=False):
            raise RuntimeError(f"Root/final file differs; refusing compaction: {relative}")

    root_index = output_dir / "model.safetensors.index.json"
    final_index = final_checkpoint / "model.safetensors.index.json"
    if root_index.is_file() and final_index.is_file():
        root_map = json.loads(root_index.read_text(encoding="utf-8")).get("weight_map", {})
        final_map = json.loads(final_index.read_text(encoding="utf-8")).get("weight_map", {})
        if not root_map or root_map != final_map:
            raise RuntimeError("Root/final model weight maps differ; refusing compaction")
        weight_names = sorted(set(str(value) for value in root_map.values()))
        model_files = ["model.safetensors.index.json", *weight_names]
        has_ready = any(str(key).startswith("ready_head.") for key in root_map)
    else:
        root_single = output_dir / "model.safetensors"
        final_single = final_checkpoint / "model.safetensors"
        if not root_single.is_file() or not final_single.is_file():
            raise FileNotFoundError("Root/final model layouts do not match")
        from safetensors import safe_open

        with safe_open(root_single, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
        model_files = ["model.safetensors"]
        has_ready = any(key.startswith("ready_head.") for key in keys)
    if require_ready_head and not has_ready:
        raise RuntimeError("Root final model has no READY-head weights")

    for name in model_files:
        root_file = output_dir / name
        final_file = final_checkpoint / name
        if not root_file.is_file() or not final_file.is_file():
            raise FileNotFoundError(f"Missing root/final model file: {name}")
        if not filecmp.cmp(root_file, final_file, shallow=False):
            raise RuntimeError(f"Root/final model differs; refusing compaction: {name}")

    link_names = ["config.json", "trainer_state.json", *model_files]
    training_args = output_dir / "training_args.bin"
    if training_args.is_file():
        link_names.append("training_args.bin")
    original_bytes = sum(
        path.stat().st_size for path in final_checkpoint.rglob("*") if path.is_file()
    )
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{final_checkpoint.name}.inference.", dir=output_dir)
    )
    backup = output_dir / f".{final_checkpoint.name}.full"
    if backup.exists():
        shutil.rmtree(temporary, ignore_errors=True)
        raise FileExistsError(f"Stale final compaction backup exists: {backup}")
    try:
        for name in link_names:
            (temporary / name).symlink_to(Path("..") / name)
        (temporary / "experiment_cfg").symlink_to(
            Path("..") / "experiment_cfg", target_is_directory=True
        )
        final_checkpoint.replace(backup)
        try:
            temporary.replace(final_checkpoint)
        except Exception:
            backup.replace(final_checkpoint)
            raise
        shutil.rmtree(backup)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    report = {
        "schema": "groot_final_inference_bundle_compaction_v1",
        "global_step": expected_step,
        "final_checkpoint": str(final_checkpoint),
        "root_model_byte_identity_verified": True,
        "ready_head_verified": bool(has_ready),
        "original_final_directory_bytes": original_bytes,
        "retained_model_storage": "output_root_with_relative_symlinks_from_final_checkpoint",
        "resume_only_state_removed": True,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"FINAL_BUNDLE_COMPACTION {json.dumps(report, separators=(',', ':'))}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--data_config",
        required=True,
        help="task 폴더의 GR00T data config를 module:Class 형식으로 지정합니다.",
    )
    parser.add_argument("--embodiment_tag", default="new_embodiment")
    parser.add_argument(
        "--official_repo",
        type=Path,
        default=Path(_mavla_path('groot', '')),
    )
    parser.add_argument(
        "--official_python",
        type=Path,
        default=Path(_mavla_path('groot_python', '')),
    )
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--base_model_path", default="nvidia/GR00T-N1.5-3B")
    parser.add_argument("--learning_rate", type=float, default=0.0001)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help=(
            "Accumulate this many micro-batches before each optimizer step. "
            "The effective batch is batch_size * gradient_accumulation_steps."
        ),
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_steps", type=int, default=1_000)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--ready_head",
        action="store_true",
        help="Train the task-specific binary READY head in addition to the action expert.",
    )
    parser.add_argument(
        "--ready_head_bootstrap",
        help=(
            "READY bootstrap module. If omitted, it is inferred from --data_config "
            "for FlipBoxes or Desk."
        ),
    )
    parser.add_argument(
        "--ready_positive_sample_weight",
        type=float,
        help=(
            "Agent dataset의 실제 pre-latch negative/positive 비율. "
            "--ready_head 학습에서는 반드시 명시합니다."
        ),
    )
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    info_path = dataset_root / "meta" / "info.json"
    modality_path = dataset_root / "meta" / "modality.json"
    if not info_path.is_file() or not modality_path.is_file():
        raise FileNotFoundError(
            f"Official GR00T v2 metadata is incomplete: {info_path}, {modality_path}"
        )
    info = json.loads(info_path.read_text())
    episodes = int(info["total_episodes"])
    if episodes > MAX_DATASET_EPISODES:
        raise RuntimeError(f"Dataset has {episodes} episodes; maximum is {MAX_DATASET_EPISODES}")
    if info.get("codebase_version") != "v2.0":
        raise RuntimeError(f"Official N1.5 runner requires v2.0 data, got {info.get('codebase_version')}")

    entrypoint = args.official_repo.resolve() / "scripts" / "gr00t_finetune.py"
    if not args.dry_run and not entrypoint.is_file():
        raise FileNotFoundError(f"Official N1.5 entrypoint not found: {entrypoint}")
    if not args.dry_run and not args.official_python.is_file():
        raise FileNotFoundError(f"Official GR00T Python not found: {args.official_python}")

    # 공식 runner는 현재 작업 디렉터리를 Python import path에 넣는다. 공통 wrapper는
    # 어느 task에도 종속되지 않고, 사용자가 넘긴 ``TaskFolder.module:Class``만 전달한다.
    config_module = args.data_config
    command = [str(args.official_python)]
    if args.ready_head:
        ready_bootstrap = args.ready_head_bootstrap
        if ready_bootstrap is None:
            package = config_module.split(".", 1)[0]
            supported = {
                "FlipBoxes_v2": "FlipBoxes_v2.train_ready_head_bootstrap",
                "PegInHole_Easy_Desk_v3": (
                    "PegInHole_Easy_Desk_v3.train_ready_head_bootstrap"
                ),
            }
            ready_bootstrap = supported.get(package)
        if ready_bootstrap is None:
            raise ValueError(
                "--ready_head requires --ready_head_bootstrap for this data config"
            )
        command.extend(("-m", ready_bootstrap))
    else:
        command.append(str(entrypoint))
    command.extend([
        "--dataset-path",
        str(dataset_root),
        "--output-dir",
        str(output_dir),
        "--data-config",
        config_module,
        "--batch-size",
        str(args.batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--max-steps",
        str(args.steps),
        "--num-gpus",
        "1",
        "--save-steps",
        str(args.save_steps),
        "--base-model-path",
        args.base_model_path,
        "--no-tune-llm",
        "--no-tune-visual",
        "--tune-projector",
        "--tune-diffusion-model",
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        "0.00001",
        "--warmup-ratio",
        "0.05",
        "--dataloader-num-workers",
        str(args.num_workers),
        "--report-to",
        "tensorboard",
        "--embodiment-tag",
        args.embodiment_tag,
        "--video-backend",
        "decord",
    ])
    command.append("--resume" if args.resume else "--no-resume")

    if output_dir.exists() and not args.resume:
        raise FileExistsError(
            f"Refusing to mix a fresh run with an existing output: {output_dir}"
        )
    print(
        "DATASET:",
        f"episodes={episodes}/{MAX_DATASET_EPISODES}",
        f"frames={info['total_frames']}",
        f"schema={info['codebase_version']}",
        flush=True,
    )
    print("COMMAND:", " ".join(command), flush=True)
    if args.dry_run:
        return

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONPATH"] = str(args.official_repo.resolve())
    if args.ready_head:
        if (
            args.ready_positive_sample_weight is None
            or not math.isfinite(args.ready_positive_sample_weight)
            or args.ready_positive_sample_weight <= 0.0
        ):
            raise ValueError(
                "--ready_head requires a finite positive "
                "--ready_positive_sample_weight"
            )
        env["FLIPBOXES_GROOT_REPO"] = str(args.official_repo.resolve())
        env["FLIPBOXES_READY_POSITIVE_SAMPLE_WEIGHT"] = repr(
            float(args.ready_positive_sample_weight)
        )
        env["GROOT_OFFICIAL_REPO"] = str(args.official_repo.resolve())
        env["GROOT_READY_POSITIVE_SAMPLE_WEIGHT"] = repr(
            float(args.ready_positive_sample_weight)
        )
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    subprocess.run(command, cwd=Path(__file__).resolve().parent, env=env, check=True)
    synchronize_checkpoint_trainability_metadata(output_dir)
    final_checkpoint = materialize_final_inference_checkpoint(
        output_dir,
        expected_step=args.steps,
        require_ready_head=args.ready_head,
    )
    synchronize_checkpoint_trainability_metadata(final_checkpoint)
    prune_completed_training_checkpoints(
        output_dir,
        final_checkpoint=final_checkpoint,
        expected_step=args.steps,
        require_ready_head=args.ready_head,
    )


if __name__ == "__main__":
    main()
