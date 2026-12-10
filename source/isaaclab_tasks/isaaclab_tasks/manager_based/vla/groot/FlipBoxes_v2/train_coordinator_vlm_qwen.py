#!/usr/bin/env python3
"""Qwen2.5-VL-3B coordinator를 공식 Qwen trainer로 fine-tune한다.

이 모델은 robot action을 생성하지 않는다. 네 RGB를 보고 R/L/TOP과 각 agent의 고유
L target을 JSON/language로 반환하고, memory=(1,1) event에서 별도 flip instruction을
반환하는 coordinator다. 기본 15 epoch는 VLA의 reasoning40 실험과 맞추되 물리
demonstration은 converter manifest의 최대 50 제한을 다시 검증한다.
"""

from __future__ import annotations

from mavla_paths import resolve_path as _mavla_path

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .coordinator_image_preprocessing import (
    PREPROCESSING_CONFIG_NAME,
    NO_PREPROCESSING,
    preprocessing_spec,
    validate_preprocessing_spec,
)


MAX_PHYSICAL_EPISODES = 50
DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
CHECKPOINT_DIRECTORY_PATTERN = re.compile(r"checkpoint-(\d+)")
TRAINING_MODES = ("lora", "full_llm_merger")
TRAINING_PROVENANCE_NAME = "flipboxes_coordinator_training_provenance.json"


def validate_training_samples(samples: list, manifest: dict) -> None:
    """Validate event-specific media and answers before starting GPU training."""
    staged = manifest.get("schema") == "flipboxes_staged_coordinator_dataset_v1"
    if staged:
        from .completion_vlm_input import COMPLETION_VIEW_SPEC
        from .staged_coordination import validate_completion
        from .staged_vlm_contract import validate_staged_approach
        from .staged_approach_input import validate_approach_view_spec, DETAIL_VIEW_SPEC
        approach_spec = validate_approach_view_spec(manifest.get('approach_view_spec'))
        if approach_spec == DETAIL_VIEW_SPEC and manifest.get('image_preprocessing', {}).get('mode') != 'none':
            raise ValueError('Full/detail approach inputs must retain the full image context')
        if manifest.get("sample_count_is_not_demonstration_count") is not True:
            raise ValueError("Staged samples must preserve physical demonstration counts")
        if manifest.get("completion_view_spec") != COMPLETION_VIEW_SPEC or manifest.get("completion_barcode_pass") is not False:
            raise ValueError("Staged completion training requires the shared eight-view direct-inference contract")
    seen = set()
    for sample in samples:
        if sample.get("id") in seen:
            raise ValueError("Duplicate training sample id")
        seen.add(sample.get("id"))
        conversations = sample.get("conversations", [])
        if len(conversations) != 2 or [c.get("from") for c in conversations] != ["human", "gpt"]:
            raise ValueError("Training sample must contain one human/assistant pair")
        expected = 4
        if staged:
            answer = json.loads(conversations[1]["value"])
            if answer.get("schema") == "flipboxes_completion_v1":
                validate_completion(answer)
                expected = 8
            elif answer.get("schema") == "flipboxes_vlm_approach_v3":
                validate_staged_approach(answer)
                expected = 8 if approach_spec == DETAIL_VIEW_SPEC else 4
            else:
                raise ValueError("Unexpected staged training answer schema")
        images = sample.get("image")
        if (not isinstance(images, list) or len(images) != expected
                or len(set(images)) != expected
                or conversations[0].get("value", "").count("<image>") != expected):
            raise ValueError(f"Expected {expected} distinct images and matching placeholders for this event")


def _sha256(path: Path) -> str:
    """학습 입력 파일을 모델 bundle과 재현 가능하게 연결한다."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training_provenance(
    *,
    annotation: Path,
    manifest_path: Path,
    manifest: dict,
    samples: list,
    args: argparse.Namespace,
    image_spec: dict,
) -> dict:
    """완성 모델이 어느 40-demo 파생 데이터로 학습됐는지 기록한다."""

    result = {
        "schema": "flipboxes_coordinator_training_provenance_v1",
        "annotation": str(annotation),
        "annotation_sha256": _sha256(annotation),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "num_physical_episodes": int(manifest["num_physical_episodes"]),
        "num_sft_samples": len(samples),
        "training_mode": args.training_mode,
        "base_model": args.model,
        "epochs": float(args.epochs),
        "batch_size": int(args.batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "lora_rank": int(args.lora_rank) if args.training_mode == "lora" else None,
        "image_preprocessing": image_spec,
    }
    if manifest.get("schema") == "flipboxes_staged_coordinator_dataset_v1":
        result["staged_input_contract"] = {key: manifest[key] for key in (
            "schema", "completion_view_spec", "completion_barcode_pass",
            "completion_full_frame_size", "approach_source_resize")}
    if manifest.get("dataset_scope"):
        result["supervision_sources"] = {key: manifest[key] for key in (
            "dataset_scope", "legacy_precontact_visual_only_episodes",
            "force_controlled_motion_episode_sources", "newly_collected_physical_episodes",
            "split", "final_heldout_evaluation", "old_full_model_has_seen_development_images")}
    if 'approach_view_spec' in manifest:
        result['approach_view_spec'] = manifest['approach_view_spec']
    if getattr(args, 'class_balanced_sampling', False):
        from .qwen_balanced_sampling import class_weights
        _, counts = class_weights(samples, power=args.class_balance_power)
        result['training_sampler'] = dict(kind='tempered_inverse_class_frequency', replacement=True,
            balance_power=float(args.class_balance_power), num_draws_per_epoch=len(samples),
            class_counts=counts)
    return result


def _persist_training_provenance(output: Path, expected: dict) -> Path:
    """기존 provenance가 다른 학습 입력을 가리키면 resume/재사용을 거부한다."""

    path = output / TRAINING_PROVENANCE_NAME
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current != expected:
            raise ValueError(
                "Existing Qwen training provenance differs from this invocation: "
                f"{path}"
            )
    else:
        path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return path


def _completed_adapter(output: Path, *, expected_epochs: float) -> bool:
    """config 하나가 아니라 weight와 최종 trainer epoch까지 완료됐는지 본다."""

    config = output / "adapter_config.json"
    weights = any(output.glob("adapter_model.*"))
    state_path = output / "trainer_state.json"
    if not config.is_file() or not weights or not state_path.is_file():
        return False
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return float(state.get("epoch", 0.0)) + 1.0e-6 >= float(expected_epochs)


def _completed_full_model(output: Path, *, expected_epochs: float) -> bool:
    """전체 language model+visual merger bundle과 최종 epoch를 함께 확인한다."""

    config = output / "config.json"
    weights = any(output.glob("model*.safetensors"))
    state_path = output / "trainer_state.json"
    if not config.is_file() or not weights or not state_path.is_file():
        return False
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return float(state.get("epoch", 0.0)) + 1.0e-6 >= float(expected_epochs)


def _completed_model(
    output: Path, *, expected_epochs: float, training_mode: str
) -> bool:
    if training_mode == "lora":
        return _completed_adapter(output, expected_epochs=expected_epochs)
    if training_mode == "full_llm_merger":
        return _completed_full_model(output, expected_epochs=expected_epochs)
    raise ValueError(f"Unknown Qwen training mode: {training_mode!r}")


def _legacy_alias_matches_completed_full_model(
    *,
    requested_output: Path,
    resolved_output: Path,
    annotation: Path,
    manifest_path: Path,
    manifest: dict,
    samples: list,
    args: argparse.Namespace,
    image_spec: dict,
) -> bool:
    """실행 중인 옛 wrapper의 symlink alias만 안전하게 no-op 처리한다.

    reasoning40을 실행한 뒤 coordinator가 LoRA에서 full LLM+merger로 교체되었다.
    이미 떠 있는 bash는 옛 output alias와 기본 ``training_mode=lora``를 계속
    사용하므로, 그대로 두면 완성된 full-model directory를 LoRA output으로 다시
    열려다 실패한다. 임의 output 재사용은 허용하지 않는다. 요청 경로가 실제
    symlink이고 그 target이 완성 full model이며, 저장 provenance와 현재 입력의
    byte hash 및 모든 공통 학습 설정이 정확히 같을 때만 재학습 없이 반환한다.
    """

    if (
        args.training_mode != "lora"
        or not requested_output.is_symlink()
        or not _completed_full_model(resolved_output, expected_epochs=args.epochs)
    ):
        return False
    provenance_path = resolved_output / TRAINING_PROVENANCE_NAME
    if not provenance_path.is_file():
        raise FileNotFoundError(
            f"Completed full-model alias lacks training provenance: {provenance_path}"
        )
    current = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected_common = {
        "schema": "flipboxes_coordinator_training_provenance_v1",
        "annotation_sha256": _sha256(annotation),
        "manifest_sha256": _sha256(manifest_path),
        "num_physical_episodes": int(manifest["num_physical_episodes"]),
        "num_sft_samples": len(samples),
        "training_mode": "full_llm_merger",
        "base_model": args.model,
        "epochs": float(args.epochs),
        "batch_size": int(args.batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "learning_rate": float(args.learning_rate),
        "image_preprocessing": image_spec,
    }
    mismatches = {
        key: {"actual": current.get(key), "expected": value}
        for key, value in expected_common.items()
        if current.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "Legacy Qwen alias does not match the completed full-model provenance: "
            f"{mismatches}"
        )
    print(
        "Qwen legacy output alias resolves to the verified completed "
        f"full_llm_merger bundle; skipping stale LoRA invocation: {requested_output} "
        f"-> {resolved_output}",
        flush=True,
    )
    return True


def _prune_completed_adapter_checkpoints(
    output: Path, *, expected_epochs: float
) -> dict:
    """최종 LoRA bundle이 완전한 경우에만 resume용 중간 폴더를 제거한다."""

    output = output.expanduser().resolve()
    if not _completed_adapter(output, expected_epochs=expected_epochs):
        raise RuntimeError(
            f"Refusing to prune incomplete Qwen adapter output: {output}"
        )
    final_state = json.loads(
        (output / "trainer_state.json").read_text(encoding="utf-8")
    )
    final_step = int(final_state.get("global_step", -1))
    if final_step <= 0:
        raise RuntimeError(f"Final Qwen trainer_state has invalid step: {final_state}")

    candidates: list[tuple[int, Path]] = []
    for path in output.iterdir():
        match = CHECKPOINT_DIRECTORY_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"Refusing to prune non-directory checkpoint path: {path}")
        step = int(match.group(1))
        state_path = path / "trainer_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Refusing to prune malformed Qwen checkpoint: {state_path}"
            )
        checkpoint_state = json.loads(state_path.read_text(encoding="utf-8"))
        if int(checkpoint_state.get("global_step", -1)) != step or step > final_step:
            raise RuntimeError(
                f"Qwen checkpoint directory/state mismatch at {path}: "
                f"state={checkpoint_state.get('global_step')}, final={final_step}"
            )
        candidates.append((step, path))

    removed = []
    for _, path in candidates:
        if path.parent != output or CHECKPOINT_DIRECTORY_PATTERN.fullmatch(path.name) is None:
            raise RuntimeError(f"Unsafe Qwen checkpoint prune target: {path}")
        shutil.rmtree(path)
        removed.append(str(path))
    report = {
        "schema": "qwen_completed_checkpoint_cleanup_v1",
        "final_step": final_step,
        "final_epoch": float(final_state["epoch"]),
        "removed": removed,
    }
    (output / "checkpoint_cleanup.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"QWEN_CHECKPOINT_CLEANUP {json.dumps(report, separators=(',', ':'))}")
    return report


def _prune_completed_full_model_checkpoints(
    output: Path, *, expected_epochs: float
) -> dict:
    """완성된 full-model root를 보존하고 큰 optimizer checkpoint만 제거한다."""

    output = output.expanduser().resolve()
    if not _completed_full_model(output, expected_epochs=expected_epochs):
        raise RuntimeError(f"Refusing to prune incomplete Qwen full model: {output}")
    final_state = json.loads(
        (output / "trainer_state.json").read_text(encoding="utf-8")
    )
    final_step = int(final_state.get("global_step", -1))
    if final_step <= 0:
        raise RuntimeError(f"Final Qwen trainer_state has invalid step: {final_state}")
    removed = []
    for path in output.iterdir():
        match = CHECKPOINT_DIRECTORY_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        if not path.is_dir() or path.is_symlink():
            raise RuntimeError(f"Refusing to prune non-directory checkpoint path: {path}")
        step = int(match.group(1))
        state_path = path / "trainer_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Malformed Qwen full-model checkpoint: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if int(state.get("global_step", -1)) != step or step > final_step:
            raise RuntimeError(f"Qwen checkpoint directory/state mismatch at {path}")
        shutil.rmtree(path)
        removed.append(str(path))
    report = {
        "schema": "qwen_completed_checkpoint_cleanup_v1",
        "training_mode": "full_llm_merger",
        "final_step": final_step,
        "final_epoch": float(final_state["epoch"]),
        "removed": removed,
    }
    (output / "checkpoint_cleanup.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"QWEN_CHECKPOINT_CLEANUP {json.dumps(report, separators=(',', ':'))}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--qwen_repo",
        type=Path,
        default=Path(_mavla_path('qwen', '')),
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gpu", default="4")
    parser.add_argument("--epochs", type=float, default=15.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1.0e-5)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument('--class_balanced_sampling', action='store_true',
                        help='Balance existing approach/status/target and completion classes; single GPU only.')
    parser.add_argument('--class_balance_power', type=float, default=1.0,
                        help='Inverse-frequency exponent in [0,1]; 1 is fully balanced and 0 is natural sampling.')
    parser.add_argument(
        "--training_mode",
        choices=TRAINING_MODES,
        default="lora",
        help=(
            "lora는 공식 attention LoRA만 학습한다. full_llm_merger는 vision tower를 "
            "고정하고 visual merger(projector)+language model을 함께 학습한다."
        ),
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error("epochs, batch size, and gradient accumulation must be positive")
    if args.learning_rate <= 0 or args.lora_rank <= 0:
        parser.error("learning rate and LoRA rank must be positive")
    if not 0.0 <= args.class_balance_power <= 1.0:
        parser.error("class_balance_power must be in [0,1]")
    return args


def main() -> None:
    args = parse_args()
    annotation = args.annotation.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    data_path = args.data_path.expanduser().resolve()
    # ``resolve``하기 전 경로도 보존해야 위의 제한된 symlink compatibility를
    # 검증할 수 있다. 일반 canonical 실행은 항상 resolved ``output``만 사용한다.
    requested_output = args.output_dir.expanduser().absolute()
    output = requested_output.resolve()
    qwen_repo = args.qwen_repo.expanduser().resolve()
    # Preserve the venv entry point: resolving its symlink invokes the base
    # interpreter directly and silently loses that virtual environment.
    python = args.python.expanduser().absolute()
    for path in (annotation, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (data_path, qwen_repo):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not python.is_file():
        raise FileNotFoundError(python)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = int(manifest.get("num_physical_episodes", 0))
    if not 1 <= episodes <= MAX_PHYSICAL_EPISODES:
        raise ValueError(
            f"Physical demonstrations must be in [1,{MAX_PHYSICAL_EPISODES}], got {episodes}"
        )
    samples = json.loads(annotation.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or len(samples) != int(manifest["num_sft_samples"]):
        raise ValueError("Qwen annotation count does not match its manifest")
    validate_training_samples(samples, manifest)

    image_spec = validate_preprocessing_spec(
        manifest.get("image_preprocessing", preprocessing_spec(NO_PREPROCESSING))
    )
    if _legacy_alias_matches_completed_full_model(
        requested_output=requested_output,
        resolved_output=output,
        annotation=annotation,
        manifest_path=manifest_path,
        manifest=manifest,
        samples=samples,
        args=args,
        image_spec=image_spec,
    ):
        return
    expected_provenance = _training_provenance(
        annotation=annotation,
        manifest_path=manifest_path,
        manifest=manifest,
        samples=samples,
        args=args,
        image_spec=image_spec,
    )

    resumable = output.is_dir() and any(output.glob("checkpoint-*/trainer_state.json"))
    completed = _completed_model(
        output, expected_epochs=args.epochs, training_mode=args.training_mode
    )
    if output.exists() and not (resumable or completed):
        raise FileExistsError(
            f"Output exists without a resumable/complete LoRA checkpoint: {output}"
        )
    preprocessing_path = output / PREPROCESSING_CONFIG_NAME
    if output.exists() and preprocessing_path.is_file():
        existing_spec = validate_preprocessing_spec(
            json.loads(preprocessing_path.read_text(encoding="utf-8"))
        )
        if existing_spec != image_spec:
            raise ValueError(
                "Refusing to resume Qwen training with different image preprocessing"
            )
    output.mkdir(parents=True, exist_ok=True)
    if 'approach_view_spec' in manifest:
        from .staged_approach_input import CONFIG_NAME, validate_approach_view_spec
        view_spec = validate_approach_view_spec(manifest['approach_view_spec'])
        view_path = output/CONFIG_NAME
        if view_path.exists() and json.loads(view_path.read_text()) != view_spec:
            raise ValueError('Refusing to resume with a different approach view specification')
    _persist_training_provenance(output, expected_provenance)
    if 'approach_view_spec' in manifest and not view_path.exists():
        view_path.write_text(json.dumps(view_spec, indent=2)+'\n')
    if not preprocessing_path.is_file():
        preprocessing_path.write_text(
            json.dumps(image_spec, indent=2) + "\n", encoding="utf-8"
        )
    if completed:
        if args.training_mode == "lora":
            _prune_completed_adapter_checkpoints(
                output, expected_epochs=args.epochs
            )
        else:
            _prune_completed_full_model_checkpoints(
                output, expected_epochs=args.epochs
            )
        print(
            f"Qwen coordinator adapter already complete through epoch {args.epochs}: {output}"
        )
        return

    bootstrap = Path(__file__).with_name("qwen_vlm_train_bootstrap.py").resolve()
    command = [
        str(python), str(bootstrap),
        "--model_name_or_path", args.model,
        "--dataset_use", "flipboxes_coordinator",
        "--data_flatten", "False",
        "--tune_mm_vision", "False",
        "--tune_mm_mlp", "True" if args.training_mode == "full_llm_merger" else "False",
        "--tune_mm_llm", "True",
        "--bf16",
        "--lora_enable", "True" if args.training_mode == "lora" else "False",
        "--lora_r", str(args.lora_rank),
        "--lora_alpha", str(args.lora_rank * 2),
        "--lora_dropout", "0.0",
        "--output_dir", str(output),
        "--num_train_epochs", str(args.epochs),
        "--per_device_train_batch_size", str(args.batch_size),
        "--per_device_eval_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        # 저장 RGB는 224x224이지만 processor pixel budget은 전처리 spec의
        # 448x448로 고정한다. 작은 barcode를 더 촘촘히 tokenize하며 HTTP server도
        # model bundle의 같은 값을 읽으므로 train/deploy 해상도 차이가 없다.
        "--max_pixels", str(int(image_spec["processor_max_pixels"])),
        "--min_pixels", str(int(image_spec["processor_min_pixels"])),
        "--eval_strategy", "no",
        # 75~95개 표본의 full fine-tune은 중간 shard 저장이 실제 학습보다 더
        # 오래 걸린다. 최종 root는 trainer가 항상 저장하므로 full mode는 마지막
        # bundle만 남기고, 작은 LoRA만 epoch resume checkpoint를 둔다.
        "--save_strategy", "epoch" if args.training_mode == "lora" else "no",
        "--save_total_limit", "2",
        "--learning_rate", str(args.learning_rate),
        "--weight_decay", "0.0",
        "--warmup_ratio", "0.05",
        "--max_grad_norm", "1.0",
        "--lr_scheduler_type", "cosine",
        "--logging_steps", "1",
        "--model_max_length", "4096",
        "--gradient_checkpointing", "True",
        "--dataloader_num_workers", "2",
        "--report_to", "none",
        "--run_name", "flipboxes-coordinator-qwen25vl3b",
        "--seed", "42",
    ]
    print(
        f"QWEN_COORDINATOR physical_episodes={episodes}/{MAX_PHYSICAL_EPISODES} "
        f"sft_samples={len(samples)} epochs={args.epochs} gpu={args.gpu}",
        flush=True,
    )
    print("COMMAND:", " ".join(command), flush=True)
    if args.dry_run:
        return
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["FLIPBOXES_QWEN_REPO"] = str(qwen_repo)
    env["FLIPBOXES_QWEN_ANNOTATION"] = str(annotation)
    env["FLIPBOXES_QWEN_DATA_PATH"] = str(data_path)
    env["FLIPBOXES_QWEN_MANIFEST"] = str(manifest_path)
    if args.class_balanced_sampling:
        env['FLIPBOXES_QWEN_BALANCED_SAMPLING'] = '1'
        env['FLIPBOXES_QWEN_BALANCE_POWER'] = str(args.class_balance_power)
    else:
        env.pop('FLIPBOXES_QWEN_BALANCED_SAMPLING', None)
        env.pop('FLIPBOXES_QWEN_BALANCE_POWER', None)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    subprocess.run(command, cwd=bootstrap.parent, env=env, check=True)
    if not _completed_model(
        output, expected_epochs=args.epochs, training_mode=args.training_mode
    ):
        raise RuntimeError(
            f"Qwen trainer returned without a complete epoch-{args.epochs} "
            f"{args.training_mode} bundle"
        )
    if args.training_mode == "lora":
        _prune_completed_adapter_checkpoints(output, expected_epochs=args.epochs)
    else:
        _prune_completed_full_model_checkpoints(output, expected_epochs=args.epochs)


if __name__ == "__main__":
    main()
