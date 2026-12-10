#!/usr/bin/env python3
"""Download benchmark datasets, checkpoints, and shared VLM weights from Hugging Face Hub.

Datasets and checkpoints are hosted separately from the GitHub source repository:
  - Datasets:    https://huggingface.co/datasets/Hoogdle/multi-vla-benchmark-datasets
  - Checkpoints: https://huggingface.co/Hoogdle/multi-vla-benchmark-checkpoints
  - Shared VLMs: Qwen/Qwen2.5-VL-3B-Instruct, Qwen/Qwen2.5-VL-7B-Instruct
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

DEFAULT_DATASETS_REPO = "Hoogdle/multi-vla-benchmark-datasets"
DEFAULT_CHECKPOINTS_REPO = "Hoogdle/multi-vla-benchmark-checkpoints"
SHARED_VLM_REPOS = {
    "Qwen2.5-VL-3B-Instruct": "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen2.5-VL-7B-Instruct": "Qwen/Qwen2.5-VL-7B-Instruct",
}
VALID_TASKS = ("FlipBoxes", "CoverObjects", "EasyDesk", "ChairAssembly", "TakingBalls")


def _snapshot_download(
    repo_id: str,
    local_dir: Path,
    *,
    repo_type: str = "model",
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    token: str | None = None,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to download artifacts. "
            "Install it with: python -m pip install -U huggingface_hub"
        ) from exc

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_type} '{repo_id}' -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        token=token,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (defaults to parent of tools/).",
    )
    parser.add_argument(
        "--only",
        choices=("all", "datasets", "checkpoints", "shared"),
        default="all",
        help="Subset of artifacts to download (default: all).",
    )
    parser.add_argument(
        "--task",
        action="append",
        choices=VALID_TASKS,
        help="Limit dataset/checkpoint download to one or more tasks (repeatable).",
    )
    parser.add_argument(
        "--skip-optimizer",
        action="store_true",
        help="Skip optimizer/train_state files in checkpoints (inference-only download).",
    )
    parser.add_argument(
        "--datasets-repo",
        default=DEFAULT_DATASETS_REPO,
        help=f"Hugging Face dataset repo ID (default: {DEFAULT_DATASETS_REPO}).",
    )
    parser.add_argument(
        "--checkpoints-repo",
        default=DEFAULT_CHECKPOINTS_REPO,
        help=f"Hugging Face model repo ID (default: {DEFAULT_CHECKPOINTS_REPO}).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face access token (otherwise uses cached hf auth login / HF_TOKEN).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run tools/manage_artifacts.py verify after downloading.",
    )
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="Run tools/manage_artifacts.py verify --hash after downloading.",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    allow_tasks = [f"{t}/**" for t in args.task] if args.task else None

    if args.only in ("all", "datasets"):
        _snapshot_download(
            args.datasets_repo,
            root / "datasets",
            repo_type="dataset",
            allow_patterns=allow_tasks,
            ignore_patterns=["README.md", ".gitattributes"],
            token=args.token,
        )

    if args.only in ("all", "checkpoints"):
        ignore = ["README.md", ".gitattributes"]
        if args.skip_optimizer:
            ignore.extend(["**/optimizer.pt", "**/train_state/**"])
        _snapshot_download(
            args.checkpoints_repo,
            root / "checkpoints",
            repo_type="model",
            allow_patterns=allow_tasks,
            ignore_patterns=ignore,
            token=args.token,
        )

    if args.only in ("all", "shared"):
        for folder_name, repo_id in SHARED_VLM_REPOS.items():
            _snapshot_download(
                repo_id,
                root / "checkpoints" / "_shared" / folder_name,
                repo_type="model",
                token=args.token,
            )

    if args.verify or args.verify_hash:
        cmd = [sys.executable, str(root / "tools" / "manage_artifacts.py"), "verify"]
        if args.verify_hash:
            cmd.append("--hash")
        subprocess.run(cmd, check=True)

    print("Artifact download complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
