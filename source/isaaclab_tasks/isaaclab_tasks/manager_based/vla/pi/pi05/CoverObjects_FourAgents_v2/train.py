"""Guarded OpenPI training entrypoint; no dataset/checkpoint can be created locally."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

from .shared import paths, task_contract as task
from coverobjects_shared.dataset_contract import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=task.AGENTS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gpu", type=int, choices=paths.ALLOWED_GPUS, required=True)
    args = parser.parse_args()
    if paths.SERVER_PROFILE == "a100":
        raise RuntimeError("A100 requires train_epochs with all 15 held-out epoch evaluations")
    output = paths.artifact_path(args.output)
    _, digest = validate_dataset(args.dataset)
    paths.configure_caches()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .base_config import make_train_config, dataset_repo_id
    cfg = make_train_config(args.agent, output=output, steps=args.steps, batch_size=args.batch_size)
    norm = cfg.assets_dirs / dataset_repo_id(args.agent) / "norm_stats.json"
    if not norm.is_file():
        raise ValueError("Prepare and audit PI0.5 train-only normalization before training")
    preparation = json.loads((output / f"{args.agent}_preparation.json").read_text())
    if (preparation.get("dataset_manifest_sha256") != digest
            or preparation.get("norm_stats_sha256") != hashlib.sha256(norm.read_bytes()).hexdigest()
            or preparation.get("agent") != args.agent):
        raise ValueError("Normalization provenance does not match this dataset/agent")
    # The dataset cache link must resolve to this exact audited source.
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    cache = (HF_LEROBOT_HOME / dataset_repo_id(args.agent)).resolve()
    if cache != paths.artifact_path(Path(args.dataset) / args.agent):
        raise ValueError("LeRobot cache does not identify the audited task dataset")
    entry = paths.OPENPI_REPO / "scripts/train.py"
    record = {"agent": args.agent, "steps": args.steps, "batch_size": args.batch_size,
              "dataset_manifest_sha256": digest, "task_success_measured": False}
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{args.agent}_training_started.json").open("x") as stream:
        json.dump(record, stream, indent=2)
    spec = importlib.util.spec_from_file_location("coverobjects_official_pi_train", entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(cfg)
    checkpoint = cfg.checkpoint_dir / str(args.steps - 1)
    if not (checkpoint / "params").is_dir() or not (checkpoint / "assets").is_dir():
        raise RuntimeError("Incomplete final PI0.5 checkpoint")
    record.update(completed=True, checkpoint=str(checkpoint))
    with (output / f"{args.agent}_training_complete.json").open("x") as stream:
        json.dump(record, stream, indent=2)


if __name__ == "__main__":
    main()
