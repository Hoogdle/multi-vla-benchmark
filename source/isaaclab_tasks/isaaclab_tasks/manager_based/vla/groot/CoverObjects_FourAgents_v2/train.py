"""Four independent GR00T adapters; sequential jobs, server-only datasets/checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .paths import artifact_path, configure_caches, GROOT_PYTHON, GROOT_REPO, ALLOWED_GPUS, SERVER_PROFILE
from .dataset_contract import validate_dataset
from .task_contract import AGENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, choices=ALLOWED_GPUS, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if SERVER_PROFILE == "a100":
        raise RuntimeError("A100 requires train_epochs or run_a100_training with all 15 held-out epoch evaluations")
    dataset, output = artifact_path(args.dataset), artifact_path(args.output)
    if min(args.epochs, args.batch_size) < 1:
        raise ValueError("Positive training limits required")
    _, digest = validate_dataset(dataset)
    groot_root = Path(__file__).resolve().parent.parent
    official = GROOT_REPO
    schedule = []
    for agent in AGENTS:
        frames = json.loads((dataset / agent / "meta/info.json").read_text())["total_frames"]
        steps = math.ceil(frames / args.batch_size) * args.epochs
        command = [str(GROOT_PYTHON), str(official / "scripts/gr00t_finetune.py"),
                   "--dataset-path", str(dataset / agent), "--output-dir", str(output / agent),
                   "--data-config", "CoverObjects_FourAgents_v2.data_config:CoverObjectsDataConfig",
                   "--base-model-path", "nvidia/GR00T-N1.5-3B", "--batch-size", str(args.batch_size),
                   "--max-steps", str(steps), "--save-steps", str(steps), "--num-gpus", "1",
                   "--no-tune-llm", "--no-tune-visual", "--tune-projector", "--tune-diffusion-model",
                   "--learning-rate", "0.0001", "--embodiment-tag", "new_embodiment",
                   "--video-backend", "decord", "--dataloader-num-workers", "4", "--no-resume"]
        schedule.append(dict(agent=agent, frames=frames, steps=steps, command=command))
    print(json.dumps(schedule, indent=2))
    if args.dry_run:
        return
    configure_caches()
    output.mkdir(parents=True, exist_ok=False)
    (output / "schedule.json").write_text(json.dumps(schedule, indent=2))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), NO_ALBUMENTATIONS_UPDATE="1",
               PYTHONPATH=os.pathsep.join((str(official), str(groot_root))))
    sys.path.insert(0, str(groot_root))
    from train_groot_official import materialize_final_inference_checkpoint, synchronize_checkpoint_trainability_metadata
    checkpoints = {}
    for item in schedule:
        with (output / f"{item['agent']}.log").open("x") as stream:
            subprocess.run(item["command"], cwd=groot_root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        checkpoint = materialize_final_inference_checkpoint(output / item["agent"],
                                                            expected_step=item["steps"], require_ready_head=False)
        synchronize_checkpoint_trainability_metadata(checkpoint)
        checkpoints[item["agent"]] = str(checkpoint)
    (output / "training_complete.json").write_text(json.dumps({"checkpoints": checkpoints,
        "dataset_manifest_sha256": digest, "runtime_ik": True, "task_success_measured": False}, indent=2))


if __name__ == "__main__":
    main()
