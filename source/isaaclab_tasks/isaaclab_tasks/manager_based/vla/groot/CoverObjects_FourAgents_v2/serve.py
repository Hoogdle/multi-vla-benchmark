"""Guarded entrypoint to the installed GR00T server; one invocation per robot."""
import argparse
import os
from pathlib import Path
import subprocess
import json

from .paths import artifact_path, configure_caches, GROOT_PYTHON, GROOT_REPO, ALLOWED_GPUS
from .task_contract import AGENTS


def checkpoint_has_done_head(checkpoint):
    if ((checkpoint / "causal_done_checkpoint.json").is_file()
            and (checkpoint / "done_head.safetensors").is_file()):
        return True
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        return any(key.startswith("done_head.")
                   for key in json.loads(index.read_text()).get("weight_map", {}))
    single = checkpoint / "model.safetensors"
    if not single.is_file():
        return False
    from safetensors import safe_open
    with safe_open(single, framework="pt", device="cpu") as handle:
        return any(key.startswith("done_head.") for key in handle.keys())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=AGENTS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--gpu", type=int, choices=ALLOWED_GPUS, required=True)
    args = parser.parse_args()
    checkpoint = artifact_path(args.checkpoint)
    if checkpoint.parent.name != args.agent:
        raise ValueError("Checkpoint must belong to the specified agent directory")
    configure_caches()
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(GROOT_REPO))))
    done_head = checkpoint_has_done_head(checkpoint)
    model_checkpoint = checkpoint
    if done_head and (checkpoint / "causal_done_checkpoint.json").is_file():
        from .done_head_model import resolve_compact_done_parent
        model_checkpoint, _ = resolve_compact_done_parent(checkpoint)
    command = [str(GROOT_PYTHON), str(root / "serve_groot_official.py"),
                    "--checkpoint", str(model_checkpoint), "--data_config",
                    ("CoverObjects_FourAgents_v2.done_data_config:CoverObjectsDoneDataConfig" if done_head
                     else "CoverObjects_FourAgents_v2.data_config:CoverObjectsDataConfig"),
                    "--official_repo", str(GROOT_REPO), "--gpu", str(args.gpu),
                    "--host", args.host, "--port", str(args.port)]
    if done_head:
        command += ["--coverobjects_done_head", "--coverobjects_done_checkpoint", str(checkpoint)]
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
