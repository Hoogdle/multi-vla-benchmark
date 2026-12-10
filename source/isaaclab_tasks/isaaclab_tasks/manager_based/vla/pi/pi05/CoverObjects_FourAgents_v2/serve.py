"""Serve one completed CoverObjects PI0.5 adapter with checked task metadata."""
import argparse
import json
import os
from pathlib import Path

from .shared import paths, task_contract as task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=task.AGENTS, required=True)
    parser.add_argument("--output", required=True, help="The PI0.5 training output root")
    parser.add_argument("--checkpoint", help="Explicit epoch checkpoint for asynchronous closed-loop evaluation")
    parser.add_argument("--steps", type=int, help="Scheduled total optimizer steps for an explicit checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", type=int, choices=paths.ALLOWED_GPUS, required=True)
    args = parser.parse_args()
    output = paths.artifact_path(args.output)
    paths.configure_caches()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.checkpoint:
        if not args.steps or args.steps < 1:
            parser.error("--steps is required with --checkpoint")
        checkpoint = paths.artifact_path(args.checkpoint)
        record = {"agent": args.agent, "steps": args.steps, "batch_size": args.batch_size}
    else:
        record = json.loads((output / f"{args.agent}_training_complete.json").read_text())
        if record.get("completed") is not True or record.get("agent") != args.agent:
            raise ValueError("Missing matching completed training record")
        checkpoint = paths.artifact_path(record["checkpoint"])
    if not checkpoint.is_relative_to(output / args.agent):
        raise ValueError("Checkpoint belongs to a different training run")
    if not (checkpoint / "params").is_dir() or not (checkpoint / "assets").is_dir():
        raise ValueError("Incomplete PI0.5 epoch checkpoint")
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from serve_pi05 import DeterministicNoisePolicy
    from .base_config import make_train_config
    cfg = make_train_config(args.agent, output=output, steps=record["steps"], batch_size=record["batch_size"])
    policy = policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={"num_steps": 10})
    wrapped = DeterministicNoisePolicy(policy, checkpoint, model_action_horizon=16,
                                       model_action_dim=32, dataset_action_dim=task.ACTION_DIM)
    metadata = dict(wrapped.metadata, task=paths.TASK, agent=args.agent, state_dim=task.STATE_DIM,
                    action_dim=task.ACTION_DIM, action_space="relative_ee_cartesian_axis_angle_10hz", runtime_ik=True)
    print(f"COVEROBJECTS_PI05_SERVER checkpoint={checkpoint} port={args.port} gpu={args.gpu}", flush=True)
    WebsocketPolicyServer(policy=wrapped, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
