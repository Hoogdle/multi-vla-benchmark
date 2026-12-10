"""Serve one intermediate PI0.5 pure official-flow checkpoint."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent", choices=("north", "south"), required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()

    pi_root = (Path(__file__).resolve().parents[2] /
               "source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/pi/pi05")
    sys.path.insert(0, str(pi_root))
    from TakingBallsPiPureOfficialFlow.config import make_config
    from TakingBalls.serve import TakingBallsNoisePolicy
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    run = args.training_run.resolve()
    record = json.loads((run / f"{args.agent}_training_started.json").read_text())
    if (record.get("schema") != "takingballs_pi05_pure_official_flow_training_v1"
            or record.get("steps_per_epoch") != 4183
            or record.get("batch_size") != 32):
        raise ValueError("wrong PI0.5 pure official-flow training record")
    checkpoint = args.checkpoint.resolve()
    metadata = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
    if not metadata.get("commit_timestamp_nsecs") or not (checkpoint / "params").is_dir():
        raise ValueError("PI0.5 checkpoint is not fully committed")
    config = make_config(
        args.agent,
        record["source_dataset"],
        record["prepared_root"],
        run,
    )
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, repo_id=record["repo_id"]),
    )
    policy = policy_config.create_trained_policy(
        config, checkpoint, sample_kwargs={"num_steps": 10}
    )
    wrapped = TakingBallsNoisePolicy(
        policy,
        checkpoint,
        model_action_horizon=16,
        model_action_dim=32,
        dataset_action_dim=9,
    )
    server_metadata = dict(
        wrapped.metadata,
        task="TakingBalls_CenterStop",
        agent=args.agent,
        action_dim=9,
        state_dim=13,
        action_horizon=16,
        action_space="relative_ee_axis_angle_50hz",
        policy_backend="pi05",
        runtime_ik=False,
        runtime_high_level_ik=False,
        low_level_differential_controller="TCPJacobianAction_DLS",
        flow_objective="unmodified_openpi_pi05_flow_loss",
        auxiliary_head=None,
    )
    print(json.dumps({
        "stage": "serving", "agent": args.agent, "port": args.port,
        "checkpoint": str(checkpoint), "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }), flush=True)
    WebsocketPolicyServer(
        policy=wrapped, host="127.0.0.1", port=args.port, metadata=server_metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
