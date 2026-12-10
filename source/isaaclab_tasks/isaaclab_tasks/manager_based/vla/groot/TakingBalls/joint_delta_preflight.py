"""Strict development preflight for the separately named relative representation."""
import hashlib
import json
from pathlib import Path

from evaluate_groot import build_cases


def validated_development_spec(args, root):
    indices = args.diagnostic_indices
    if not indices or len(indices) != len(set(indices)) or any(not 0 <= i < 50 for i in indices):
        raise ValueError("development indices must be unique in 0..49")
    if (args.training_run/"diagnostic_complete.json").exists():
        raise ValueError("increment candidate requires full command coverage")
    training = json.loads((args.training_run/"training_complete.json").read_text())
    dataset = Path(training["dataset"])
    digest = hashlib.sha256((dataset/"manifest.json").read_bytes()).hexdigest()
    manifest = json.loads((dataset/"manifest.json").read_text())
    audit = json.loads((dataset/"audit.json").read_text())
    config = "TakingBalls.data_config_delta:TakingBallsJointDeltaDataConfig"
    if (training.get("dataset_manifest_sha256") != digest or audit.get("passed") is not True
            or audit.get("manifest_sha256") != digest or Path(audit["dataset"]).resolve() != dataset.resolve()
            or training.get("representation") != "relative_joint_10hz" or training.get("data_config") != config
            or manifest.get("representation") != "relative_joint_10hz"
            or manifest.get("action_semantics") != "successive_joint_increment_q_next_minus_q_current"
            or manifest.get("command_coverage") != 50 or manifest.get("environment") != "TakingBalls_CenterStop"
            or manifest.get("state_dim") != 13 or manifest.get("action_dim") != 10 or manifest.get("fps") != 10):
        raise ValueError("relative checkpoint/data/audit contract mismatch")
    if args.max_steps <= 0 or args.north_port == args.south_port:
        raise ValueError("positive step limit and distinct policy ports required")
    all_cases = build_cases(args.seed_base, 1)
    cases = [all_cases[index] for index in indices]
    if set(c["seed"] for c in cases) & set(manifest["seeds"]):
        raise ValueError("evaluation and training spawn seeds overlap")
    if len(training["schedule"]) != 2 or set(training["checkpoints"]) != {"north", "south"}:
        raise ValueError("requires exactly two trained agents")
    if {item["agent"] for item in training["schedule"]} != {"north", "south"}:
        raise ValueError("invalid paired training schedule")
    for item in training["schedule"]:
        checkpoint = Path(training["checkpoints"][item["agent"]])
        if json.loads((checkpoint/"trainer_state.json").read_text())["global_step"] != item["steps"]:
            raise ValueError("checkpoint step mismatch")
        index = checkpoint/"model.safetensors.index.json"
        weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if any(not (checkpoint/name).is_file() for name in weights) or not (checkpoint/"experiment_cfg/metadata.json").is_file():
            raise ValueError("incomplete inference checkpoint")
    return {"schema": "takingballs_groot_evaluation_v1", "training": training, "cases": cases,
        "policy_representation": "relative_joint_10hz", "action_interval_steps": 5, "action_horizon": 4,
        "purpose": "joint_increment_visual_done_development", "coordination_variant": "groot_motor_with_vlm_done_publication",
        "max_steps": args.max_steps, "sim_gpu": args.sim_gpu, "policy_gpu": args.policy_gpu, "retries": 0,
        "policy_cpu_threads": 4, "vlm_endpoint": "http://127.0.0.1:8094", "completion_vlm_endpoint": "http://127.0.0.1:8095",
        "comparison_limitations": "Previously observed development seeds; changed motor representation and VLM-assisted done publication. Not a final held-out result."}
