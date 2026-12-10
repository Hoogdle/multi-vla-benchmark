"""Validate one rectangle and one cylinder converted-action replay and seal the training gate."""

import argparse
import hashlib
import json

from . import paths
from .dataset_contract import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--reports", nargs=2, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    train = paths.artifact_path(args.train)
    validation = paths.artifact_path(args.validation)
    output = paths.artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    training, train_digest = validate_dataset(train)
    _, validation_digest = validate_dataset(validation, training_root=train)
    source_hashes = {row["source_sha256"] for row in training["episodes"]}
    sealed = []
    for value in args.reports:
        report_path = paths.artifact_path(value)
        raw = report_path.read_bytes()
        report = json.loads(raw)
        if (report.get("kind") != "converted_relative_ee_physics_replay"
                or report.get("runtime_controller") != "direct_tcp_dls_damping_0.025_without_teacher_gain"
                or report.get("dataset_manifest_sha256") != train_digest
                or report.get("source_sha256") not in source_hashes
                or report.get("replay_complete") is not True
                or report.get("exited_intact") is not True
                or report.get("passed") is not True):
            raise ValueError(f"Converted EE replay did not pass the deployment contract: {report_path}")
        sealed.append({
            "shape": report["shape"],
            "source_sha256": report["source_sha256"],
            "report": str(report_path),
            "report_sha256": hashlib.sha256(raw).hexdigest(),
        })
    if len(sealed) != 2 or {row["shape"] for row in sealed} != {"rectangle", "cylinder"}:
        raise ValueError("Exactly one passing rectangle and one passing cylinder replay are required")
    payload = {
        "schema": "coverobjects_ee_physics_replay_gate_v1",
        "passed": True,
        "train_manifest_sha256": train_digest,
        "validation_manifest_sha256": validation_digest,
        "replays": sealed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({
        "output": str(output),
        "passed": True,
        "shapes": sorted(row["shape"] for row in sealed),
        "train_manifest_sha256": train_digest,
        "validation_manifest_sha256": validation_digest,
    }), flush=True)


if __name__ == "__main__":
    main()
