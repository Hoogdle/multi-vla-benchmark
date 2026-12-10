"""Evaluate an explicitly selected agent pair from completed fixed-role runs.

Selection is a development decision, not a new training run. Each source must
independently pass the original fixed-role training and checkpoint validation.
"""
import copy
import hashlib
import json
from pathlib import Path

import evaluate_compositional as fixed

original_training_record = fixed.training_record
COMMON = ("representation", "data_config", "joint_label_source", "compositional_split",
          "dataset", "dataset_manifest_sha256", "initialization", "normalization_reference",
          "training_augmentation", "training_sampling")


def selection_record(run, split_path):
    marker = run / "checkpoint_selection.json"
    selection = json.loads(marker.read_text())
    if (selection.get("schema") != "takingballs_fixed_role_checkpoint_selection_v1"
            or set(selection.get("agents", {})) != {"north", "south"}
            or selection.get("selection_partition") != "train"
            or not selection.get("rationale")):
        raise ValueError("explicit two-agent development selection required")
    sources, manifests = {}, {}
    for agent, item in selection["agents"].items():
        source = Path(item["training_run"])
        training, manifest, digest = original_training_record(source, split_path)
        if digest != item["training_report_sha256"]:
            raise ValueError("source training record changed after selection")
        sources[agent] = {"training_run": str(source.resolve()),
                          "training_report_sha256": digest, "training": training}
        manifests[agent] = manifest
    north, south = (sources[a]["training"] for a in ("north", "south"))
    for field in COMMON:
        if north.get(field) != south.get(field):
            raise ValueError(f"incompatible source training: {field}")
    training = {field: copy.deepcopy(north.get(field)) for field in COMMON}
    training.update(purpose="compositional_checkpoint_selection", gpu=None,
                    checkpoints={}, schedule=[], agent_gpus={},
                    checkpoint_selection={"declaration": selection, "sources": sources})
    for agent, source in sources.items():
        record = source["training"]
        training["checkpoints"][agent] = record["checkpoints"][agent]
        training["schedule"].append(copy.deepcopy(next(r for r in record["schedule"] if r["agent"] == agent)))
        training["agent_gpus"][agent] = record.get("agent_gpus", {}).get(agent, record.get("gpu"))
    fixed.validate_checkpoint_pair(training)
    return training, manifests["north"], hashlib.sha256(marker.read_bytes()).hexdigest()


if __name__ == "__main__":
    fixed.training_record = selection_record
    fixed.EXTRA_SOURCES += (Path(__file__).name,)
    fixed.main()
