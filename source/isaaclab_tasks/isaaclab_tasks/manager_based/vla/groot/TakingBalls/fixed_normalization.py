"""Create an explicit training view with a previous joint policy's normalization.

Raw observations, targets and videos remain unchanged. Observed statistics stay
available separately; meta/stats.json is the declared normalization reference.
This is opt-in because changed min/max values change a warm-start model's units.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_audit(dataset, audit):
    record = read(audit)
    if (record.get("passed") is not True or record.get("manifest_sha256") != digest(dataset / "manifest.json")
            or Path(record["dataset"]).resolve() != dataset.resolve()):
        raise ValueError("dataset audit missing or mismatched")


def check_layout(source, reference):
    a, b = read(source / "manifest.json"), read(reference / "manifest.json")
    expected = {"representation": "absolute_joint_10hz", "state_dim": 13, "action_dim": 10,
                "fps": 10, "sample_stride": 5, "environment": "TakingBalls_CenterStop"}
    if any(a.get(k) != v or b.get(k) != v for k, v in expected.items()):
        raise ValueError("fixed normalization requires matching joint layouts")
    for agent in ("north", "south"):
        if read(source / agent / "meta/modality.json") != read(reference / agent / "meta/modality.json"):
            raise ValueError("modality layout mismatch")
        observed = read(source / agent / "meta/stats.json")
        original = read(reference / agent / "meta/stats.json")
        for key, length in (("observation.state", 13), ("action", 10)):
            for stats in (observed, original):
                if len(stats[key]["min"]) != length or len(stats[key]["max"]) != length:
                    raise ValueError("normalization dimension mismatch")
            for lo, hi, new_lo, new_hi in zip(original[key]["min"], original[key]["max"],
                                               observed[key]["min"], observed[key]["max"]):
                if lo == hi and (new_lo != lo or new_hi != hi):
                    raise ValueError("new values in a constant reference dimension would be lost")


def build_view(source, reference, source_audit, reference_audit, output):
    source, reference, output = (p.resolve() for p in (source, reference, output))
    if output.exists() or output.with_name(output.name + ".partial").exists():
        raise FileExistsError(output)
    verify_audit(source, source_audit)
    verify_audit(reference, reference_audit)
    check_layout(source, reference)
    if "normalization_reference" in read(source / "manifest.json"):
        raise ValueError("source must contain its own observed statistics")
    provenance = {"schema": "takingballs_fixed_normalization_v1", "mode": "min_max",
        "dataset": str(reference), "dataset_manifest_sha256": digest(reference / "manifest.json"),
        "observed_dataset": str(source), "observed_manifest_sha256": digest(source / "manifest.json"),
        "source_audit": str(source_audit.resolve()), "source_audit_sha256": digest(source_audit),
        "reference_audit": str(reference_audit.resolve()), "reference_audit_sha256": digest(reference_audit),
        "raw_observations_or_targets_modified": False, "outside_reference_range": "no_clipping",
        "agents": {agent: {"stats_sha256": digest(reference / agent / "meta/stats.json"),
                           "observed_stats_sha256": digest(source / agent / "meta/stats.json"),
                           "modality_sha256": digest(reference / agent / "meta/modality.json")}
                   for agent in ("north", "south")}}
    staging = output.with_name(output.name + ".partial")
    staging.mkdir(parents=True)
    try:
        for agent in ("north", "south"):
            for name in ("data", "videos"):
                # Immutable payload is shared to avoid duplicating videos. Metadata
                # is copied, so changing the training reference cannot alter source.
                shutil.copytree(source / agent / name, staging / agent / name, copy_function=os.link)
            shutil.copytree(source / agent / "meta", staging / agent / "meta")
            meta = staging / agent / "meta"
            (meta / "stats.json").rename(meta / "observed_stats.json")
            shutil.copy2(reference / agent / "meta/stats.json", meta / "stats.json")
            (meta / "normalization_reference.json").write_text(json.dumps(provenance, indent=2))
        manifest = read(source / "manifest.json")
        manifest["normalization_reference"] = provenance
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging)
        raise
    return provenance


def verify_warm_start(dataset, initialization, audit):
    """Authorize changed data only with audited, byte-identical model units."""
    verify_audit(dataset, audit)
    manifest = read(dataset / "manifest.json")
    reference = manifest.get("normalization_reference", {})
    original = Path(initialization["dataset"])
    if (reference.get("schema") != "takingballs_fixed_normalization_v1"
            or reference.get("dataset_manifest_sha256") != initialization["dataset_manifest_sha256"]
            or digest(original / "manifest.json") != initialization["dataset_manifest_sha256"]
            or Path(reference["dataset"]).resolve() != original.resolve()
            or reference.get("mode") != "min_max"
            or reference.get("raw_observations_or_targets_modified") is not False):
        raise ValueError("normalization reference does not match the initial model")
    check_layout(dataset, original)
    for agent, record in reference["agents"].items():
        if agent not in ("north", "south"):
            raise ValueError("unexpected agent")
        meta = dataset / agent / "meta"
        if (digest(meta / "stats.json") != record["stats_sha256"]
                or digest(original / agent / "meta/stats.json") != record["stats_sha256"]
                or digest(meta / "observed_stats.json") != record["observed_stats_sha256"]
                or digest(meta / "modality.json") != record["modality_sha256"]):
            raise ValueError("normalization metadata changed")
    if set(reference["agents"]) != {"north", "south"}:
        raise ValueError("both agent references required")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reference", "source_audit", "reference_audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_view(args.source, args.reference, args.source_audit,
                               args.reference_audit, args.output), indent=2))


if __name__ == "__main__":
    main()
