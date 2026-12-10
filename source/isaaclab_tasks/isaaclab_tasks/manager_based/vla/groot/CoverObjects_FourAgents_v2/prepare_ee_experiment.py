"""Re-audit 48 native-EE successes and freeze the 40/8 A100 experiment split."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

from .audit_raw_episode import audit_episode
from .experiment_split import split_episodes
from .paths import artifact_path, require_server
from .task_contract import (
    DEMONSTRATIONS_PER_SHAPE,
    PHYSICAL_EARLY_STOP_SUCCESSES,
    PHYSICAL_EVAL_MAX_TRIALS,
    TRAINING_EPOCHS,
    TRAINING_SHAPES,
    VALIDATION_COUNTS,
)


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _audit_source(source):
    return audit_episode(source)


def completed_collect_only_progress(progress):
    configuration = progress.get("configuration", {})
    owner = progress.get("owner", {})
    owner_pid = int(owner.get("pid", -1))
    owner_stat = Path(f"/proc/{owner_pid}/stat")
    owner_live = (owner_stat.exists()
                  and owner_stat.read_text().rsplit(")", 1)[1].split()[19]
                  == str(owner.get("start_ticks")))
    return (
        progress.get("collection_complete") is True
        and progress.get("phase") in ("collection_complete", "complete")
        and progress.get("training_started") is False
        and not owner_live
        and configuration.get("collect_only") is True
        and configuration.get("native_ee_control") is True
        and len(configuration.get("shapes", [])) == 1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--progress",
        nargs="+",
        required=True,
        help="Completed collect_and_train progress.json files in deterministic inventory order",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    require_server()
    output = artifact_path(args.output)
    if output.exists():
        raise FileExistsError(output)

    progress_paths = [artifact_path(path) for path in args.progress]
    if len(set(progress_paths)) != len(progress_paths):
        raise ValueError("Repeated collection progress file")
    progress_records = []
    accepted = []
    for progress_path in progress_paths:
        raw = progress_path.read_bytes()
        progress = json.loads(raw)
        configuration = progress.get("configuration", {})
        # Collectors launched before the completion-schema correction use
        # phase=collection_complete/completed=false.  They are still finished
        # artifacts when the explicit collection_complete bit is true, the
        # owner process has exited, and their exact target inventory validates.
        if not completed_collect_only_progress(progress):
            raise ValueError(f"Collection is not a completed native-EE run: {progress_path}")
        shape = configuration["shapes"][0]
        rows = progress.get("accepted", [])
        if len(rows) != configuration.get("successes_per_shape"):
            raise ValueError(f"Accepted count differs from the configured target: {progress_path}")
        for row in rows:
            if row.get("shape") != shape:
                raise ValueError(f"Accepted row has the wrong shape: {progress_path}")
            accepted.append(dict(row))
        progress_records.append({
            "path": str(progress_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "run_name": configuration.get("run_name"),
            "shape": shape,
            "accepted": len(rows),
            "failed_attempts": len(progress.get("failed_attempts", [])),
        })

    expected = {
        shape: DEMONSTRATIONS_PER_SHAPE + VALIDATION_COUNTS[shape]
        for shape in TRAINING_SHAPES
    }
    if Counter(row.get("shape") for row in accepted) != Counter(expected):
        raise ValueError(f"Expected exactly {expected} verified source episodes")
    sources = [artifact_path(row["source"]) for row in accepted]
    if len(set(sources)) != len(sources):
        raise ValueError("Repeated accepted source directory")

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.audit_workers, mp_context=context) as pool:
        audits = list(pool.map(_audit_source, map(str, sources)))

    entries = []
    environment_profile = None
    for row, source, audit in zip(accepted, sources, audits):
        metadata_path = source / "episode.json"
        metadata = json.loads(metadata_path.read_text())
        if (audit.get("passed") is not True
                or audit.get("source_sha256") != row.get("source_sha256")
                or audit.get("shape") != row.get("shape")
                or audit.get("spawn_seed") != row.get("seed")
                or audit.get("source") != str(source)):
            raise ValueError(f"Collector acceptance and independent audit disagree: {source}")
        profile = {
            "initialization": metadata.get("initialization"),
            "control_configuration": metadata.get("control_configuration"),
            "object_scale": metadata.get("result", {}).get("object_scale"),
        }
        if not all(profile.values()):
            raise ValueError(f"Missing environment profile: {source}")
        if environment_profile is None:
            environment_profile = profile
        elif profile != environment_profile:
            raise ValueError("The 48 recordings do not share one initialization/control profile")
        entries.append({
            "episode_id": audit["episode_id"],
            "shape": audit["shape"],
            "spawn_seed": audit["spawn_seed"],
            "source_sha256": audit["source_sha256"],
            "metadata_sha256": audit["metadata_sha256"],
            "source": str(source),
            "frames": audit["frames"],
            "instruction_label_source": audit["instruction_label_source"],
            "raw_audit_passed": True,
        })

    split = split_episodes(entries)
    payload = {
        "schema": "coverobjects_native_ee_experiment_plan_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **split,
        "training_epochs": TRAINING_EPOCHS,
        "batch_size": 32,
        "raw_episode_count": len(entries),
        "raw_shape_counts": dict(Counter(row["shape"] for row in entries)),
        "raw_audit": {
            "passed": True,
            "scope": "all 48 source episodes, every action/state/instruction row and all six videos",
            "workers": args.audit_workers,
            "episodes": audits,
        },
        "environment_profile": environment_profile,
        "collection_progress": progress_records,
        "vlm_output_in_vla_dataset": False,
        "instruction_label_source": "recorded_simulator_oracle_phase_instruction",
        "physical_early_stop": {
            "required_successes": PHYSICAL_EARLY_STOP_SUCCESSES,
            "maximum_trials_per_epoch": PHYSICAL_EVAL_MAX_TRIALS,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(json.dumps({
        "output": str(output),
        "split_sha256": payload["split_sha256"],
        "train": len(payload["train"]),
        "validation": len(payload["validation"]),
        "raw_shape_counts": payload["raw_shape_counts"],
        "raw_audit_passed": True,
    }), flush=True)


if __name__ == "__main__":
    main()
