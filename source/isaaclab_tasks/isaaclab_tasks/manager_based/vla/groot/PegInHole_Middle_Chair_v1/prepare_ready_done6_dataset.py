"""Project the audited Chair dataset to joints9 + READY3 + DONE3."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from .a100_paths import configure, inside
from .prepare_a100_dataset import statistics
from .ready_done6_contract import (
    MEMORY_CONTRACT,
    MEMORY_DIM,
    STATE_DIM,
    project_state,
    static_instruction,
)
from .task_contract import SOCKET_FOR_AGENT, SPATIAL_LEGS
from .train_a100_groot import atomic_json
from .training_contract import AGENTS, digest, validate_prepared_dataset


LEG_PATTERN = re.compile(
    r"LEG_(?:CLOSEST_TO_CHAIR|MIDDLE_DISTANCE_FROM_CHAIR|FARTHEST_FROM_CHAIR)"
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def assigned_leg(table, tasks: dict[int, str]) -> str:
    labels = {
        match
        for task_index in set(map(int, table["task_index"]))
        for match in LEG_PATTERN.findall(tasks[task_index])
    }
    if len(labels) != 1:
        raise ValueError(f"Episode must contain exactly one spatial leg label: {labels}")
    return labels.pop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure()
    source, output = inside(args.source), inside(args.output)
    source_manifest = validate_prepared_dataset(source)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    atomic_json(output / "status.json", {
        "schema": "chair_ready_done6_prepare_status_v1",
        "stage": "converting", "pid": os.getpid(), "started_at": time.time(),
    })

    import pandas as pd

    reports = {}
    audited_files = []
    ready_counts = np.zeros(3, dtype=np.int64)
    done_counts = np.zeros(3, dtype=np.int64)
    try:
        for agent in AGENTS:
            source_root = source / "groot" / agent
            target = output / "groot" / agent
            (target / "data/chunk-000").mkdir(parents=True)
            (target / "meta").mkdir(parents=True)
            source_tasks = {
                int(row["task_index"]): row["task"]
                for row in map(json.loads, (source_root / "meta/tasks.jsonl").read_text().splitlines())
            }
            fixed_tasks = {
                leg: static_instruction(agent, leg, SOCKET_FOR_AGENT[agent])
                for leg in SPATIAL_LEGS
            }
            task_indices = {leg: index for index, leg in enumerate(SPATIAL_LEGS)}
            episodes = []
            all_states, all_actions = [], []
            for episode in range(40):
                source_parquet = source_root / "data/chunk-000" / f"episode_{episode:06d}.parquet"
                table = pd.read_parquet(source_parquet)
                old_states = np.stack(table["observation.state"]).astype(np.float32)
                old_actions = np.stack(table["action"]).astype(np.float32)
                if old_states.shape != (len(table), 41) or old_actions.shape != (len(table), 11):
                    raise ValueError(f"Malformed source arrays: {source_parquet}")
                states = np.stack([project_state(row) for row in old_states])
                leg = assigned_leg(table, source_tasks)
                index = task_indices[leg]
                table["observation.state"] = list(states)
                table["task_index"] = np.full(len(table), index, dtype=np.int64)
                table["annotation.human.action.task_description"] = np.full(
                    len(table), index, dtype=np.int64
                )
                if not np.array_equal(np.stack(table["action"]), old_actions):
                    raise AssertionError("6D projection changed action supervision")
                destination = target / "data/chunk-000" / f"episode_{episode:06d}.parquet"
                table.to_parquet(destination, index=False)
                audited_files.append(destination)
                all_states.append(states)
                all_actions.append(old_actions)
                ready_counts += np.count_nonzero(states[:, 9:12] >= .5, axis=0)
                done_counts += np.count_nonzero(states[:, 12:15] >= .5, axis=0)
                episodes.append({
                    "episode_index": episode,
                    "length": len(table),
                    "tasks": [fixed_tasks[leg]],
                    "spatial_leg": leg,
                })

            for key in ("own_wrist", "overhead"):
                directory = target / "videos/chunk-000" / f"observation.images.{key}"
                directory.mkdir(parents=True)
                for episode in range(40):
                    destination = directory / f"episode_{episode:06d}.mp4"
                    original = (
                        source_root / "videos/chunk-000" / f"observation.images.{key}"
                        / f"episode_{episode:06d}.mp4"
                    ).resolve()
                    destination.symlink_to(os.path.relpath(original, destination.parent))

            states = np.concatenate(all_states)
            actions = np.concatenate(all_actions)
            info = json.loads((source_root / "meta/info.json").read_text())
            info.update(
                robot_type=f"chair_franka_{agent}_ready_done6",
                total_tasks=len(fixed_tasks),
            )
            info["features"]["observation.state"].update(
                shape=[STATE_DIM],
                names=[
                    *(f"joint_{index}" for index in range(9)),
                    *(f"READY_{name}" for name in AGENTS),
                    *(f"DONE_{name}" for name in AGENTS),
                ],
            )
            modality = json.loads((source_root / "meta/modality.json").read_text())
            modality["state"]["shared_memory"].update(start=9, end=STATE_DIM)
            meta = {
                "info.json": info,
                "modality.json": modality,
                "stats.json": {
                    "observation.state": statistics(states),
                    "action": statistics(actions),
                },
            }
            for name, value in meta.items():
                atomic_json(target / "meta" / name, value)
                audited_files.append(target / "meta" / name)
            tasks_rows = [
                {"task_index": task_indices[leg], "task": fixed_tasks[leg]}
                for leg in SPATIAL_LEGS
            ]
            write_jsonl(target / "meta/tasks.jsonl", tasks_rows)
            write_jsonl(target / "meta/episodes.jsonl", episodes)
            audited_files += [target / "meta/tasks.jsonl", target / "meta/episodes.jsonl"]
            reports[agent] = {
                "frames": len(states), "episodes": 40, "tasks": len(fixed_tasks),
                "dataset": str(target),
            }

        manifest = {
            "schema": "chair_groot_ready_done6_v1",
            "source": str(source),
            "source_manifest_sha256": digest(source / "manifest.json"),
            "source_audit_sha256": digest(source / "audit.json"),
            "physical_episodes": 40,
            "dataset_fps": 50,
            "source_camera_fps": 10,
            "video_alignment": "10_hz_latest_frame_repeated_on_50_hz_grid",
            "state_dim": STATE_DIM,
            "robot_state_dim": 9,
            "memory_dim": MEMORY_DIM,
            "memory_contract": MEMORY_CONTRACT,
            "memory_order": [
                *(f"READY_{agent}" for agent in AGENTS),
                *(f"DONE_{agent}" for agent in AGENTS),
            ],
            "memory_off_contract": "same_6d_shape_all_zeros",
            "instruction_contract": "episode_static_assignment_and_predecessor_v1",
            "instruction_leaks_phase_or_owner": False,
            "action_unchanged_from_source": True,
            "runtime_action_dim": 10,
            "stored_action_dim": 11,
            "agents": reports,
            "ready_positive_rows": ready_counts.tolist(),
            "done_positive_rows": done_counts.tolist(),
            "vlm_output_in_vla_dataset": False,
            "training_ready": True,
        }
        atomic_json(output / "manifest.json", manifest)
        audited_files.append(output / "manifest.json")
        atomic_json(output / "audit.json", {
            "schema": "chair_ready_done6_audit_v1",
            "passed": True,
            "files_sha256": {
                str(path.relative_to(output)): digest(path) for path in audited_files
            },
        })
        atomic_json(output / "status.json", {
            "schema": "chair_ready_done6_prepare_status_v1",
            "stage": "completed", "pid": os.getpid(), "agents": reports,
            "completed_at": time.time(),
        })
        print(json.dumps(manifest, indent=2))
    except BaseException as error:
        atomic_json(output / "status.json", {
            "schema": "chair_ready_done6_prepare_status_v1",
            "stage": "failed", "pid": os.getpid(), "error": repr(error),
            "failed_at": time.time(),
        })
        raise


if __name__ == "__main__":
    main()
