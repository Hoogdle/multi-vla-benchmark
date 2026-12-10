"""Convert successful causal TakingBalls recordings to two official GR00T v2 datasets.

Run on the server. Videos and parquet never need to be downloaded locally.
Partial command coverage requires an explicit diagnostic flag and is recorded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agent_contract import AGENTS, ACTION_DIM, STATE_DIM, CAMERAS, FPS, modality, split_sample
from serve_vlm import load_contract
from video_conversion import VerifiedVideoTranscoder


def stats(array):
    return {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist(),
            "mean": array.mean(axis=0).tolist(), "std": array.std(axis=0).tolist(),
            "q01": np.quantile(array, 0.01, axis=0).tolist(), "q99": np.quantile(array, 0.99, axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow_partial_matrix", action="store_true")
    args = parser.parse_args()
    contract = load_contract()
    results = [json.loads((p / "result.json").read_text()) for p in args.episodes]
    for p, result in zip(args.episodes, results):
        if (not result["success"] or result.get("failure") is not None or result.get("collision_probe") or result.get("diagnostic_bounded_ik")
                or result.get("diagnostic_corrected_tcp_ik") or result["max_interarm_force_n"] > 1e-6
                or result["controller"] != "physical_ik_expert"):
            raise ValueError(f"refusing failed or diagnostic episode: {p}")
        if result.get('teacher_terminal_hold_completed_steps', 0) < result.get('teacher_terminal_hold_requested_steps', 0):
            raise ValueError(f'teacher terminal recording is incomplete: {p}')
        if result.get("completion_source") != "vlm" or not result.get("button_pressed"):
            raise ValueError(f"a real final VLM instruction and button press are required: {p}")
        if (result.get("environment") != "TakingBalls_CenterStop"
                or result.get("center_stop_completed") is not True or result.get("rail_mode_at_result") != "rail_on"):
            raise ValueError(f"CenterStop arrival and physical rail restart must be verified: {p}")
    plans = [contract.TaskPlan.from_dict(r["plan"]) for r in results]
    coverage = {(p.red_keep, p.blue_keep, p.red_agent) for p in plans}
    if len(coverage) != 50 and not args.allow_partial_matrix:
        raise ValueError(f"only {len(coverage)}/50 commands covered")
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "takingballs_groot_dataset_v1", "physical_episodes": len(results),
                "environment": "TakingBalls_CenterStop",
                "command_coverage": len(coverage), "state_dim": STATE_DIM, "action_dim": ACTION_DIM,
                "source_episodes": [str(p.resolve()) for p in args.episodes],
                "seeds": [r["spawn_seed"] for r in results], "agents": {}}
    manifest["low_level_controllers"] = dict(Counter(r.get("low_level_arm_controller", "legacy_unspecified") for r in results))
    video_converter = VerifiedVideoTranscoder(['-vf', 'scale=224:224', '-c:v', 'libx264',
                                              '-crf', '18', '-pix_fmt', 'yuv420p'])
    for agent in AGENTS:
        root = temporary / agent
        (root / "meta").mkdir(parents=True)
        tasks, episodes, all_states, all_actions, episode_stats = {}, [], [], [], []
        total_frames = 0
        for episode_index, (path, result) in enumerate(zip(args.episodes, results)):
            samples = json.loads((path / "samples.json").read_text())
            if len(samples) != result["steps"] or [s["step"] for s in samples] != list(range(len(samples))):
                raise ValueError(f"frame sequence mismatch: {path}")
            if any("memory_next" not in s or "language" not in s for s in samples):
                raise ValueError(f"recording predates causal memory/language contract: {path}")
            for previous, current in zip(samples, samples[1:]):
                if previous["memory_next"] != current["memory"]:
                    raise ValueError(f"memory causality mismatch: {path}, frame {current['step']}")
            state_action = [split_sample(s, agent) for s in samples]
            states = np.asarray([x[0] for x in state_action], dtype=np.float32)
            actions = np.asarray([x[1] for x in state_action], dtype=np.float32)
            all_states.append(states)
            all_actions.append(actions)
            language_ids = []
            for sample in samples:
                text = sample["language"][agent]
                if text not in tasks:
                    tasks[text] = len(tasks)
                language_ids.append(tasks[text])
            n = len(samples)
            table = pa.table({"observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), STATE_DIM)),
                "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), ACTION_DIM)),
                "timestamp": pa.array(np.arange(n, dtype=np.float32)/FPS),
                "frame_index": np.arange(n, dtype=np.int64), "episode_index": np.full(n, episode_index, dtype=np.int64),
                "index": np.arange(total_frames, total_frames+n, dtype=np.int64),
                "task_index": pa.array(language_ids, type=pa.int64()),
                "annotation.human.action.task_description": pa.array(language_ids, type=pa.int64())})
            data_dir = root / f"data/chunk-{episode_index//1000:03d}"
            data_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, data_dir / f"episode_{episode_index:06d}.parquet")
            for camera in CAMERAS:
                source = path / (f"{agent}_wrist.mp4" if camera == "own_wrist" else f"{camera}.mp4")
                video_dir = root / f"videos/chunk-{episode_index//1000:03d}/observation.images.{camera}"
                video_dir.mkdir(parents=True, exist_ok=True)
                destination = video_dir / f"episode_{episode_index:06d}.mp4"
                video_converter.convert(source, destination, n)
            episodes.append({"episode_index": episode_index, "length": n,
                             "tasks": list(dict.fromkeys(s["language"][agent] for s in samples))})
            episode_stats.append({"episode_index": episode_index,
                                  "stats": {"observation.state": stats(states), "action": stats(actions)}})
            total_frames += n
        numeric = {"observation.state": ("float32", STATE_DIM), "action": ("float32", ACTION_DIM),
                   "timestamp": ("float32", 1), **{k: ("int64", 1) for k in
                   ("index", "frame_index", "episode_index", "task_index", "annotation.human.action.task_description")}}
        features = {k: {"dtype": dtype, "shape": [size], "names": None} for k, (dtype, size) in numeric.items()}
        for camera in CAMERAS:
            features[f"observation.images.{camera}"] = {"dtype": "video", "shape": [224, 224, 3],
                "names": ["height", "width", "channel"], "video_info": {"video.fps": FPS,
                "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}}
        info = {"codebase_version": "v2.0", "robot_type": "franka", "total_episodes": len(episodes),
                "total_frames": total_frames, "total_tasks": len(tasks), "total_videos": 3*len(episodes),
                "total_chunks": (len(episodes)+999)//1000, "chunks_size": 1000, "fps": FPS,
                "splits": {"train": f"0:{len(episodes)}"},
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": features}
        for name, value in {"info": info, "modality": modality(), "stats": {
                "observation.state": stats(np.concatenate(all_states)), "action": stats(np.concatenate(all_actions))}}.items():
            (root / "meta" / f"{name}.json").write_text(json.dumps(value, indent=2))
        for name, rows in {"episodes": episodes, "episodes_stats": episode_stats,
                           "tasks": [{"task_index": i, "task": t} for t, i in tasks.items()]}.items():
            (root / "meta" / f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        manifest["agents"][agent] = {"frames": total_frames, "tasks": len(tasks)}
    manifest['video_conversion'] = video_converter.report()
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
