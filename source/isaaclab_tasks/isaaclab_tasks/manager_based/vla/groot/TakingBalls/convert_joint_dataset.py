"""Build a separate 10 Hz absolute-joint imitation dataset from verified recordings.

Observation at t predicts measured arm joints at t+5 physics control steps,
with the original gripper and access/done labels at t. No failed episode or
evaluation rollout is added. The original 50 Hz Cartesian dataset is preserved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from convert_dataset import stats
from agent_contract import AGENTS, CAMERAS, modality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--joint_label_source', choices=('measured_future', 'recorded_target'), default='measured_future')
    args = parser.parse_args()
    source_manifest = args.source_dataset/"manifest.json"
    manifest = json.loads(source_manifest.read_text())
    if 'video_conversion' in manifest:
        manifest['source_video_conversion'] = manifest.pop('video_conversion')
    if manifest.get("action_dim") != 9 or manifest.get("state_dim") != 13:
        raise ValueError("requires the verified 50 Hz Cartesian dataset")
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name+".partial")
    temporary.mkdir(parents=True, exist_ok=False)
    manifest.update(representation="absolute_joint_10hz", action_dim=10, fps=10,
                    source_dataset=str(args.source_dataset.resolve()), sample_stride=5,
                    source_dataset_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest())
    manifest['joint_label_source'] = args.joint_label_source
    manifest['joint_target_offset_steps'] = 4 if args.joint_label_source == 'recorded_target' else 5
    manifest['joint_target_boundary'] = ('last_recorded_actuator_command' if args.joint_label_source == 'recorded_target'
                                        else 'final_observation_when_available_else_last_pre_action_state')
    manifest['terminal_observation_episodes'] = 0
    for episode in manifest["source_episodes"]:
        result = json.loads((Path(episode)/"result.json").read_text())
        manifest['terminal_observation_episodes'] += int('final_joints' in result)
        if args.joint_label_source == 'recorded_target' and result.get('recorded_joint_position_targets') is not True:
            raise ValueError(f'source lacks actual actuator target recordings: {episode}')
        if (not result.get("success") or result.get("controller") != "physical_ik_expert"
                or result.get("diagnostic_bounded_ik") or result.get("diagnostic_corrected_tcp_ik")):
            raise ValueError(f"invalid source demonstration: {episode}")
    for agent in AGENTS:
        source = args.source_dataset/agent
        root = temporary/agent
        (root/"meta").mkdir(parents=True)
        info = json.loads((source/"meta/info.json").read_text())
        if info["fps"] != 50:
            raise ValueError("source frame rate must be 50 Hz")
        tasks = {r["task_index"]: r["task"] for r in map(json.loads, (source/"meta/tasks.jsonl").read_text().splitlines())}
        episodes, episode_stats, all_states, all_actions = [], [], [], []
        total = 0
        for index in range(info["total_episodes"]):
            relative = f"data/chunk-{index//1000:03d}/episode_{index:06d}.parquet"
            original = pq.read_table(source/relative).to_pydict()
            states = np.asarray(original["observation.state"], dtype=np.float32)
            actions = np.asarray(original["action"], dtype=np.float32)
            selected = np.arange(0, len(states), 5)
            future = np.minimum(selected+5, len(states)-1)
            joint_targets = states[future, :7].copy()
            result = json.loads((Path(manifest['source_episodes'][index])/'result.json').read_text())
            if args.joint_label_source == 'recorded_target':
                samples = json.loads((Path(manifest['source_episodes'][index])/'samples.json').read_text())
                commands = np.asarray([row['joint_position_targets'][agent] for row in samples], dtype=np.float32)
                if commands.shape != (len(states), 9) or not np.isfinite(commands).all():
                    raise ValueError('invalid actuator command recording')
                joint_targets = commands[np.minimum(selected+4, len(states)-1), :7]
            elif 'final_joints' in result:
                terminal = np.asarray(result['final_joints'][agent], dtype=np.float32)
                if terminal.shape != (9,) or not np.isfinite(terminal).all():
                    raise ValueError('invalid recorded terminal joint observation')
                joint_targets[selected+5 >= len(states)] = terminal[:7]
            joint_actions = np.concatenate((joint_targets, actions[selected, 6:]), axis=-1)
            states = states[selected]
            labels = np.asarray(original["task_index"], dtype=np.int64)[selected]
            n = len(selected)
            table = pa.table({"observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 13)),
                "action": pa.array(joint_actions.tolist(), type=pa.list_(pa.float32(), 10)),
                "timestamp": np.arange(n, dtype=np.float32)/10,
                "frame_index": np.arange(n, dtype=np.int64), "episode_index": np.full(n, index, dtype=np.int64),
                "index": np.arange(total, total+n, dtype=np.int64), "task_index": labels,
                "annotation.human.action.task_description": labels})
            (root/relative).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, root/relative)
            for camera in CAMERAS:
                video_relative = f"videos/chunk-{index//1000:03d}/observation.images.{camera}/episode_{index:06d}.mp4"
                destination = root/video_relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(source/video_relative),
                    "-vf", "select=not(mod(n\\,5)),setpts=N/(10*TB)", "-r", "10", "-c:v", "libx264",
                    "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p", str(destination)], check=True)
                with av.open(str(destination)) as video:
                    if sum(1 for _ in video.decode(video=0)) != n:
                        raise ValueError(f"frame alignment failed: {destination}")
            episodes.append({"episode_index": index, "length": n,
                             "tasks": list(dict.fromkeys(tasks[int(i)] for i in labels))})
            episode_stats.append({"episode_index": index,
                                  "stats": {"observation.state": stats(states), "action": stats(joint_actions)}})
            all_states.append(states); all_actions.append(joint_actions); total += n
        mod = modality()
        mod["action"] = {"joint_position": {"start": 0, "end": 7, "absolute": True, "dtype": "float32"},
            **{name: {"start": i, "end": i+1, "absolute": True, "dtype": "float32"}
               for i, name in enumerate(("gripper", "access_request", "done_candidate"), 7)}}
        info.update(fps=10, total_frames=total)
        info["features"]["action"]["shape"] = [10]
        for camera in CAMERAS:
            info["features"][f"observation.images.{camera}"]["video_info"]["video.fps"] = 10
        for name, data in {"info": info, "modality": mod, "stats": {
                "observation.state": stats(np.concatenate(all_states)), "action": stats(np.concatenate(all_actions))}}.items():
            (root/"meta"/f"{name}.json").write_text(json.dumps(data, indent=2))
        for name, rows in {"episodes": episodes, "episodes_stats": episode_stats}.items():
            (root/"meta"/f"{name}.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        shutil.copyfile(source/"meta/tasks.jsonl", root/"meta/tasks.jsonl")
        manifest["agents"][agent]["frames"] = total
    (temporary/"manifest.json").write_text(json.dumps(manifest, indent=2))
    temporary.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
