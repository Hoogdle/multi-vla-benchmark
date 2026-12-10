"""Audit converted training labels against recordings and the official GR00T loader.

Run with the server's official GR00T Python; this does not run a policy or
establish task success. Full-frame numeric/language checks are supplemented by
official-loader checks at episode boundaries and language transitions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from agent_contract import AGENTS, split_sample
from data_config import TakingBallsDataConfig, TakingBallsJointDataConfig
from gr00t.data.dataset import LeRobotSingleDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_file = args.dataset / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    joint_mode = manifest.get("representation") == "absolute_joint_10hz"
    cfg = TakingBallsJointDataConfig() if joint_mode else TakingBallsDataConfig()
    # Numeric/language retrieval uses the exact official implementation. Video
    # frame counts were checked during conversion; avoid decoding the corpus again.
    modalities = {k: v for k, v in cfg.modality_config().items() if k != "video"}
    report = {"dataset": str(args.dataset.resolve()), "manifest_sha256": hashlib.sha256(
        manifest_file.read_bytes()).hexdigest(), "agents": {}}
    for agent in AGENTS:
        root = args.dataset / agent
        loader = LeRobotSingleDataset(root, modalities, "new_embodiment", video_backend="decord")
        tasks = {r["task_index"]: r["task"] for r in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())}
        frames, checks, colors = 0, 0, {"red": 0, "blue": 0}
        for index, episode in enumerate(manifest["source_episodes"]):
            source = Path(episode)
            result = json.loads((source / "result.json").read_text())
            color = next(c for c, a in result["plan"]["assign"].items() if a == agent)
            colors[color] += 1
            samples = json.loads((source / "samples.json").read_text())
            table = pq.read_table(root / f"data/chunk-{index//1000:03d}/episode_{index:06d}.parquet").to_pydict()
            expected = [split_sample(sample, agent) for sample in samples]
            states = np.asarray([s for s, _ in expected], dtype=np.float32)
            actions = np.asarray([a for _, a in expected], dtype=np.float32)
            language = [s["language"][agent] for s in samples]
            if joint_mode:
                indices = np.arange(0, len(samples), 5)
                if manifest.get('joint_label_source', 'measured_future') == 'recorded_target':
                    assert result.get('recorded_joint_position_targets') is True
                    targets = np.asarray([samples[min(int(i)+4, len(samples)-1)]['joint_position_targets'][agent][:7]
                                          for i in indices], dtype=np.float32)
                else:
                    measured_joints = states[:, :7]
                    if 'final_joints' in result:
                        measured_joints = np.vstack((measured_joints, np.asarray(result['final_joints'][agent][:7], dtype=np.float32)))
                    future = np.minimum(indices+5, len(measured_joints)-1)
                    targets = measured_joints[future]
                actions = np.concatenate((targets, actions[indices, 6:]), axis=-1)
                states = states[indices]
                language = [language[i] for i in indices]
            np.testing.assert_array_equal(table["observation.state"], states)
            np.testing.assert_array_equal(table["action"], actions)
            assert [tasks[i] for i in table["annotation.human.action.task_description"]] == language
            assert table["task_index"] == table["annotation.human.action.task_description"]
            assert f" {color} balls" in language[0], (agent, source, language[0])
            points = {0, len(states)-1} | {i for i in range(1, len(states)) if language[i] != language[i-1]}
            for frame in sorted(points):
                raw = loader.get_step_data(index, frame)
                assert raw[cfg.language_keys[0]] == [language[frame]]
                loaded_state = np.concatenate([raw[k] for k in cfg.state_keys], axis=-1)
                np.testing.assert_array_equal(loaded_state, states[[max(0, frame+cfg.state_indices[0]), frame]])
                loaded_action = np.concatenate([raw[k] for k in cfg.action_keys], axis=-1)
                length = min(16, len(states)-frame)
                np.testing.assert_array_equal(loaded_action[:length], actions[frame:frame+length])
                checks += 1
            frames += len(states)
        report["agents"][agent] = {"frames_checked": frames, "official_loader_samples": checks,
                                    "assigned_color_episodes": colors}
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
