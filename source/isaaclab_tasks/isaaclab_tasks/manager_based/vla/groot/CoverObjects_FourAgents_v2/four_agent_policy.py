"""Synchronous four-policy inference with per-socket thread ownership and causal chunks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

from .task_contract import AGENTS, STATE_DIM, ACTION_DIM, ACTION_HORIZON


def groot_client_factory(**kwargs):
    path = Path(__file__).resolve().parent.parent / "official_inference_client.py"
    spec = importlib.util.spec_from_file_location("coverobjects_groot_wire", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.OfficialGrootClient(**kwargs)


class FourAgentPolicy:
    def __init__(self, ports, *, backend="groot", horizon=4, seed=42, client_factory=None):
        if set(ports) != set(AGENTS) or len(set(ports.values())) != 4:
            raise ValueError("Four distinct ports in canonical agent order are required")
        if backend not in ("groot", "pi05") or not 1 <= horizon <= ACTION_HORIZON:
            raise ValueError("Unknown backend or invalid execution horizon")
        self.backend, self.horizon, self.seed = backend, horizon, seed
        self.clients = {}
        self.executors = {a: ThreadPoolExecutor(max_workers=1) for a in AGENTS}
        factory = client_factory or groot_client_factory
        try:
            for index, agent in enumerate(AGENTS):
                self.clients[agent] = self.executors[agent].submit(factory, port=ports[agent]).result()
                if backend == "groot":
                    if not self.executors[agent].submit(self.clients[agent].ping).result():
                        raise ConnectionError(f"{agent} GR00T server is unavailable")
                    self.executors[agent].submit(self.clients[agent].set_policy_seed, seed + index).result()
                else:
                    expected = {"task": "CoverObjects_FourAgents_v2", "agent": agent,
                                "action_dim": ACTION_DIM, "state_dim": STATE_DIM,
                                "action_space": "relative_ee_cartesian_axis_angle_10hz", "runtime_ik": True}
                    if any(self.clients[agent].metadata.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Wrong {agent} PI0.5 server metadata")
        except Exception:
            self.close()
            raise
        self.reset()

    def reset(self):
        self.history = {a: deque(maxlen=6) for a in AGENTS}
        self.chunks, self.context = None, None
        self.offset = self.repeat = self.call_index = 0

    def select_action(self, joints, images, memory, instructions):
        if set(joints) != set(AGENTS) or set(instructions) != set(AGENTS):
            raise ValueError("Four complete simultaneous observations required")
        context = (memory.episode_id, memory.stage_id, *memory.observation(),
                   *(instructions[a] for a in AGENTS))
        if self.context is not None and context[:2] != self.context[:2]:
            self.history = {a: deque(maxlen=6) for a in AGENTS}
        for agent in AGENTS:
            state = np.asarray([*joints[agent], *memory.observation()], dtype=np.float32)
            if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
                raise ValueError("Invalid own-joint/shared-memory observation")
            self.history[agent].append(state)
        if self.chunks is None or self.offset >= self.horizon or context != self.context:
            requests = {}
            for index, agent in enumerate(AGENTS):
                states = np.stack((self.history[agent][0], self.history[agent][-1]))
                if self.backend == "groot":
                    request = {"state.arm_joints": states[:, :7], "state.gripper_joints": states[:, 7:9],
                               "state.shared_memory": states[:, 9:],
                               "annotation.human.action.task_description": [instructions[agent]]}
                else:
                    request = {"observation/state": states[-1], "prompt": instructions[agent],
                               "__policy_seed__": np.int64(self.seed + index),
                               "__policy_call_index__": np.int64(self.call_index)}
                for key, source in (("own_wrist", f"{agent}_wrist"),
                                    ("external_north", "external_north"), ("external_south", "external_south")):
                    pixels = np.asarray(images[source])
                    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                        raise ValueError(f"Invalid RGB: {source}")
                    pixels = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))
                    request[("video." if self.backend == "groot" else "observation/") + key] = (
                        pixels[None] if self.backend == "groot" else pixels)
                requests[agent] = request
            futures = {a: self.executors[a].submit(
                self.clients[a].get_action if self.backend == "groot" else self.clients[a].infer, requests[a])
                for a in AGENTS}
            chunks = {}
            for agent, future in futures.items():
                response = future.result()
                if self.backend == "groot":
                    parts = [("cartesian_translation", 3), ("cartesian_rotation", 3),
                             ("gripper", 1), ("ready", 1), ("clear", 1), ("done", 1)]
                    values = [np.asarray(response[f"action.{key}"], dtype=np.float32) for key, _ in parts]
                    if any(x.shape != (ACTION_HORIZON, dim) for x, (_, dim) in zip(values, parts)):
                        raise ValueError("GR00T response modality mismatch")
                    chunk = np.concatenate(values, axis=-1)
                else:
                    chunk = np.asarray(response["actions"], dtype=np.float32)
                if chunk.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(chunk).all():
                    raise ValueError("Invalid four-agent policy output; no fallback")
                chunks[agent] = chunk
            self.chunks, self.context = chunks, context
            self.offset = self.repeat = 0
            self.call_index += 1
        result = {a: self.chunks[a][self.offset].copy() for a in AGENTS}
        self.repeat += 1
        if self.repeat == 5:
            self.offset += 1
            self.repeat = 0
        return result

    def close(self):
        try:
            for agent, client in self.clients.items():
                self.executors[agent].submit(client.close).result()
        finally:
            self.clients.clear()
            for executor in self.executors.values():
                executor.shutdown(wait=True, cancel_futures=True)
