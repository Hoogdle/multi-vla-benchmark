"""Three-agent Middle Chair PI0.5 websocket policy client."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from isaaclab_tasks.manager_based.vla.pi.pi05.pi05_inference_client import (
    Pi05WebsocketClient,
)

from .task_contract import ACTION_DIM_PER_AGENT, AGENTS


class ChairMultiAgentPi05Policy:
    def __init__(
        self,
        ports: dict[str, int],
        *,
        horizon: int = 4,
        observation_stride: int = 5,
        seed: int = 42,
        host: str = "127.0.0.1",
        memory_dim: int = 6,
        checkpoints: dict[str, str] | None = None,
    ) -> None:
        if set(ports) != set(AGENTS) or len(set(ports.values())) != len(AGENTS):
            raise ValueError("Chair PI0.5 ports must contain three distinct agents")
        if not 1 <= horizon <= 16 or observation_stride not in (1, 4, 5):
            raise ValueError("Invalid Chair PI0.5 horizon or observation stride")
        if memory_dim != 6:
            raise ValueError("Current Chair PI0.5 checkpoint requires READY/DONE 6D")
        self.executors = {agent: ThreadPoolExecutor(max_workers=1) for agent in AGENTS}
        self.clients = {}
        self.horizon = int(horizon)
        self.seed = int(seed)
        self.call_index = 0
        self.chunk = None
        self.offset = 0
        self.context = None
        self.gripper_closed = dict.fromkeys(AGENTS, False)
        self.last_raw_proposal = {}
        self.last_decoded_command = {}
        self.last_replanned = False
        self.last_chunk_offset = 0
        try:
            for agent in AGENTS:
                client = self.executors[agent].submit(
                    Pi05WebsocketClient, host=host, port=ports[agent]
                ).result()
                expected = {
                    "backend": "pi05", "task": "PegInHole_Middle_Chair_v1",
                    "agent": agent, "state_dim": 15, "action_dim": 10,
                    "action_horizon": 16,
                    "memory_contract": "ready_done_latches_6d_v1",
                    "action_space": "relative_ee_6d_gripper_REQUEST_READY_DONE",
                    "policy_rng_mode": "episode_seed_and_call_index_v1",
                }
                if checkpoints is not None:
                    expected["checkpoint"] = str(checkpoints[agent])
                mismatch = {
                    key: (value, client.metadata.get(key))
                    for key, value in expected.items() if client.metadata.get(key) != value
                }
                if mismatch:
                    raise ValueError(f"Incompatible Chair PI0.5 {agent} server: {mismatch}")
                self.clients[agent] = client
        except Exception:
            self.close()
            raise

    @staticmethod
    def _resize(pixels: np.ndarray) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"Chair RGB must be HxWx3, got {pixels.shape}")
        return np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))

    def select_action(self, joints, images, memory, instructions):
        context = (tuple(memory), *(instructions[agent] for agent in AGENTS))
        self.last_replanned = self.chunk is None or self.offset >= self.horizon or context != self.context
        if self.last_replanned:
            requests = {}
            for agent in AGENTS:
                state = np.asarray([*joints[agent], *memory], dtype=np.float32)
                if state.shape != (15,) or not np.isfinite(state).all():
                    raise ValueError(f"Invalid Chair PI0.5 {agent} state: {state.shape}")
                requests[agent] = {
                    "observation/state": state,
                    "observation/overhead": self._resize(images["overhead"]),
                    "observation/own_wrist": self._resize(images[f"{agent}_wrist"]),
                    "prompt": instructions[agent],
                    "__policy_seed__": np.int64(self.seed),
                    "__policy_call_index__": np.int64(self.call_index),
                }
            futures = {
                agent: self.executors[agent].submit(self.clients[agent].infer, requests[agent])
                for agent in AGENTS
            }
            chunks = {}
            for agent, future in futures.items():
                actions = np.asarray(future.result()["actions"], dtype=np.float32)
                if actions.shape != (16, 10) or not np.isfinite(actions).all():
                    raise ValueError(f"Invalid Chair PI0.5 {agent} action: {actions.shape}")
                chunks[agent] = actions
            self.chunk = chunks
            self.offset = 0
            self.context = context
            self.call_index += 1
        self.last_chunk_offset = self.offset
        output = {}
        for agent in AGENTS:
            raw = self.chunk[agent][self.offset].copy()
            closed_probability = float(raw[6])
            if closed_probability >= 0.55:
                self.gripper_closed[agent] = True
            elif closed_probability <= 0.45:
                self.gripper_closed[agent] = False
            decoded = raw.copy()
            decoded[6] = -1.0 if self.gripper_closed[agent] else 1.0
            if decoded.shape != (ACTION_DIM_PER_AGENT,):
                raise AssertionError("Chair PI0.5 runtime action width changed")
            output[agent] = decoded
            self.last_raw_proposal[agent] = raw.astype(float).tolist()
            self.last_decoded_command[agent] = decoded.astype(float).tolist()
        self.offset += 1
        return output

    def action_provenance(self) -> dict:
        return {
            "replanned": bool(self.last_replanned),
            "chunk_offset": int(self.last_chunk_offset),
            "policy_call_index": max(0, int(self.call_index) - 1),
            "current_raw_proposal": dict(self.last_raw_proposal),
            "raw_proposal": dict(self.last_raw_proposal),
            "decoded_command": dict(self.last_decoded_command),
        }

    def close(self) -> None:
        for agent, client in list(getattr(self, "clients", {}).items()):
            self.executors[agent].submit(client.close).result()
        getattr(self, "clients", {}).clear()
        for executor in getattr(self, "executors", {}).values():
            executor.shutdown(wait=True, cancel_futures=True)

