"""Three-agent Chair GR00T client with memory-aware chunk invalidation."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

try:
    from ..official_inference_client import OfficialGrootClient
except ImportError:  # Standalone PYTHONPATH rooted at the GR00T task directory.
    from official_inference_client import OfficialGrootClient

from .task_contract import ACTION_DIM_PER_AGENT, AGENTS, MEMORY_DIM


class ChairMultiAgentPolicy:
    """Query three policies without generating any scripted motor trajectory.

    Each server predicts a 16-step 6D relative-EE chunk and four current-frame
    binary probabilities. Only ``horizon`` motion rows are executed. A memory
    or instruction transition invalidates the remainder immediately.
    """

    def __init__(
        self,
        ports: dict[str, int],
        *,
        horizon: int = 4,
        observation_stride: int = 4,
        seed: int = 42,
        host: str = "127.0.0.1",
        memory_dim: int = MEMORY_DIM,
    ) -> None:
        if set(ports) != set(AGENTS):
            raise ValueError("Chair ports must contain exactly the three agents")
        if len(set(ports.values())) != len(AGENTS):
            raise ValueError("Chair policy ports must be distinct")
        if not 1 <= horizon <= 16:
            raise ValueError("Chair execution horizon must be in [1, 16]")
        if observation_stride not in (1, 4, 5):
            raise ValueError("Chair observation stride must be 1, 4, or 5")
        if type(memory_dim) is not int or memory_dim <= 0:
            raise ValueError("Chair memory dimension must be a positive integer")
        self.executors = {agent: ThreadPoolExecutor(max_workers=1) for agent in AGENTS}
        self.clients: dict[str, OfficialGrootClient] = {}
        try:
            for agent in AGENTS:
                self.clients[agent] = self.executors[agent].submit(
                    self._connect, host, ports[agent], seed, agent
                ).result()
        except Exception:
            self.close()
            raise
        self.history = {
            agent: deque(maxlen=observation_stride + 1) for agent in AGENTS
        }
        self.horizon = int(horizon)
        self.seed = int(seed)
        self.memory_dim = memory_dim
        self.state_dim = 9 + memory_dim
        self.call_index = 0
        self.chunk: dict[str, np.ndarray] | None = None
        self.discrete: dict[str, np.ndarray] | None = None
        self.offset = 0
        self.context = None
        self.gripper_closed = dict.fromkeys(AGENTS, False)
        # Read-only provenance for the evaluator.  These values never feed back
        # into the policy, controller, or runtime arbitration.
        self.last_raw_proposal: dict[str, dict] = {}
        self.last_decoded_command: dict[str, np.ndarray] = {}
        self.last_replanned = False
        self.last_chunk_offset = 0

    @staticmethod
    def _connect(host: str, port: int, seed: int, expected_agent: str):
        client = OfficialGrootClient(host=host, port=port)
        try:
            if not client.ping():
                raise ConnectionError(f"Chair policy server is unavailable on {host}:{port}")
            metadata = client.get_metadata()
            if (
                metadata.get("backend") != "groot"
                or metadata.get("agent") != expected_agent
                or metadata.get("chair_discrete_head") is not True
                or metadata.get("action")
                != "relative_ee_cartesian6_plus_gripper_REQUEST_READY_DONE_BCE"
            ):
                raise RuntimeError(
                    f"Invalid {expected_agent} Chair policy server contract: {metadata}"
                )
            client.set_policy_seed(seed)
            return client
        except Exception:
            client.close()
            raise

    @staticmethod
    def _resize(pixels: np.ndarray) -> np.ndarray:
        pixels = np.asarray(pixels, dtype=np.uint8)
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError(f"Chair RGB must be HxWx3, got {pixels.shape}")
        return np.asarray(
            Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR)
        )

    def select_action(
        self,
        joints: dict[str, list[float]],
        images: dict[str, np.ndarray],
        memory: list[float],
        instructions: dict[str, str],
    ) -> dict[str, np.ndarray]:
        if set(joints) != set(AGENTS) or set(instructions) != set(AGENTS):
            raise ValueError("Chair observation must contain exactly three agents")
        if len(memory) != self.memory_dim:
            raise ValueError(f"Chair memory must have {self.memory_dim} values")
        if "overhead" not in images or any(
            f"{agent}_wrist" not in images for agent in AGENTS
        ):
            raise ValueError("Chair policy requires overhead and all three wrist images")
        for agent in AGENTS:
            state = np.asarray([*joints[agent], *memory], dtype=np.float32)
            if state.shape != (self.state_dim,) or not np.isfinite(state).all():
                raise ValueError(f"Invalid {agent} Chair state: {state.shape}")
            self.history[agent].append(state)

        context = (tuple(memory), *(instructions[agent] for agent in AGENTS))
        context_changed = context != self.context
        should_replan = self.chunk is None or self.offset >= self.horizon or context_changed
        self.last_replanned = should_replan
        if should_replan:
            requests = {}
            for agent in AGENTS:
                history = list(self.history[agent])
                state = np.stack((history[0], history[-1]))
                requests[agent] = {
                    "state.arm_joints": state[:, :7],
                    "state.gripper_joints": state[:, 7:9],
                    "state.shared_memory": state[:, 9:],
                    "annotation.human.action.task_description": [instructions[agent]],
                    "video.own_wrist": self._resize(images[f"{agent}_wrist"])[None],
                    "video.overhead": self._resize(images["overhead"])[None],
                    "__policy_seed__": self.seed,
                    "__policy_call_index__": self.call_index,
                }
            futures = {
                agent: self.executors[agent].submit(
                    self.clients[agent].get_action, requests[agent]
                )
                for agent in AGENTS
            }
            chunks, discrete = {}, {}
            for agent in AGENTS:
                prediction = futures[agent].result()
                motion_parts = []
                for key, width in (
                    ("cartesian_translation", 3),
                    ("cartesian_rotation", 3),
                ):
                    values = np.asarray(prediction[f"action.{key}"], dtype=np.float32)
                    if values.shape != (16, width) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {agent} action.{key}: {values.shape}")
                    motion_parts.append(values)
                chunks[agent] = np.concatenate(motion_parts, axis=1)
                probabilities = np.asarray(
                    prediction.get("discrete_probability"), dtype=np.float32
                ).reshape(-1)
                if probabilities.shape != (4,) or not np.isfinite(probabilities).all():
                    raise ValueError(
                        f"Invalid {agent} Chair discrete probabilities: {probabilities}"
                    )
                if np.any((probabilities < 0.0) | (probabilities > 1.0)):
                    raise ValueError(f"Out-of-range {agent} probabilities: {probabilities}")
                closed_probability = float(probabilities[0])
                if closed_probability >= 0.55:
                    self.gripper_closed[agent] = True
                elif closed_probability <= 0.45:
                    self.gripper_closed[agent] = False
                discrete[agent] = np.asarray(
                    [
                        -1.0 if self.gripper_closed[agent] else 1.0,
                        *probabilities[1:],
                    ],
                    dtype=np.float32,
                )
                self.last_raw_proposal[agent] = {
                    "cartesian_translation": motion_parts[0].astype(float).tolist(),
                    "cartesian_rotation": motion_parts[1].astype(float).tolist(),
                    "discrete_probability": probabilities.astype(float).tolist(),
                    "policy_call_index": self.call_index,
                }
            self.chunk = chunks
            self.discrete = discrete
            self.offset = 0
            self.context = context
            self.call_index += 1

        result = {}
        self.last_chunk_offset = self.offset
        for agent in AGENTS:
            values = np.concatenate((self.chunk[agent][self.offset], self.discrete[agent]))
            if values.shape != (ACTION_DIM_PER_AGENT,):
                raise AssertionError("Chair runtime action width changed")
            result[agent] = values
            self.last_decoded_command[agent] = values.copy()
        self.offset += 1
        return result

    def action_provenance(self) -> dict:
        """Return a copy of the latest raw and decoded outputs for logging only."""

        current_raw = {}
        for agent in AGENTS:
            if self.chunk is None or self.discrete is None:
                continue
            current_raw[agent] = [
                *self.chunk[agent][self.last_chunk_offset].astype(float).tolist(),
                *self.last_raw_proposal[agent]["discrete_probability"],
            ]
        return {
            "replanned": bool(self.last_replanned),
            "chunk_offset": int(self.last_chunk_offset),
            "policy_call_index": max(0, int(self.call_index) - 1),
            "current_raw_proposal": current_raw,
            "raw_proposal": {
                agent: dict(value) for agent, value in self.last_raw_proposal.items()
            },
            "decoded_command": {
                agent: value.astype(float).tolist()
                for agent, value in self.last_decoded_command.items()
            },
        }

    def close(self) -> None:
        for agent, client in list(self.clients.items()):
            self.executors[agent].submit(client.close).result()
        self.clients.clear()
        for executor in self.executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
