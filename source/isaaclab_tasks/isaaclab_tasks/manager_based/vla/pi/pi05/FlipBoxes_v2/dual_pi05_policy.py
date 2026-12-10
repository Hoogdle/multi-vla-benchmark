"""같은 FlipBoxes observation을 두 PI0.5 websocket server에 동기 전송한다."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

try:
    from ..pi05_inference_client import Pi05WebsocketClient
except ImportError:  # pi05 root에서 top-level task package로 import할 때
    from pi05_inference_client import Pi05WebsocketClient

from .flipboxes_contract import ACTION_DIM, ACTION_HORIZON, STATE_DIM, TASK_ID, TASK_LANGUAGE


class DualPi05Policy:
    """두 PI server의 action chunk를 동일 길이로 소비하는 policy facade."""

    def __init__(
        self,
        *,
        north_host: str,
        north_port: int,
        south_host: str,
        south_port: int,
        action_horizon: int = 8,
        policy_seed: int = 42,
    ):
        if not 1 <= action_horizon <= ACTION_HORIZON:
            raise ValueError(f"action_horizon must be in [1,{ACTION_HORIZON}]")
        self.action_horizon = int(action_horizon)
        self.policy_seed = int(policy_seed)
        self.clients = {
            "north": Pi05WebsocketClient(north_host, north_port),
            "south": Pi05WebsocketClient(south_host, south_port),
        }
        for agent, client in self.clients.items():
            expected = {"task": TASK_ID, "agent": agent, "action_dim": ACTION_DIM}
            mismatch = {
                key: (value, client.metadata.get(key))
                for key, value in expected.items()
                if client.metadata.get(key) != value
            }
            if mismatch:
                self.close()
                raise RuntimeError(f"PI0.5 {agent} server metadata mismatch: {mismatch}")
        # 각 원소는 (예측을 요청한 environment step, 16x6 full chunk)다.
        # ``action_horizon``은 chunk를 잘라 버리는 길이가 아니라 새 chunk를 요청하는
        # 주기다. 8이면 이전/새 chunk가 8 step 겹쳐 같은 시각 예측을 평균한다.
        self.chunks = {agent: deque() for agent in TASK_LANGUAGE}
        self.step_index = 0
        self.call_index = 0
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-pi05")

    @staticmethod
    def _state(full_state: np.ndarray, agent: str) -> np.ndarray:
        full_state = np.asarray(full_state, dtype=np.float32).reshape(-1)
        if full_state.shape != (32,):
            raise ValueError(f"FlipBoxes full state must be 32D, got {full_state.shape}")
        # raw state=[north joint9, south joint9, previous full env action14].
        # PI0.5에는 자기 joint 9D만 제공한다. 예측 previous action을 다시 입력하면
        # 작은 closed-loop 오차가 다음 예측으로 되먹임되므로 사용하지 않는다.
        if agent == "north":
            result = full_state[:9]
        else:
            result = full_state[9:18]
        if result.shape != (STATE_DIM,) or not np.isfinite(result).all():
            raise ValueError(f"Bad {agent} state")
        return result.astype(np.float32, copy=False)

    def _request(self, raw: dict, agent: str) -> dict:
        return {
            "observation/own_wrist_image": raw[f"observation.images.{agent}_wrist_rgb"],
            "observation/external_north_image": raw["observation.images.north_rear_rgb"],
            "observation/external_south_image": raw["observation.images.south_rear_rgb"],
            "observation/state": self._state(raw["observation.state"], agent),
            "prompt": TASK_LANGUAGE[agent],
            # 두 model은 weight/observation이 이미 다르다. bimanual phase를 맞추기
            # 위해 같은 episode seed와 같은 call index를 양 server에 전달한다.
            "__policy_seed__": np.int64(self.policy_seed),
            "__policy_call_index__": np.int64(self.call_index),
        }

    @staticmethod
    def _unpack(response: dict) -> np.ndarray:
        if "actions" not in response:
            raise RuntimeError(f"PI0.5 response has no actions: {response.keys()}")
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.shape != (ACTION_HORIZON, ACTION_DIM):
            raise RuntimeError(
                f"Expected PI0.5 action {(ACTION_HORIZON, ACTION_DIM)}, got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise RuntimeError("PI0.5 returned NaN/Inf")
        return actions

    def _replan(self, observation: dict) -> None:
        requests = {agent: self._request(observation, agent) for agent in TASK_LANGUAGE}
        futures = {
            agent: self.executor.submit(self.clients[agent].infer, requests[agent])
            for agent in TASK_LANGUAGE
        }
        chunks = {agent: self._unpack(future.result()) for agent, future in futures.items()}
        for agent in TASK_LANGUAGE:
            self.chunks[agent].append((self.step_index, chunks[agent]))
        self.call_index += 1

    def _ensemble_action(self, agent: str) -> np.ndarray:
        """현재 시각을 덮는 PI0.5 chunk를 plan age 가중치로 평균한다."""

        active: list[tuple[np.ndarray, float]] = []
        kept = deque()
        for start_step, chunk in self.chunks[agent]:
            chunk_index = self.step_index - start_step
            if chunk_index >= ACTION_HORIZON:
                continue
            kept.append((start_step, chunk))
            if chunk_index >= 0:
                weight = math.exp(-0.05 * chunk_index)
                active.append((chunk[chunk_index], weight))
        self.chunks[agent] = kept
        if not active:
            raise RuntimeError(f"No {agent} PI0.5 chunk covers step {self.step_index}")
        numerator = sum(action * weight for action, weight in active)
        denominator = sum(weight for _, weight in active)
        return np.asarray(numerator / denominator, dtype=np.float32)

    def select_action(self, observation: dict) -> np.ndarray:
        counts = {agent: len(chunks) for agent, chunks in self.chunks.items()}
        if len(set(counts.values())) != 1:
            raise RuntimeError(f"Dual PI chunk histories lost synchronization: {counts}")
        if next(iter(counts.values())) == 0 or self.step_index % self.action_horizon == 0:
            self._replan(observation)
        north = self._ensemble_action("north")
        south = self._ensemble_action("south")
        self.step_index += 1
        return np.concatenate((north, south))

    def observe(self, observation: dict) -> None:
        """공통 runner의 VLA 안정화 hook.

        현재 PI0.5 입력은 단일 시각 state이므로 별도 history를 저장하지 않는다.
        hook을 명시해 두 backend가 동일한 61-step 시작 규약을 공유하게 한다.
        """

        del observation

    def clear_action_queue(self) -> None:
        for chunks in self.chunks.values():
            chunks.clear()

    def reset(self) -> None:
        self.clear_action_queue()
        self.step_index = 0
        self.call_index = 0

    def close(self) -> None:
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        for client in getattr(self, "clients", {}).values():
            client.close()
