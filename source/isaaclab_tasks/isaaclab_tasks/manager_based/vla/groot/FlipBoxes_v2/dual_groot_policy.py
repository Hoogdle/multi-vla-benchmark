"""같은 Isaac observation으로 두 GR00T server를 동기 호출하는 runtime adapter.

각 server는 6D policy 하나만 가진다. 이 class는 두 응답을 받은 뒤에만 한 시각의
12D arm command를 반환한다. 따라서 north inference가 먼저 끝나도 환경을 먼저
step하지 않으며, 두 agent가 항상 동일한 ``observation_t``를 기준으로 행동한다.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

try:
    from ..official_inference_client import OfficialGrootClient
except ImportError:  # Groot root에서 ``FlipBoxes_v2`` top-level package로 실행할 때
    from official_inference_client import OfficialGrootClient

from .agent_contract import (
    AGENTS,
    AGENT_ACTION_DIM,
    MODEL_ACTION_HORIZON,
    STATE_HISTORY_INDICES,
    split_agent_sample,
)


class DualGrootPolicy:
    """north/south GR00T ZMQ server와 queue를 한 lifecycle로 관리한다."""

    def __init__(
        self,
        *,
        north_host: str,
        north_port: int,
        south_host: str,
        south_port: int,
        action_horizon: int = 8,
        action_execution_mode: str = "temporal_ensemble",
        policy_seed: int = 42,
        task_instructions: dict[str, str] | None = None,
    ):
        if not 1 <= action_horizon <= MODEL_ACTION_HORIZON:
            raise ValueError(f"action_horizon must be in [1, {MODEL_ACTION_HORIZON}]")
        if action_execution_mode not in {"open_loop", "temporal_ensemble"}:
            raise ValueError(
                "action_execution_mode must be 'open_loop' or 'temporal_ensemble'"
            )
        self.action_horizon = int(action_horizon)
        self.action_execution_mode = action_execution_mode
        self.policy_seed = int(policy_seed)
        self.task_instructions = {
            agent: AGENTS[agent].task_language for agent in AGENTS
        }
        if task_instructions is not None:
            self.set_task_instructions(task_instructions)
        self.clients = {
            "north": OfficialGrootClient(north_host, north_port),
            "south": OfficialGrootClient(south_host, south_port),
        }
        unreachable = [name for name, client in self.clients.items() if not client.ping()]
        if unreachable:
            self.close()
            raise ConnectionError(f"GR00T servers are unreachable: {unreachable}")
        # 각 원소는 (chunk가 예측된 environment step, 16x6 action)이다. replan
        # interval이 16보다 작으면 이전/새 chunk가 겹치며 아래에서 같은 시각의
        # 예측을 temporal ensemble한다.
        self.chunks = {name: deque() for name in AGENTS}
        self.step_index = 0
        # select_action()은 action chunk를 소비하는 동안에도 매 environment step
        # 호출된다. 따라서 모델 재계획 시점만이 아니라 실제 50 Hz joint state를
        # 보존할 수 있다. t-4를 읽으려면 현재를 포함해 5 frame만 있으면 된다.
        history_length = 1 - min(STATE_HISTORY_INDICES)
        self.state_histories = {
            name: deque(maxlen=history_length) for name in AGENTS
        }
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-groot")
        self.reset()

    @staticmethod
    def _current_state(raw: dict, agent: str) -> np.ndarray:
        state, _ = split_agent_sample(
            raw["observation.state"], np.zeros(12, dtype=np.float32), agent
        )
        return state

    def _append_state_history(self, raw: dict) -> None:
        """현재 실제 joint state를 양 agent history에 같은 simulation 시각으로 넣는다."""

        for agent in AGENTS:
            self.state_histories[agent].append(self._current_state(raw, agent))

    def _selected_state_history(self, agent: str) -> np.ndarray:
        """공식 delta_indices처럼 부족한 episode 앞부분은 첫 state로 padding한다."""

        history = self.state_histories[agent]
        if not history:
            raise RuntimeError(f"{agent} state history is empty")
        values = list(history)
        current_index = len(values) - 1
        selected = [values[max(0, current_index + delta)] for delta in STATE_HISTORY_INDICES]
        return np.stack(selected).astype(np.float32, copy=False)

    def _observation_for_agent(self, raw: dict, agent: str) -> dict:
        state = self._selected_state_history(agent)
        return {
            "video.own_wrist": raw[f"observation.images.{agent}_wrist_rgb"][None, ...],
            "video.external_north": raw["observation.images.north_rear_rgb"][None, ...],
            "video.external_south": raw["observation.images.south_rear_rgb"][None, ...],
            # shape=(2,D): [t-4, t]. Gr00tPolicy는 이를 unbatched temporal state로
            # 받아 내부에서 batch 축을 추가한다. 영상은 현재 시각 한 장만 사용한다.
            "state.arm_joints": state[:, :7],
            "state.gripper_joints": state[:, 7:9],
            "annotation.human.action.task_description": [self.task_instructions[agent]],
        }

    def set_task_instructions(self, instructions: dict[str, str]) -> None:
        """한 physical episode의 north/south 언어 지시를 원자적으로 교체한다."""

        if set(instructions) != set(AGENTS):
            raise ValueError(
                f"task instructions must contain exactly {tuple(AGENTS)}, "
                f"got {tuple(instructions)}"
            )
        cleaned = {agent: str(instructions[agent]).strip() for agent in AGENTS}
        if any(not text for text in cleaned.values()):
            raise ValueError("task instructions must not be empty")
        self.task_instructions = cleaned

    @staticmethod
    def _unpack(response: dict) -> np.ndarray:
        required = ("action.cartesian_translation", "action.cartesian_rotation")
        missing = [key for key in required if key not in response]
        if missing:
            raise RuntimeError(f"GR00T response missing keys: {missing}")
        translation = np.asarray(response[required[0]], dtype=np.float32)
        rotation = np.asarray(response[required[1]], dtype=np.float32)
        if translation.shape != (MODEL_ACTION_HORIZON, 3) or rotation.shape != (
            MODEL_ACTION_HORIZON,
            3,
        ):
            raise RuntimeError(
                f"Unexpected GR00T action shapes: translation={translation.shape}, "
                f"rotation={rotation.shape}"
            )
        action = np.concatenate((translation, rotation), axis=-1)
        if not np.isfinite(action).all():
            raise RuntimeError("GR00T returned NaN/Inf")
        return action

    def _replan(self, observation: dict) -> None:
        requests = {
            agent: self._observation_for_agent(observation, agent) for agent in AGENTS
        }
        # 두 network request는 병렬이지만 아래 future 결과를 모두 받은 뒤에만 queue를
        # 채운다. 이것이 동일 observation에 대한 inference barrier다.
        futures = {
            agent: self.executor.submit(self.clients[agent].get_action, requests[agent])
            for agent in AGENTS
        }
        chunks = {agent: self._unpack(future.result()) for agent, future in futures.items()}
        for agent in AGENTS:
            self.chunks[agent].append((self.step_index, chunks[agent]))

    def _ensemble_action(self, agent: str) -> np.ndarray:
        """현재 step을 덮는 모든 chunk 예측을 plan age 기반으로 평균한다.

        최신 observation에서 만든 chunk에 조금 더 큰 가중치를 주되, 이전 chunk의
        같은 시각 예측도 남겨 chunk 경계의 갑작스러운 mode 전환을 줄인다. 0.05는
        8-step 된 예측의 weight를 약 0.67로 유지하므로 최신:이전이 약 60:40이다.
        """

        active: list[tuple[np.ndarray, float]] = []
        kept = deque()
        for start_step, chunk in self.chunks[agent]:
            chunk_index = self.step_index - start_step
            if chunk_index >= MODEL_ACTION_HORIZON:
                continue
            kept.append((start_step, chunk))
            if chunk_index >= 0:
                weight = math.exp(-0.05 * chunk_index)
                active.append((chunk[chunk_index], weight))
        self.chunks[agent] = kept
        if not active:
            raise RuntimeError(f"No {agent} GR00T chunk covers step {self.step_index}")
        numerator = sum(action * weight for action, weight in active)
        denominator = sum(weight for _, weight in active)
        return np.asarray(numerator / denominator, dtype=np.float32)

    def _prepare_replan(self) -> None:
        """공식 open-loop mode에서는 이전 예측을 버리고 새 chunk 하나만 사용한다.

        GR00T 공식 평가 코드는 한 번 받은 chunk의 앞 ``action_horizon``개를 순서대로
        실행한 뒤 새 chunk를 요청한다. ``open_loop``는 그 동작을 그대로 재현한다.
        기존 ``temporal_ensemble``은 이전 chunk도 남겨 같은 시각 예측을 평균한다.
        """

        if self.action_execution_mode == "open_loop":
            self.clear_action_queue()

    def select_action(self, observation: dict) -> np.ndarray:
        # queue에 남은 action이 있어도 반드시 매 50 Hz step의 측정 state를 쌓는다.
        # 재계획 때만 append하면 t-4가 4 simulation step이 아니라 4 chunk가 된다.
        self._append_state_history(observation)
        chunk_counts = {name: len(chunks) for name, chunks in self.chunks.items()}
        if len(set(chunk_counts.values())) != 1:
            raise RuntimeError(f"Dual GR00T chunk histories lost synchronization: {chunk_counts}")
        if next(iter(chunk_counts.values())) == 0 or self.step_index % self.action_horizon == 0:
            self._prepare_replan()
            self._replan(observation)
        north = self._ensemble_action("north")
        south = self._ensemble_action("south")
        if north.shape != (AGENT_ACTION_DIM,) or south.shape != (AGENT_ACTION_DIM,):
            raise RuntimeError(f"Bad agent action shapes: north={north.shape}, south={south.shape}")
        self.step_index += 1
        return np.concatenate((north, south))

    def observe(self, observation: dict) -> None:
        """추론 전 환경 안정화 구간의 측정 joint state만 history에 넣는다.

        성공 시연의 wait/settle 구간처럼 arm action을 외부에서 0으로 유지하는 동안
        호출된다. 모델 action chunk나 ``step_index``는 소비하지 않으므로 첫 추론은
        시연에서 실제 접근이 시작된 시각과 같은 policy step 0에서 시작한다.
        """

        self._append_state_history(observation)

    def clear_action_queue(self) -> None:
        for chunks in self.chunks.values():
            chunks.clear()

    def reset(self) -> None:
        self.clear_action_queue()
        self.step_index = 0
        for history in self.state_histories.values():
            history.clear()
        # 두 독립 network의 weight/observation은 이미 다르므로 seed까지 분리할
        # 필요가 없다. 같은 diffusion seed를 사용해 한 bimanual episode 안에서
        # stochastic action phase가 서로 다른 방향으로 갈라지는 것을 줄인다.
        for agent in AGENTS:
            self.clients[agent].set_policy_seed(self.policy_seed)

    def close(self) -> None:
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        for client in getattr(self, "clients", {}).values():
            client.close()
