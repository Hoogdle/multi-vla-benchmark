"""공유 READY memory와 READY output head를 쓰는 두 GR00T runtime adapter.

두 agent 모두 ``[north_READY, south_READY]``를 state로 보고, 각자 6D arm command와
1D ``publish_READY``를 예측한다. READY는 episode 동안 latch되지만 arm command를
코드로 차단하지 않는다. 따라서 상대가 준비되지 않았을 때 pre-contact pose에서
기다리는 행동은 language와 demonstration으로 학습해야 한다.
"""

from __future__ import annotations

import numpy as np

from isaaclab_tasks.manager_based.manipulation.FlipBoxes_v2.face_reasoning import (
    DualAgentMemoryBank,
)

from .agent_contract import AGENTS, AGENT_ACTION_DIM, MODEL_ACTION_HORIZON
from .communication_contract import (
    READY_CONFIRMATION_REPLANS,
    validate_ready_runtime_schedule,
)
from .dual_groot_policy import DualGrootPolicy


class DualGrootCommunicationPolicy(DualGrootPolicy):
    """별도 READY head를 공유 bank에 기록하고 6D arm만 env에 반환한다."""
    arm_action_dim = AGENT_ACTION_DIM

    def __init__(
        self,
        *,
        ready_threshold: float = 0.5,
        ready_confirmation_replans: int = READY_CONFIRMATION_REPLANS,
        shared_memory_enabled: bool = True,
        **kwargs,
    ):
        if not 0.0 < ready_threshold < 1.0:
            raise ValueError("ready_threshold must be in (0,1)")
        if ready_confirmation_replans <= 0:
            raise ValueError("ready_confirmation_replans must be positive")
        self.communication_memory = DualAgentMemoryBank()
        self.shared_memory_enabled = bool(shared_memory_enabled)
        self.last_ready_outputs = np.zeros(2, dtype=np.float32)
        self.ready_threshold = float(ready_threshold)
        self.ready_confirmation_replans = int(ready_confirmation_replans)
        self.ready_streaks = {agent: 0 for agent in AGENTS}
        self._ready_outputs_pending = False
        self.flip_task_instructions: dict[str, str] | None = None
        super().__init__(**kwargs)
        validate_ready_runtime_schedule(
            action_horizon=self.action_horizon,
            confirmation_replans=self.ready_confirmation_replans,
        )

    def set_two_stage_task_instructions(
        self,
        *,
        approach: dict[str, str],
        flip: dict[str, str],
    ) -> None:
        """외부 VLM/oracle가 만든 두 단계 문장을 저장한다.

        approach 문장은 memory가 11이 되기 전, flip 문장은 11이 된 뒤의 첫 새
        GR00T request부터 사용한다.
        """

        self.set_approach_task_instructions(approach)
        self.set_flip_task_instructions(flip)

    def set_approach_task_instructions(self, approach: dict[str, str]) -> None:
        """memory가 11이 되기 전에 보낼 첫 단계 instruction을 설정한다.

        새 episode/새 접근 계획을 시작할 때 이전 episode의 두 번째 문장이 남지
        않도록 flip instruction도 함께 비운다.
        """

        self.set_task_instructions(approach)
        self.flip_task_instructions = None

    def set_flip_task_instructions(self, flip: dict[str, str]) -> None:
        """외부 VLM이 memory=11을 확인한 뒤 보낼 두 번째 instruction을 설정한다."""

        if set(flip) != set(AGENTS):
            raise ValueError(f"flip instructions must contain exactly {tuple(AGENTS)}")
        cleaned = {agent: str(flip[agent]).strip() for agent in AGENTS}
        if any(not text for text in cleaned.values()):
            raise ValueError("flip instructions must not be empty")
        self.flip_task_instructions = cleaned

    def _append_state_history(self, raw: dict) -> None:
        memory = (self.communication_memory.observation() if self.shared_memory_enabled
                  else np.zeros(2, dtype=np.float32))
        for agent in AGENTS:
            own_state = self._current_state(raw, agent)
            self.state_histories[agent].append(
                np.concatenate((own_state, memory)).astype(np.float32, copy=False)
            )

    def _observation_for_agent(self, raw: dict, agent: str) -> dict:
        state = self._selected_state_history(agent)
        instructions = (
            self.flip_task_instructions
            if self.shared_memory_enabled and self.communication_memory.both_ready
            and self.flip_task_instructions is not None
            else self.task_instructions
        )
        return {
            "video.own_wrist": raw[f"observation.images.{agent}_wrist_rgb"][None, ...],
            "video.external_north": raw["observation.images.north_rear_rgb"][None, ...],
            "video.external_south": raw["observation.images.south_rear_rgb"][None, ...],
            "state.arm_joints": state[:, :7],
            "state.gripper_joints": state[:, 7:9],
            "state.shared_ready_memory": state[:, 9:11],
            "annotation.human.action.task_description": [instructions[agent]],
        }

    @staticmethod
    def _unpack(response: dict) -> tuple[np.ndarray, float]:
        required = ("action.cartesian_translation", "action.cartesian_rotation")
        missing = [key for key in required if key not in response]
        if "ready_probability" not in response:
            missing.append("ready_probability")
        if missing:
            raise RuntimeError(f"GR00T communication response missing keys: {missing}")
        components = [np.asarray(response[key], dtype=np.float32) for key in required]
        expected = ((MODEL_ACTION_HORIZON, 3), (MODEL_ACTION_HORIZON, 3))
        if tuple(value.shape for value in components) != expected:
            raise RuntimeError(
                "Unexpected GR00T communication action shapes: "
                f"actual={tuple(value.shape for value in components)}, expected={expected}"
            )
        action = np.concatenate(components, axis=-1)
        if action.shape != (MODEL_ACTION_HORIZON, AGENT_ACTION_DIM):
            raise RuntimeError(f"Bad concatenated communication action shape: {action.shape}")
        probability_values = np.asarray(response["ready_probability"], dtype=np.float32).reshape(-1)
        if probability_values.shape != (1,):
            raise RuntimeError(
                f"READY head must return one probability, got {probability_values.shape}"
            )
        probability = float(probability_values[0])
        if not np.isfinite(action).all() or not np.isfinite(probability):
            raise RuntimeError("GR00T communication response contains NaN or Inf")
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(f"READY probability is outside [0,1]: {probability}")
        return action, probability

    def _replan(self, observation: dict) -> None:
        requests = {
            agent: self._observation_for_agent(observation, agent) for agent in AGENTS
        }
        futures = {
            agent: self.executor.submit(self.clients[agent].get_action, requests[agent])
            for agent in AGENTS
        }
        unpacked = {agent: self._unpack(future.result()) for agent, future in futures.items()}
        for agent in AGENTS:
            action_chunk, probability = unpacked[agent]
            self.chunks[agent].append((self.step_index, action_chunk))
            self.last_ready_outputs[list(AGENTS).index(agent)] = probability
        self._ready_outputs_pending = True

    def select_action(self, observation: dict) -> np.ndarray:
        self._append_state_history(observation)
        chunk_counts = {name: len(chunks) for name, chunks in self.chunks.items()}
        if len(set(chunk_counts.values())) != 1:
            raise RuntimeError(f"Dual GR00T chunk histories lost synchronization: {chunk_counts}")
        if next(iter(chunk_counts.values())) == 0 or self.step_index % self.action_horizon == 0:
            self._prepare_replan()
            self._replan(observation)

        outputs = {agent: self._ensemble_action(agent) for agent in AGENTS}
        for agent, output in outputs.items():
            if output.shape != (self.arm_action_dim,):
                raise RuntimeError(f"Bad {agent} communication action shape: {output.shape}")

        # READY output은 action과 같은 observation_t에서 계산하지만 여기서 bank에
        # 쓰지 않는다. Controller가 env.step(action_t)을 실행한 뒤
        # commit_ready_outputs()를 호출해야 teacher dataset과 같은 인과 순서다.
        self.step_index += 1
        return np.concatenate([outputs[agent] for agent in AGENTS]).astype(
            np.float32, copy=False
        )

    def commit_ready_outputs(self) -> bool:
        """직전 action이 env.step된 뒤 pending READY를 latch하고 전환 여부를 반환한다."""

        if not self.shared_memory_enabled:
            self.communication_memory.reset()
            self._ready_outputs_pending = False
            return False
        memory_before_publish = self.communication_memory.observation()
        if self._ready_outputs_pending:
            for index, agent in enumerate(AGENTS):
                probability = float(self.last_ready_outputs[index])
                if probability >= self.ready_threshold:
                    self.ready_streaks[agent] += 1
                else:
                    self.ready_streaks[agent] = 0
                publish = self.ready_streaks[agent] >= self.ready_confirmation_replans
                self.communication_memory.publish_ready(agent, publish)
            self._ready_outputs_pending = False

        # 00->10/01도 observation 조건이 바뀐 사건이다. 이전 memory로 만든 남은
        # chunk를 계속 실행하지 않고 다음 environment step에 새 shared state로
        # 재계획한다. 11 전환에서는 새 flip language도 같은 재계획부터 적용된다.
        memory_after_publish = self.communication_memory.observation()
        changed = not np.array_equal(memory_before_publish, memory_after_publish)
        if changed:
            self.clear_action_queue()
        return changed

    def reset(self) -> None:
        super().reset()
        self.communication_memory.reset()
        self.last_ready_outputs = np.zeros(2, dtype=np.float32)
        self.ready_streaks = {agent: 0 for agent in AGENTS}
        self._ready_outputs_pending = False


class DualGrootJointCommunicationPolicy(DualGrootCommunicationPolicy):
    """Keep the same shared READY timing while returning seven joint targets per arm."""
    arm_action_dim = 7

    @staticmethod
    def _unpack(response):
        if 'action.joint_position_target' not in response or 'ready_probability' not in response:
            raise RuntimeError('Joint GR00T response requires joint_position_target and ready_probability')
        action = np.asarray(response['action.joint_position_target'], dtype=np.float32)
        probability = np.asarray(response['ready_probability'], dtype=np.float32).reshape(-1)
        if action.shape != (MODEL_ACTION_HORIZON, 7) or probability.shape != (1,):
            raise RuntimeError('Invalid joint GR00T action/READY shapes')
        if not np.isfinite(action).all() or not np.isfinite(probability).all() or not 0 <= probability[0] <= 1:
            raise RuntimeError('Invalid joint GR00T action/READY values')
        return action, float(probability[0])


class DualGrootJointDeltaCommunicationPolicy(DualGrootJointCommunicationPolicy):
    """Return increments; the runner adds live measured joints once per interval."""
    @staticmethod
    def _unpack(response):
        if 'action.joint_position_delta' not in response:
            raise RuntimeError('Joint delta GR00T response requires joint_position_delta')
        mapped = dict(response)
        mapped['action.joint_position_target'] = mapped.pop('action.joint_position_delta')
        return DualGrootJointCommunicationPolicy._unpack(mapped)
