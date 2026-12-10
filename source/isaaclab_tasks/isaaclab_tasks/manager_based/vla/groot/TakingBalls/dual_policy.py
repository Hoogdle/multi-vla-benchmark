"""Two learned GR00T agents with shared-memory-aware action chunk invalidation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
from PIL import Image

from official_inference_client import OfficialGrootClient
from .agent_contract import AGENTS, STATE_DIM, ACTION_DIM


class DualTakingBallsPolicy:
    def __init__(self, north_port, south_port, *, horizon=4, seed=42,
                 representation="cartesian", action_execution_mode="open_loop",
                 require_causal_controls_head=False, expected_checkpoints=None):
        if not 1 <= horizon <= 16:
            raise ValueError("execution horizon must be in [1, 16]")
        if representation not in {"cartesian", "absolute_joint_10hz"}:
            raise ValueError("unknown policy action representation")
        if action_execution_mode not in {"open_loop", "temporal_ensemble"}:
            raise ValueError("action_execution_mode must be open_loop or temporal_ensemble")
        if action_execution_mode == "temporal_ensemble" and representation != "cartesian":
            raise ValueError("temporal ensemble is defined only for the Cartesian policy")
        self.interval = 5 if representation == "absolute_joint_10hz" else 1
        self.action_dim = 10 if self.interval == 5 else ACTION_DIM
        self.parts = ([("joint_position", 7)] if self.interval == 5 else
                      [("cartesian_translation", 3), ("cartesian_rotation", 3)])
        self.parts += [("gripper", 1), ("access_request", 1), ("done_candidate", 1)]
        # Each ZMQ socket is created, used and closed on one dedicated thread.
        self.executors = {a: ThreadPoolExecutor(max_workers=1) for a in AGENTS}
        self.clients = {}
        self.server_metadata = {}
        if expected_checkpoints is not None and set(expected_checkpoints) != set(AGENTS):
            raise ValueError("expected_checkpoints must contain north and south")
        try:
            for agent, port in zip(AGENTS, (north_port, south_port)):
                client, metadata = self.executors[agent].submit(
                    self._connect, port, seed, agent, representation == "cartesian",
                    require_causal_controls_head,
                    None if expected_checkpoints is None else expected_checkpoints[agent],
                ).result()
                self.clients[agent] = client
                self.server_metadata[agent] = metadata
        except Exception:
            self.close()
            raise
        self.history = {a: deque(maxlen=6 if self.interval == 5 else 5) for a in AGENTS}
        self.horizon = horizon
        self.action_execution_mode = action_execution_mode
        self.seed = int(seed)
        self.call_index = 0
        self.chunk = None
        self.offset = 0
        self.repeat = 0
        self.context = None
        # Diagnostic temporal-ensemble mode keeps every 16-step motion chunk
        # that still covers the current environment step.  Discrete controls
        # deliberately remain the latest classifier probabilities: averaging
        # DONE/access probabilities from observations taken before a memory or
        # physical-state transition would change their causal meaning.
        self.motion_chunks = {a: deque() for a in AGENTS}
        self.latest_auxiliary = None
        self.step_index = 0
        # The clean model predicts gripper state with a binary head. Keep a
        # small hysteresis band so adjacent replans cannot chatter the jaws.
        self.gripper_closed = {a: False for a in AGENTS}
        self.causal_controls_verified = bool(
            require_causal_controls_head
            and all(metadata.get("takingballs_causal_controls_head") is True
                    for metadata in self.server_metadata.values())
        )
        self.verified_checkpoints = {
            agent: metadata.get("checkpoint") for agent, metadata in self.server_metadata.items()
        }
    @staticmethod
    def _connect(port, seed, expected_agent, require_discrete_head,
                 require_causal_controls_head, expected_checkpoint):
        client = OfficialGrootClient(port=port)
        try:
            if not client.ping():
                raise ConnectionError("TakingBalls GR00T inference server is unavailable")
            if require_discrete_head:
                metadata = client.get_metadata()
                if (metadata.get("backend") != "groot"
                        or metadata.get("agent") != expected_agent
                        or metadata.get("takingballs_discrete_head") is not True
                        or (require_causal_controls_head
                            and metadata.get("takingballs_causal_controls_head") is not True)
                        or metadata.get("action")
                        != "relative_ee_cartesian6_plus_gripper_access_done_BCE"):
                    raise RuntimeError(
                        f"invalid {expected_agent} TakingBalls GR00T server contract: {metadata}"
                    )
                if (expected_checkpoint is not None
                        and Path(metadata.get("checkpoint", "")).resolve()
                        != Path(expected_checkpoint).resolve()):
                    raise RuntimeError(
                        f"wrong {expected_agent} TakingBalls GR00T checkpoint: {metadata}"
                    )
            client.set_policy_seed(seed)
            return client, metadata if require_discrete_head else {}
        except Exception:
            client.close()
            raise

    def select_action(self, joints, images, memory, instructions):
        if set(instructions) != set(AGENTS) or len(memory) != 4:
            raise ValueError("invalid dual observation context")
        for agent in AGENTS:
            state = np.asarray(list(joints[agent]) + list(memory), dtype=np.float32)
            if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
                raise ValueError("invalid learned policy state")
            self.history[agent].append(state)
        context = (tuple(memory), *(instructions[a] for a in AGENTS))
        context_changed = context != self.context
        if context_changed:
            for chunks in self.motion_chunks.values():
                chunks.clear()
        should_replan = (self.chunk is None or self.offset >= self.horizon or context_changed)
        if self.action_execution_mode == "temporal_ensemble":
            should_replan = (not self.motion_chunks[AGENTS[0]]
                             or self.step_index % self.horizon == 0 or context_changed)
        if should_replan:
            requests = {}
            for agent in AGENTS:
                history = list(self.history[agent])
                state = np.stack((history[0], history[-1]))
                request = {"state.arm_joints": state[:, :7], "state.gripper_joints": state[:, 7:9],
                           "state.shared_memory": state[:, 9:],
                           "annotation.human.action.task_description": [instructions[agent]],
                           "__policy_seed__": self.seed,
                           "__policy_call_index__": self.call_index}
                for key, source in (("own_wrist", f"{agent}_wrist"), ("external_north", "external_north"),
                                    ("external_south", "external_south")):
                    pixels = np.asarray(images[source], dtype=np.uint8)
                    pixels = np.asarray(Image.fromarray(pixels).resize((224, 224), Image.Resampling.BILINEAR))
                    request[f"video.{key}"] = pixels[None]
                requests[agent] = request
            futures = {a: self.executors[a].submit(self.clients[a].get_action, requests[a]) for a in AGENTS}
            chunks = {}
            auxiliary_by_agent = {}
            for agent, future in futures.items():
                response = future.result()
                discrete = response.get("discrete_probability")
                response_parts = self.parts
                if discrete is not None:
                    if self.interval != 1:
                        raise ValueError("TakingBalls discrete head requires Cartesian representation")
                    response_parts = [("cartesian_translation", 3), ("cartesian_rotation", 3)]
                parts = []
                for key, dim in response_parts:
                    part = np.asarray(response[f"action.{key}"], dtype=np.float32)
                    if part.shape != (16, dim) or not np.isfinite(part).all():
                        raise ValueError(f"invalid {agent} GR00T output: {key} {part.shape}")
                    parts.append(part)
                if discrete is not None:
                    probability = np.asarray(discrete, dtype=np.float32).reshape(-1)
                    if probability.shape != (3,) or not np.isfinite(probability).all():
                        raise ValueError(f"invalid {agent} discrete probability: {probability}")
                    if np.any((probability < 0) | (probability > 1)):
                        raise ValueError(f"out-of-range {agent} discrete probability: {probability}")
                    closed_probability, access_probability, done_probability = probability
                    if closed_probability >= 0.55:
                        self.gripper_closed[agent] = True
                    elif closed_probability <= 0.45:
                        self.gripper_closed[agent] = False
                    gripper = -1.0 if self.gripper_closed[agent] else 1.0
                    auxiliary = np.repeat(
                        np.asarray([[gripper, access_probability, done_probability]], dtype=np.float32),
                        16, axis=0)
                    parts.append(auxiliary)
                    auxiliary_by_agent[agent] = auxiliary[0].copy()
                chunks[agent] = np.concatenate(parts, axis=-1)
                if chunks[agent].shape != (16, self.action_dim):
                    raise ValueError("invalid action contract")
            self.chunk, self.offset, self.context = chunks, 0, context
            if self.action_execution_mode == "temporal_ensemble":
                if set(auxiliary_by_agent) != set(AGENTS):
                    raise ValueError("temporal ensemble requires the separate discrete control head")
                for agent in AGENTS:
                    self.motion_chunks[agent].append((self.step_index, chunks[agent][:, :6].copy()))
                self.latest_auxiliary = auxiliary_by_agent
            self.call_index += 1
            self.repeat = 0
        if self.action_execution_mode == "temporal_ensemble":
            result = {}
            for agent in AGENTS:
                active = []
                kept = deque()
                for start_step, motion in self.motion_chunks[agent]:
                    age = self.step_index - start_step
                    if age >= 16:
                        continue
                    kept.append((start_step, motion))
                    if age >= 0:
                        active.append((motion[age], math.exp(-0.05 * age)))
                self.motion_chunks[agent] = kept
                if not active:
                    raise RuntimeError(f"no {agent} action chunk covers step {self.step_index}")
                weight_sum = sum(weight for _, weight in active)
                motion = sum(value * weight for value, weight in active) / weight_sum
                result[agent] = np.concatenate(
                    (np.asarray(motion, dtype=np.float32), self.latest_auxiliary[agent])
                )
            self.step_index += 1
        else:
            result = {a: self.chunk[a][self.offset].copy() for a in AGENTS}
            self.repeat += 1
            if self.repeat >= self.interval:
                self.offset += 1
                self.repeat = 0
        return result

    def close(self):
        for agent, client in self.clients.items():
            self.executors[agent].submit(client.close).result()
        self.clients.clear()
        for executor in self.executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
