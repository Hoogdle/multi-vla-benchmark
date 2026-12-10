"""학습된 PI0.5 checkpoint를 공식 OpenPI websocket으로 제공한다."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

import numpy as np

from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

class DeterministicNoisePolicy:
    """episode/call 번호로 flow sampling noise를 고정하는 얇은 policy wrapper.

    episode가 일찍 끝난 checkpoint와 timeout인 checkpoint를 공정하게 비교하려면 다음
    episode의 noise가 이전 episode 길이에 의존하면 안 된다. evaluator가 보낸 reserved
    key 두 개로 매 inference의 표준정규 noise를 직접 만들고 underlying PI policy에
    전달한다. image/state/action transform은 underlying 공식 policy가 그대로 담당한다.
    """

    def __init__(
        self,
        policy,
        checkpoint: Path,
        *,
        model_action_horizon: int,
        model_action_dim: int,
        dataset_action_dim: int,
    ):
        self.policy = policy
        # evaluator가 같은 port에 떠 있는 다른 실험 server를 잘못 호출하지 않도록
        # 실제 load한 checkpoint의 canonical absolute path를 handshake에 싣는다.
        self.checkpoint = checkpoint.resolve()
        self.model_action_horizon = model_action_horizon
        self.model_action_dim = model_action_dim
        self.dataset_action_dim = dataset_action_dim

    @property
    def metadata(self) -> dict:
        return {
            **self.policy.metadata,
            "policy_rng_mode": "episode_seed_and_call_index_v1",
            "action_horizon": self.model_action_horizon,
            "action_dim": self.dataset_action_dim,
            "checkpoint": str(self.checkpoint),
        }

    def infer(self, observation: dict) -> dict:
        observation = dict(observation)
        episode_seed = int(observation.pop("__policy_seed__"))
        call_index = int(observation.pop("__policy_call_index__"))
        seed_sequence = np.random.SeedSequence([episode_seed, call_index])
        rng = np.random.default_rng(seed_sequence)
        noise = rng.standard_normal(
            (self.model_action_horizon, self.model_action_dim), dtype=np.float32
        )
        return self.policy.infer(observation, noise=noise)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task_config", required=True, help="학습 때 사용한 task PI0.5 config module")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=0; no other GPU is allowed")
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / "params").is_dir() or not (checkpoint / "assets").is_dir():
        raise FileNotFoundError(f"Incomplete OpenPI checkpoint: {checkpoint}")

    task_config = importlib.import_module(args.task_config)
    config = task_config.make_train_config()
    policy = policy_config.create_trained_policy(
        config,
        checkpoint,
        default_prompt=task_config.TASK_LANGUAGE,
    )
    wrapped = DeterministicNoisePolicy(
        policy,
        checkpoint,
        model_action_horizon=int(task_config.MODEL_ACTION_HORIZON),
        model_action_dim=int(task_config.MODEL_ACTION_DIM),
        dataset_action_dim=int(task_config.DATASET_ACTION_DIM),
    )
    print(
        f"PI05_SERVER checkpoint={checkpoint} host={args.host} port={args.port} "
        f"visible_gpu=0 task_config={args.task_config}",
        flush=True,
    )
    WebsocketPolicyServer(
        policy=wrapped,
        host=args.host,
        port=args.port,
        metadata=wrapped.metadata,
    ).serve_forever()


if __name__ == "__main__":
    main()
