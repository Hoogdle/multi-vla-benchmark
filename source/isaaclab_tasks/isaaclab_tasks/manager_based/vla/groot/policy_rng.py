"""Isaac 환경 randomization과 stochastic VLA policy의 RNG stream을 분리한다.

Isaac Lab reset event와 GR00T diffusion은 모두 process-global Torch RNG를 사용한다.
분리하지 않으면 action horizon이 짧아 policy inference 횟수가 많아질수록 더 많은
난수를 소비하고, 그 결과 다음 episode의 cube 초기 위치까지 달라질 수 있다.
``IsolatedPolicyRNG``는 policy 호출 동안만 별도 Python/NumPy/Torch RNG state를
활성화하고 끝나면 환경 state를 정확히 복원한다.
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch


# torch.manual_seed가 안정적으로 받는 비음수 signed-64 범위 안에서 episode별
# seed를 만든다. 0-based episode index를 더하는 단순 규칙은 결과 JSON만 보고도
# 각 episode의 diffusion stream을 독립적으로 재현할 수 있다는 장점이 있다.
POLICY_SEED_MODULUS = 2**63 - 1


def derive_episode_policy_seed(base_seed: int, episode_index: int) -> int:
    """base seed와 0-based episode 번호로 독립적인 policy seed를 만든다."""

    if episode_index < 0:
        raise ValueError("episode_index must be non-negative")
    return (int(base_seed) + int(episode_index)) % POLICY_SEED_MODULUS


@dataclass
class GlobalRNGState:
    """한 process의 Python, NumPy, Torch CPU 및 선택 CUDA device RNG snapshot."""

    python: object
    numpy: tuple
    torch_cpu: torch.Tensor
    torch_cuda: torch.Tensor | None


def capture_global_rng_state(device: torch.device) -> GlobalRNGState:
    """현재 global RNG state를 tensor를 생성하지 않고 복사해 둔다."""

    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return GlobalRNGState(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch_cpu=torch.random.get_rng_state(),
        torch_cuda=cuda_state,
    )


def restore_global_rng_state(state: GlobalRNGState, device: torch.device) -> None:
    """``capture_global_rng_state``로 저장한 네 RNG를 같은 process에 복원한다."""

    random.setstate(state.python)
    np.random.set_state(state.numpy)
    torch.random.set_rng_state(state.torch_cpu)
    if device.type == "cuda":
        if state.torch_cuda is None:
            raise ValueError("CUDA RNG state is missing for a CUDA device")
        torch.cuda.set_rng_state(state.torch_cuda, device)


class IsolatedPolicyRNG:
    """여러 policy 호출 사이에는 이어지되 환경과는 격리된 RNG stream.

    이 context manager는 single-threaded evaluation loop용이다. 같은 process의
    여러 thread가 동시에 global RNG를 쓰는 경우에는 state swap이 안전하지 않다.
    """

    def __init__(self, seed: int, device: torch.device):
        self.device = device

        # 별도 policy state를 만드는 과정 자체가 환경 RNG를 덮어쓰지 않게 먼저
        # 환경 snapshot을 저장하고 마지막에 되돌린다.
        environment_state = capture_global_rng_state(device)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if device.type == "cuda":
            # torch.manual_seed도 CUDA를 seed하지만 선택 device를 명시해 의도를
            # 분명히 하고, 다른 GPU의 global state는 이 evaluator가 사용하지 않는다.
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        self._policy_state = capture_global_rng_state(device)
        restore_global_rng_state(environment_state, device)

    @contextmanager
    def activate(self) -> Iterator[None]:
        """context 안에서는 policy stream, 밖에서는 원래 환경 stream을 사용한다."""

        environment_state = capture_global_rng_state(self.device)
        restore_global_rng_state(self._policy_state, self.device)
        try:
            yield
        finally:
            # 다음 inference는 이번에 소비한 지점부터 이어져야 한다. 매 호출에
            # 같은 noise를 반복하지 않도록 갱신된 policy state를 먼저 저장한다.
            self._policy_state = capture_global_rng_state(self.device)
            restore_global_rng_state(environment_state, self.device)
