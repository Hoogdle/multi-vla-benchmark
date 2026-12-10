"""Direction-preserving slew limit for learned joint targets."""
import math
import torch


def limit_joint_delta(delta: torch.Tensor, max_step: float = .06) -> torch.Tensor:
    """Scale each joint vector uniformly so no component exceeds max_step.

    Independent component clipping changes the direction of the joint vector
    and can reverse its Cartesian motion before the access gate is evaluated.
    """
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    peak = delta.abs().amax(dim=-1, keepdim=True)
    return delta * (max_step/peak.clamp_min(1e-12)).clamp(max=1.)
