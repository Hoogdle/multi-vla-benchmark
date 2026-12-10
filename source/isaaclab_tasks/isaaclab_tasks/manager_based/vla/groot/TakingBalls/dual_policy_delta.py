"""Decode learned successive joint increments into held absolute motor targets."""
import numpy as np

from .agent_contract import AGENTS
from .dual_policy import DualTakingBallsPolicy


class DualTakingBallsDeltaPolicy(DualTakingBallsPolicy):
    def __init__(self, *args, representation="relative_joint_10hz", **kwargs):
        # The wrapper's physical executor uses absolute targets; only this
        # adapter decodes relative model outputs. Never request absolute outputs
        # from the relative checkpoint or integrate the same delta every 20 ms.
        if representation not in {"relative_joint_10hz", "absolute_joint_10hz"}:
            raise ValueError("joint increment adapter requires joint execution")
        super().__init__(*args, representation="absolute_joint_10hz", **kwargs)
        self.parts[0] = ("joint_delta", 7)
        self.held_targets = None

    def select_action(self, joints, images, memory, instructions):
        result = super().select_action(joints, images, memory, instructions)
        # repeat==1 marks the first control step of a new 10 Hz target,
        # including an early chunk reset caused by memory/language changes.
        if self.repeat == 1:
            self.held_targets = {agent: np.asarray(joints[agent][:7], dtype=np.float32)+result[agent][:7]
                                 for agent in AGENTS}
        for agent in AGENTS:
            result[agent][:7] = self.held_targets[agent]
        return result
