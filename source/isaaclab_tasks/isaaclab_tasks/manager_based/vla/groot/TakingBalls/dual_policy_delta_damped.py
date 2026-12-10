"""Declared 0.5 motor-gain variant; no visual target selection or IK correction."""
import numpy as np

from .agent_contract import AGENTS
from .dual_policy_delta import DualTakingBallsDeltaPolicy


class DualTakingBallsDampedDeltaPolicy(DualTakingBallsDeltaPolicy):
    motor_gain = 0.5

    def select_action(self, joints, images, memory, instructions):
        result = super().select_action(joints, images, memory, instructions)
        if self.repeat == 1:
            for agent in AGENTS:
                anchor = np.asarray(joints[agent][:7], dtype=np.float32)
                self.held_targets[agent] = anchor + self.motor_gain*(self.held_targets[agent]-anchor)
                result[agent][:7] = self.held_targets[agent]
        return result
