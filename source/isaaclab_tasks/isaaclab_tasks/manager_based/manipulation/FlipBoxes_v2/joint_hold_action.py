"""Task-local IK action with an explicit servo hold for the stationary arm."""

from .pad_cartesian_action import PadCartesianAction


class JointHoldIKAction(PadCartesianAction):
    """Hold measured joint targets without teleporting or disabling dynamics.

    The single-environment FlipBoxes runner enables this only after the VLM
    assigns the other arm to the button. Reset removes the hold for a new task.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.hold_joint_positions = None

    def hold_current_joints(self):
        if self.num_envs != 1:
            raise ValueError("FlipBoxes button hold currently requires one environment")
        self.hold_joint_positions = self._asset.data.joint_pos[:, self._joint_ids].detach().clone()

    def apply_actions(self):
        if self.hold_joint_positions is None:
            return super().apply_actions()
        self._asset.set_joint_position_target(self.hold_joint_positions, self._joint_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.hold_joint_positions = None
