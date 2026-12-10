"""GR00T predicts successive 0.1 s joint increments, with absolute joint state."""
from .data_config import TakingBallsJointDataConfig


class TakingBallsJointDeltaDataConfig(TakingBallsJointDataConfig):
    action_keys = ["action.joint_delta", "action.gripper", "action.access_request", "action.done_candidate"]
