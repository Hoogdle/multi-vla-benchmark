"""GR00T dense 100 Hz actions, with 0.1 second proprioceptive history."""
from TakingBalls.data_config import TakingBallsJointDataConfig


class TakingBallsPhysicsDataConfig(TakingBallsJointDataConfig):
    state_indices = [-10, 0]
