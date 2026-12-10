"""Existing pending-done augmentation with the corrected physics time axis."""
from TakingBalls.memory_training_config import PendingDonePublication
from .data_config import TakingBallsPhysicsDataConfig


class NorthDataConfig(TakingBallsPhysicsDataConfig):
    own_index = 0

    def transform(self):
        composed = super().transform()
        composed.transforms.insert(0, PendingDonePublication(
            apply_to=['state.shared_memory'], own_index=self.own_index))
        return composed


class SouthDataConfig(NorthDataConfig):
    own_index = 1
