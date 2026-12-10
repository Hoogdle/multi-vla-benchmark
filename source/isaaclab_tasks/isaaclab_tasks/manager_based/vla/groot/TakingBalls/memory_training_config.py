"""Optional communication augmentation; standard joint transforms at inference."""
from gr00t.data.transform.base import ModalityTransform
from pydantic import Field
from .data_config import TakingBallsJointDataConfig
from .done_publication import pending_done_observation


class PendingDonePublication(ModalityTransform):
    own_index: int = Field(ge=0, le=1)
    probability: float = Field(default=.5, ge=0., le=1.)

    def apply(self, data):
        if not self.training:
            return data
        return pending_done_observation(data, self.own_index, self.probability)


class TakingBallsJointNorthMemoryDataConfig(TakingBallsJointDataConfig):
    own_index = 0

    def transform(self):
        composed = super().transform()
        composed.transforms.insert(0, PendingDonePublication(
            apply_to=["state.shared_memory"], own_index=self.own_index))
        return composed


class TakingBallsJointSouthMemoryDataConfig(TakingBallsJointNorthMemoryDataConfig):
    own_index = 1
