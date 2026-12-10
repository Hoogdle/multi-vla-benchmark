"""Official GR00T N1.5 transforms for TakingBalls physical demonstrations."""
from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
from gr00t.data.transform.video import VideoToTensor, VideoResize, VideoColorJitter, VideoToNumpy
from gr00t.experiment.data_config import BaseDataConfig
from gr00t.model.transforms import GR00TTransform


class TakingBallsDataConfig(BaseDataConfig):
    video_keys = ["video.own_wrist", "video.external_north", "video.external_south"]
    state_keys = ["state.arm_joints", "state.gripper_joints", "state.shared_memory"]
    action_keys = ["action.cartesian_translation", "action.cartesian_rotation", "action.gripper",
                   "action.access_request", "action.done_candidate"]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    state_indices = [-4, 0]
    action_indices = list(range(16))

    def modality_config(self):
        return {"video": ModalityConfig(delta_indices=[0], modality_keys=self.video_keys),
                "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
                "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
                "language": ModalityConfig(delta_indices=[0], modality_keys=self.language_keys)}

    def transform(self):
        return ComposedModalityTransform(transforms=[
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # Color is task identity: keep hue augmentation small and preserve
            # the full frame so counting evidence is not cropped away.
            VideoColorJitter(apply_to=self.video_keys, brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                                 normalization_modes={key: "min_max" for key in self.state_keys}),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys,
                                 normalization_modes={key: "min_max" for key in self.action_keys}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=self.state_keys,
                            action_concat_order=self.action_keys),
            GR00TTransform(state_horizon=2, action_horizon=16, max_state_dim=64, max_action_dim=32),
        ])


class TakingBallsJointDataConfig(TakingBallsDataConfig):
    """10 Hz direct joint targets; same cameras and own-joint/shared-memory state."""
    action_keys = ["action.joint_position", "action.gripper", "action.access_request", "action.done_candidate"]
    state_indices = [-1, 0]

