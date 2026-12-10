"""Official dense action windows may start only at a real RGB observation."""
import json
from gr00t.data.dataset import LeRobotSingleDataset


class PhysicsDataset(LeRobotSingleDataset):
    def _get_all_steps(self):
        info = json.loads((self.dataset_path/'meta/info.json').read_text())
        if info.get('fps') != 100 or info.get('physics100_valid_window_start_stride') != 2:
            raise ValueError('Requires dense 100 Hz commands and 50 Hz observation boundaries')
        return [(episode, frame) for episode,frame in super()._get_all_steps() if frame % 2 == 0]

    def get_step_data(self, trajectory_id, base_index):
        if base_index % 2:
            raise ValueError('No fresh RGB observation exists at an odd physics substep')
        return super().get_step_data(trajectory_id, base_index)
