"""Preserve joint labels, READY causality and interval-scoped physical servo commands."""
import ast
import importlib
from pathlib import Path
import sys
import types
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT/'source/isaaclab_tasks/isaaclab_tasks/manager_based/vla/groot/FlipBoxes_v2'
package = types.ModuleType('joint_action_test_package')
package.__path__ = [str(TASK)]
sys.modules[package.__name__] = package
contract = importlib.import_module(package.__name__+'.joint_action_contract')
communication = importlib.import_module(package.__name__+'.communication_contract')


class BaseAction:
    def process_actions(self, actions):
        pass

    def apply_actions(self):
        self.cartesian_calls += 1

    def reset(self, env_ids=None):
        pass


def load_class(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    return namespace[name]


motion = ROOT/'source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/FlipBoxes_v2'
Pad = load_class(motion/'pad_cartesian_action.py', 'PadCartesianAction',
                 {'torch': torch, 'DifferentialInverseKinematicsAction': BaseAction})
Hold = load_class(motion/'joint_hold_action.py', 'JointHoldIKAction', {'PadCartesianAction': Pad})


class JointActionTest(unittest.TestCase):
    def action(self, cls=Pad):
        action = cls.__new__(cls)
        action._joint_ids = list(range(7))
        action._ik_controller = object()
        action.num_envs = 1
        action.cartesian_calls = 0
        action.hold_joint_positions = None
        self.writes = []
        action._asset = types.SimpleNamespace(device='cpu', data=types.SimpleNamespace(
            joint_pos=torch.zeros(1, 7), soft_joint_pos_limits=torch.tensor([[[-2., 2.]]*7])),
            set_joint_position_target=lambda q, ids: self.writes.append(q.clone()))
        return action

    def test_targets_apply_only_in_the_queued_interval_and_reset_clears_them(self):
        action = self.action()
        target = torch.full((1, 7), .4)
        action.queue_joint_position_target(target)
        target.zero_()
        self.assertEqual(self.writes, [])
        action.process_actions(None)
        for _ in range(10):
            action.apply_actions()
        self.assertEqual(len(self.writes), 10)
        torch.testing.assert_close(self.writes[-1], torch.full((1, 7), .4))
        action.process_actions(None)
        action.apply_actions()
        self.assertEqual(action.cartesian_calls, 1)
        action.queue_joint_position_target(torch.ones(1, 7))
        action.reset()
        action.process_actions(None)
        action.apply_actions()
        self.assertEqual(action.cartesian_calls, 2)

    def test_joint_limits_and_invalid_values(self):
        action = self.action()
        action.queue_joint_position_target(torch.tensor([[3., -3., 0., 0., 0., 0., 0.]]))
        action.process_actions(None)
        action.apply_actions()
        torch.testing.assert_close(self.writes[-1][0, :2], torch.tensor([2., -2.]))
        for bad in (torch.zeros(7), torch.full((1, 7), float('nan'))):
            with self.assertRaises(ValueError):
                action.queue_joint_position_target(bad)

    def test_button_hold_overrides_predicted_joint_motion(self):
        action = self.action(Hold)
        action.hold_current_joints()
        action.queue_joint_position_target(torch.ones(1, 7))
        action.process_actions(None)
        action.apply_actions()
        torch.testing.assert_close(self.writes[-1], torch.zeros(1, 7))

    def test_labels_use_executed_targets_not_observed_positions(self):
        values = {a: np.arange(7, dtype=np.float32) for a in ('north', 'south')}
        row = {'executed_joint_position_targets_rad': values,
               'agent_joint_positions_rad': dict(north=np.zeros(7), south=np.zeros(7))}
        target = contract.recorded_joint_target(row, 'north')
        values['north'].fill(0)
        np.testing.assert_array_equal(target, np.arange(7))
        with self.assertRaises(ValueError):
            contract.recorded_joint_target({'agent_joint_positions_rad': row['agent_joint_positions_rad']}, 'north')

    def test_seventh_joint_stays_motion_and_ready_guard_are_separate(self):
        chunk = np.zeros((3, 9), dtype=np.float32)
        chunk[:, 6] = -1.7
        chunk[:, 7] = 1.
        chunk[:, 8] = [0, 1, 3]
        motion, ready, valid = communication.split_ready_training_chunk(chunk, motion_action_dim=7)
        self.assertEqual(motion.shape, (3, 7))
        np.testing.assert_array_equal(motion[:, 6], chunk[:, 6])
        np.testing.assert_array_equal(ready, [1])
        np.testing.assert_array_equal(valid, [True, False, False])
        with self.assertRaises(ValueError):
            communication.split_ready_training_chunk(chunk)

    def test_modality_does_not_expose_targets_as_observations(self):
        value = contract.groot_joint_communication_modality()
        self.assertEqual(value['action']['joint_position_target']['end'], 7)
        self.assertEqual(value['action']['publish_ready']['start'], 7)
        self.assertNotIn('joint_position_target', value['state'])
        self.assertNotIn('cartesian_translation', value['action'])

    def test_replay_must_use_the_recorded_spawn_seed_not_just_demo_seed(self):
        meta = dict(seed=94003, spawn=dict(barcode_mode='side', yaw_deg=-80,
                    position_jitter_bounds_m=dict(x=.04, y=.05)))
        kwargs = dict(seed=94003, mode='side', yaw=-80, x_jitter=.04, y_jitter=.05)
        contract.validate_joint_replay_context(meta, **kwargs)
        for override in (dict(seed=None), dict(seed=42), dict(yaw=80), dict(y_jitter=.04)):
            with self.assertRaises(ValueError):
                contract.validate_joint_replay_context(meta, **(kwargs | override))


if __name__ == '__main__':
    unittest.main()
