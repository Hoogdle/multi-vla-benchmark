import unittest

import numpy as np

from .dense_controls_contract import (
    access_regime_weight,
    causal_control_targets,
    causal_gripper_target,
)


class DenseControlsContractTest(unittest.TestCase):
    def setUp(self):
        self.action = np.zeros((16, 10), dtype=np.float32)
        self.state = np.zeros((2, 13), dtype=np.float32)
        self.state[:, 7:9] = 0.04

    def test_open_jaw_gets_close_lead_in(self):
        self.action[12, 6] = 1
        self.assertEqual(causal_gripper_target(self.action, self.state), (1.0, True))

    def test_closed_jaw_gets_open_lead_in(self):
        # A real ball keeps the fingers near 0.03 m rather than fully closed.
        self.state[:, 7:9] = 0.03
        self.action[:, 6] = 1
        self.action[9:, 6] = 0
        self.assertEqual(causal_gripper_target(self.action, self.state), (0.0, True))

    def test_all_controls_are_causal_and_done_masks_post_latch(self):
        self.action[5, 6] = 1
        self.action[7, 7] = 1
        self.action[10, 8] = 1
        target, valid = causal_control_targets(self.action, self.state, own_memory_index=1)
        np.testing.assert_array_equal(target, [1, 1, 1])
        np.testing.assert_array_equal(valid, [True, True, True])
        self.state[-1, 12] = 1
        target, valid = causal_control_targets(self.action, self.state, own_memory_index=1)
        self.assertFalse(bool(valid[2]))

    def test_access_regimes_weight_only_initiation_and_release(self):
        self.assertEqual(access_regime_weight(
            0, self.state, own_memory_index=1, initiation_positive_weight=25), 1)
        self.assertEqual(access_regime_weight(
            1, self.state, own_memory_index=1, initiation_positive_weight=25), 25)
        self.state[-1, 10] = 1
        self.assertEqual(access_regime_weight(
            1, self.state, own_memory_index=1, initiation_positive_weight=25), 1)
        self.assertEqual(access_regime_weight(
            0, self.state, own_memory_index=1, initiation_positive_weight=25), 25)


if __name__ == "__main__":
    unittest.main()
