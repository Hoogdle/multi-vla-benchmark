import unittest

import numpy as np

from .dense_access_contract import causal_access_target, initiation_positive_weight


class DenseAccessContractTest(unittest.TestCase):
    def setUp(self):
        self.action = np.zeros((16, 10), dtype=np.float32)
        self.state = np.zeros((2, 13), dtype=np.float32)

    def test_future_publication_is_a_pre_latch_candidate(self):
        self.action[12, 7] = 1.0
        self.assertEqual(causal_access_target(self.action, self.state, own_memory_index=1), (1.0, True))

    def test_post_latch_uses_current_hold_or_release_label(self):
        self.state[-1, 10] = 1.0
        self.action[12, 7] = 1.0
        self.assertEqual(causal_access_target(self.action, self.state, own_memory_index=1), (0.0, True))
        self.action[0, 7] = 1.0
        self.assertEqual(causal_access_target(self.action, self.state, own_memory_index=1), (1.0, True))

    def test_inverse_frequency_weight_is_bounded(self):
        self.assertEqual(initiation_positive_weight(positive=10, negative=500, cap=25), 25.0)
        self.assertEqual(initiation_positive_weight(positive=10, negative=20), 2.0)


if __name__ == "__main__":
    unittest.main()
