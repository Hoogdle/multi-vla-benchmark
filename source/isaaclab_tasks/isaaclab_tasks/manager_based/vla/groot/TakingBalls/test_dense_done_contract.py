from __future__ import annotations

import unittest

import numpy as np

from .dense_done_contract import (
    MAX_DENSE_DONE_POSITIVE_WEIGHT,
    causal_done_target,
    dense_positive_weight,
)


class DenseDoneContractTest(unittest.TestCase):
    def setUp(self):
        self.action = np.zeros((16, 10), dtype=np.float32)
        self.state = np.zeros((2, 13), dtype=np.float32)

    def test_future_publish_makes_current_row_positive(self):
        self.action[15, 8] = 1.0
        self.assertEqual(causal_done_target(self.action, self.state, own_memory_index=0), (1.0, True))

    def test_no_future_publish_is_negative(self):
        self.assertEqual(causal_done_target(self.action, self.state, own_memory_index=1), (0.0, True))

    def test_post_latch_row_is_invalid(self):
        self.action[0, 8] = 1.0
        self.state[-1, 11] = 1.0
        self.assertEqual(causal_done_target(self.action, self.state, own_memory_index=0), (0.0, False))

    def test_sparse_weights_are_capped_at_flipboxes_scale(self):
        self.assertEqual(MAX_DENSE_DONE_POSITIVE_WEIGHT, 25.0)
        self.assertEqual(dense_positive_weight(pre_latch_negative=101828, episodes=40), 25.0)
        self.assertEqual(dense_positive_weight(pre_latch_negative=79475, episodes=40), 25.0)

    def test_non_sparse_weight_is_not_raised_to_cap(self):
        self.assertEqual(dense_positive_weight(pre_latch_negative=800, episodes=40), 0.3125)


if __name__ == "__main__":
    unittest.main()
