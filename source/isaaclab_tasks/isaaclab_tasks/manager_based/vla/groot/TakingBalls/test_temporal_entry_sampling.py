"""Sampling probability and coverage contracts for rare access-start examples."""
import unittest

import numpy as np
from temporal_entry_sampling import add_entry_mass
from temporal_phase_sampling import sampling_weights


class EntrySamplingTests(unittest.TestCase):
    def setUp(self):
        self.phases = ['home']*10 + ['request']*2 + ['descend']*4 + ['grasp']*3 + ['lift']*5
        self.base = sampling_weights(self.phases, .5)
        self.mask = np.asarray([p == 'request' for p in self.phases])

    def test_mixture_preserves_critical_mass_and_positive_coverage(self):
        result = add_entry_mass(self.base, self.mask)
        expected = np.full(len(self.phases), .45/len(self.phases))
        for phase in ('descend', 'grasp', 'lift'):
            selected = np.asarray(self.phases) == phase
            expected[selected] += .5/3/selected.sum()
        expected[self.mask] += .05/self.mask.sum()
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-16)
        self.assertAlmostEqual(result.sum(), 1.)
        self.assertTrue((result > 0).all())
        self.assertAlmostEqual(result[self.mask].sum(), .05+.45*2/len(self.phases))

    def test_zero_fraction_is_exact_baseline_without_mutation(self):
        original = self.base.copy()
        result = add_entry_mass(self.base, self.mask, entry_fraction=0.)
        np.testing.assert_array_equal(result, original)
        result[0] = 0
        np.testing.assert_array_equal(self.base, original)

    def test_absent_entries_and_invalid_mixture_rejected(self):
        for mask, fraction in ((np.zeros(len(self.base), dtype=bool), .05),
                               (self.mask, .5), (self.mask, -.1), (self.mask, float('nan'))):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    add_entry_mass(self.base, mask, entry_fraction=fraction)

    def test_frame_order_permutation_is_respected(self):
        order = np.random.default_rng(123).permutation(len(self.base))
        expected = add_entry_mass(self.base, self.mask)[order]
        np.testing.assert_allclose(add_entry_mass(self.base[order], self.mask[order]), expected)


if __name__ == '__main__':
    unittest.main()
