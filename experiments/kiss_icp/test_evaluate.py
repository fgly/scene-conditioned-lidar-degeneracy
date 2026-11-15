"""Small checks for fixed-scale alignment and exclusion of reference gaps."""
import unittest

import numpy as np

from evaluate import align, interpolate, displacement_pairs


class EvaluationChecks(unittest.TestCase):
    def test_rigid_alignment_preserves_scale(self):
        p = np.random.default_rng(42).normal(size=(30, 3))
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        target = p @ rotation.T + [3., 5., -2.]
        np.testing.assert_allclose(align(p, target), target, atol=1e-12)
        self.assertGreater(np.linalg.norm(align(2 * p, target) - target), 1.)

    def test_reference_gaps_exclude_displacement_pairs(self):
        reference = np.array([[0., 0., 0., 0.], [1., 1., 0., 0.],
                              [20., 20., 0., 0.], [21., 21., 0., 0.]])
        times = np.arange(22.)
        _, valid = interpolate(reference, times, 1.)
        np.testing.assert_array_equal(np.flatnonzero(valid), [0, 1, 20, 21])
        self.assertEqual(displacement_pairs(valid, 10).shape, (0, 2))
        np.testing.assert_array_equal(displacement_pairs(np.ones(12, dtype=bool), 10),
                                      [[0, 10], [1, 11]])


if __name__ == '__main__':
    unittest.main()
