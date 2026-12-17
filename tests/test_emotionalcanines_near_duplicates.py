import unittest
import numpy as np

from tools.audit_emotionalcanines_near_duplicates import best_normalized_correlation, refine_native


class CanineNearDuplicateTests(unittest.TestCase):
    def test_exact_crop_reports_original_sample_intervals(self):
        x = np.random.default_rng(41).normal(size=1000)
        y = x[50:950].copy()
        coarse = best_normalized_correlation(x, y, 100, .8)
        self.assertEqual(coarse["lag_samples"], 50)
        result = refine_native(x, y, coarse["lag_samples"], 3, 100, .8)
        self.assertEqual((result["x_start"], result["y_start"], result["overlap_samples"]), (50, 0, 900))
        self.assertTrue(result["aligned_samples_exactly_equal"])
        self.assertAlmostEqual(result["signed_correlation"], 1)

    def test_gain_and_polarity_copy_does_not_require_equal_bytes(self):
        x = np.random.default_rng(42).normal(size=1000)
        y = np.concatenate([np.zeros(20), -2 * x[:-20] + .3])
        coarse = best_normalized_correlation(x, y, 100, .8)
        self.assertEqual(coarse["lag_samples"], -20)
        result = refine_native(x, y, coarse["lag_samples"], 3, 100, .8)
        self.assertAlmostEqual(result["signed_correlation"], -1)
        self.assertAlmostEqual(result["gain_y_to_x"], -.5)
        self.assertLess(result["normalized_affine_residual_rmse"], 1e-10)
        self.assertFalse(result["aligned_samples_exactly_equal"])

    def test_independent_noise_does_not_pass_frozen_gate(self):
        rng = np.random.default_rng(43)
        result = best_normalized_correlation(rng.normal(size=1000), rng.normal(size=1000), 100, .8)
        self.assertLess(abs(result["signed_correlation"]), .99)


if __name__ == "__main__":
    unittest.main()
