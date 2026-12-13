import unittest

import numpy as np

from gepfoam import GEPRegressorScalar
from gepfoam._evaluate import _evaluation_map


class TestMetrics(unittest.TestCase):
    def test_nmae_weights_both_absolute_error_and_target(self):
        y = np.array([-3.0, 1.0, 2.0])
        y_pred = np.array([-1.0, 1.0, 1.0])
        metric = _evaluation_map["nmae"]
        self.assertAlmostEqual(metric(y, y_pred), 3 / 6)
        self.assertAlmostEqual(metric(y, y_pred, w=[2, 1, 3]), 7 / 13)

    def test_nmae_penalizes_invalid_predictions_and_undefined_normalization(self):
        metric = _evaluation_map["nmae"]
        for invalid in (np.nan, np.inf, 1j):
            self.assertEqual(metric([1, 2], [invalid, 0]), 1e30)
        self.assertEqual(metric([0, 0], [0, 0]), 1e30)
        self.assertEqual(metric([1, 2], [1, 2], w=[0, 0]), 1e30)

    def test_nmse_matches_one_minus_r2(self):
        y = np.array([1.0, 2.0, 4.0, 8.0])
        y_pred = np.array([1.2, 1.9, 3.7, 7.6])

        nmse = _evaluation_map["nmse"](y, y_pred)
        negative_r2 = _evaluation_map["r2"](y, y_pred)

        self.assertAlmostEqual(nmse, negative_r2 + 1.0)

    def test_mse_is_not_public_metric(self):
        est = GEPRegressorScalar(metric="mse")

        with self.assertRaisesRegex(ValueError, "Unsupported metric"):
            est._init_metric()


if __name__ == "__main__":
    unittest.main()
