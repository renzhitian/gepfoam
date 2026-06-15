import unittest

import numpy as np

from gepfoam import GEPRegressorScalar
from gepfoam._evaluate import _evaluation_map


class TestMetrics(unittest.TestCase):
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
