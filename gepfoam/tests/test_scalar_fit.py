import unittest

import numpy as np

from gepfoam import GEPRegressorScalar


class TestScalarFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(30, 2))
        self.y = 1.3 * self.X[:, 0] - 0.4 * self.X[:, 1] + 0.8

    def _fit(self, **kwargs):
        est = GEPRegressorScalar(
            generations=1,
            population_size=10,
            n_genes=1,
            linker=None,
            head_length=3,
            n_rnc=2,
            warm_start=False,
            write_files=False,
            verbose=0,
            random_state=123,
            **kwargs,
        )
        est.fit_scalar(self.X, self.y)
        self.assertTrue(hasattr(est, "_program_alone"))
        self.assertGreater(len(est.hof), 0)
        return est

    def test_basic(self):
        self._fit(LOCAL_OPTIMIZER=False, LINEAR_SCALING=False)

    def test_linear_scaling(self):
        self._fit(LOCAL_OPTIMIZER=False, LINEAR_SCALING=True)

    def test_local_optimizer(self):
        self._fit(
            LOCAL_OPTIMIZER=True,
            LINEAR_SCALING=False,
            opt_period=1,
            opt_selector=2,
            function_set=("add",),
        )

    def test_local_optimizer_with_linear_scaling(self):
        self._fit(
            LOCAL_OPTIMIZER=True,
            LINEAR_SCALING=True,
            opt_period=1,
            opt_selector=2,
            function_set=("add",),
        )


if __name__ == "__main__":
    unittest.main()
