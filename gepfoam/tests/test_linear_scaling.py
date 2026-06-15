import unittest

import numpy as np

from gepfoam import GEPRegressorScalar, GEPRegressorTensor
from gepfoam.support.visualization import _add_linear_scaling_wrapper


class TestLinearScaling(unittest.TestCase):
    def test_predict_applies_linear_scaling_coefficients(self):
        est = GEPRegressorTensor(LINEAR_SCALING=True, verbose=0)

        class Coef:
            values = (2.0, -1.0)

        class Individual:
            coef = Coef()

        ind = Individual()
        est._program_alone = ind
        est.toolbox = object()
        est.execute = lambda individual, toolbox, X: np.array([1.0, 2.0, 3.0])

        pred = est.predict(ind, np.zeros((3, 1)))

        np.testing.assert_allclose(pred, np.array([1.0, 3.0, 5.0]))

    def test_scalar_linear_scaling_predicts_scaled_expression(self):
        rng = np.random.default_rng(14)
        X = rng.normal(size=(40, 2))
        y = 2.0 * X[:, 0] - 3.0

        est = GEPRegressorScalar(
            generations=1,
            population_size=8,
            LOCAL_OPTIMIZER=False,
            LINEAR_SCALING=True,
            n_genes=1,
            linker=None,
            head_length=3,
            function_set=("add", "sub", "mul"),
            n_rnc=1,
            warm_start=False,
            write_files=False,
            verbose=0,
            random_state=10,
            metric="r2",
        )

        est.fit_scalar(X, y)
        pred = np.asarray(est.predict(est._program_alone, X))

        self.assertTrue(hasattr(est._program_alone, "coef"))
        self.assertIn(pred.ndim, (0, 1))

    def test_tensor_local_optimizer_linear_scaling_runs_once_per_generation(self):
        rng = np.random.default_rng(12)
        X_scalar = rng.normal(size=(30, 2))
        X_tensor = rng.normal(size=(30, 2))
        y = 0.5 * X_tensor[:, 0] - 0.2 * X_tensor[:, 1] + 0.1 * X_scalar[:, 0]

        est = GEPRegressorTensor(
            generations=1,
            population_size=8,
            opt_period=1,
            opt_selector=2,
            LOCAL_OPTIMIZER=True,
            LINEAR_SCALING=True,
            n_genes=1,
            n_genes_host=2,
            linker=None,
            homeotic=True,
            head_length=3,
            head_length_host=2,
            head_length_homeotic=2,
            function_set=("add", "sub", "mul"),
            host_function_set=("add", "sub"),
            homeotic_function_set=("add", "sub"),
            n_rnc=1,
            warm_start=False,
            write_files=False,
            verbose=0,
            random_state=9,
            feature_names=["x0", "x1"],
            tensor_names=["T0", "T1"],
            metric="nmse",
        )

        est.fit_tensor(X_scalar, X_tensor, y)

        generations = [record["gen"] for record in est.log]
        self.assertEqual(generations, [0, 1])
        self.assertGreater(len(est.hof), 0)

    def test_tree_wrapper_represents_final_linear_scaling_model(self):
        class FakeGraph:
            def __init__(self):
                self.nodes = {}
                self.edges = []

            def node(self, name, label):
                self.nodes[name] = label

            def edge(self, left, right):
                self.edges.append((left, right))

        class Coef:
            values = (2.0, 3.0)

        class Individual:
            coef = Coef()

        graph = FakeGraph()
        _add_linear_scaling_wrapper(graph, Individual(), "raw_root")

        self.assertEqual(graph.nodes["__linear_scaling_add"], "+")
        self.assertEqual(graph.nodes["__linear_scaling_mul"], "*")
        self.assertEqual(graph.nodes["__linear_scaling_a"], "2")
        self.assertEqual(graph.nodes["__linear_scaling_b"], "3")
        self.assertIn(("__linear_scaling_mul", "raw_root"), graph.edges)
        self.assertIn(("__linear_scaling_add", "__linear_scaling_mul"), graph.edges)


if __name__ == "__main__":
    unittest.main()
