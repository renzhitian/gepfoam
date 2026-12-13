import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from deap import creator

from gepfoam import GEPRegressorScalar, GEPRegressorTensor
from gepfoam.core import entity
from gepfoam.estimators._base import BaseSymbolic


class TestEstimatorFit(unittest.TestCase):
    def test_deap_creator_class_is_recreated_when_base_is_stale(self):
        class StaleChromosome(list):
            pass

        name = "GEPStaleCreatorSmoke"
        if hasattr(creator, name):
            delattr(creator, name)
        creator.create(name, StaleChromosome)

        try:
            cls = BaseSymbolic._ensure_creator_class(name, entity.Chromosome)

            self.assertTrue(issubclass(cls, entity.Chromosome))
            self.assertFalse(issubclass(cls, StaleChromosome))
        finally:
            if hasattr(creator, name):
                delattr(creator, name)

    def test_scalar_fit_predict(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 2))
        y = 1.3 * X[:, 0] - 0.4 * X[:, 1] + 0.8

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
            LOCAL_OPTIMIZER=False,
            LINEAR_SCALING=False,
        )
        est.fit_scalar(X, y)
        y_pred = np.asarray(est.predict(est._program_alone, X))

        self.assertTrue(hasattr(est, "_program_alone"))
        self.assertGreater(len(est.hof), 0)
        self.assertIn(y_pred.ndim, (0, 1))

    def test_export_tree_creates_directory_without_write_files(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(20, 2))
        y = X[:, 0] + 0.25

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=1,
                linker=None,
                head_length=3,
                n_rnc=1,
                warm_start=False,
                write_files=False,
                reporting_path=tmp,
                verbose=0,
                random_state=8,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            with patch("gepfoam.estimators._base.export_expression_tree") as export_mock:
                tree_path = est.export_tree(est._program_alone)

            self.assertEqual(tree_path, str(Path(tmp) / "offline" / "basic" / "tree.pdf"))
            self.assertTrue(Path(tree_path).parent.is_dir())
            export_mock.assert_called_once()

    def test_export_tree_message_uses_final_expression(self):
        rng = np.random.default_rng(9)
        X = rng.normal(size=(20, 2))
        y = X[:, 0] + X[:, 1]

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=2,
                head_length=3,
                head_length_homeotic=2,
                n_rnc=1,
                homeotic=True,
                function_set=("add", "sub", "mul"),
                homeotic_function_set=("add", "sub"),
                warm_start=False,
                write_files=False,
                reporting_path=tmp,
                verbose=1,
                random_state=12,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            stream = StringIO()
            with (
                patch("gepfoam.estimators._base.export_expression_tree"),
                patch("sys.stdout", stream),
            ):
                est.export_tree(est._program_alone)

            message = stream.getvalue()
            self.assertIn("Saved expression tree for", message)
            self.assertNotIn("HomeoticGene", message)

    def test_export_tree_returns_none_when_graphviz_python_package_is_missing(self):
        rng = np.random.default_rng(13)
        X = rng.normal(size=(20, 2))
        y = X[:, 0]

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=1,
                linker=None,
                head_length=3,
                n_rnc=1,
                warm_start=False,
                write_files=False,
                reporting_path=tmp,
                verbose=0,
                random_state=14,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            with patch("gepfoam.estimators._base.export_expression_tree", side_effect=ImportError("graphviz")):
                tree_path = est.export_tree(est._program_alone)

            self.assertIsNone(tree_path)

    def test_export_tree_returns_dot_path_when_graphviz_executable_is_missing(self):
        class FakeExecutableNotFound(RuntimeError):
            pass

        rng = np.random.default_rng(15)
        X = rng.normal(size=(20, 2))
        y = X[:, 0]

        def write_dot_then_fail(*args, **kwargs):
            dot_path = Path(kwargs["file"]).with_suffix(".dot")
            dot_path.write_text("graph {}", encoding="utf-8")
            raise FakeExecutableNotFound("dot")

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=1,
                linker=None,
                head_length=3,
                n_rnc=1,
                warm_start=False,
                write_files=False,
                reporting_path=tmp,
                verbose=0,
                random_state=16,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            with (
                patch("gepfoam.estimators._base._GRAPHVIZ_EXECUTABLE_ERRORS", (FakeExecutableNotFound,)),
                patch("gepfoam.estimators._base.export_expression_tree", side_effect=write_dot_then_fail),
            ):
                tree_path = est.export_tree(est._program_alone)

            expected = Path(tmp) / "offline" / "basic" / "tree.dot"
            self.assertEqual(tree_path, str(expected))
            self.assertTrue(expected.is_file())

    def test_write_files_true_writes_offline_reports(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(20, 2))
        y = X[:, 0] - 0.5 * X[:, 1]

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=1,
                linker=None,
                head_length=3,
                n_rnc=1,
                warm_start=False,
                write_files=True,
                reporting_path=tmp,
                verbose=0,
                random_state=5,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            out_dir = Path(tmp) / "offline" / "basic"
            self.assertTrue((out_dir / "convergence_history.txt").is_file())
            self.assertTrue((out_dir / "offline_all_history.csv").is_file())
            self.assertTrue((out_dir / "convergence_history.png").is_file())

    def test_scalar_checkpoint_round_trip(self):
        rng = np.random.default_rng(19)
        X = rng.normal(size=(18, 2))
        y = X[:, 0] - 0.25 * X[:, 1]

        with TemporaryDirectory() as tmp:
            checkpoint_dir = Path(tmp) / "checkpoints"
            params = dict(
                generations=1,
                population_size=6,
                n_genes=1,
                linker=None,
                head_length=3,
                n_rnc=1,
                warm_start=False,
                write_files=False,
                checkpoint_dir=checkpoint_dir,
                verbose=0,
                random_state=20,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est = GEPRegressorScalar(**params)
            est.fit_scalar(X, y)
            checkpoint_path = est.save_checkpoint()

            self.assertTrue(checkpoint_path.is_file())
            self.assertEqual(checkpoint_path.parent, checkpoint_dir)

            resumed = GEPRegressorScalar(**{**params, "warm_start": True})
            resumed.fit_scalar(X, y)

            self.assertEqual(resumed.prior_generations, 1)
            self.assertEqual(resumed.log.select("gen"), [0, 1, 2])

    def test_homeotic_report_models_are_final_expressions(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(20, 2))
        y = X[:, 0] + X[:, 1]

        with TemporaryDirectory() as tmp:
            est = GEPRegressorScalar(
                generations=1,
                population_size=6,
                n_genes=2,
                head_length=3,
                head_length_homeotic=2,
                n_rnc=1,
                homeotic=True,
                function_set=("add", "sub", "mul"),
                homeotic_function_set=("add", "sub"),
                warm_start=False,
                write_files=True,
                reporting_path=tmp,
                verbose=0,
                random_state=6,
                LOCAL_OPTIMIZER=False,
                LINEAR_SCALING=False,
            )
            est.fit_scalar(X, y)

            history = Path(tmp) / "offline" / "basic" / "offline_all_history.csv"
            text = history.read_text(encoding="utf-8")
            self.assertNotIn("HomeoticGene", text)
            self.assertNotIn("operator.", text)

    def test_tensor_fit_predict(self):
        rng = np.random.default_rng(1)
        X_scalar = rng.normal(size=(30, 2))
        X_tensor = rng.normal(size=(30, 2))
        y = 0.5 * X_tensor[:, 0] - 0.2 * X_tensor[:, 1] + 0.1 * X_scalar[:, 0]

        est = GEPRegressorTensor(
            generations=1,
            population_size=8,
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
            random_state=7,
            feature_names=["x0", "x1"],
            tensor_names=["T0", "T1"],
            metric="nmse",
        )
        est.fit_tensor(X_scalar, X_tensor, y)
        X_all = np.hstack((X_scalar, X_tensor))
        y_pred = np.asarray(est.predict(est._program_alone, X_all))

        self.assertTrue(hasattr(est, "_program_alone"))
        self.assertGreater(len(est.hof), 0)
        self.assertIn(y_pred.ndim, (0, 1))

    def test_tensor_checkpoint_round_trip(self):
        rng = np.random.default_rng(21)
        X_scalar = rng.normal(size=(18, 2))
        X_tensor = rng.normal(size=(18, 2))
        y = 0.4 * X_tensor[:, 0] - 0.2 * X_tensor[:, 1]

        with TemporaryDirectory() as tmp:
            checkpoint_dir = Path(tmp) / "checkpoints"
            params = dict(
                generations=1,
                population_size=8,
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
                checkpoint_dir=checkpoint_dir,
                verbose=0,
                random_state=22,
                feature_names=["x0", "x1"],
                tensor_names=["T0", "T1"],
                metric="nmse",
            )
            est = GEPRegressorTensor(**params)
            est.fit_tensor(X_scalar, X_tensor, y)
            checkpoint_path = est.save_checkpoint()

            self.assertTrue(checkpoint_path.is_file())
            self.assertEqual(checkpoint_path.name, "tensor_8_1.pickle")

            resumed = GEPRegressorTensor(**{**params, "warm_start": True})
            resumed.fit_tensor(X_scalar, X_tensor, y)

            self.assertEqual(resumed.prior_generations, 1)
            self.assertEqual(resumed.log.select("gen"), [0, 1, 2])

    def test_tensor_nsga2_write_files_creates_pareto_plot(self):
        rng = np.random.default_rng(17)
        Xs_scalar = [rng.normal(size=(16, 2)), rng.normal(size=(16, 2))]
        Xs_tensor = [rng.normal(size=(16, 2)), rng.normal(size=(16, 2))]
        ys = [
            0.5 * Xs_tensor[0][:, 0] - 0.1 * Xs_tensor[0][:, 1],
            0.3 * Xs_tensor[1][:, 0] + 0.2 * Xs_tensor[1][:, 1],
        ]

        with TemporaryDirectory() as tmp:
            est = GEPRegressorTensor(
                NSGA2=True,
                canonical_nsga2=True,
                number_of_case=2,
                generations=1,
                population_size=8,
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
                write_files=True,
                reporting_path=tmp,
                verbose=0,
                random_state=18,
                feature_names=["x0", "x1"],
                tensor_names=["T0", "T1"],
                metric="r2",
            )
            est.objective_names = ["case_a", "case_b"]
            est.fit_tensor_nsga2(Xs_scalar, Xs_tensor, ys)

            out_dir = Path(tmp) / "offline" / "basic"
            self.assertTrue((out_dir / "pareto_front.png").is_file())
            self.assertEqual(est.plot_pareto_front_offline(["case_a", "case_b"]), out_dir / "pareto_front.png")

    def test_tensor_nsga2_requires_matching_constructor_config(self):
        rng = np.random.default_rng(21)
        Xs_scalar = [rng.normal(size=(8, 2)), rng.normal(size=(8, 2))]
        Xs_tensor = [rng.normal(size=(8, 2)), rng.normal(size=(8, 2))]
        ys = [rng.normal(size=8), rng.normal(size=8)]

        base_params = dict(
            generations=1,
            population_size=8,
            n_genes=1,
            n_genes_host=2,
            linker=None,
            homeotic=True,
            head_length=3,
            head_length_host=2,
            head_length_homeotic=2,
            function_set=("add", "sub"),
            host_function_set=("add", "sub"),
            homeotic_function_set=("add", "sub"),
            n_rnc=1,
            warm_start=False,
            write_files=False,
            verbose=0,
            random_state=21,
        )

        with self.assertRaisesRegex(ValueError, "NSGA2=True or canonical_nsga2=True"):
            GEPRegressorTensor(**base_params).fit_tensor_nsga2(Xs_scalar, Xs_tensor, ys)

        with self.assertRaisesRegex(ValueError, "number_of_case to match"):
            GEPRegressorTensor(
                **base_params,
                NSGA2=True,
                canonical_nsga2=True,
                number_of_case=1,
            ).fit_tensor_nsga2(Xs_scalar, Xs_tensor, ys)

    def test_tensor_single_host_fit_with_local_optimizer(self):
        rng = np.random.default_rng(10)
        X_scalar = rng.normal(size=(24, 2))
        X_tensor = rng.normal(size=(24, 2))
        y = 0.4 * X_tensor[:, 0] + 0.1 * X_scalar[:, 0]

        est = GEPRegressorTensor(
            generations=1,
            population_size=8,
            opt_period=1,
            opt_selector=2,
            LOCAL_OPTIMIZER=True,
            LINEAR_SCALING=False,
            n_genes=1,
            n_genes_host=1,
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
            random_state=11,
            feature_names=["x0", "x1"],
            tensor_names=["T0", "T1"],
            metric="nmse",
        )

        est.fit_tensor(X_scalar, X_tensor, y)
        X_all = np.hstack((X_scalar, X_tensor))
        y_pred = np.asarray(est.predict(est._program_alone, X_all))

        self.assertTrue(hasattr(est, "_program_alone"))
        self.assertGreater(len(est.hof), 0)
        self.assertIn(y_pred.ndim, (0, 1))


if __name__ == "__main__":
    unittest.main()
