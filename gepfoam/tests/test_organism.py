"""Checks for coupled offline fitting, case-wise selection and reporting."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.exceptions import NotFittedError

from gepfoam import GEPRegressorOrganism


class TestOrganism(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(24, 2))
        self.tensor = rng.normal(size=(24, 2))
        self.bij = self.x[:, 0] * self.tensor[:, 0] + self.tensor[:, 1]
        self.xk = self.x[:15, 1:]
        self.basis = rng.normal(size=(15, 1))
        self.k = self.basis[:, 0] * (1 - self.xk[:, 0])
        self.data = self.x, self.tensor, self.bij, self.xk, self.basis, self.k
        self.cases = [[a[:8], a[8:]] for a in self.data]
        self.params = dict(
            population_size=8, generations=1, random_state=23,
            n_genes_bij=1, n_genes_k=2, n_genes_host_k=1,
            head_length=2, head_length_host=2, head_length_homeotic=2,
            metric_bij="nmae", metric_k="nmse",
            feature_names_bij=("Temperature", "x"), feature_names_k=("x",),
            tensor_names_bij=("A", "B"), tensor_names_k=("basis",),
            function_set_k=("add", "sub"),
        )

    @staticmethod
    def scores(est, pair, data, wb=None, wk=None):
        """Recompute each branch score from predictions without the metric registry."""
        x, tensor, bij, xk, basis, k = data
        pred = est.predict_organism(pair, np.hstack((x, tensor)), np.hstack((xk, basis)))
        b_err = np.average(abs(pred["bij"] - bij), weights=wb) / np.average(abs(bij), weights=wb)
        k_err = np.average((pred["k"] - k)**2, weights=wk)
        k_var = np.average((k - np.average(k, weights=wk))**2, weights=wk)
        return b_err, k_err / k_var

    def test_weighted_pair_with_independent_sample_weights(self):
        wb = np.arange(1, len(self.bij) + 1)
        wk = np.arange(1, len(self.k) + 1)
        est = GEPRegressorOrganism(**self.params, bij_weight=2, k_weight=0.25)
        est.fit_organism(*self.data, sample_weight_bij=wb, sample_weight_k=wk)
        self.assertEqual(len(set(est.initial_population_report["simplified_expressions"])), 8)
        for pair in est.pop:
            self.assertFalse(hasattr(pair.bij, "fitness"))
            self.assertFalse(hasattr(pair.k, "fitness"))
            self.assertEqual((len(pair.bij), len(pair.k)), (1, 2))
            self.assertIsNone(pair.k.linker)
            self.assertNotEqual(str(pair.k), "None")
            b, k = self.scores(est, pair, self.data, wb, wk)
            np.testing.assert_allclose(pair.fitness.values, (2 * b + 0.25 * k,))
        self.assertIs(est._program_alone, est.hof[0])
        self.assertEqual(est.get_organism_expressions(), est.hof[0].expressions)
        self.assertEqual(est.organism_to_str(), str(est.hof[0]))
        self.assertEqual(set(est.simplify(est.hof[0])), {"bij", "k"})

    def test_nsga2_keeps_one_joint_objective_per_case(self):
        for canonical, mode in ((False, "mean"), (True, "max")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                est = GEPRegressorOrganism(
                    **self.params, canonical_nsga2=canonical, organism_fitness_mode=mode,
                    reporting_path=tmp, write_files=True,
                )
                est.fit_organism_nsga2(*self.cases)
                self.assertEqual(est.number_of_case, 2)
                for pair in est.pop:
                    expected = []
                    for case in zip(*self.cases):
                        b, k = self.scores(est, pair, case)
                        expected.append(max(b, k) if mode == "max" else (b + k) / 2)
                    np.testing.assert_allclose(pair.fitness.values, expected)
                best = min(est.pareto_front, key=lambda p: sum(p.fitness.values))
                self.assertIs(est._program_alone, best)
                output = Path(tmp) / "offline" / "basic"
                self.assertTrue((output / "pareto_front.png").is_file())
                with (output / "offline_all_history.csv").open() as file:
                    row = next(csv.DictReader(file, delimiter="\t"))
                self.assertIn("bij", row["Model"])
                self.assertIn("k", row["Model"])
                self.assertIn("fitness_1", row)
                est.save_checkpoint()
                resumed = GEPRegressorOrganism(
                    **self.params, canonical_nsga2=canonical, organism_fitness_mode=mode,
                    reporting_path=tmp, warm_start=True,
                ).fit_organism_nsga2(*self.cases)
                self.assertEqual(resumed.log.select("gen"), [0, 1, 2])

    def test_warm_start_and_separate_tree_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            params = dict(self.params, reporting_path=tmp)
            est = GEPRegressorOrganism(**params).fit_organism(*self.data)
            with patch("gepfoam.estimators._base.export_expression_tree") as render:
                paths = est.export_tree()
            self.assertEqual(render.call_count, 2)
            self.assertEqual(Path(paths["bij"]).name, "tree_bijDelta.pdf")
            self.assertEqual(Path(paths["k"]).name, "tree_kDeficit.pdf")
            path = est.save_checkpoint()
            self.assertEqual(path.name, "organism_8_1.pickle")
            self.assertNotIn(b"GEPRegressorTensor", path.read_bytes())
            resumed = GEPRegressorOrganism(**params, warm_start=True)
            with patch.object(resumed, "_make_unique_initial_population", side_effect=AssertionError):
                resumed.fit_organism(*self.data)
            self.assertEqual(resumed.log.select("gen"), [0, 1, 2])
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                GEPRegressorOrganism(**params, warm_start=True, k_weight=2).fit_organism(*self.data)

    def test_configuration_and_case_validation(self):
        for invalid in (
            dict(organism_fitness_mode="other"), dict(k_weight=-1),
            dict(LOCAL_OPTIMIZER=True), dict(LINEAR_SCALING=True), dict(homeotic=False),
            dict(metric_k="other"), dict(feature_names_bij=("same", "same")),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GEPRegressorOrganism(**{**self.params, **invalid}).fit_organism(*self.data)
        est = GEPRegressorOrganism(**self.params)
        with self.assertRaises(NotFittedError):
            est.get_organism_expressions()
        with self.assertRaisesRegex(ValueError, "same number"):
            est.fit_organism_nsga2(*self.cases[:-1], [self.k])
        self.cases[0][1] = self.x[8:, :1]
        with self.assertRaisesRegex(ValueError, "column counts"):
            est.fit_organism_nsga2(*self.cases)


if __name__ == "__main__":
    unittest.main()
