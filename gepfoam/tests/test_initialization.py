"""Regression tests for expression uniqueness and weighted primitive sampling."""

import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gepfoam import GEPRegressorScalar
from gepfoam.core.entity import Organism
from gepfoam.core.symbol import EphemeralTerminal
from gepfoam.support.initialization import make_unique_population
from gepfoam.support.simplification import (
    _simplify_from_strs,
    parse_organism_population_to_strs,
    parse_population_to_strs,
)
from gepfoam.tools._util import _choose_a_head_symbol
from gepfoam.tools.mutation import _choose_p_terminal_for_head, _choose_p_terminal_for_tail
from gepfoam.tools.toolbox import Toolbox


def fixed_draws(draws):
    """Provide deterministic draws while retaining the real expression parser."""
    tb = Toolbox()
    candidates = iter(draws)
    tb.register("population", lambda n: [next(candidates) for _ in range(n)])
    tb.register("parse_to_strs", parse_population_to_strs, pset=SimpleNamespace(input_names=["x"]))
    return tb


class TestUniquePopulation(unittest.TestCase):
    def test_replacements_only_fill_duplicate_slots(self):
        tb = fixed_draws(["x", "add(x, 0)", "2", "mul(1, x)", "x", "3", "4"])
        pop, report = make_unique_population(tb, 4, 3)
        self.assertEqual(pop, ["x", "3", "2", "4"])
        self.assertEqual(report["simplified_expressions"], pop)
        self.assertEqual(report["initial_duplicates"], 2)
        self.assertEqual(report["duplicates_rejected"], 3)
        self.assertEqual(report["replacement_draws"], 3)
        self.assertEqual(report["replacement_rounds"], 2)

    def test_replacement_budget_is_global(self):
        tb = fixed_draws(["x"] * 5)
        with self.assertRaisesRegex(RuntimeError, "2 replacement draws"):
            make_unique_population(tb, 3, 2)
        for budget in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                make_unique_population(tb, 3, budget)
        self.assertEqual(make_unique_population(fixed_draws(["x"]), 1, 0)[0], ["x"])

    def test_pair_identity_uses_both_components_in_order(self):
        first = Organism.from_components("x", "y")
        second = Organism.from_components("x", "add(y, 0)")
        third = Organism.from_components("x", "x")
        extra = Organism.from_components("y", "x")
        tb = fixed_draws([first, second, third, extra])
        x = SimpleNamespace(input_names=["x"])
        y = SimpleNamespace(input_names=["y"])
        tb.register("parse_to_strs", parse_organism_population_to_strs,
                    pset_bij=x, hset_bij=y, pset_k=x, hset_k=y)
        pop, report = make_unique_population(tb, 3, 1)
        self.assertEqual(report["simplified_expressions"], ["(x, y)", "(y, x)", "(x, x)"])
        self.assertIsNot(pop[0], first)

    def test_scaling_uses_identity_before_fit_and_preserves_input_names(self):
        class Model:
            def __str__(self):
                return "add(sin_input, 0)"

        model = Model()
        pset = SimpleNamespace(input_names=["sin_input"])
        for coefficients, expected in (((), "sin_input"), ((2, 3), "2*sin_input + 3")):
            model.coef = SimpleNamespace(values=coefficients)
            codes, symbols = parse_population_to_strs([model], pset)
            self.assertEqual(str(_simplify_from_strs(codes[0], symbols)), expected)


class TestHeadSampling(unittest.TestCase):
    def test_legacy_bound_constant_generator_can_still_be_loaded(self):
        est = GEPRegressorScalar(range_gen_rnc=(1.25, 1.25))
        est.legacy_constant = EphemeralTerminal("enc", est._gen_rnc)
        restored = pickle.loads(pickle.dumps(est))
        restored.legacy_constant.update_value()
        self.assertEqual(restored.legacy_constant.value, 1.25)
        self.assertNotIn(b"GEPRegressorScalar", pickle.dumps(est._constant_generator))

    def test_repetitions_count_towards_function_pool_size(self):
        funcs = ["add", "sub", "add"]
        terminals = ["x", "y"]
        with patch("random.randrange", side_effect=range(5)) as draw:
            values = [_choose_a_head_symbol(funcs, terminals) for _ in range(5)]
        draw.assert_called_with(5)
        self.assertTrue(all(v in funcs for v in values[:3]))
        self.assertTrue(all(v in terminals for v in values[3:]))

    def test_ephemeral_draw_preserves_template(self):
        values = iter([1, 2, 3])
        template = EphemeralTerminal("enc", lambda: next(values))
        first = _choose_a_head_symbol([], [template])
        second = _choose_a_head_symbol([], [template])
        self.assertEqual([template.value, first.value, second.value], [1, 2, 3])

    def test_host_mutation_uses_distinct_head_and_tail_masks(self):
        hset = SimpleNamespace(p_terminals=["p"])
        with patch("random.random", side_effect=[0.49, 0.5, 0.79, 0.8]):
            self.assertEqual(_choose_p_terminal_for_head(hset), "p")
            self.assertIsNone(_choose_p_terminal_for_head(hset))
            self.assertEqual(_choose_p_terminal_for_tail(hset), "p")
            self.assertIsNone(_choose_p_terminal_for_tail(hset))


if __name__ == "__main__":
    unittest.main()
