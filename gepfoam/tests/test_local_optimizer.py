import unittest

import numpy as np

from gepfoam import GEPRegressorTensor
from gepfoam.algorithms.local_optimizer import local_optimizer
from gepfoam.core import entity, symbol
from gepfoam.core.symbol import EphemeralTerminal
from gepfoam.tools.functions import _function_map


class TestLocalOptimizer(unittest.TestCase):
    def test_single_gene_ephemeral_is_updated(self):
        pset = symbol.PrimitiveSet("MainSmoke", input_names=["x_0"])
        pset.add_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )
        pset.add_ephemeral_terminal("enc", lambda: 0.0)

        add_primitive = [f for f in pset.functions if f.name == "add"][0]
        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        enc_terminal = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)][0]

        gene = entity.Gene.from_genome([add_primitive, x0_terminal, enc_terminal], head_length=1)
        chrom = entity.Chromosome.from_genes([gene], linker=None)

        x = np.linspace(-1.0, 1.0, 21)
        y = x + 3.0
        features = [symbol.Feature("x_0", x)]
        objectives = [symbol.Objective("y", y)]

        before = None
        for node in chrom[0]:
            if isinstance(node, EphemeralTerminal):
                before = float(node.value)
                break
        self.assertIsNotNone(before)

        optimized = local_optimizer(chrom, features=features, objects=objectives, verbose=0)

        after = None
        for node in optimized[0]:
            if isinstance(node, EphemeralTerminal):
                after = float(node.value)
                break
        self.assertIsNotNone(after)
        self.assertGreater(abs(after - before), 1e-8)

    def test_constant_expression_is_optimized(self):
        pset = symbol.PrimitiveSet("ConstantSmoke", input_names=[])
        pset.add_ephemeral_terminal("enc", lambda: 0.0)
        enc_terminal = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)][0]

        gene = entity.Gene.from_genome([enc_terminal], head_length=1)
        chrom = entity.Chromosome.from_genes([gene], linker=None)

        y = np.full(12, 2.5)
        optimized = local_optimizer(
            chrom,
            features=[],
            objects=[symbol.Objective("y", y)],
            verbose=0,
        )

        self.assertAlmostEqual(float(optimized[0][0].value), 2.5, places=6)

    def test_two_constants_are_written_back_in_correct_order(self):
        pset = symbol.PrimitiveSet("TwoConstantSmoke", input_names=["x_0"])
        for name in ("add", "mul"):
            pset.add_function(
                _function_map[name].func,
                _function_map[name].arity,
                _function_map[name].name,
            )
        pset.add_ephemeral_terminal("a", lambda: 0.0)
        pset.add_ephemeral_terminal("b", lambda: 0.0)

        add_primitive = [f for f in pset.functions if f.name == "add"][0]
        mul_primitive = [f for f in pset.functions if f.name == "mul"][0]
        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        constants = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)]

        gene = entity.Gene.from_genome(
            [add_primitive, mul_primitive, constants[1], constants[0], x0_terminal],
            head_length=2,
        )
        chrom = entity.Chromosome.from_genes([gene], linker=None)

        x = np.linspace(-1.0, 1.0, 31)
        y = 2.0 * x + 3.0
        optimized = local_optimizer(
            chrom,
            features=[symbol.Feature("x_0", x)],
            objects=[symbol.Objective("y", y)],
            verbose=0,
        )

        values = [float(node.value) for node in optimized[0] if isinstance(node, EphemeralTerminal)]
        self.assertAlmostEqual(values[0], 3.0, places=6)
        self.assertAlmostEqual(values[1], 2.0, places=6)

    def test_initial_constants_are_clipped_to_optimizer_bounds(self):
        pset = symbol.PrimitiveSet("BoundedConstantSmoke", input_names=[])
        pset.add_ephemeral_terminal("enc", lambda: 100.0)
        enc_terminal = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)][0]

        gene = entity.Gene.from_genome([enc_terminal], head_length=1)
        chrom = entity.Chromosome.from_genes([gene], linker=None)

        y = np.full(12, 2.5)
        optimized = local_optimizer(
            chrom,
            features=[],
            objects=[symbol.Objective("y", y)],
            bounds=(-5.0, 5.0),
            verbose=0,
        )

        self.assertAlmostEqual(float(optimized[0][0].value), 2.5, places=6)

    def test_creator_like_homeotic_scalar_individual_is_optimized(self):
        class CreatorLikeScalarIndividual(list):
            pass

        pset = symbol.PrimitiveSet("CreatorLikeHomeoticSmoke", input_names=["x_0"])
        pset.add_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )
        pset.add_homeotic_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )
        pset.add_homeotic_terminal(0)
        pset.add_homeotic_terminal(1)
        pset.add_ephemeral_terminal("a", lambda: 0.0)
        pset.add_ephemeral_terminal("b", lambda: 0.0)

        add_primitive = [f for f in pset.functions if f.name == "add"][0]
        homeotic_add = [f for f in pset.homeotic_functions if f.name == "add"][0]
        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        constants = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)]

        gene_0 = entity.Gene.from_genome(
            [add_primitive, x0_terminal, constants[0]],
            head_length=1,
        )
        gene_1 = entity.Gene.from_genome([constants[1]], head_length=1)
        homeotic_linker = entity.HomeoticGene.from_genome(
            [homeotic_add, pset.homeotic_terminals[0], pset.homeotic_terminals[1]],
            head_length=1,
            n_genes=2,
        )

        individual = CreatorLikeScalarIndividual([gene_0, gene_1])
        individual.linker = homeotic_linker

        x = np.linspace(-1.0, 1.0, 31)
        y = x + 3.0
        optimized = local_optimizer(
            individual,
            features=[symbol.Feature("x_0", x)],
            objects=[symbol.Objective("y", y)],
            verbose=0,
        )

        optimized_constants = [
            float(node.value)
            for gene in optimized
            for node in gene
            if isinstance(node, EphemeralTerminal)
        ]
        self.assertAlmostEqual(sum(optimized_constants), 3.0, places=6)

    def test_requires_exactly_one_objective(self):
        pset = symbol.PrimitiveSet("BadObjectiveSmoke", input_names=[])
        pset.add_ephemeral_terminal("enc", lambda: 0.0)
        enc_terminal = [t for t in pset.terminals if isinstance(t, EphemeralTerminal)][0]
        gene = entity.Gene.from_genome([enc_terminal], head_length=1)
        chrom = entity.Chromosome.from_genes([gene], linker=None)

        with self.assertRaises(ValueError):
            local_optimizer(chrom, features=[], objects=[])

    def test_tensor_single_objective_local_optimizer_runs_once_per_generation(self):
        rng = np.random.default_rng(1)
        X_scalar = rng.normal(size=(30, 2))
        X_tensor = rng.normal(size=(30, 2))
        y = 0.5 * X_tensor[:, 0] - 0.2 * X_tensor[:, 1] + 0.1 * X_scalar[:, 0]

        est = GEPRegressorTensor(
            generations=1,
            population_size=8,
            opt_period=1,
            opt_selector=2,
            LOCAL_OPTIMIZER=True,
            LINEAR_SCALING=False,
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

        generations = [record["gen"] for record in est.log]
        self.assertEqual(generations, [0, 1])
        self.assertGreater(len(est.hof), 0)


if __name__ == "__main__":
    unittest.main()
