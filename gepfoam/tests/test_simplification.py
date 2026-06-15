import operator
import unittest
from functools import partial

import sympy as sp

from gepfoam.core import entity, symbol
from gepfoam.support.genotype_archive import serialize_individual
from gepfoam.support.simplification import simplify
from gepfoam.support.visualization import graph
from gepfoam.tools.functions import _function_map
from gepfoam.tools.parser import compile_


class HomeoticGene(list):
    def __init__(self, genome, head_length):
        super().__init__(genome)
        self._head_length = head_length

    @property
    def __name__(self):
        return self.__class__.__name__

    @property
    def kexpression(self):
        return entity.HomeoticGene.kexpression.fget(self)

    @property
    def head_length(self):
        return self._head_length

    @property
    def tail_length(self):
        return len(self) - self.head_length

    @property
    def size(self):
        return len(self.kexpression)

    def __str__(self):
        return entity.HomeoticGene.__str__(self)


class TestSimplification(unittest.TestCase):
    def test_accepts_chromosome_like_deap_individual(self):
        pset = symbol.PrimitiveSet("ReloadedCreatorSmoke", input_names=["x_0"])
        pset.add_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )

        add_primitive = [f for f in pset.functions if f.name == "add"][0]
        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        gene = entity.Gene.from_genome([add_primitive, x0_terminal, x0_terminal], head_length=1)

        class CreatorLikeIndividual(list):
            pass

        ind = CreatorLikeIndividual([gene])
        ind.linker = operator.add

        self.assertEqual(simplify(ind), 2 * sp.Symbol("x_0"))

    def test_visualization_accepts_chromosome_like_deap_individual(self):
        pset = symbol.PrimitiveSet("ReloadedCreatorGraphSmoke", input_names=["x_0"])
        pset.add_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )

        add_primitive = [f for f in pset.functions if f.name == "add"][0]
        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        gene = entity.Gene.from_genome([add_primitive, x0_terminal, x0_terminal], head_length=1)

        class CreatorLikeIndividual(list):
            pass

        ind = CreatorLikeIndividual([gene, gene])
        ind.linker = operator.add

        nodes, edges, labels = graph(ind)

        self.assertIn(0, nodes)
        self.assertIn((0, 1), edges)
        self.assertEqual(labels[0], "add")

    def test_homeotic_like_scalar_linker_is_handled_consistently(self):
        pset = symbol.PrimitiveSet("ReloadedHomeoticSmoke", input_names=["x_0"])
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

        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        homeotic_add = [f for f in pset.homeotic_functions if f.name == "add"][0]
        gene_0 = entity.Gene.from_genome([x0_terminal], head_length=1)
        gene_1 = entity.Gene.from_genome([x0_terminal], head_length=1)
        stale_linker = HomeoticGene(
            [homeotic_add, pset.homeotic_terminals[0], pset.homeotic_terminals[1]],
            head_length=1,
        )

        chrom = entity.Chromosome.from_genes([gene_0, gene_1], linker=stale_linker)

        self.assertEqual(simplify(chrom), 2 * sp.Symbol("x_0"))
        self.assertEqual(compile_(chrom, pset)(3.0), 6.0)
        self.assertNotIn("HomeoticGene", str(chrom))

        nodes, edges, labels = graph(chrom)
        self.assertIn(0, nodes)
        self.assertIn((0, 1), edges)
        self.assertEqual(labels[0], "MainGene")

        record = serialize_individual(chrom)
        self.assertEqual(record["homeotic_gene"]["kind"], "HomeoticGene")

    def test_tensor_simplification_accepts_homeotic_like_linker(self):
        pset = symbol.PrimitiveSet("TensorHomeoticSmoke", input_names=["x_0"])
        pset.add_homeotic_function(
            _function_map["add"].func,
            _function_map["add"].arity,
            _function_map["add"].name,
        )
        pset.add_homeotic_terminal(0)
        pset.add_homeotic_terminal(1)

        hset = symbol.PrimitiveSet("HostHomeoticSmoke", input_names=["T_0"])
        hset.add_p_terminal(0)

        x0_terminal = [t for t in pset.terminals if t.name == "x_0"][0]
        tensor_terminal = [t for t in hset.host_terminals if t.name == "T_0"][0]
        homeotic_add = [f for f in pset.homeotic_functions if f.name == "add"][0]

        def make_plasmid_gene():
            return entity.Gene.from_genome([x0_terminal], head_length=1)

        def make_main_gene():
            p_gene = entity.PGene.from_genome([hset.p_terminals[0]], head_length=1)
            host_gene = entity.HostGene.from_genome([tensor_terminal], head_length=1)
            return entity.MainGene(lambda: p_gene, lambda: host_gene)

        host = entity.HostChromosome(gene_gen=make_main_gene, n_hosts=2)
        stale_linker = HomeoticGene(
            [homeotic_add, pset.homeotic_terminals[0], pset.homeotic_terminals[1]],
            head_length=1,
        )
        tensor_chrom = entity.TensorChromosome(
            gene_gen=make_plasmid_gene,
            n_genes=1,
            host=partial(lambda host_chrom: host_chrom, host),
            linker=stale_linker,
        )

        self.assertEqual(simplify(tensor_chrom), 2 * sp.Symbol("T_0") * sp.Symbol("x_0"))
        nodes, edges, labels = graph(tensor_chrom)
        self.assertIn(0, nodes)
        self.assertEqual(labels[0], "PlasmidGene")


if __name__ == "__main__":
    unittest.main()
