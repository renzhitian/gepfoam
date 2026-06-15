import unittest

import numpy as np
from deap import base, creator, tools

from gepfoam.algorithms.basic import gep_simple_nsga2
from gepfoam.tools.toolbox import Toolbox


class TestNSGA2Logging(unittest.TestCase):
    def test_header_contains_per_objective_columns_side_by_side(self):
        if not hasattr(creator, "FitnessMin2ObjTest"):
            creator.create("FitnessMin2ObjTest", base.Fitness, weights=(-1.0, -1.0))
        if not hasattr(creator, "Individual2ObjTest"):
            creator.create("Individual2ObjTest", list, fitness=creator.FitnessMin2ObjTest)

        pop = [creator.Individual2ObjTest([i]) for i in range(6)]

        def evaluate(ind):
            x = ind[0]
            return (float((x - 2) ** 2), float((x + 1) ** 2))

        tb = Toolbox()
        tb.register("select", tools.selNSGA2, k=len(pop))
        gof = tools.HallOfFame(len(pop))
        stats = tools.Statistics(key=lambda ind: ind.fitness.values)
        stats.register("avg", np.mean, axis=0)
        stats.register("std", np.std, axis=0)
        stats.register("min", np.min, axis=0)
        stats.register("max", np.max, axis=0)

        _, logbook, _, _ = gep_simple_nsga2(
            prior_generations=0,
            log=False,
            population=pop,
            toolbox=tb,
            evaluate=evaluate,
            n_generations=0,
            stats=stats,
            generation_of_fame=gof,
            number_of_case=2,
            verbose=0,
        )

        header = list(logbook.header)
        self.assertIn("min_0", header)
        self.assertIn("min_1", header)
        self.assertIn("avg_0", header)
        self.assertIn("avg_1", header)

        # side-by-side ordering by metric
        self.assertLess(header.index("avg_0"), header.index("avg_1"))
        self.assertLess(header.index("std_0"), header.index("std_1"))
        self.assertLess(header.index("min_0"), header.index("min_1"))
        self.assertLess(header.index("max_0"), header.index("max_1"))


if __name__ == "__main__":
    unittest.main()
