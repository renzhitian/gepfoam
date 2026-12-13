"""Coupled offline regression with two tensor chromosomes per individual."""

import random
from keyword import iskeyword
from numbers import Real

import numpy as np
from deap import base, tools
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import _check_sample_weight, check_X_y

from ..core.entity import Organism
from ..support.simplification import parse_organism_population_to_strs
from ..tools.toolbox import Toolbox
from ._search import _TensorSearch
from ._tensor import GEPRegressorTensor


_COMPONENT_PARAMS = (
    "n_genes", "n_genes_host", "head_length", "head_length_host",
    "head_length_homeotic", "n_rnc", "function_set", "host_function_set",
    "homeotic_function_set", "feature_names", "tensor_names", "metric",
)


def _vary_pair(bij_op, k_op, *individuals):
    """Apply one in-place mutation or crossover to both sets of chromosomes."""
    if bij_op is not None:
        bij_op(*(ind.bij for ind in individuals))
    if k_op is not None:
        k_op(*(ind.k for ind in individuals))
    return individuals


class GEPRegressorOrganism(_TensorSearch):
    """Evolve two tensor-basis expressions as a single offline model.

    Each candidate contains a ``bij`` and a ``k`` chromosome. Each branch has
    its own data, primitive sets and metric. Append ``_bij`` or ``_k`` to a
    shared setting such as ``metric``, ``feature_names``, ``tensor_names``,
    the function sets, gene counts, head lengths or ``n_rnc`` to override it.

    For each case, ``organism_fitness_mode="weighted_sum"`` minimizes
    ``bij_weight * fitness_bij + k_weight * fitness_k`` (both weights default
    to one). Modes ``"mean"`` and ``"max"`` use the unweighted average and
    the worse of the two minimized scores, respectively.
    """

    _candidate_type = "organism"
    _pareto_metric = "combined"

    def __init__(self, *, organism_fitness_mode="weighted_sum", bij_weight=1.0,
                 k_weight=1.0, **kwargs):
        self.organism_fitness_mode = organism_fitness_mode
        self.bij_weight = bij_weight
        self.k_weight = k_weight
        kwargs.setdefault("reporting_path", "output_organism/")
        kwargs.setdefault("TENSOR", True)
        kwargs.setdefault("homeotic", True)
        overrides = {
            f"{param}_{name}": kwargs.pop(f"{param}_{name}", None)
            for name in ("bij", "k") for param in _COMPONENT_PARAMS
        }
        super().__init__(**kwargs)
        for key, value in overrides.items():
            shared = key.rsplit("_", 1)[0]
            if value is None:
                value = getattr(self, shared)
            if value is None and shared in ("host_function_set", "homeotic_function_set"):
                value = ("add", "sub", "add")
            setattr(self, key, value)

    def fit_organism(self, X_bij_scalar, X_bij_tensor, y_bij, X_k_scalar, X_k_tensor, y_k,
                     *, sample_weight_bij=None, sample_weight_k=None):
        """Fit one case, with optional per-row weights for each branch.

        Supply two triples of scalar feature matrices, basis matrices and
        target vectors. Rows must align within each triple. The two triples
        may have different sample counts and numbers of columns.
        """
        return self._fit(
            [(X_bij_scalar, X_bij_tensor, y_bij)],
            [(X_k_scalar, X_k_tensor, y_k)],
            sample_weight_bij, sample_weight_k,
        )

    def fit_organism_nsga2(self, Xs_bij_scalar, Xs_bij_tensor, ys_bij,
                           Xs_k_scalar, Xs_k_tensor, ys_k):
        """Fit two or more cases with one joint NSGA-II objective per case.

        Each argument is a list or tuple of arrays in the same case order.
        Within each branch, the column ordering must be identical across cases.
        Set ``canonical_nsga2=True`` for parent-plus-offspring selection.
        """
        inputs = (Xs_bij_scalar, Xs_bij_tensor, ys_bij, Xs_k_scalar, Xs_k_tensor, ys_k)
        if not all(isinstance(values, (list, tuple)) for values in inputs):
            raise TypeError("All six inputs must be lists or tuples of cases.")
        if len({len(values) for values in inputs}) != 1 or len(ys_bij) < 2:
            raise ValueError("Provide the same number of cases (at least 2) for all six inputs.")
        return self._fit(list(zip(*inputs[:3])), list(zip(*inputs[3:])))

    def _fit(self, bij_cases, k_cases, sample_weight_bij=None, sample_weight_k=None):
        """Configure separate branch evaluators and evolve the paired population."""
        if not self.homeotic or not self.TENSOR:
            raise ValueError("Coupled regression requires homeotic=True and TENSOR=True.")
        if self.LOCAL_OPTIMIZER or self.LINEAR_SCALING:
            raise ValueError("Coupled regression does not support LOCAL_OPTIMIZER or LINEAR_SCALING.")
        if self.organism_fitness_mode not in ("weighted_sum", "mean", "max"):
            raise ValueError("organism_fitness_mode must be 'weighted_sum', 'mean' or 'max'.")
        if self.organism_fitness_mode == "weighted_sum":
            weights = (self.bij_weight, self.k_weight)
            if not all(isinstance(w, Real) and np.isfinite(w) and w >= 0 for w in weights) or not any(weights):
                raise ValueError("Use finite, nonnegative branch weights with at least one positive weight.")

        self.number_of_case = len(bij_cases)
        multi_case = self.number_of_case > 1
        if self.verbose:
            print(f"seed={self.random_state}")
        np.random.seed(self.random_state)
        random.seed(self.random_state)
        bij = self._build_component("bij", bij_cases, sample_weight_bij)
        k = self._build_component("k", k_cases, sample_weight_k)
        self.toolbox_bij, self.toolbox_k = bij.toolbox, k.toolbox
        self.evaluate_bij, self.evaluate_k = bij.evaluate, k.evaluate
        self._build_toolbox(bij, k)
        self._search_config = (
            self.number_of_case, self.organism_fitness_mode, self.bij_weight, self.k_weight,
            self.ephemeral_constant, tuple(self.range_gen_rnc),
            *[tuple(getattr(branch, param) for param in _COMPONENT_PARAMS) for branch in (bij, k)],
        )
        self._start_search(multi_case=multi_case)
        self._run_basic_search(multi_case=multi_case)
        return self._finish_search(multi_case=multi_case)

    def _build_component(self, name, cases, sample_weight):
        """Build one unscored tensor chromosome generator and its case evaluator."""
        matrices, targets = [], []
        for i, (scalar, basis, y) in enumerate(cases):
            scalar, basis = np.asarray(scalar), np.asarray(basis)
            if scalar.ndim != 2 or basis.ndim != 2 or not scalar.shape[1] or not basis.shape[1]:
                raise ValueError(f"{name} case {i}: expected two nonempty 2D matrices.")
            if scalar.shape[0] != basis.shape[0]:
                raise ValueError(f"{name} case {i}: scalar and basis rows must align.")
            widths = scalar.shape[1], basis.shape[1]
            if i == 0:
                first_scalar, first_basis, first_widths = scalar, basis, widths
            elif widths != first_widths:
                raise ValueError(f"{name} case {i}: column counts differ from the first case.")
            X, y = check_X_y(np.column_stack((scalar, basis)), y, y_numeric=True)
            matrices.append(X)
            targets.append(y)

        options = self.params.copy()
        options.update({param: getattr(self, f"{param}_{name}") for param in _COMPONENT_PARAMS})
        for key, prefix, width in zip(("feature_names", "tensor_names"), (f"{name}_x", f"T_{name}"), first_widths):
            if options[key] is None:
                options[key] = [f"{prefix}_{i}" for i in range(width)]
            if len(options[key]) != width:
                raise ValueError(f"{key}_{name} must contain {width} names.")
            options[key] = tuple(options[key])
        names = options["feature_names"] + options["tensor_names"]
        if len(set(names)) != len(names) or any(not s.isidentifier() or iskeyword(s) for s in names):
            raise ValueError(f"{name} input names must be distinct Python identifiers.")

        branch = GEPRegressorTensor(**options)
        branch._configure_tensor(first_scalar, first_basis, targets[0], component=True)
        if len(cases) == 1:
            branch.sample_weight = None
            if sample_weight is not None:
                branch.sample_weight = _check_sample_weight(sample_weight, matrices[0])
            branch._register_tensor_evaluation(matrices[0], targets[0])
        else:
            branch._register_tensor_evaluation_nsga2(matrices, targets)
        return branch

    def _build_toolbox(self, bij, k):
        """Attach fitness only to the pair and share each operator probability."""
        n = self.number_of_case
        fitness = self._ensure_creator_class(f"GEPOrganismFitnessMin{n}", base.Fitness, weights=(-1,) * n)
        individual = self._ensure_creator_class(f"GEPOrganismIndividual{n}", Organism, fitness=fitness)
        self.toolbox = Toolbox()
        self.toolbox.register("individual", individual, bij_gen=bij.toolbox.individual, k_gen=k.toolbox.individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register(
            "parse_to_strs", parse_organism_population_to_strs,
            pset_bij=bij.pset, hset_bij=bij.hset, pset_k=k.pset, hset_k=k.hset,
        )
        for name, probability in bij.toolbox.pbs.items():
            ops = [
                None if name.endswith("_homeotic") and branch.n_genes_host == 1
                else getattr(branch.toolbox, name)
                for branch in (bij, k)
            ]
            self.toolbox.register(name, _vary_pair, *ops, pb=probability)
        self.stats = bij.stats

    def evaluate(self, individual):
        """Combine minimized branch scores independently for each case."""
        values = zip(self.evaluate_bij(individual.bij), self.evaluate_k(individual.k))
        if self.organism_fitness_mode == "mean":
            return tuple(0.5 * (b + k) for b, k in values)
        if self.organism_fitness_mode == "max":
            return tuple(max(b, k) for b, k in values)
        return tuple(self.bij_weight * b + self.k_weight * k for b, k in values)

    def _selected(self, individual):
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEPRegressorOrganism is not fitted.")
        return self._program_alone if individual is None else individual

    def get_organism_expressions(self, individual=None):
        """Return the raw bij and k expressions, defaulting to the selected pair."""
        return self._selected(individual).expressions

    def organism_to_str(self, individual=None):
        """Format both expressions as one named pair."""
        return str(self._selected(individual))

    def predict_organism(self, individual, X_bij, X_k):
        """Predict both targets using scalar columns followed by basis columns."""
        pair = self._selected(individual)
        return {
            "bij": self.toolbox_bij.compile(pair.bij)(*np.asarray(X_bij).T),
            "k": self.toolbox_k.compile(pair.k)(*np.asarray(X_k).T),
        }

    def predict(self, ind, X):
        """Predict from a pair of combined input matrices, ordered as bij, k."""
        X_bij, X_k = X
        return self.predict_organism(ind, X_bij, X_k)

    def export_tree(self, ind=None, path="offline"):
        """Export separate bij and k trees and return the two named paths."""
        pair = self._selected(ind)
        return {
            "bij": self._export_tree(pair.bij, path, "tree_bijDelta.pdf"),
            "k": self._export_tree(pair.k, path, "tree_kDeficit.pdf"),
        }
