"""Tensor-basis offline GEP regressor."""
from deap import base, tools
from functools import partial
import random
from ..core import symbol, entity
from ..tools.toolbox import Toolbox
from ..tools.parser import compile_host_homeotic_gene_
from ..algorithms.local_optimizer import local_optimizer
from ..algorithms import linear_scaling, copt
from ..tools import mutation, crossover
from ..support.simplification import parse_population_to_strs
import numpy as np
from sklearn.utils.validation import check_X_y, _check_sample_weight
from ..tools.functions import _function_map
from .._evaluate import _execute, _execute_nsga2, _plain_evaluate, _plain_evaluate_nsga2, _evaluate_linear_scaling
from ._search import _TensorSearch



__all__ = ['GEPRegressorTensor']

class GEPRegressorTensor(_TensorSearch):
    """Offline tensor-basis Gene Expression Programming regressor.

    The tensor regressor discovers scalar coefficient expressions that combine
    scalar input features with tensor-basis columns. It is intended for
    tensor-basis symbolic regression workflows such as tensor-valued closure
    correction discovery from offline data.

    Inputs are provided in two blocks: ``X_scalar`` for scalar invariants or
    features, and ``X_tensor`` for tensor-basis columns. Internally these blocks
    are concatenated for evaluation, while separate primitive sets are used for
    plasmid, host, and homeotic parts of the tensor chromosome.
    """

    _candidate_type = "tensor"

    def __init__(self, **kwargs):
        kwargs.setdefault('reporting_path', 'output_tensor/')
        kwargs.setdefault('TENSOR', True)
        super().__init__(**kwargs)

        n_objectives = max(int(getattr(self, "number_of_case", 1)), 1)
        if not (self.NSGA2 or self.canonical_nsga2):
            n_objectives = 1

        self._fitness_cls = self._ensure_creator_class(
            f"GEPTensorFitnessMin{n_objectives}",
            base.Fitness,
            weights=(-1,) * n_objectives,
        )
        self._fit_cls = self._ensure_creator_class("GEPFitProperty", entity.CandidateProperty)
        self._r2_cls = self._ensure_creator_class("GEPR2Property", entity.CandidateProperty)
        self._r2_m_cls = self._ensure_creator_class("GEPR2MProperty", entity.CandidateProperty)
        self._r2_p_cls = self._ensure_creator_class("GEPR2PProperty", entity.CandidateProperty)
        self._sim_state_cls = self._ensure_creator_class("GEPSimStateProperty", entity.CandidateProperty)
        self._complexity_cls = self._ensure_creator_class("GEPComplexityProperty", entity.CandidateProperty)
        self._expression_cls = self._ensure_creator_class("GEPExpressionProperty", entity.CandidateProperty)
        if self.LINEAR_SCALING == True:
            self._coef_cls = self._ensure_creator_class("GEPLinearScalingCoef", base.Fitness, weights=(1, 1))
            self._individual_cls = self._ensure_creator_class(
                            f"GEPTensorIndividualLinear{n_objectives}",
                            entity.TensorChromosome,
                            fitness=self._fitness_cls,
                            coef=self._coef_cls,
                            fit=self._fit_cls,
                            r2=self._r2_cls,
                            r2_m=self._r2_m_cls,
                            r2_p=self._r2_p_cls,
                            sim_state=self._sim_state_cls,
                            complexity=self._complexity_cls,
                            expression=self._expression_cls)
        else:
            self._individual_cls = self._ensure_creator_class(
                            f"GEPTensorIndividual{n_objectives}",
                            entity.TensorChromosome,
                            fitness=self._fitness_cls,
                            fit=self._fit_cls,
                            r2=self._r2_cls,
                            r2_m=self._r2_m_cls,
                            r2_p=self._r2_p_cls,
                            sim_state=self._sim_state_cls,
                            complexity=self._complexity_cls,
                            expression=self._expression_cls)

            
        
    def fit_tensor(self, X_scalar, X_tensor, y, sample_weight=None):
        """Fit the tensor-basis GEP regressor.

        Parameters
        ----------
        X_scalar : array-like, shape = [n_samples, n_features]
            Scalar invariant or feature matrix.
            
        X_tensor : array-like, shape = [n_samples, n_tensor_basis]
            Tensor-basis matrix aligned row-by-row with ``X_scalar``.

        y : array-like, shape = [n_samples]
            Scalar target values corresponding to the tensor-basis expansion.

        sample_weight : array-like, shape = [n_samples], optional
            Weights applied to individual samples.

        Returns
        -------
        self : GEPRegressorTensor
            Fitted estimator.
        """
        self.sample_weight = sample_weight
        
        self._validate_tensor_fit_config()
        
        # build X and validate
        X = np.concatenate((X_scalar, X_tensor), axis=1)
        seed = self.random_state
        if getattr(self, "verbose", 1) >= 1:
            print(f"seed={seed}")
        np.random.seed(seed)
        random.seed(seed)
        
        if self.sample_weight is not None:
            self.sample_weight = _check_sample_weight(self.sample_weight, X)
        
        X, y = check_X_y(X, y, y_numeric=True)
        self._configure_tensor(X_scalar, X_tensor, y)
        self._register_tensor_evaluation(X, y)
        self._start_search(multi_case=False)
        self._run_tensor_evolution()
        return self._finish_search(multi_case=False)

    def fit_tensor_nsga2(self, Xs_scalar, Xs_tensor, ys):
        """Fit a multi-case tensor-basis model with NSGA-II.
    
        Each case contributes one objective, so the returned fitness is a tuple
        ``(err_case_0, err_case_1, ..., err_case_k)``. Each entry follows the
        selected minimized metric (``NMSE``, ``NMAE``, or ``-R2``).

        Parameters
        ----------
        Xs_scalar : sequence of array-like
            Scalar feature matrices, one per case.
        Xs_tensor : sequence of array-like
            Tensor-basis matrices, one per case.
        ys : sequence of array-like
            Target arrays, one per case.

        Returns
        -------
        self : GEPRegressorTensor
            Fitted estimator with ``pareto_front`` and a representative
            ``_program_alone`` selected from the front.
    
        Notes
        -----
        This is an offline multi-case algorithm. It does not evaluate
        candidates through an external simulation runtime.
        """
        # -----------------------------
        # 0) Validate inputs
        # -----------------------------
        if not isinstance(Xs_scalar, (list, tuple)) or not isinstance(Xs_tensor, (list, tuple)):
            raise TypeError("Xs_scalar and Xs_tensor must be list/tuple of arrays.")
        if not isinstance(ys, (list, tuple)):
            raise TypeError("ys must be list/tuple of arrays.")
        if not (len(Xs_scalar) == len(Xs_tensor) == len(ys)):
            raise ValueError("Xs_scalar, Xs_tensor, ys must have the same number of cases.")
        if len(Xs_scalar) == 0:
            raise ValueError("At least one case is required.")
        if len(Xs_scalar) < 2:
            raise ValueError(
                "fit_tensor_nsga2 requires at least 2 cases. "
                "Use fit_tensor(...) for single-case offline evolution."
            )
        if not (self.NSGA2 or self.canonical_nsga2):
            raise ValueError(
                "fit_tensor_nsga2 requires the estimator to be constructed with "
                "NSGA2=True or canonical_nsga2=True."
            )
        if int(self.number_of_case) != len(ys):
            raise ValueError(
                "fit_tensor_nsga2 requires number_of_case to match the number "
                f"of cases. Got number_of_case={self.number_of_case} and "
                f"{len(ys)} cases."
            )
    
        # Convert Xs to numpy + case-wise concat (keep case-wise structure)
        Xs = []
        for i, (X_s, X_t, y) in enumerate(zip(Xs_scalar, Xs_tensor, ys)):
            X_s = np.asarray(X_s)
            X_t = np.asarray(X_t)
            y_arr = np.asarray(y)
    
            if X_s.shape[0] != X_t.shape[0]:
                raise ValueError(f"Case {i}: X_scalar and X_tensor must have same n_samples.")
            if X_s.shape[0] != y_arr.shape[0]:
                raise ValueError(f"Case {i}: y must have same n_samples as X inputs.")
    
            Xs.append(np.concatenate((X_s, X_t), axis=1))
    
        # -----------------------------
        # 1) Standard tensor-only config checks + seed
        # -----------------------------
        self._validate_tensor_fit_config()
    
        seed = self.random_state
        if getattr(self, "verbose", 1) >= 1:
            print(f"seed={seed}")
        np.random.seed(seed)
        random.seed(seed)
    
        self._configure_tensor(np.asarray(Xs_scalar[0]), np.asarray(Xs_tensor[0]), ys)
        self._register_tensor_evaluation_nsga2(Xs, ys)
        self._start_search(multi_case=True)
        self._run_basic_search(multi_case=True)
        return self._finish_search(multi_case=True)

    def _configure_tensor(self, X_scalar, X_tensor, y, *, component=False):
        """Register a standalone tensor candidate or an unscored organism component."""
        self._init_metric()
        objectives = self._build_tensor_symbol_objects(X_scalar, X_tensor, y)
        self._build_tensor_primitive_sets()
        self._register_tensor_functions_and_terminals()
        if component:
            self._individual_cls = entity.TensorChromosome
        self._build_tensor_toolbox(objectives)
        self._register_tensor_operators_and_stats(component=component)

    def _validate_tensor_fit_config(self) -> None:
        """Tensor-only sanity checks for fit_tensor()."""
        if self.homeotic is not True:
            raise ValueError("fit_tensor requires self.homeotic == True.")
    
        if self.linker is not None:
            if self.n_genes == 1:
                raise ValueError(
                    f"linker must be None when n_genes==1. However, linker=={self.linker}"
                )
        else:
            if self.n_genes != 1:
                raise ValueError("when n_genes != 1, linker must not be None")
    
        if self.LINEAR_SCALING and self.LOCAL_OPTIMIZER and getattr(self, "verbose", 1) >= 1:
            print("Both LINEAR_SCALING and LOCAL_OPTIMIZER are switched on!")
            
    def _build_tensor_symbol_objects(self, X_scalar: np.ndarray, X_tensor: np.ndarray, y: np.ndarray):
        """Create self.features, self.tensors, and objectives for tensor regression."""
        n_tensors = X_tensor.shape[1]
        n_features = X_scalar.shape[1]
    
        # Tensor basis features
        if getattr(self, "tensor_names", None) is not None:
            self.tensors = [symbol.Feature(self.tensor_names[i], X_tensor[:, i]) for i in range(n_tensors)]
        else:
            self.tensors = [symbol.Feature(f"T_{i}", X_tensor[:, i]) for i in range(n_tensors)]
    
        # Scalar invariant features
        if getattr(self, "feature_names", None) is not None:
            self.features = [symbol.Feature(self.feature_names[i], X_scalar[:, i]) for i in range(n_features)]
        else:
            self.features = [symbol.Feature(f"x_{i}", X_scalar[:, i]) for i in range(n_features)]
    
        objectives = [symbol.Objective("y", y)]
        return objectives

    def _build_tensor_primitive_sets(self) -> None:
        """Create plasmid (pset) and host (hset) primitive sets for tensor regression."""
        self.pset = symbol.PrimitiveSet("plasmid", input_names=[f.name for f in self.features], host=False)
        self.hset = symbol.PrimitiveSet("host", input_names=[t.name for t in self.tensors], host=True)
        # Host genes multiply coefficients by basis columns even when the
        # scalar search grammar omits multiplication.
        self.hset.globals["mul"] = np.multiply
        
    def _register_tensor_functions_and_terminals(self) -> None:
        """Register plasmid/host/homeotic functions and terminals for tensor regression."""
        # plasmid functions
        for fn in self.function_set:
            if not isinstance(fn, str):
                raise TypeError(f"Invalid type {type(fn)} in `function_set` (only str supported).")
            if fn not in _function_map:
                raise ValueError(f"invalid function name {fn} found in `function_set`.")
            f = _function_map[fn]
            self.pset.add_function(f.func, f.arity, f.name)
        if not self.pset._functions:
            raise ValueError("No valid functions found in `function_set`.")
    
        # host functions
        for fn in self.host_function_set:
            if not isinstance(fn, str):
                raise TypeError(f"Invalid type {type(fn)} in `host_function_set` (only str supported).")
            if fn not in _function_map:
                raise ValueError(f"invalid function name {fn} found in `host_function_set`.")
            f = _function_map[fn]
            self.hset.add_host_function(f.func, f.arity, f.name)
        if not self.hset._host_functions:
            raise ValueError("No valid functions found in `host_function_set`.")
    
        # homeotic functions (on pset)
        for fn in self.homeotic_function_set:
            if not isinstance(fn, str):
                raise TypeError(f"Invalid type {type(fn)} in `homeotic_function_set` (only str supported).")
            if fn not in _function_map:
                raise ValueError(f"invalid function name {fn} found in `homeotic_function_set`.")
            f = _function_map[fn]
            self.pset.add_homeotic_function(f.func, f.arity, f.name)
        if not self.pset._homeotic_functions:
            raise ValueError("No valid functions found in `homeotic_function_set`.")
    
        # terminals
        for i in range(self.n_genes_host):  # host gene terminals in plasmid set
            self.pset.add_homeotic_terminal(i)
        for i in range(self.n_genes):       # plasmid gene terminals in host set
            self.hset.add_p_terminal(i)
    
        # ephemeral constants (ENC / RNC)
        if self.ephemeral_constant:
            for _ in range(self.n_rnc):
                self.pset.add_ephemeral_terminal(name="enc", gen=self._constant_generator)

    def _build_tensor_toolbox(self, objectives) -> None:
        """Register generators, compilation helpers, and optimizer hooks."""
        self.toolbox = Toolbox()
    
        # gene generators
        self.toolbox.register("gene_gen", entity.Gene, pset=self.pset, head_length=self.head_length)
        self.toolbox.register("p_gen", entity.PGene, hset=self.hset, head_length=self.head_length_host)
        self.toolbox.register("host_gen", entity.HostGene, hset=self.hset, head_length=self.head_length_host)
    
        self.toolbox.register(
            "Main_gene",
            entity.MainGene,
            p_gene_gen=self.toolbox.p_gen,
            host_gene_gen=self.toolbox.host_gen,
        )
    
        self.toolbox.register(
            "Host",
            entity.HostChromosome,
            gene_gen=self.toolbox.Main_gene,
            n_hosts=self.n_genes_host,
        )
    
        self.toolbox.register(
            "homeotic_gen",
            entity.HomeoticGene,
            pset=self.pset,
            head_length=self.head_length_homeotic,
        )
    
        # individuals
        if self.n_genes_host == 1:
            self.toolbox.register(
                "individual",
                self._individual_cls,
                gene_gen=self.toolbox.gene_gen,
                n_genes=self.n_genes,
                host=self.toolbox.Host,
                linker=None,
            )
        else:
            self.toolbox.register(
                "individual",
                self._individual_cls,
                gene_gen=self.toolbox.gene_gen,
                n_genes=self.n_genes,
                host=self.toolbox.Host,
                linker=self.toolbox.homeotic_gen,
            )
    
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
    
        # compile + simplify helpers
        self.toolbox.register("compile", compile_host_homeotic_gene_, pset=self.pset, hset=self.hset)
        self.toolbox.register("parse_to_strs", parse_population_to_strs, pset=self.pset, hset=self.hset)
    
        # local optimizer
        self.toolbox.register(
            "optimizer",
            local_optimizer,
            features=self.features + self.tensors,
            objects=objectives,
            jac="2-point",
            bounds=self.rng_opt_bounds,
            method="trf",
            verbose=max(getattr(self, "verbose", 1) - 1, 0),
        )
        
        
    
    def _register_tensor_evaluation(self, X: np.ndarray, y: np.ndarray) -> None:
        """Attach execution + evaluation function for tensor regression."""
        self.execute = partial(_execute, TENSOR=self.TENSOR)
        self.toolbox.register("pred", _execute, TENSOR=self.TENSOR)
    
        if self.LINEAR_SCALING:
            self.evaluate = partial(
                _evaluate_linear_scaling,
                toolbox=self.toolbox,
                X=X,
                y=y,
                metric=self._metric,
                TENSOR=self.TENSOR,
                sample_weight=self.sample_weight,
            )
        else:
            self.evaluate = partial(
                _plain_evaluate,
                toolbox=self.toolbox,
                X=X,
                y=y,
                metric=self._metric,
                sample_weight=self.sample_weight,
            )

    def _register_tensor_evaluation_nsga2(self, Xs: np.ndarray, ys: np.ndarray) -> None:
        """Attach execution and evaluation functions for multi-case NSGA-II."""
        self.execute = partial(_execute_nsga2)
        self.toolbox.register("pred", _execute_nsga2)
        self.evaluate = partial(
            _plain_evaluate_nsga2,
            toolbox=self.toolbox,
            Xs=Xs,
            ys=ys,
            metric=self._metric,
        )

    def _register_tensor_operators_and_stats(self, *, component=False) -> None:
        """Register mutations, crossovers, ephemeral mutation and statistics."""
        # plasmid mutations
        self.toolbox.register("mut_uniform", mutation.mutate_uniform, pset=self.pset, ind_pb=f"{2*self.factor}p")
        self.toolbox.pbs["mut_uniform"] = 1
    
        self.toolbox.register("mut_invert", mutation.invert, pb=0.1 * self.factor)
        self.toolbox.register("mut_is_transpose", mutation.is_transpose, pb=0.1 * self.factor)
        self.toolbox.register("mut_ris_transpose", mutation.ris_transpose, pb=0.1 * self.factor)
        self.toolbox.register("mut_gene_transpose", mutation.gene_transpose, pb=0.1 * self.factor)
    
        # host mutations
        self.toolbox.register("mut_uniform_host", mutation.mutate_uniform_host, hset=self.hset, ind_pb=f"{2*self.factor}p")
        self.toolbox.pbs["mut_uniform_host"] = 1
    
        self.toolbox.register("mut_invert_host", mutation.invert_host, pb=0.1 * self.factor)
        self.toolbox.register("mut_is_transpose_host", mutation.is_transpose_host, pb=0.1 * self.factor)
        self.toolbox.register("mut_ris_transpose_host", mutation.ris_transpose_host, pb=0.1 * self.factor)
        self.toolbox.register("mut_host_transpose", mutation.host_transpose, pb=0.1 * self.factor)
    
        # A coupled operator handles each branch's optional linker separately.
        if self.homeotic and (self.n_genes_host > 1 or component):
            self.toolbox.register("mut_uniform_homeotic", mutation.mutate_uniform_homeotic, pset=self.pset, ind_pb=f"{2*self.factor}p")
            self.toolbox.pbs["mut_uniform_homeotic"] = 1
    
            self.toolbox.register("mut_invert_homeotic", mutation.invert_homeotic, pb=0.1 * self.factor)
            self.toolbox.register("mut_is_transpose_homeotic", mutation.is_transpose_homeotic, pb=0.1 * self.factor)
            self.toolbox.register("mut_ris_transpose_homeotic", mutation.ris_transpose_homeotic, pb=0.1 * self.factor)
    
        # crossovers
        self.toolbox.register("cx_1p", crossover.crossover_one_point, pb=0.3 * self.factor)
        self.toolbox.register("cx_2p", crossover.crossover_two_point, pb=0.2 * self.factor)
        self.toolbox.register("cx_gene", crossover.crossover_gene, pb=0.1 * self.factor)
    
        self.toolbox.register("cx_1p_host", crossover.crossover_one_point_host, pb=0.3 * self.factor)
        self.toolbox.register("cx_2p_host", crossover.crossover_two_point_host, pb=0.2 * self.factor)
        self.toolbox.register("cx_host", crossover.crossover_host, pb=0.1 * self.factor)
    
        # ephemeral mutation
        self.toolbox.register("mut_ephemeral", mutation.mutate_uniform_ephemeral, ind_pb=f"{1*self.factor}p")
        self.toolbox.pbs["mut_ephemeral"] = 1
    
        # stats
        self.stats = tools.Statistics(key=self.stat_key)
        self.stats.register("avg", np.mean, axis=0)
        # self.stats.register("std", np.std, axis=0)
        self.stats.register("min", np.min, axis=0)
        # self.stats.register("max", np.max, axis=0)

    def _run_tensor_evolution(self) -> None:
        """Run the tensor evolution loop based on optimizer/linear scaling switches."""
        if self.LOCAL_OPTIMIZER and self.LINEAR_SCALING:
            (
                self.pop,
                self.log,
                self.offline_history,
                self.all_history,
                self.offline_accumulated_history,
                self.candidate_records,
            ) = copt.gep_local_optimize_linear_scaling(
                self.prior_generations,
                self.log,
                self.pop,
                self.toolbox,
                self.evaluate,
                n_generations=self.generations,
                n_elites=1,
                stats=self.stats,
                generation_of_fame=self.gof,
                hall_of_fame=self.hof,
                stop_cri=self.stopping_criteria,
                write_files=self.write_files,
                opt_period=self.opt_period,
                opt_selector=self.opt_selector,
                previous_records=self.previous_records,
                verbose=self.verbose,
            )
    
        elif self.LOCAL_OPTIMIZER:
            (
                self.pop,
                self.log,
                self.offline_history,
                self.all_history,
                self.offline_accumulated_history,
                self.candidate_records,
            ) = copt.gep_local_optimize(
                self.prior_generations,
                self.log,
                self.pop,
                self.toolbox,
                self.evaluate,
                n_generations=self.generations,
                n_elites=1,
                stats=self.stats,
                generation_of_fame=self.gof,
                hall_of_fame=self.hof,
                stop_cri=self.stopping_criteria,
                write_files=self.write_files,
                opt_period=self.opt_period,
                opt_selector=self.opt_selector,
                previous_records=self.previous_records,
                verbose=self.verbose,
            )
    
        elif self.LINEAR_SCALING:
            (
                self.pop,
                self.log,
                self.offline_history,
                self.all_history,
                self.offline_accumulated_history,
                self.candidate_records,
            ) = linear_scaling.gep_linear_scaling(
                self.prior_generations,
                self.log,
                self.pop,
                self.toolbox,
                self.evaluate,
                n_generations=self.generations,
                n_elites=1,
                stats=self.stats,
                generation_of_fame=self.gof,
                hall_of_fame=self.hof,
                stop_cri=self.stopping_criteria,
                write_files=self.write_files,
                previous_records=self.previous_records,
                verbose=self.verbose,
            )
    
        else:
            self._run_basic_search()
