"""Scalar offline GEP regressor."""
from deap import base, tools
from functools import partial
import pickle
import pathlib, os
import random
from ..core import symbol, entity
from ..tools.toolbox import Toolbox
from ..tools.parser import compile_
from ..algorithms.local_optimizer import local_optimizer
from ..algorithms import basic, copt, linear_scaling
from ..tools import mutation, crossover
from ..support.checkpoints import (
    generation_checkpoint_path,
    latest_generation_checkpoint,
)
from ..support.simplification import parse_population_to_strs
import numpy as np
from sklearn.base import RegressorMixin
from sklearn.utils.validation import check_X_y, _check_sample_weight
from ..tools.functions import _function_map
from .._evaluate import _execute, _plain_evaluate, _evaluate_linear_scaling
from ._base import BaseSymbolic



__all__ = ['GEPRegressorScalar']

class GEPRegressorScalar(BaseSymbolic, RegressorMixin):
    """Offline scalar Gene Expression Programming regressor.

    The scalar regressor discovers a symbolic expression mapping scalar input
    features to a scalar target. It is used for ordinary nondimensional
    symbolic regression and for dimensional scalar regression when the user
    provides dimensional input features directly.

    Parameters are passed as keyword arguments and validated against the public
    defaults in :mod:`gepfoam.default_initialization`. Evolution minimizes
    ``"nmse"`` and ``"nmae"`` directly and minimizes ``-R2`` for ``"r2"``.

    Optional local optimization refines ephemeral constants in single-objective
    scalar models. Optional linear scaling fits an affine correction to each
    candidate expression during evaluation.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault('reporting_path', 'output_scalar/')

        super().__init__(**kwargs)
    
        self._fitness_cls = self._ensure_creator_class("GEPScalarFitnessMin", base.Fitness, weights=(-1,))
        self._fit_cls = self._ensure_creator_class("GEPFitProperty", entity.CandidateProperty)
        self._r2_cls = self._ensure_creator_class("GEPR2Property", entity.CandidateProperty)
        self._r2_p_cls = self._ensure_creator_class("GEPR2PProperty", entity.CandidateProperty)
        self._complexity_cls = self._ensure_creator_class("GEPComplexityProperty", entity.CandidateProperty)
        self._expression_cls = self._ensure_creator_class("GEPExpressionProperty", entity.CandidateProperty)
        if self.LINEAR_SCALING == True:
            self._coef_cls = self._ensure_creator_class("GEPLinearScalingCoef", base.Fitness, weights=(1, 1))
            self._individual_cls = self._ensure_creator_class(
                           "GEPScalarIndividualLinear",
                           entity.Chromosome,
                           fitness=self._fitness_cls,
                           coef=self._coef_cls,
                           fit=self._fit_cls,
                           r2=self._r2_cls,
                           r2_p=self._r2_p_cls,
                           complexity=self._complexity_cls,
                           expression=self._expression_cls)
        else:
            self._individual_cls = self._ensure_creator_class(
                           "GEPScalarIndividual",
                           entity.Chromosome,
                           fitness=self._fitness_cls,
                           fit=self._fit_cls,
                           r2=self._r2_cls,
                           r2_p=self._r2_p_cls,
                           complexity=self._complexity_cls,
                           expression=self._expression_cls)
            
            
    def fit_scalar(self, X, y, sample_weight=None):
        """Fit the scalar GEP regressor.

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            Scalar input features.

        y : array-like, shape = [n_samples]
            Scalar target values.

        sample_weight : array-like, shape = [n_samples], optional
            Weights applied to individual samples.

        Returns
        -------
        self : GEPRegressorScalar
            Fitted estimator.
        """
        self.sample_weight = sample_weight

        seed = self.random_state
        if getattr(self, "verbose", 1) >= 1:
            print(f'seed={seed}')

        np.random.seed(seed)
        random.seed(seed)

        if self.sample_weight is not None:
            self.sample_weight = _check_sample_weight(self.sample_weight, X)

        X, y = check_X_y(X, y, y_numeric=True)
        self._init_metric()

        objectives = self._build_scalar_symbol_objects(X, y)
        self._build_scalar_primitive_set()
        self._register_scalar_functions_and_terminals()
        self._build_scalar_toolbox(X, objectives)
        self._register_scalar_selection(X)
        self._register_scalar_evaluation(X, y)
        self._register_scalar_operators_and_stats()

        if not self.warm_start:
            self._init_scalar_state_fresh()
        else:
            self._load_scalar_state_warm_start()

        self._run_scalar_evolution()
        self._program_alone = self.hof[0]
        self._write_requested_offline_outputs()

        return self

    def _build_scalar_symbol_objects(self, X: np.ndarray, y: np.ndarray):
        """Create scalar features and objective symbols."""
        n_features = X.shape[1]
        if self.feature_names is not None:
            self.features = [symbol.Feature(self.feature_names[i], X[:, i]) for i in range(n_features)]
        else:
            self.features = [symbol.Feature(f'x_{i}', X[:, i]) for i in range(n_features)]
        return [symbol.Objective('y', y)]

    def _build_scalar_primitive_set(self) -> None:
        self.pset = symbol.PrimitiveSet('Main', input_names=[feature.name for feature in self.features], host=False)

    def _register_scalar_functions_and_terminals(self) -> None:
        for function in self.function_set:
            if isinstance(function, str):
                if function not in _function_map:
                    raise ValueError('invalid function name %s found in `function_set`.' % function)
                self.pset.add_function(
                    _function_map[function].func,
                    _function_map[function].arity,
                    _function_map[function].name,
                )
            else:
                raise ValueError('invalid type %s found in `function_set`.' % type(function))
        if not self.pset._functions:
            raise ValueError('No valid functions found in `function_set`.')

        if self.homeotic:
            for function in self.homeotic_function_set:
                if isinstance(function, str):
                    if function not in _function_map:
                        raise ValueError('invalid function name %s found in `function_set`.' % function)
                    self.pset.add_homeotic_function(
                        _function_map[function].func,
                        _function_map[function].arity,
                        _function_map[function].name,
                    )
                else:
                    raise ValueError('invalid type %s found in `homeotic_functions`.' % type(function))
            if not self.pset._homeotic_functions:
                raise ValueError('No valid functions found in `homeotic_functions`.')
            for i in range(self.n_genes):
                self.pset.add_homeotic_terminal(i)

        if self.ephemeral_constant:
            for _ in range(self.n_rnc):
                self.pset.add_ephemeral_terminal(name='enc', gen=self._constant_generator)

    def _build_scalar_toolbox(self, X: np.ndarray, objectives) -> None:
        self.toolbox = Toolbox()
        self.toolbox.register('gene_gen', entity.Gene, pset=self.pset, head_length=self.head_length)

        if self.homeotic:
            self.toolbox.register(
                'homeotic_gen',
                entity.HomeoticGene,
                pset=self.pset,
                head_length=self.head_length_homeotic,
            )
            self.toolbox.register(
                'individual',
                self._individual_cls,
                gene_gen=self.toolbox.gene_gen,
                n_genes=self.n_genes,
                linker=self.toolbox.homeotic_gen,
            )
        elif self.n_genes == 1:
            self.toolbox.register(
                'individual',
                self._individual_cls,
                gene_gen=self.toolbox.gene_gen,
                n_genes=self.n_genes,
                linker=None,
            )
        else:
            self.toolbox.register(
                'individual',
                self._individual_cls,
                gene_gen=self.toolbox.gene_gen,
                n_genes=self.n_genes,
                linker=self.linker,
            )

        self.toolbox.register('population', tools.initRepeat, list, self.toolbox.individual)

        self.toolbox.register('compile', compile_, pset=self.pset)
        self.toolbox.register('parse_to_strs', parse_population_to_strs, pset=self.pset)
        self.toolbox.register(
            'optimizer',
            local_optimizer,
            features=self.features,
            objects=objectives,
            jac='2-point',
            bounds=self.rng_opt_bounds,
            method='trf',
            verbose=max(self.verbose - 1, 0),
        )

    def _register_scalar_selection(self, X: np.ndarray) -> None:
        self.toolbox.register('select', tools.selTournament, tournsize=self.tournament_size)

    def _register_scalar_evaluation(self, X: np.ndarray, y: np.ndarray) -> None:
        self.execute = partial(_execute, TENSOR=self.TENSOR)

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

    def _register_scalar_operators_and_stats(self) -> None:
        # pb=1 means applying uniform mutation to each individual.
        self.toolbox.register('mut_uniform', mutation.mutate_uniform, pset=self.pset, ind_pb=f'{2*self.factor}p')
        self.toolbox.pbs['mut_uniform'] = 1

        self.toolbox.register('mut_invert', mutation.invert, pb=0.1 * self.factor)
        self.toolbox.register('mut_is_transpose', mutation.is_transpose, pb=0.1 * self.factor)
        self.toolbox.register('mut_ris_transpose', mutation.ris_transpose, pb=0.1 * self.factor)
        self.toolbox.register('mut_gene_transpose', mutation.gene_transpose, pb=0.1 * self.factor)

        if self.homeotic:
            self.toolbox.register(
                'mut_uniform_homeotic',
                mutation.mutate_uniform_homeotic,
                pset=self.pset,
                ind_pb=f'{2*self.factor}p',
            )
            self.toolbox.pbs['mut_uniform_homeotic'] = 1

            self.toolbox.register('mut_invert_homeotic', mutation.invert_homeotic, pb=0.1 * self.factor)
            self.toolbox.register('mut_is_transpose_homeotic', mutation.is_transpose_homeotic, pb=0.1 * self.factor)
            self.toolbox.register('mut_ris_transpose_homeotic', mutation.ris_transpose_homeotic, pb=0.1 * self.factor)

        self.toolbox.register('cx_1p', crossover.crossover_one_point, pb=0.3 * self.factor)
        self.toolbox.register('cx_2p', crossover.crossover_two_point, pb=0.2 * self.factor)
        self.toolbox.register('cx_gene', crossover.crossover_gene, pb=0.1 * self.factor)
        self.toolbox.register('mut_ephemeral', mutation.mutate_uniform_ephemeral, ind_pb=f'{1*self.factor}p')
        self.toolbox.pbs['mut_ephemeral'] = 1

        self.stats = tools.Statistics(key=self.stat_key)
        self.stats.register('avg', np.mean)
        self.stats.register('std', np.std)
        self.stats.register('min', np.min)
        self.stats.register('max', np.max)

    def _init_scalar_state_fresh(self) -> None:
        """Initialize a fresh scalar search with distinct expressions."""
        self.pop = self._make_unique_initial_population()
        self.gof = tools.HallOfFame(self.population_size * 2)
        self.hof = tools.HallOfFame(self.population_size)
        self.prior_generations = 0
        self.log = False
        self.previous_records = None

    def _load_scalar_state_warm_start(self, pickle_folder: str | None = None) -> None:
        """Load scalar evolution state from the newest compatible checkpoint."""
        search_specs = []
        if pickle_folder is not None:
            p = pathlib.Path(pickle_folder)
            search_specs.append((p, f"scalar_{self.population_size}_*.pickle"))
        else:
            search_specs.append(
                (self._checkpoint_directory(), f"scalar_{self.population_size}_*.pickle")
            )

        latest = None
        errors = []
        for folder, pattern in search_specs:
            try:
                latest = latest_generation_checkpoint(folder, pattern)
                break
            except ValueError as exc:
                errors.append(str(exc))
        if latest is None:
            raise ValueError("No scalar warm-start checkpoint found. " + " ".join(errors))

        if getattr(self, "verbose", 0) >= 1:
            print(f"Reading {latest.name} from {os.path.abspath(latest.parent)}")
        with open(latest, 'rb') as file:
            previous_est = pickle.load(file)

        if isinstance(previous_est, dict):
            self.pop = previous_est["pop"]
            self.log = previous_est["log"]
            self.gof = previous_est["gof"]
            self.hof = previous_est["hof"]
            self.prior_generations = previous_est["log"][-1]['gen']
            self.previous_records = {
                'convergence_history': previous_est.get('offline_history', []),
                'all_history': previous_est.get('all_history', []),
                'accumulated_history': previous_est.get('offline_accumulated_history', []),
                'candidate_records': previous_est.get('candidate_records', {}),
            }
            return

        raise TypeError("Scalar warm-start checkpoints must contain a dictionary payload.")

    def _run_scalar_evolution(self) -> None:
        """Run scalar evolution based on optimizer/linear scaling switches."""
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
            (
                self.pop,
                self.log,
                self.all_history,
                self.candidate_records,
            ) = basic.gep_simple(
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

    def save_checkpoint(self, checkpoint_dir: str | None = None):
        """Save scalar evolution state for a later ``warm_start=True`` run."""
        if not hasattr(self, "log") or self.log is False:
            raise RuntimeError("Cannot save a checkpoint before fitting the estimator.")

        checkpoint_folder = self._checkpoint_directory(checkpoint_dir)
        os.makedirs(checkpoint_folder, exist_ok=True)
        gen = self.log[-1]['gen']
        path = generation_checkpoint_path(checkpoint_folder, "scalar", self.population_size, gen)
        payload = {
            "estimator_type": "scalar",
            "pop": self.pop,
            "log": self.log,
            "gof": self.gof,
            "hof": self.hof,
            "offline_history": getattr(self, "offline_history", []),
            "all_history": getattr(self, "all_history", []),
            "offline_accumulated_history": getattr(self, "offline_accumulated_history", []),
            "candidate_records": getattr(self, "candidate_records", {}),
        }
        with open(path, "wb") as file:
            pickle.dump(payload, file)
        if getattr(self, "verbose", 0) >= 1:
            print(f"Saved {path}")
        return path
