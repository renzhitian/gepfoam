"""Shared estimator utilities for offline GEP regressors."""

import random
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from deap import creator
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError

from .._evaluate import _evaluation_map
from ..default_initialization import default_params
from ..support.initialization import make_unique_population
from ..support.paths import reporting_file_path, reporting_stage_dir
from ..support.simplification import simplify_for_report
from ..support.visualization import export_expression_tree
from ..support.write_file import (
    plot_offline,
    plot_pareto_front as plot_pareto_front_report,
    write_offline_files,
)
from ..tools.functions import _function_map

try:
    from graphviz.backend.execute import ExecutableNotFound as _GraphvizExecutableNotFound
except ImportError:
    _GRAPHVIZ_EXECUTABLE_ERRORS = ()
else:
    _GRAPHVIZ_EXECUTABLE_ERRORS = (_GraphvizExecutableNotFound,)


@dataclass(frozen=True)
class _UniformConstant:
    """Keep the sampling bounds, not a reference to the estimator, in each gene."""

    low: float
    high: float
    __name__ = "uniform"

    def __call__(self):
        return random.uniform(self.low, self.high)


class BaseSymbolic(BaseEstimator, metaclass=ABCMeta):
    """Shared base class for offline GEP regression estimators.

    This class validates public constructor parameters, stores estimator
    configuration, and provides common utilities for prediction, simplification,
    plotting, and checkpoint/report output. Users should instantiate
    :class:`GEPRegressorScalar`, :class:`GEPRegressorTensor` or
    :class:`GEPRegressorOrganism` directly.
    """

    @abstractmethod
    def __init__(self, **params):
        unknown = set(params).difference(default_params)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise TypeError(f"Unknown public parameter(s): {names}")

        self.params = default_params.copy()
        self.params.update(params)

        for key, value in self.params.items():
            setattr(self, key, value)

    def _gen_rnc(self):
        """Support older checkpoints that stored this bound generator method."""
        return random.uniform(*self.range_gen_rnc)

    @property
    def _constant_generator(self):
        """Return a standalone generator for ephemeral constants."""
        return _UniformConstant(*self.range_gen_rnc)

    def _make_unique_initial_population(self):
        """Draw a fresh population and record the accepted expressions and retry counts."""
        population, self.initial_population_report = make_unique_population(
            self.toolbox,
            self.population_size,
            getattr(self, "initial_population_max_attempts", default_params["initial_population_max_attempts"]),
        )
        return population

    def _init_metric(self) -> None:
        """Validate and store the configured public fitness metric."""
        if self.metric not in _evaluation_map:
            raise ValueError(f"Unsupported metric: {self.metric}")
        self._metric = _evaluation_map[self.metric]

    def _add_function_set(self, *, fn_names, add_method, label: str):
        """Register named primitive functions with a primitive set."""
        for fn in fn_names:
            if not isinstance(fn, str):
                raise TypeError(f"{label}: only str is supported, got {type(fn).__name__}")
            if fn not in _function_map:
                raise ValueError(f"{label}: invalid function '{fn}'")
            f = _function_map[fn]
            add_method(f.func, f.arity, f.name)

    @staticmethod
    def stat_key(ind):
        """Return the DEAP fitness values used by statistics collectors."""
        return ind.fitness.values

    @staticmethod
    def _ensure_creator_class(name, base_cls, **attrs):
        """Return a DEAP creator class compatible with the current base class."""
        if hasattr(creator, name) and not issubclass(getattr(creator, name), base_cls):
            delattr(creator, name)
        if not hasattr(creator, name):
            creator.create(name, base_cls, **attrs)
        return getattr(creator, name)

    def __str__(self):
        """Return the fitted symbolic program as a string when available."""
        if not hasattr(self, "_program_alone"):
            return self.__repr__()
        return self._program_alone.__str__()

    def export_tree(self, ind, path="offline"):
        """Export an offline individual's expression tree.

        Parameters
        ----------
        ind : individual
            Fitted GEP individual to visualize.
        path : {"offline"}, default="offline"
            Reporting stage. Only offline export is part of the public release.

        Returns
        -------
        str or None
            Path to the rendered PDF. If the Graphviz ``dot`` executable is
            unavailable but a DOT source file was created, the DOT path is
            returned instead. If the optional Python ``graphviz`` package is
            unavailable, ``None`` is returned.
        """
        return self._export_tree(ind, path, "tree.pdf")

    def _export_tree(self, ind, path, filename):
        """Render a single chromosome under the requested report filename."""
        if path != "offline":
            raise ValueError("Only offline expression-tree export is supported.")
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")

        rename_labels = {
            "add": "+",
            "subtract": "-",
            "sub": "-",
            "multiply": "*",
            "mul": "*",
            "_protected_div": "/",
        }
        target = reporting_file_path(
            self.reporting_path,
            path,
            filename,
            local_optimizer=self.LOCAL_OPTIMIZER,
            linear_scaling=self.LINEAR_SCALING,
        )

        Path(target).parent.mkdir(parents=True, exist_ok=True)
        try:
            export_expression_tree(ind, label_renaming_map=rename_labels, file=target)
        except ImportError as exc:
            if getattr(self, "verbose", 0) >= 1:
                print(f"Expression tree was not exported because the optional graphviz package is unavailable: {exc}")
            return None
        except Exception as exc:
            if not (_GRAPHVIZ_EXECUTABLE_ERRORS and isinstance(exc, _GRAPHVIZ_EXECUTABLE_ERRORS)):
                raise
            dot_target = str(Path(target).with_suffix(".dot"))
            if not Path(dot_target).is_file():
                raise
            if getattr(self, "verbose", 0) >= 1:
                print(f"Saved expression tree DOT source for {self.simplify(ind)} to {dot_target}")
                print(f"Tree PDF was not rendered because Graphviz 'dot' is unavailable: {exc}")
            return dot_target

        if getattr(self, "verbose", 0) >= 1:
            print(f"Saved expression tree for {self.simplify(ind)} to {target}")
        return target

    def predict(self, ind, X):
        """Evaluate a fitted individual on input samples.

        Parameters
        ----------
        ind : individual
            Fitted GEP individual, typically ``est._program_alone``.
        X : array-like, shape = [n_samples, n_features]
            Input samples. For tensor regression this is the concatenation of
            scalar features and tensor-basis columns used internally by
            :meth:`fit_tensor`.

        Returns
        -------
        array-like
            Predicted values after any configured linear scaling. Constant
            expressions may return a scalar; callers that require a 1D array
            should broadcast scalar outputs explicitly.
        """
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")

        y_pred = self.execute(individual=ind, toolbox=self.toolbox, X=X)
        if self.LINEAR_SCALING:
            a, b = ind.coef.values
            y_pred = a * np.asarray(y_pred) + b

        return y_pred

    def simplify(self, ind):
        """Convert a fitted individual into a simplified SymPy expression.

        Parameters
        ----------
        ind : individual
            Fitted GEP individual.

        Returns
        -------
        sympy.Expr or dict
            Simplified symbolic expression. If linear scaling is active, the
            learned affine scaling is applied. Organisms return both expressions
            keyed by ``bij`` and ``k``.
        """
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")

        return simplify_for_report(ind)

    @property
    def write_files_offline(self):
        """Write offline convergence and history files for the fitted model."""
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")
        self._write_offline_files()

    def _write_offline_files(self):
        """Write offline convergence/history tables for the fitted model."""
        write_offline_files(
            self.number_of_case,
            self.LOCAL_OPTIMIZER,
            self.LINEAR_SCALING,
            self.reporting_path,
            self.log,
            self.all_history,
        )

    @property
    def plot_convergence_history_offline(self):
        """Plot offline convergence history for the fitted model."""
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")
        self._plot_convergence_history()

    def _plot_convergence_history(self):
        """Write the offline convergence plot for the fitted model."""
        plot_offline(
            self.number_of_case,
            self.LOCAL_OPTIMIZER,
            self.LINEAR_SCALING,
            self.reporting_path,
            self.log,
        )

    def _checkpoint_directory(self, checkpoint_dir=None) -> Path:
        """Return the directory used for warm-start checkpoints."""
        if checkpoint_dir is not None:
            return Path(checkpoint_dir)
        configured = getattr(self, "checkpoint_dir", None)
        if configured is not None:
            return Path(configured)
        return reporting_stage_dir(
            self.reporting_path,
            "offline",
            local_optimizer=self.LOCAL_OPTIMIZER,
            linear_scaling=self.LINEAR_SCALING,
        ) / "checkpoints"

    def plot_pareto_front_offline(self, objective_names=None):
        """Write a two-objective Pareto-front plot for an NSGA-II fit.

        Parameters
        ----------
        objective_names : sequence of str, optional
            Names for the two objectives. If omitted, ``self.objective_names``
            is used when present; otherwise generic objective labels are used.

        Returns
        -------
        pathlib.Path or None
            Path to ``pareto_front.png``. ``None`` is returned when the fitted
            model does not have a two-objective Pareto front.
        """
        if not hasattr(self, "_program_alone"):
            raise NotFittedError("GEP estimator is not fitted.")
        if not hasattr(self, "pareto_front") or not hasattr(self, "pop"):
            return None

        names = objective_names
        if names is None:
            names = getattr(self, "objective_names", None)

        target = reporting_file_path(
            self.reporting_path,
            "offline",
            "pareto_front.png",
            local_optimizer=self.LOCAL_OPTIMIZER,
            linear_scaling=self.LINEAR_SCALING,
        )
        out_path = plot_pareto_front_report(
            self.pop,
            self.pareto_front,
            self._program_alone,
            target,
            objective_names=names,
            metric=getattr(self, "_pareto_metric", self.metric),
        )
        if out_path is not None and getattr(self, "verbose", 0) >= 1:
            print(f"Saved Pareto front plot to {out_path}")
        return out_path

    def _write_requested_offline_outputs(self):
        """Write standard offline outputs when ``write_files`` is enabled."""
        if not self.write_files:
            return
        self._write_offline_files()
        self._plot_convergence_history()
        self.plot_pareto_front_offline()
