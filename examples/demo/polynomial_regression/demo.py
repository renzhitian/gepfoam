"""Synthetic polynomial regression demo for the public estimator API.

This example uses a conventional two-gene scalar chromosome, local optimization
of ephemeral constants, and linear scaling. When both optimization switches are
enabled, selected individuals first have their constants locally refined and
are then re-evaluated with a fitted affine wrapper ``a * expression + b``.

The run starts from a fresh population. Optional checkpoint saving is left as a
commented line in ``run_gep`` so the default demo output focuses on the offline
reporting folders.
"""

from __future__ import annotations

import operator
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gepfoam import GEPRegressorScalar


def make_data(seed: int = 42, n_samples: int = 400):
    """Create a deterministic two-feature polynomial regression dataset."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    y = 0.567 * X[:, 0] / 1.5**2 - 1.68 * X[:, 1] ** 2 + 2.334 * X[:, 1] - 5.689
    return train_test_split(X, y, test_size=0.1, random_state=seed)


def predict_array(est, X):
    """Evaluate a model and broadcast constant predictions when needed."""
    y_pred = np.asarray(est.predict(est._program_alone, X))
    if y_pred.ndim == 0:
        return np.full(X.shape[0], float(y_pred))
    return y_pred.reshape(-1)


def run_gep(
    X_train,
    X_test,
    y_train,
    y_test,
    random_state: int = 42,
    population_size: int = 100,
    generations: int = 50,
    LOCAL_OPTIMIZER: bool = True,
    LINEAR_SCALING: bool = True,
    write_files: bool = False,
    verbose: int = 1,
):
    """Fit the scalar GEP estimator and print its test-set score.

    The main switches in this demo are:

    ``homeotic=False``
        Use a conventional scalar chromosome. With ``n_genes=2``, the two gene
        expressions are combined by ``linker``. Setting ``homeotic=True`` uses
        an evolved homeotic linker gene instead.

    ``linker=operator.add``
        Combine multiple conventional genes by addition when ``homeotic=False``.
        For a single-gene scalar run, use ``n_genes=1`` and ``linker=None``.

    ``LOCAL_OPTIMIZER``
        Periodically refit ephemeral constants in selected individuals with a
        least-squares local optimizer. ``opt_period``, ``opt_selector``, and
        ``rng_opt_bounds`` control how often it runs, how many individuals are
        refined, and the allowed coefficient range.

    ``LINEAR_SCALING``
        Fit an affine wrapper ``a * expression + b`` during evaluation. This is
        useful when the symbolic structure is good but needs a final scale and
        offset correction.

    ``write_files``
        Write convergence/history reports under ``reporting_path`` when enabled.
        The best-model expression tree is exported after fitting regardless of
        this setting.

    ``warm_start=False``
        Start from a new population for a reproducible demo run. Uncomment
        ``est.save_checkpoint()`` after fitting if you want a warm-start file.
    """
    est = GEPRegressorScalar(
        warm_start=False,
        LOCAL_OPTIMIZER=LOCAL_OPTIMIZER,
        LINEAR_SCALING=LINEAR_SCALING,
        write_files=write_files,
        reporting_path="output/",
        homeotic=False,
        # Used only when homeotic=False.
        linker=operator.add,
        population_size=population_size,
        generations=generations,
        opt_period=20,
        opt_selector=20,
        n_genes=2,
        function_set=("add", "sub", "mul", "_protected_div"),
        # Used only when homeotic=True.
        homeotic_function_set=("add", "sub"),
        head_length=5,
        head_length_homeotic=2,
        factor=2,
        n_rnc=5,
        range_gen_rnc=(-2.0, 2.0),
        rng_opt_bounds=(-100, 100),
        tournament_size=3, # Empirically, 3% of the population 
        metric="r2",
        verbose=verbose,
        random_state=random_state,
    )

    start = time.time()
    est.fit_scalar(X_train, y_train)
    elapsed = time.time() - start

    # checkpoint_path = est.save_checkpoint()

    y_pred = predict_array(est, X_test)
    print(f"GEP time used: {elapsed:.2f} seconds")
    print(f"GEP best model: {est.simplify(est._program_alone)}")
    print(f"GEP R2 score: {r2_score(y_test, y_pred):.4f}")
    # print(f"GEP checkpoint: {checkpoint_path}")
    tree_path = est.export_tree(est._program_alone)
    if tree_path is not None:
        print(f"GEP best-model tree artifact: {tree_path}")
    return est


def main(data_seed: int = 42, random_state: int = 11):
    """Run the polynomial scalar-regression demo."""
    X_train, X_test, y_train, y_test = make_data(seed=data_seed)
    return run_gep(X_train, X_test, y_train, y_test, random_state=random_state)


if __name__ == "__main__":
    main()
