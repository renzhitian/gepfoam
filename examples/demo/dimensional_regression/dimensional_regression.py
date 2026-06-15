"""Dimensional tensor-basis regression demo for the public estimator API.

This example uses scalar features to learn coefficient expressions and combines
them with dimensional basis columns
(``G1_s``, ``G1_omega``, and ``epsilon``) through ``GEPRegressorTensor``. It
uses local optimization of ephemeral constants and linear scaling. When both
optimization switches are enabled, selected individuals first have their
constants locally refined and are then re-evaluated with a fitted affine wrapper
``a * expression + b``.

The run starts from a fresh population. Optional checkpoint saving is left as a
commented line in ``run_gep`` so the default demo output focuses on the offline
reporting folders.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gepfoam import GEPRegressorTensor


SCALAR_FEATURES = [
    "S2_s",
    "S2_omega",
    "W2_s",
    "W2_omega",
    "W2S2_s",
    "W2S2_omega",
    "q_Q",
    "q_T",
    "q_gamma",
    "q_Re",
    "q_CP_B",
    "q_tauk_B",
]

DIMENSIONAL_BASES = ["G1_s", "G1_omega", "epsilon"]


def load_data(max_samples: int = 300):
    """Load scalar features, dimensional basis columns, and target values."""
    data_path = Path(__file__).with_name("data_PH.csv")
    df = pd.read_csv(data_path, sep="\t").head(max_samples)
    X_feature = df[SCALAR_FEATURES].to_numpy()
    X_basis = df[DIMENSIONAL_BASES].to_numpy()
    y = df["y"].to_numpy()
    return X_feature, X_basis, y


def predict_array(est, X):
    """Evaluate a model and broadcast constant predictions when needed."""
    y_pred = np.asarray(est.predict(est._program_alone, X))
    if y_pred.ndim == 0:
        return np.full(X.shape[0], float(y_pred))
    return y_pred.reshape(-1)


def run_gep(
    X_feature_train,
    X_feature_test,
    X_basis_train,
    X_basis_test,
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
    """Fit the tensor-basis GEP estimator and print its test-set score.

    The main switches in this demo are:

    ``GEPRegressorTensor``
        Learn coefficient expressions from scalar features and combine them
        with user-provided dimensional basis columns.

    ``homeotic=True``
        Use the tensor chromosome structure: plasmid genes, host genes, and a
        homeotic linker gene. The host genes combine the dimensional basis
        columns with learned scalar coefficients.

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
    est = GEPRegressorTensor(
        warm_start=False,
        LOCAL_OPTIMIZER=LOCAL_OPTIMIZER,
        LINEAR_SCALING=LINEAR_SCALING,
        write_files=write_files,
        reporting_path="output/",
        homeotic=True,
        population_size=population_size,
        generations=generations,
        opt_period=3,
        opt_selector=3,
        tournament_size=3,
        n_genes=1,
        n_genes_host=2,
        linker=None,
        head_length=4,
        head_length_host=3,
        head_length_homeotic=2,
        function_set=("add", "sub", "mul", "tanh", "_protected_div"),
        host_function_set=("add", "sub"),
        homeotic_function_set=("add", "sub"),
        ephemeral_constant=True,
        range_gen_rnc=(-2.0, 2.0),
        rng_opt_bounds=(-100, 100),
        metric="r2",
        factor=1,
        n_rnc=2,
        feature_names=SCALAR_FEATURES,
        tensor_names=DIMENSIONAL_BASES,
        verbose=verbose,
        random_state=random_state,
    )

    start = time.time()
    est.fit_tensor(X_feature_train, X_basis_train, y_train)
    elapsed = time.time() - start
    
    # checkpoint_path = est.save_checkpoint()

    X_test = np.hstack((X_feature_test, X_basis_test))
    y_pred = predict_array(est, X_test)
    print(f"GEP time used: {elapsed:.2f} seconds")
    print(f"GEP best model: {est.simplify(est._program_alone)}")
    print(f"GEP R2 score: {r2_score(y_test, y_pred):.4f}")
    # print(f"GEP checkpoint: {checkpoint_path}")
    tree_path = est.export_tree(est._program_alone)
    if tree_path is not None:
        print(f"GEP best-model tree artifact: {tree_path}")
    return est


def main(max_samples: int = 300, data_seed: int = 42, random_state: int = 409):
    """Run the dimensional tensor-basis regression demo."""
    X_feature, X_basis, y = load_data(max_samples=max_samples)
    X_feature_train, X_feature_test, X_basis_train, X_basis_test, y_train, y_test = train_test_split(
        X_feature,
        X_basis,
        y,
        test_size=0.1,
        random_state=data_seed,
    )
    return run_gep(
        X_feature_train,
        X_feature_test,
        X_basis_train,
        X_basis_test,
        y_train,
        y_test,
        random_state=random_state,
    )
    


if __name__ == "__main__":
    main()
