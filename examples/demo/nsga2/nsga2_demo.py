"""Multi-case NSGA-II tensor-basis regression demo.

This example fits one tensor-basis symbolic model to two regression cases while
keeping each case as a separate NSGA-II objective. The tab-delimited case files
listed in ``data/metadata.json`` are loaded as case-preserving arrays:

``Xs_scalar = [case_1_scalar_features, case_2_scalar_features]``
    Nondimensional scalar features used by the learned coefficient expressions.

``Xs_tensor = [case_1_tensor_bases, case_2_tensor_bases]``
    Tensor-basis columns combined by the tensor chromosome.

``ys = [case_1_target, case_2_target]``
    Case-specific regression targets. Each target contributes one minimized
    fitness value, so the Pareto front represents trade-offs between cases.

Local optimization and linear scaling are left off here because this public demo
focuses on case-wise Pareto evolution. The single-objective demos show those
refinement switches. Standard offline history and convergence files are written
under ``output/offline/basic/``.

The run starts from a fresh population. Optional checkpoint saving is left as a
commented line in ``run_gep`` so the default demo output focuses on the offline
reporting folders.
"""

from __future__ import annotations

import json
import os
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
from gepfoam.support.paths import reporting_stage_dir


def _metadata_delimiter(metadata):
    """Return the delimiter used by the per-case data files."""
    delimiter = metadata.get("csv_delimiter", "\t")
    if delimiter == "\\t":
        return "\t"
    return delimiter


def load_data(max_samples_per_case: int | None = 220, sample_seed: int = 42):
    """Load case-preserving arrays for multi-objective tensor regression.

    Parameters
    ----------
    max_samples_per_case : int, default=220
        Maximum number of samples retained from each case for the lightweight
        public demo. Set to ``None`` to use all samples from the per-case CSV
        files.
    sample_seed : int, default=42
        Seed used for deterministic per-case subsampling.

    Returns
    -------
    tuple
        ``(case_names, scalar_names, tensor_names, Xs_scalar, Xs_tensor, ys)``,
        where the final three entries are lists with one array per case.
    """
    metadata_path = Path(__file__).with_name("data") / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    delimiter = _metadata_delimiter(metadata)

    case_names = [case["case_name"] for case in metadata["cases"]]
    scalar_names = metadata["scalar_feature_names"]
    tensor_names = metadata["tensor_basis_names"]

    Xs_scalar = []
    Xs_tensor = []
    ys = []
    for case_index, case in enumerate(metadata["cases"]):
        data_path = Path(__file__).parent / case["csv_file"]
        frame = pd.read_csv(data_path, sep=delimiter)

        if max_samples_per_case is not None and len(frame) > max_samples_per_case:
            rng = np.random.default_rng(sample_seed + case_index)
            sample_index = np.sort(rng.choice(len(frame), size=max_samples_per_case, replace=False))
            frame = frame.iloc[sample_index]

        Xs_scalar.append(frame[scalar_names].to_numpy(dtype=float))
        Xs_tensor.append(frame[tensor_names].to_numpy(dtype=float))
        ys.append(frame["y"].to_numpy(dtype=float))

    return case_names, scalar_names, tensor_names, Xs_scalar, Xs_tensor, ys


def split_cases(Xs_scalar, Xs_tensor, ys, test_size: float = 0.2, random_state: int = 42):
    """Split every case independently while preserving case boundaries."""
    Xs_scalar_train = []
    Xs_scalar_test = []
    Xs_tensor_train = []
    Xs_tensor_test = []
    ys_train = []
    ys_test = []

    for case_index, (X_scalar, X_tensor, y) in enumerate(zip(Xs_scalar, Xs_tensor, ys)):
        X_scalar_train, X_scalar_test, X_tensor_train, X_tensor_test, y_train, y_test = train_test_split(
            X_scalar,
            X_tensor,
            y,
            test_size=test_size,
            random_state=random_state + case_index,
        )
        Xs_scalar_train.append(X_scalar_train)
        Xs_scalar_test.append(X_scalar_test)
        Xs_tensor_train.append(X_tensor_train)
        Xs_tensor_test.append(X_tensor_test)
        ys_train.append(y_train)
        ys_test.append(y_test)

    return Xs_scalar_train, Xs_scalar_test, Xs_tensor_train, Xs_tensor_test, ys_train, ys_test


def predict_array(est, X):
    """Evaluate a model and broadcast constant predictions when needed."""
    y_pred = np.asarray(est.predict(est._program_alone, X))
    if y_pred.ndim == 0:
        return np.full(X.shape[0], float(y_pred))
    return y_pred.reshape(-1)


def score_cases(est, case_names, Xs_scalar, Xs_tensor, ys):
    """Compute one R2 score per case for the representative Pareto model."""
    scores = []
    for case_name, X_scalar, X_tensor, y in zip(case_names, Xs_scalar, Xs_tensor, ys):
        X = np.hstack((X_scalar, X_tensor))
        y_pred = predict_array(est, X)
        scores.append((case_name, r2_score(y, y_pred)))
    return scores


def run_gep(
    case_names,
    scalar_names,
    tensor_names,
    Xs_scalar_train,
    Xs_scalar_test,
    Xs_tensor_train,
    Xs_tensor_test,
    ys_train,
    ys_test,
    random_state: int = 42,
    population_size: int = 100,
    generations: int = 50,
    verbose: int = 1,
):
    """Fit the NSGA-II tensor-basis estimator and report per-case scores.

    ``NSGA2=True`` and ``canonical_nsga2=True``
        Use the case-wise Pareto algorithm. Each case contributes one objective.

    ``number_of_case=len(case_names)``
        Creates a two-objective fitness class for the two retained demo cases.

    ``population_size=100`` and ``generations=50``
        Use the same demonstration scale as the single-objective examples.

    ``metric="r2"``
        Uses ``-R2`` as the minimized fitness for each case, so lower fitness is
        better while printed R2 scores remain in the usual larger-is-better form.

    ``write_files=True``
        Uses the standard estimator export path. For this basic NSGA-II run,
        convergence/history files are written under ``output/offline/basic/``.
        The representative model tree is exported after fitting through the same
        reporting directory convention.

    ``warm_start=False``
        Start from a new population for a reproducible demo run. Uncomment
        ``est.save_checkpoint()`` after fitting if you want a warm-start file.
    """
    est = GEPRegressorTensor(
        NSGA2=True,
        canonical_nsga2=True,
        number_of_case=len(case_names),
        warm_start=False,
        LOCAL_OPTIMIZER=False,
        LINEAR_SCALING=False,
        write_files=True,
        reporting_path="output/",
        homeotic=True,
        population_size=population_size,
        generations=generations,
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
        n_rnc=10,
        feature_names=scalar_names,
        tensor_names=tensor_names,
        verbose=verbose,
        random_state=random_state,
    )
    est.objective_names = case_names

    start = time.time()
    est.fit_tensor_nsga2(Xs_scalar_train, Xs_tensor_train, ys_train)
    elapsed = time.time() - start

    # checkpoint_path = est.save_checkpoint()

    fitness = tuple(float(value) for value in est._program_alone.fitness.values)
    scores = score_cases(est, case_names, Xs_scalar_test, Xs_tensor_test, ys_test)

    print(f"GEP time used: {elapsed:.2f} seconds")
    print(f"GEP Pareto front size: {len(est.pareto_front)}")
    print(f"GEP representative fitness (-R2 per case): {fitness}")
    print(f"GEP representative model: {est.simplify(est._program_alone)}")
    print("GEP per-case R2 scores:")
    for case_name, score in scores:
        print(f"  {case_name}: {score:.4f}")
    print(f"GEP mean R2 score: {np.mean([score for _, score in scores]):.4f}")

    out_dir = reporting_stage_dir(
        est.reporting_path,
        "offline",
        local_optimizer=est.LOCAL_OPTIMIZER,
        linear_scaling=est.LINEAR_SCALING,
    )
    print(f"GEP offline output directory: {out_dir}")
    print(f"GEP convergence history: {out_dir / 'convergence_history.txt'}")
    print(f"GEP convergence plot: {out_dir / 'convergence_history.png'}")
    print(f"GEP all-history file: {out_dir / 'offline_all_history.csv'}")
    # print(f"GEP checkpoint: {checkpoint_path}")
    pareto_plot_path = out_dir / "pareto_front.png"
    if pareto_plot_path.is_file():
        print(f"GEP Pareto front plot: {pareto_plot_path}")

    tree_path = est.export_tree(est._program_alone)
    if tree_path is not None:
        print(f"GEP representative-model tree artifact: {tree_path}")
    return est


def main(
    max_samples_per_case: int = 220,
    data_seed: int = 42,
    random_state: int = 42,
    population_size: int = 100,
    generations: int = 50,
):
    """Run the multi-case NSGA-II tensor-basis regression demo."""
    case_names, scalar_names, tensor_names, Xs_scalar, Xs_tensor, ys = load_data(
        max_samples_per_case=max_samples_per_case,
        sample_seed=data_seed,
    )
    Xs_scalar_train, Xs_scalar_test, Xs_tensor_train, Xs_tensor_test, ys_train, ys_test = split_cases(
        Xs_scalar,
        Xs_tensor,
        ys,
        test_size=0.2,
        random_state=data_seed,
    )
    return run_gep(
        case_names,
        scalar_names,
        tensor_names,
        Xs_scalar_train,
        Xs_scalar_test,
        Xs_tensor_train,
        Xs_tensor_test,
        ys_train,
        ys_test,
        random_state=random_state,
        population_size=population_size,
        generations=generations,
    )


if __name__ == "__main__":
    if os.environ.get("GEPFOAM_DEMO_SMOKE"):
        main(max_samples_per_case=80, population_size=40, generations=8)
    else:
        main()
