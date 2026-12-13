"""Discover two synthetic corrections with a single shared fitness.

The bij branch uses tensor-basis columns and the k branch uses dimensional
basis columns. The data are synthetic, so the two target expressions are
known. The search ranks pairs by their mean normalized absolute error.
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gepfoam import GEPRegressorOrganism


def make_data(n_samples=300, seed=42):
    """Generate two feature/basis/target triples with different column counts."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n_samples, 2))
    tensor = rng.normal(size=(n_samples, 2))
    basis = rng.uniform(0, 5, (n_samples, 1))
    bij = x[:, 0] * tensor[:, 0] + tensor[:, 1]
    k = (1 - x[:, 1]) * basis[:, 0]
    return x, tensor, bij, x[:, 1:], basis, k


def run_gep(train, test, population_size=100, generations=50, random_state=42, write_files=False):
    """Fit the pair, report held-out scores separately and export both trees."""
    est = GEPRegressorOrganism(
        population_size=population_size,
        generations=generations,
        random_state=random_state,
        head_length=2,
        head_length_host=2,
        head_length_homeotic=2,
        n_genes_bij=2,
        n_genes_k=1,
        feature_names_bij=("x0", "x1"),
        feature_names_k=("x1",),
        tensor_names_bij=("T0", "T1"),
        tensor_names_k=("G0",),
        function_set=("add", "sub", "mul"),
        metric="nmae",
        organism_fitness_mode="mean",
        warm_start=False,
        write_files=write_files,
        reporting_path="output/",
        verbose=1,
    )
    start = time.perf_counter()
    est.fit_organism(*train)
    print(f"GEP time used: {time.perf_counter() - start:.2f} seconds")
    # checkpoint_path = est.save_checkpoint()

    x_bij, tensor, y_bij, x_k, basis, y_k = test
    best = est._program_alone
    predictions = est.predict_organism(
        best, np.column_stack((x_bij, tensor)), np.column_stack((x_k, basis))
    )
    models = est.simplify(best)
    print(f"Shared training fitness: {best.fitness.values[0]:.6g}")
    for name, target in (("bij", y_bij), ("k", y_k)):
        print(f"{name} model: {models[name]}")
        print(f"{name} test R2 score: {r2_score(target, predictions[name]):.4f}")
    est.export_tree(best)
    return est


def main():
    """Split both targets using the same sample indices for this paired dataset."""
    split = train_test_split(*make_data(), test_size=0.2, random_state=42)
    return run_gep(split[::2], split[1::2])


if __name__ == "__main__":
    main()
