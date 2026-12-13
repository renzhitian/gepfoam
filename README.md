# [gepfoam](https://github.com/renzhitian/gepfoam)

[`gepfoam`](https://github.com/renzhitian/gepfoam) uses tensor-based gene expression programming (TB-GEP) to discover symbolic models from tabular data. Its estimators fit scalar, dimensional and tensor-basis expressions, either individually or as a pair with a shared fitness.

The package was originally developed for turbulence-model discovery with OpenFOAM-based computational fluid dynamics (CFD) evaluations. This public release focuses on the offline TB-GEP model-discovery and regression components only. It does not require OpenFOAM, and external simulation coupling or CFD solver-in-the-loop evaluation is not included in this release.

TB-GEP extends the usual fixed-length GEP chromosome with a modular tensor
representation. Plasmid genes discover nondimensional scalar modifiers; host
genes define tensor-basis or dimensional basis structure; and, when used, a
homeotic gene controls how host-gene outputs are assembled into the final
symbolic expression. This separation lets the search evolve compact expressions
for tensorial and dimensional quantities while retaining the syntactic validity
and genetic-operator structure of GEP.

## What It Provides

- [`GEPRegressorScalar`](gepfoam/estimators/_scalar.py) for scalar symbolic
  regression, including nondimensional or dimensional scalar regression when the
  user supplies the corresponding input features.
- [`GEPRegressorTensor`](gepfoam/estimators/_tensor.py) for tensor-basis symbolic
  regression and dimensional regression, such as discovering tensorial or
  dimensional closure corrections from scalar features and tensor-basis or
  dimensional basis columns.
- [`GEPRegressorOrganism`](gepfoam/estimators/_organism.py) for evolving two
  tensor-basis expressions together. For example, an anisotropy correction
  (`bij`) and an energy deficit (`k`) can have separate inputs and targets
  while sharing one fitness per case.
- Offline evolutionary search with optional local optimization, linear scaling,
  symbolic simplification, checkpointing, and expression-tree visualization.
- Public fitness metrics:
  - `nmse`: normalized mean squared error, minimized directly.
  - `nmae`: mean absolute error divided by the mean absolute target value.
  - `r2`: coefficient of determination, internally minimized as `-R2`.

Local optimization and linear scaling are available for single-case scalar
and tensor fits. Leave both disabled for coupled regression and NSGA-II.

For nonconstant targets with the same sample weights, `NMSE = 1 - R2`.
All three metrics follow the convention that smaller fitness is better.

## Install

Use the provided conda environment from the repository root:

```bash
conda env create -f environment.yml
conda activate gepfoam
python -m pip install .
```

The first command creates an environment with the required third-party
dependencies. The final `python -m pip install .` command installs `gepfoam`
itself into that environment, so `import gepfoam` works from any directory.

Graphviz is required to render expression-tree PDFs. If Graphviz is unavailable,
the package still writes the DOT source file for the tree.

## Quick Start

```python
import numpy as np
from gepfoam import GEPRegressorScalar

rng = np.random.default_rng(42)
X = rng.uniform(-1.0, 1.0, size=(200, 2))
y = 0.5 * X[:, 0] - 1.2 * X[:, 1] ** 2 + 0.3

est = GEPRegressorScalar(
    population_size=50,
    generations=5,
    n_genes=1,
    linker=None,
    head_length=5,
    function_set=("add", "sub", "mul", "_protected_div"),
    metric="nmse",
    LOCAL_OPTIMIZER=False,
    LINEAR_SCALING=False,
    random_state=42,
    verbose=0,
    write_files=False,
)

est.fit_scalar(X, y)
y_pred = est.predict(est._program_alone, X)
print(est.simplify(est._program_alone))
```

## Coupled Regression

The [coupled demo](examples/demo/organism_regression/organism_regression.py)
generates two synthetic targets, evolves the pair and reports separate test
scores. Run it from the repository root:

```bash
python examples/demo/organism_regression/organism_regression.py
```

Use `fit_organism` for one case or `fit_organism_nsga2` for multiple cases.
The [architecture guide](docs/architecture.md#coupled-regression) explains the
input layout, branch weights and case-wise objectives.

## Reproducibility

Fresh fits start with distinct simplified expressions. Inspect
`est.initial_population_report` for the accepted expressions and replacement
counts. If the search space is too small, expand the grammar or reduce the
population size. The default limit is `initial_population_max_attempts=10000`
replacement draws.

Gene heads now sample uniformly over registered entries, including repeated
functions. This changes seeded runs relative to earlier versions. Warm starts
preserve the saved population but use the current mutation rules.

## Checkpointing

For long offline runs, checkpoints can be saved explicitly and resumed later.
The demos keep `warm_start=False` for reproducibility, but the package exposes
the utility for larger experiments:

```python
params = dict(
    population_size=50,
    generations=5,
    n_genes=1,
    linker=None,
    head_length=5,
    function_set=("add", "sub", "mul", "_protected_div"),
    checkpoint_dir="checkpoints_scalar",
    warm_start=False,
)

est = GEPRegressorScalar(**params)
est.fit_scalar(X, y)
checkpoint_path = est.save_checkpoint()

resumed = GEPRegressorScalar(**{**params, "warm_start": True})
resumed.fit_scalar(X, y)
```

If `checkpoint_dir` is omitted, checkpoints are stored under the estimator's
offline reporting directory.

## Examples

Example scripts live under [`examples/demo/`](examples/demo/):

- `scalar_regression/`: scalar symbolic regression from tabular data.
- `polynomial_regression/`: synthetic polynomial scalar regression.
- `dimensional_regression/`: dimensional-basis regression using user-provided
  scalar features and dimensional basis columns.
- `tensorial_regression/`: tensor-basis regression.
- `nsga2/`: multi-case tensor-basis regression with one Pareto objective per case.
- `organism_regression/`: two synthetic corrections selected by their mean NMAE.

## Documentation

- [Architecture and scope](docs/architecture.md) explains the TB-GEP
  representation, estimator layout, metric conventions, tensor-basis input
  shapes, and release boundaries.
- TB-GEP diagrams from the paper are included under [`docs/assets/`](docs/assets/).

## Relationship To geppy

The internal GEP backbone is related to and partly adapted from
[`geppy`](https://github.com/ShuhuaGao/geppy), while the public workflow is
different: this package exposes estimator-style APIs and adds tensor-basis and
dimensional scalar regression workflows for offline scientific model discovery.
[`geppy`](https://github.com/ShuhuaGao/geppy) is not a runtime dependency.

See [`NOTICE`](NOTICE) for attribution and license compatibility notes.


## References


- Ferreira, C. (2006). *Gene Expression Programming: Mathematical Modeling by
  an Artificial Intelligence* (Vol. 21). Springer.
- Gao, S., Sun, C., Xiang, C., Qin, K., and Lee, T. H. (2022). Learning
  asynchronous Boolean networks from single-cell data using multiobjective
  cooperative genetic programming. *IEEE Transactions on Cybernetics*, 52(5),
  2916-2930. https://doi.org/10.1109/TCYB.2020.3022430




## Citation and Acknowledgements

If you find [`gepfoam`](https://github.com/renzhitian/gepfoam) or the TB-GEP methodology useful in your research or development work, please consider citing one of the following articles. Citations help others discover the project, reproduce related work, and build on the methods provided here.

- Tian, R., Hickel, S., and Dwight, R. P. (2026). *A Bi-Fidelity Framework for
  Accelerating CFD-Driven Turbulence Model Discovery With Tensor-Based Gene
  Expression Programming*. SSRN. https://doi.org/10.2139/ssrn.6293285

- Tian, R., Hickel, S., and Dwight, R. P. (2026). Multi-fidelity turbulence
  model discovery for steady RANS via partially converged CFD-in-the-loop
  evaluations. *International Journal of Heat and Fluid Flow*, 122 (Part 2),
  110768. https://doi.org/10.1016/j.ijheatfluidflow.2026.110768

These articles describe the broader research workflow behind this project, including CFD-driven and multi-fidelity approaches for turbulence-model discovery. This repository provides the public offline TB-GEP model-discovery component.

We also kindly ask users to acknowledge the
[`geppy`](https://github.com/ShuhuaGao/geppy) lineage described in the
[`NOTICE`](NOTICE) file.

## License

This project is distributed under LGPL-3.0-only. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
