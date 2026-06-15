# Architecture And Scope

`gepfoam` is an offline tensor-based gene expression programming (TB-GEP)
package for symbolic model discovery from prepared data. It uses a GEP
backbone related to the `geppy`/DEAP style of genes, chromosomes, primitive
sets, variation operators, and evolutionary algorithms, then adds an
estimator-oriented API and tensor-basis regression structure for scientific
datasets.

The first public release is intentionally offline-only. It trains symbolic
models from prepared arrays and does not ship external simulation adapters,
solver-in-the-loop evaluation, or unreleased research infrastructure.

## Motivation From TB-GEP

Symbolic regression is useful in scientific machine learning because it returns
compact algebraic expressions instead of opaque prediction functions. The
TB-GEP methodology was developed for turbulence-model discovery, where the
unknown correction may be tensor-valued, dimensional, or a scalar coefficient
inside a larger physical model.

General-purpose GEP packages are useful for evolving scalar expressions, but
tensorial or dimensional closure discovery needs extra structure:

- scalar expressions that act as tensor-basis coefficients,
- tensor-basis or dimensional basis inputs that preserve the intended model
  form,
- separate scalar and tensor terminal sets,
- a way to activate, suppress, and combine basis terms during evolution,
- public metrics with a consistent minimization convention,
- reporting and simplification tools that keep expressions inspectable.

This is the purpose of the TB-GEP implementation in this repository: keep the
fixed-length, genetically convenient representation of GEP while adding a
modular chromosome layout that can express scalar modifiers, tensor/dimensional
backbones, and their assembly into a compact symbolic model.

## TB-GEP Representation

![TB-GEP gene structure](assets/tb_gep_gene.svg)

Standard GEP encodes a candidate expression as one or more fixed-length genes.
Each gene has a head that can contain functions and terminals, and a tail that
contains terminals only, which preserves syntactic validity after genetic
operators. TB-GEP keeps this idea but separates a tensor/dimensional expression
into three gene roles:

- **Plasmid genes** contain scalar features, scalar-compatible functions, and
  ephemeral numeric constants. They discover nondimensional scalar modifiers
  such as coefficients of tensor-basis terms.
- **Host genes** contain tensor-basis or dimensional basis terminals, compatible
  host functions such as addition/subtraction, and placeholder terminals
  `Plasmid_i`. When a host placeholder is parsed, the corresponding plasmid
  expression is inserted through multiplication.
- **Homeotic genes** operate on host-gene terminals `Gene_i` and determine how
  host expressions are activated and combined into the final model.

This modular representation is the main difference from an ordinary scalar GEP
chromosome. Plasmid genes search the scalar modifier space, host genes define
the tensorial or dimensional backbone, and the homeotic gene controls the final
combination. Mutation and crossover are applied to these gene types through
their corresponding primitive sets.

For a tensor-basis model, the resulting expression can be read schematically as

```text
model(x) = sum_i c_i(x) B_i
```

where `c_i(x)` are scalar expressions evolved by plasmid genes and `B_i` are
tensor-basis or dimensional basis columns supplied by the user. In the public
estimator API, the scalar-feature block supplies the variables used by
`c_i(x)`, while the tensor/basis block supplies `B_i`. The tensor regressor
keeps these blocks separate during primitive-set construction, then concatenates
them during fitness evaluation.

![TB-GEP expression tree](assets/tb_gep_tree.svg)

The chromosome is parsed into an expression tree in stages. Plasmid genes first
produce scalar subexpressions. Host genes then place those scalar expressions at
their `Plasmid_i` placeholders and attach them to basis terms. Finally, the
homeotic gene combines host outputs. This staged parsing lets evolution suppress
less relevant basis terms and produce compact symbolic expressions without
requiring the user to preselect a fixed active basis.

The associated paper uses this TB-GEP representation inside a larger
solver-coupled research workflow. This public repository exposes the offline
model-discovery component: fitting, simplification, visualization,
checkpointing, and reporting from prepared arrays.

## Public Estimators

The public API exposes two scikit-learn-style estimators:

```python
from gepfoam import GEPRegressorScalar, GEPRegressorTensor
```

`GEPRegressorScalar` fits a scalar symbolic expression:

```python
est.fit_scalar(X, y)
```

- `X`: array-like of shape `(n_samples, n_features)`
- `y`: array-like of shape `(n_samples,)`
- use cases: ordinary scalar regression and dimensional scalar regression from
  user-provided engineering features

`GEPRegressorTensor` fits a tensor-basis symbolic expression:

```python
est.fit_tensor(X_scalar, X_tensor, y)
```

- `X_scalar`: array-like of shape `(n_samples, n_scalar_features)`
- `X_tensor`: array-like of shape `(n_samples, n_tensor_bases)`
- `y`: array-like of shape `(n_samples,)`
- prediction uses the concatenated matrix `np.hstack((X_scalar, X_tensor))`

The tensor target is evaluated as the aligned target vector passed to `y`. If a
dataset represents tensor components by stacking rows or component terms, the
metric is computed on that flattened aligned target vector. Multi-case tensor
experiments can use `fit_tensor_nsga2`, where each case contributes one
objective.

## Metrics

The public metric surface is deliberately small:

- `nmse`: mean squared error normalized by target variance.
- `r2`: coefficient of determination.

The evolutionary algorithms minimize fitness values. Therefore:

- `metric="nmse"` minimizes `NMSE` directly.
- `metric="r2"` minimizes `-R2`.

With the same variance convention, `NMSE = 1 - R2`, so the two metrics rank
candidates consistently while preserving the optimizer convention that smaller
fitness is better.

## Local Optimization Scope

Local optimization refines ephemeral constants for a single fitted objective.
This is the supported public behavior in the first release. Multi-case and
Pareto-aware local optimization are theoretically possible, but they require an
extra design choice: scalarizing the objective vector, pooling residuals across
cases, or generating several locally optimized variants for Pareto search.

The likely next-version path is pooled residual optimization across offline
cases, followed by evaluation with the original multi-objective fitness vector.
For now, multi-case NSGA-II workflows should use evolutionary search without
local optimization.

## Main Code Areas

- `gepfoam.estimators`: public scalar and tensor estimator classes.
- `gepfoam.core`: GEP symbols, genes, chromosomes, tensor chromosomes, and
  metadata containers.
- `gepfoam.tools`: primitive-set setup, parsing, selection, mutation,
  crossover, constants, optimization helpers, and toolbox utilities.
- `gepfoam.algorithms`: offline evolutionary algorithms, local optimization,
  and linear-scaling variants used by the estimators.
- `gepfoam._evaluate`: offline execution and public fitness metrics.
- `gepfoam.support`: offline reporting, paths, visualization, simplification,
  checkpoints, and genotype archive utilities.
- `examples`: small deterministic scripts that exercise the public workflows.

## Representative Scientific Tasks

The examples are deliberately small, but they correspond to two scientific task
types from the broader TB-GEP research workflow:

- `bijDelta`-style tensor-basis regression, where tensor bases and scalar
  invariants are used to discover tensor-valued correction structure.
- `kDeficit`-style dimensional regression, where scalar modifiers are combined
  with dimensional basis terms into an interpretable scalar expression.

You can find the scientific background from the following articles:

- Schmelzer, M., Dwight, R. P., and Cinnella, P. (2020). Discovery of
  algebraic Reynolds-stress models using sparse symbolic regression.
  *Flow, Turbulence and Combustion*, 104, 579-603.
  https://doi.org/10.1007/s10494-019-00089-x

- Tian, R., Hickel, S., and Dwight, R. P. (2026). *A Bi-Fidelity Framework for
  Accelerating CFD-Driven Turbulence Model Discovery With Tensor-Based Gene
  Expression Programming*. SSRN. https://doi.org/10.2139/ssrn.6293285


The public repository trains these models offline from prepared data. Coupling
the discovered expressions into external simulation codes is outside this
release.

## Examples

Public demos live under `examples/demo/`:

- `scalar_regression`: scalar symbolic regression from tabular data.
- `dimensional_regression`: dimensional-basis regression with
  `GEPRegressorTensor`.
- `tensorial_regression`: tensor-basis regression with `GEPRegressorTensor`.
- `polynomial_regression`: synthetic polynomial scalar regression.
- `nsga2`: multi-case tensor-basis regression with one Pareto objective per
  case.

The default examples use deterministic demonstration budgets
(`population_size=100`, `generations=50`). For research-scale runs, increase
parameters such as `population_size`, `generations`, `head_length`, `n_genes`,
and the function sets after the example runs successfully.

## Relationship To geppy

`gepfoam` should be understood as a standalone package with a related/adapted
GEP backbone, not as a thin runtime wrapper around `geppy`. The usage model is
different: users interact with scalar and tensor regressors, prepared arrays,
metrics, examples, and report outputs rather than directly assembling all GEP
objects themselves.

Project-level attribution and license notes are kept in `NOTICE`.

## Not Included

The first public release does not include:

- external simulation adapters or runtime case management,
- unreleased research scripts,
- explicit unit or dimensional-checking machinery,
- generated demo outputs, checkpoints, logs, or figures.

Those boundaries keep the public package focused on mature offline symbolic
model discovery.
