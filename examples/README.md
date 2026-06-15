# Examples

The demo scripts in `examples/demo/` illustrate the intended offline workflows:

- `scalar_regression/`: scalar symbolic regression from tabular data.
- `polynomial_regression/`: synthetic polynomial scalar regression.
- `dimensional_regression/`: tensor-basis regression using scalar features,
  dimensional basis columns, and a dimensional target.
- `tensorial_regression/`: tensor-basis regression with scalar invariants and
  tensor bases.
- `nsga2/`: multi-case tensor-basis regression with NSGA-II, where each case
  contributes one objective.

These examples use deterministic demonstration budgets and are covered by smoke
tests. They are intended to be readable public workflows, not full research-scale
training runs. The NSGA-II demo is slower than the single-objective demos because
it evolves a Pareto front and writes reporting artifacts.

Generated outputs, reports, tree PDFs, logs, and checkpoints should not be
committed. They are ignored by `.gitignore` and can be regenerated locally.
