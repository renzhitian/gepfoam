"""Reporting writers for offline GEP runs."""
from __future__ import annotations
import csv
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
from typing import Any, List, Sequence

from .paths import reporting_stage_dir


def _as_flat_sequence(value: Any) -> List[Any]:
    """Return a scalar/vector fitness value as a flat Python list."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return [value.item()]
        return value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _fitness_width(values: Sequence[Any], expected_width: int | None = None) -> int:
    width = max(1, int(expected_width or 1))
    for value in values:
        width = max(width, len(_as_flat_sequence(value)))
    return width


def _cell_text(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _fitness_array(values: Sequence[Any], width: int) -> np.ndarray:
    arr = np.full((len(values), width), np.nan, dtype=float)
    for row, value in enumerate(values):
        seq = _as_flat_sequence(value)
        for col, item in enumerate(seq[:width]):
            if item is None:
                continue
            try:
                arr[row, col] = float(item)
            except (TypeError, ValueError):
                continue
    return arr


def _write_convergence_table(
    path: Path,
    gens: Sequence[Any],
    values: Sequence[Any],
    value_name: str,
    expected_width: int | None = None,
) -> int:
    width = _fitness_width(values, expected_width)
    value_cols = [value_name] if width == 1 else [f"{value_name}_{i}" for i in range(width)]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["Generation"] + value_cols)
        for gen, value in zip(gens, values):
            seq = _as_flat_sequence(value)
            row = [_cell_text(gen)]
            row.extend(_cell_text(seq[i]) if i < len(seq) else "" for i in range(width))
            writer.writerow(row)

    return width


def _plot_convergence(
    out_path: Path,
    gens: Sequence[Any],
    values: Sequence[Any],
    expected_width: int | None,
    title: str,
) -> None:
    width = _fitness_width(values, expected_width)
    y = _fitness_array(values, width)
    x = np.asarray(gens, dtype=float)

    for col in range(width):
        label = "min" if width == 1 else f"min_{col}"
        plt.plot(x, y[:, col], linewidth=2, label=label)
    if width > 1:
        plt.legend(frameon=False, fontsize=8)
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title(title)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _fitness_matrix(individuals: Sequence[Any]) -> np.ndarray:
    """Return fitness values from a population-like sequence."""
    values = []
    for ind in individuals:
        if hasattr(ind, "fitness") and ind.fitness.valid:
            values.append(_as_flat_sequence(ind.fitness.values))
    return np.asarray(values, dtype=float)


def _select_log_values(log: Any, base_name: str, expected_width: int | None = None) -> List[Any]:
    values = list(log.select(base_name))
    if any(_as_flat_sequence(value) for value in values):
        return values

    width = int(expected_width or 0)
    if width <= 0:
        return values

    split_cols = [list(log.select(f"{base_name}_{i}")) for i in range(width)]
    if not any(any(_as_flat_sequence(value) for value in col) for col in split_cols):
        return values

    n_rows = max(len(col) for col in split_cols)
    rows: List[Any] = []
    for row_idx in range(n_rows):
        row = []
        for col in split_cols:
            row.append(col[row_idx] if row_idx < len(col) else None)
        rows.append(tuple(row))
    return rows


def write_offline_files(
    case_nums,
    LOCAL_OPTIMIZER,
    LINEAR_SCALING,
    reporting_path,
    log,
    offline_all_history,
):
    """
    Write offline run artifacts:
      - convergence_history.txt (gen vs min)
      - offline_all_history.csv (tab-delimited)

    Parameters
    ----------
    case_nums : int
        Number of cases/objectives (used for column headers).
    LOCAL_OPTIMIZER : bool
    LINEAR_SCALING : bool
    reporting_path : str
        Base output directory.
    log : deap.tools.Logbook or similar
        Must support .select('gen') and .select('min').
    offline_all_history : iterable
        Each element is expected like [gen, model_str, fitness],
        where fitness is either a scalar or a sequence with length case_nums.
    """
    out_dir = reporting_stage_dir(
        reporting_path,
        "offline",
        local_optimizer=LOCAL_OPTIMIZER,
        linear_scaling=LINEAR_SCALING,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Convergence history
    # -------------------------
    gens = list(log.select("gen"))
    mins = _select_log_values(log, "min", case_nums)
    conv_path = out_dir / "convergence_history.txt"
    _write_convergence_table(conv_path, gens, mins, "fitness", case_nums)

    # -------------------------
    # Offline all history CSV (TSV)
    # -------------------------
    csv_path = out_dir / "offline_all_history.csv"
    field_names = ["Generation", "Model"] + [f"fitness_{i}" for i in range(case_nums)]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=field_names, delimiter="\t")
        writer.writeheader()

        for entry in offline_all_history:
            # Expected: [gen, model, fitness]
            gen = entry[0]
            model = entry[1]
            fit = entry[2] if len(entry) > 2 else None

            row = {"Generation": gen, "Model": model}

            # fitness can be scalar or sequence
            if isinstance(fit, (list, tuple, np.ndarray)):
                for i in range(case_nums):
                    row[f"fitness_{i}"] = fit[i] if i < len(fit) else ""
            else:
                # Scalar fitness: put it in the first fitness column.
                row["fitness_0"] = fit
                for i in range(1, case_nums):
                    row[f"fitness_{i}"] = ""

            writer.writerow(row)


        
def plot_offline(
    case_nums: int,  # kept for API compatibility (unused here)
    LOCAL_OPTIMIZER: bool,
    LINEAR_SCALING: bool,
    reporting_path: str | Path,
    log: Any,
) -> Path:
    """
    Save an offline convergence plot (gen vs min fitness) under:
      offline/{basic|linear_scaling|optimizer|optimizer_linear_scaling}/convergence_history.png
    """
    out_dir = reporting_stage_dir(
        reporting_path,
        "offline",
        local_optimizer=LOCAL_OPTIMIZER,
        linear_scaling=LINEAR_SCALING,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = list(log.select("gen"))
    mn = _select_log_values(log, "min", case_nums)
    _plot_convergence(
        out_dir / "convergence_history.png",
        gen,
        mn,
        case_nums,
        "Convergence history",
    )

    return out_dir

    
def plot_pareto_front(
    population: Sequence[Any],
    pareto_front: Sequence[Any],
    representative: Any,
    out_path: str | Path,
    *,
    objective_names: Sequence[str] | None = None,
    metric: str | None = None,
) -> Path | None:
    """Save a two-objective Pareto-front plot.

    Parameters
    ----------
    population : sequence
        Final population whose individuals have valid DEAP fitness values.
    pareto_front : sequence
        Pareto-front individuals.
    representative : individual
        Selected representative model to highlight. Usually
        ``est._program_alone``.
    out_path : str or Path
        Target image path.
    objective_names : sequence of str, optional
        Labels for the two objectives. If omitted, generic objective labels are
        used.
    metric : str, optional
        If ``"r2"``, plotted values are converted from minimized ``-R2`` back
        to ordinary R2.

    Returns
    -------
    pathlib.Path or None
        Written image path, or ``None`` when the supplied fitness values are not
        two-dimensional.
    """
    population_fitness = _fitness_matrix(population)
    front_fitness = _fitness_matrix(pareto_front)
    representative_fitness = _fitness_matrix([representative])

    if (
        population_fitness.ndim != 2
        or front_fitness.ndim != 2
        or representative_fitness.ndim != 2
        or population_fitness.shape[1] != 2
        or front_fitness.shape[1] != 2
        or representative_fitness.shape[1] != 2
    ):
        return None

    if metric == "r2":
        population_values = -population_fitness
        front_values = -front_fitness
        representative_values = -representative_fitness[0]
        axis_prefix = "R2"
        title = "Pareto front in case-wise R2 space"
        axis_limits = (0.0, 1.0)
    else:
        population_values = population_fitness
        front_values = front_fitness
        representative_values = representative_fitness[0]
        axis_prefix = "Fitness"
        title = "Pareto front in objective space"
        axis_limits = None

    if objective_names is None:
        labels = ["objective_0", "objective_1"]
    else:
        labels = [str(name) for name in objective_names[:2]]
        if len(labels) < 2:
            labels.extend(f"objective_{i}" for i in range(len(labels), 2))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.scatter(
        population_values[:, 0],
        population_values[:, 1],
        s=28,
        color="0.72",
        edgecolor="none",
        label="Final population",
    )
    ax.scatter(
        front_values[:, 0],
        front_values[:, 1],
        s=48,
        color="#c23b22",
        edgecolor="white",
        linewidth=0.6,
        label="Pareto front",
    )
    ax.scatter(
        representative_values[0],
        representative_values[1],
        s=90,
        marker="*",
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.6,
        label="Representative",
        zorder=3,
    )
    ax.set_xlabel(f"{axis_prefix}: {labels[0]}")
    ax.set_ylabel(f"{axis_prefix}: {labels[1]}")
    if axis_limits is not None:
        ax.set_xlim(axis_limits)
        ax.set_ylim(axis_limits)
    ax.set_title(title)
    ax.grid(True, linewidth=0.4, alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return out_path

    
    
