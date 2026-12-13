"""Evolution and checkpoint handling shared by tensor and coupled searches."""

import pickle

from deap import tools
from sklearn.base import RegressorMixin

from ..algorithms import basic
from ..support.checkpoints import generation_checkpoint_path, latest_generation_checkpoint
from ._base import BaseSymbolic


class _TensorSearch(BaseSymbolic, RegressorMixin):
    """Run single-objective or case-wise selection on tensor-based candidates."""

    def _start_search(self, *, multi_case):
        """Set up selection and initialize or resume the corresponding population."""
        if multi_case:
            self.toolbox.register("select", tools.selNSGA2, k=self.population_size)
        else:
            self.toolbox.register("select", tools.selTournament, tournsize=self.tournament_size)
        self._checkpoint_prefix = self._candidate_type + ("_nsga2" if multi_case else "")
        if self.warm_start:
            self._load_checkpoint()
            return
        self.pop = self._make_unique_initial_population()
        self.gof = tools.HallOfFame(self.population_size * 2)
        self.hof = tools.HallOfFame(self.population_size)
        self.pareto_front = tools.ParetoFront()
        self.prior_generations = 0
        self.log = False
        self.previous_records = None

    def _run_basic_search(self, *, multi_case=False):
        """Apply the same evolution loop to a chromosome or an entire organism."""
        algorithm = basic.gep_simple
        options = {}
        if multi_case:
            algorithm = basic.gep_canonical_nsga2 if self.canonical_nsga2 else basic.gep_simple_nsga2
            options = {"pareto_front": self.pareto_front, "number_of_case": self.number_of_case}

        self.pop, self.log, self.all_history, self.candidate_records = algorithm(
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
            **options,
        )

    def _finish_search(self, *, multi_case):
        """Choose the best single objective or minimum-sum Pareto representative."""
        if multi_case:
            self._program_alone = min(self.pareto_front, key=lambda ind: sum(ind.fitness.values))
        else:
            self._program_alone = self.hof[0]
        self._write_requested_offline_outputs()
        return self

    def _load_checkpoint(self):
        """Resume from the newest checkpoint of this candidate type and size."""
        pattern = f"{self._checkpoint_prefix}_{self.population_size}_*.pickle"
        latest = latest_generation_checkpoint(self._checkpoint_directory(), pattern)
        if self.verbose:
            print(f"Reading {latest}")
        with latest.open("rb") as file:
            previous_est = pickle.load(file)
        if not isinstance(previous_est, dict):
            raise TypeError("Warm-start checkpoints must contain a dictionary payload.")
        if previous_est.get("search_config") != getattr(self, "_search_config", None):
            raise ValueError("Checkpoint does not match the configured search.")

        self.pop = previous_est["pop"]
        self.log = previous_est["log"]
        self.gof = previous_est["gof"]
        self.hof = previous_est["hof"]
        self.pareto_front = previous_est.get("pareto_front", tools.ParetoFront())
        self.prior_generations = previous_est["log"][-1]["gen"]
        self.previous_records = {
            "convergence_history": previous_est.get("offline_history", []),
            "all_history": previous_est.get("all_history", []),
            "accumulated_history": previous_est.get("offline_accumulated_history", []),
            "candidate_records": previous_est.get("candidate_records", {}),
        }

    def save_checkpoint(self, checkpoint_dir: str | None = None):
        """Save offline evolution state for a later ``warm_start=True`` run."""
        if not hasattr(self, "log") or self.log is False:
            raise RuntimeError("Cannot save a checkpoint before fitting the estimator.")

        checkpoint_folder = self._checkpoint_directory(checkpoint_dir)
        checkpoint_folder.mkdir(parents=True, exist_ok=True)
        gen = self.log[-1]['gen']
        path = generation_checkpoint_path(
            checkpoint_folder,
            self._checkpoint_prefix,
            self.population_size,
            gen,
        )
        payload = {
            "estimator_type": self._checkpoint_prefix,
            "search_config": getattr(self, "_search_config", None),
            "pop": self.pop,
            "log": self.log,
            "gof": self.gof,
            "hof": self.hof,
            "pareto_front": getattr(self, "pareto_front", tools.ParetoFront()),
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
