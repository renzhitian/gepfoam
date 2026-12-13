"""Offline single-objective GEP evolution with linear scaling."""
import deap
from .basic import _generation_indices, _next_population, _validate_basic_toolbox
from ..support.simplification import simplify_for_report


__all__ = ['gep_linear_scaling', 'linear_scaling_simplify']


def linear_scaling_simplify(individual):
    """Return the simplified symbolic expression with affine scaling applied."""
    return simplify_for_report(individual)


def gep_linear_scaling(prior_generations, log, population, toolbox, evaluate, n_generations=100, n_elites=1,
                       stats=None, generation_of_fame=None, hall_of_fame=None,
                       stop_cri=None, write_files=True, previous_records=None, verbose=__debug__):
    """Run single-objective GEP evolution with per-individual affine scaling.

    The evaluator returns ``(fitness, (a, b))`` for each individual. The search
    stores ``a`` and ``b`` on the individual, uses the minimized fitness for
    selection, and records simplified scaled expressions when reporting is
    enabled.
    """
    _validate_basic_toolbox(toolbox)
    if log is False and previous_records is None:
        logbook = deap.tools.Logbook()
        logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])
        
        convergence_history = []
        all_history = []
        accumulated_history = []
        candidate_records = {}
        
    else:
        logbook = log
        convergence_history = previous_records['convergence_history']
        all_history = previous_records['all_history']
        accumulated_history = previous_records['accumulated_history']
        candidate_records = previous_records['candidate_records']
        
    for gen in _generation_indices(prior_generations, n_generations, previous_records):
        if gen > prior_generations:
            population = _next_population(population, toolbox, n_elites)
            if generation_of_fame is not None:
                generation_of_fame.clear()
        invalid_individuals = [ind for ind in population if not ind.fitness.valid]
        
        fitnesses = toolbox.map(evaluate, invalid_individuals)
            
        for ind, fit in zip(invalid_individuals, fitnesses):
            ind.fitness.values = tuple(fit[0] * abs(weight) for weight in ind.fitness.weights)
            ind.coef.values = fit[1]
                
        if generation_of_fame is not None:
            generation_of_fame.update(population)
        if hall_of_fame is not None:
            hall_of_fame.update(population)
            
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=len(invalid_individuals), **record)
        if verbose:
            print(logbook.stream)
        
        candidate_records.update({str(ind.fitness.values[0]): [ind, ind.fitness.values[0]]
                            for ind in population if ind.fitness.values[0] < 1e20})
        
        if write_files:
            # Record the best candidates for reporting, capped to keep files compact.
            if len(generation_of_fame) > 200:
                valid_individuals = list(generation_of_fame[:200]) 
            else: 
                valid_individuals = list(generation_of_fame) 
            if gen == 0 and verbose >= 2:
                print(f"{len(valid_individuals)} individuals will be recorded")
                
            generation = [gen] * len(valid_individuals)
            exprs = [simplify_for_report(ind) for ind in valid_individuals]
                
            fits = [ind.fitness.values[0] for ind in valid_individuals]
            
            for i, j, k in zip(generation, exprs, fits):
                all_history.append([i, j, k])
            
            convergence_history.append([gen, exprs[0], fits[0]])

        if stop_cri is not None:
            for ind in deap.tools.selBest(population, k=n_elites):
                stop = False
                if ind.fitness.values[0] < stop_cri:
                    stop = True
                    break
            if stop is True:
                break       


            

    return (
        population,
        logbook,
        convergence_history,
        all_history,
        accumulated_history,
        dict(sorted(candidate_records.items(), key=lambda item: item[1][1])),
    )
