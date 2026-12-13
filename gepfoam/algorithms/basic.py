"""Offline evolutionary loops for single- and multi-objective GEP search."""
import deap
import random
import warnings
import numpy as np
from ..support.simplification import simplify_for_report

__all__ = ['gep_simple', 'gep_simple_nsga2', 'gep_canonical_nsga2']

def _validate_basic_toolbox(tb):
    """
    Validate the operators in the toolbox *tb* according to our conventions.
    """
    assert hasattr(tb, 'select'), "The toolbox must have a 'select' operator."
    # whether the ops in .pbs are all registered
    for op in tb.pbs:
        assert op.startswith('mut') or op.startswith('cx'), "Operators must start with 'mut' or 'cx' except selection."
        assert hasattr(tb, op), "Probability for a operator called '{}' is specified, but this operator is not " \
                                "registered in the toolbox.".format(op)
    # whether all the mut_ and cx_ operators have their probabilities assigned in .pbs
    for op in [attr for attr in dir(tb) if attr.startswith('mut') or attr.startswith('cx')]:
        if op not in tb.pbs:
            warnings.warn('{0} is registered, but its probability is NOT assigned in Toolbox.pbs. '
                          'By default, the probability is ZERO and the operator {0} will NOT be applied.'.format(op),
                          category=UserWarning)


def _apply_modification(population, operator, pb):
    """
    Apply the modification given by *operator* to each individual in *population* with probability *pb* in place.
    """
    for i in range(len(population)):
        if random.random() < pb:
            population[i], = operator(population[i])
            del population[i].fitness.values
    return population


def _apply_crossover(population, operator, pb):
    """
    Mate the *population* in place using *operator* with probability *pb*.
    """
    for i in range(1, len(population), 2):
        if random.random() < pb:
            population[i - 1], population[i] = operator(population[i - 1], population[i])
            del population[i - 1].fitness.values
            del population[i].fitness.values
    return population


def _generation_indices(prior_generations, n_generations, previous_records):
    """Include generation zero only when no evaluated checkpoint was loaded."""
    first = prior_generations + int(previous_records is not None)
    return range(first, prior_generations + n_generations + 1)


def _next_population(population, toolbox, n_elites):
    """Retain the elite and vary cloned tournament winners for one generation."""
    elites = deap.tools.selBest(population, k=n_elites)
    parents = toolbox.select(population, len(population) - n_elites)
    offspring = [toolbox.clone(ind) for ind in parents]
    for op, pb in toolbox.pbs.items():
        if op.startswith("mut"):
            offspring = _apply_modification(offspring, getattr(toolbox, op), pb)
    for op, pb in toolbox.pbs.items():
        if op.startswith("cx"):
            offspring = _apply_crossover(offspring, getattr(toolbox, op), pb)
    return elites + offspring


def _multiobjective_header(stats, number_of_case):
    if not stats or not number_of_case:
        return []
    return [
        f"{field}_{i}"
        for field in stats.fields
        for i in range(number_of_case)
    ]


def _expand_multiobjective_record(record):
    expanded = {}
    for key, value in record.items():
        arr = np.asarray(value)
        if arr.ndim == 0:
            expanded[key] = value
        else:
            for i, item in enumerate(arr.ravel()):
                expanded[f"{key}_{i}"] = item
    return expanded


def gep_simple(prior_generations, log, population, toolbox, evaluate, n_generations=101, n_elites=1,
               stats=None, generation_of_fame=None, hall_of_fame=None, pareto_front=None,
               stop_cri=None, write_files=False, previous_records=None, verbose=__debug__):
    """Run elitist single-objective GEP evolution.

    The loop evaluates invalid individuals, records statistics, carries the
    best ``n_elites`` forward unchanged, then applies registered mutation and
    crossover operators to the selected offspring.

    Parameters mirror the estimator setup: ``toolbox`` supplies registered
    selection and variation operators, ``evaluate`` returns minimized fitness
    values, and ``previous_records`` resumes stored log/history state.

    Returns
    -------
    tuple
        ``(population, logbook, all_history, candidate_records)``.
        Hall-of-fame objects passed in are updated in place.
    """
    _validate_basic_toolbox(toolbox)
    if log is False and previous_records is None:
        logbook = deap.tools.Logbook()
        logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])
        all_history = []
        candidate_records = {}
        
    else:
        logbook = log
        all_history = previous_records['all_history']
        candidate_records = previous_records['candidate_records']

    
    for gen in _generation_indices(prior_generations, n_generations, previous_records):
        if gen > prior_generations:
            population = _next_population(population, toolbox, n_elites)
            if generation_of_fame is not None:
                generation_of_fame.clear()

        invalid_individuals = [ind for ind in population if not ind.fitness.valid]
        
        fitnesses = toolbox.map(evaluate, invalid_individuals)
        
        for ind, fit in zip(invalid_individuals, fitnesses):
            fit_scalar = fit[0] if isinstance(fit, tuple) else fit
            ind.fitness.values = (fit_scalar,) * len(ind.fitness.weights)
            
        # record statistics and log
        if generation_of_fame is not None:
            generation_of_fame.update(population)        
        if hall_of_fame is not None:
            hall_of_fame.update(population)
            
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=len(invalid_individuals), **record)

        if verbose:
            print(logbook.stream)
        
        # because ind.fitness.values is always in a form of tuple
        candidate_records.update({str(ind.fitness.values[0]): [ind, ind.fitness.values]
                            for ind in population if ind.fitness.values[0] < 1e20})
        
        if write_files:
            # generate all_history Only record the first 200 inds.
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
            
            
        if not stop_cri is None:
            for ind in deap.tools.selBest(population, k=n_elites):
                stop = False
                if ind.fitness.values[0] < stop_cri:
                    stop = True
                    break
            if stop is True:
                break 
            
        
    candidate_records_sorted = dict(sorted(candidate_records.items(), key=lambda item: item[1][1]))
    
    return population, logbook, all_history, candidate_records_sorted
                


def gep_simple_nsga2(prior_generations, log, population, toolbox, evaluate, n_generations=101, n_elites=1,
               stats=None, generation_of_fame=None, hall_of_fame=None, pareto_front=None,
               stop_cri=None, write_files=False, number_of_case=None, previous_records=None, verbose=__debug__):
    """Run the compact NSGA-II style loop used for offline multi-case fits."""
    _validate_basic_toolbox(toolbox)
    if log is False and previous_records is None:
        logbook = deap.tools.Logbook()
        # header is finalized after first generation once multi-objective fields are known
        logbook.header = ['gen', 'nevals'] + _multiobjective_header(stats, number_of_case)
        all_history = []
        candidate_records = {}
        
    else:
        logbook = log
        all_history = previous_records['all_history']
        candidate_records = previous_records['candidate_records']

    
    for gen in _generation_indices(prior_generations, n_generations, previous_records):
        if gen > prior_generations and generation_of_fame is not None:
            generation_of_fame.clear()
        assert number_of_case >= 2, "NSGA2 is only applicable in multi-objective evolution"
        
        # replication
        offspring = [toolbox.clone(ind) for ind in population]
        # mutation
        for op in toolbox.pbs:
            if op.startswith('mut'):
                offspring = _apply_modification(offspring, getattr(toolbox, op), toolbox.pbs[op])

        # crossover
        for op in toolbox.pbs:
            if op.startswith('cx'):
                offspring = _apply_crossover(offspring, getattr(toolbox, op), toolbox.pbs[op])
                
        
        population = population + offspring
            

        invalid_individuals = [ind for ind in population if not ind.fitness.valid]
        

        fitnesses = toolbox.map(evaluate, invalid_individuals)
        
        for ind, fit in zip(invalid_individuals, fitnesses):
            ind.fitness.values = fit
            
        population = toolbox.select(population)
        # record statistics and log
        if generation_of_fame is not None:
            generation_of_fame.update(population)        
        if hall_of_fame is not None:
            hall_of_fame.update(population)
        if pareto_front is not None:
            pareto_front.update(population)
            
        record = _expand_multiobjective_record(stats.compile(population)) if stats else {}

        logbook.record(gen=gen, nevals=len(invalid_individuals), **record)

        if verbose:
            print(logbook.stream)
        
        candidate_records.update({str(tuple(ind.fitness.values)): [ind, tuple(ind.fitness.values)]
                            for ind in population if all(v < 1e20 for v in ind.fitness.values)})
        
        if write_files:
            # generate all_history Only record the first 200 inds.
            if len(generation_of_fame) > 200:
                valid_individuals = list(generation_of_fame[:200]) 
            else: 
                valid_individuals = list(generation_of_fame) 
            if gen == 0 and verbose >= 2:
                print(f"{len(valid_individuals)} individuals will be recorded")
            
            generation = [gen] * len(valid_individuals)
            
            exprs = [simplify_for_report(ind) for ind in valid_individuals]
                    
            fits = [ind.fitness.values for ind in valid_individuals]
            
            for i, j, k in zip(generation, exprs, fits):
                all_history.append([i, j, k])

            
            
    candidate_records_sorted = dict(sorted(candidate_records.items(), key=lambda item: sum(item[1][1]) / len(item[1][1])))
    
    return population, logbook, all_history, candidate_records_sorted


def gep_canonical_nsga2(prior_generations, log, population, toolbox, evaluate, n_generations=101, n_elites=1,
               stats=None, generation_of_fame=None, hall_of_fame=None, pareto_front=None,
               stop_cri=None, write_files=False, number_of_case=None, previous_records=None, verbose=__debug__):
    """
    Canonical NSGA-II style evolution for multi-objective regression.

    Workflow:
      1) Evaluate current parent population.
      2) Build mating pool with dominance/crowding tournament.
      3) Apply variation on cloned mates to create offspring.
      4) Evaluate offspring.
      5) Apply NSGA-II environmental selection on parents + offspring.
    """
    _validate_basic_toolbox(toolbox)
    if log is False and previous_records is None:
        logbook = deap.tools.Logbook()
        logbook.header = ['gen', 'nevals'] + _multiobjective_header(stats, number_of_case)
        all_history = []
        candidate_records = {}
    else:
        logbook = log
        all_history = previous_records['all_history']
        candidate_records = previous_records['candidate_records']

    for gen in _generation_indices(prior_generations, n_generations, previous_records):
        if gen > prior_generations and generation_of_fame is not None:
            generation_of_fame.clear()
        assert number_of_case >= 2, "NSGA2 is only applicable in multi-objective evolution"

        # 1) Evaluate parents (invalid only)
        invalid_parents = [ind for ind in population if not ind.fitness.valid]
        fitnesses = toolbox.map(evaluate, invalid_parents)
        for ind, fit in zip(invalid_parents, fitnesses):
            ind.fitness.values = fit

        # Ensure rank/crowding distance are assigned before DCD mating selection.
        population = toolbox.select(population)

        # 2) Build mating pool with DCD tournament.
        pop_size = len(population)
        dcd_k = pop_size - (pop_size % 4)
        mating_pool = []
        if dcd_k > 0:
            mating_pool.extend(deap.tools.selTournamentDCD(population, dcd_k))
        remainder = pop_size - dcd_k
        if remainder > 0:
            # selTournamentDCD requires groups of 4. Use random fill for small remainder.
            mating_pool.extend(deap.tools.selRandom(population, remainder))

        # 3) Variation on cloned mating pool.
        offspring = [toolbox.clone(ind) for ind in mating_pool]
        for op in toolbox.pbs:
            if op.startswith('mut'):
                offspring = _apply_modification(offspring, getattr(toolbox, op), toolbox.pbs[op])
        for op in toolbox.pbs:
            if op.startswith('cx'):
                offspring = _apply_crossover(offspring, getattr(toolbox, op), toolbox.pbs[op])

        # 4) Evaluate offspring (invalid only)
        invalid_offspring = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(evaluate, invalid_offspring)
        for ind, fit in zip(invalid_offspring, fitnesses):
            ind.fitness.values = fit

        # 5) NSGA-II environmental selection on combined population.
        population = toolbox.select(population + offspring)

        if generation_of_fame is not None:
            generation_of_fame.update(population)
        if hall_of_fame is not None:
            hall_of_fame.update(population)
        if pareto_front is not None:
            pareto_front.update(population)

        record = _expand_multiobjective_record(stats.compile(population)) if stats else {}
        logbook.record(
            gen=gen,
            nevals=len(invalid_parents) + len(invalid_offspring),
            **record
        )
        if verbose:
            print(logbook.stream)

        candidate_records.update({str(tuple(ind.fitness.values)): [ind, tuple(ind.fitness.values)]
                            for ind in population if all(v < 1e20 for v in ind.fitness.values)})

        if write_files:
            if len(generation_of_fame) > 200:
                valid_individuals = list(generation_of_fame[:200])
            else:
                valid_individuals = list(generation_of_fame)
            if gen == 0 and verbose >= 2:
                print(f"{len(valid_individuals)} individuals will be recorded")

            generation = [gen] * len(valid_individuals)
            exprs = [simplify_for_report(ind) for ind in valid_individuals]

            fits = [ind.fitness.values for ind in valid_individuals]
            for i, j, k in zip(generation, exprs, fits):
                all_history.append([i, j, k])

                
    candidate_records_sorted = dict(sorted(candidate_records.items(), key=lambda item: sum(item[1][1]) / len(item[1][1])))
    
    return population, logbook, all_history, candidate_records_sorted
    
