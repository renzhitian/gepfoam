"""Offline single-objective GEP evolution with linear scaling."""
import deap
import random
import warnings
from ..support.simplification import simplify, simplify_for_report


__all__ = ['gep_linear_scaling', 'linear_scaling_simplify']


def linear_scaling_simplify(individual):
    """Return the simplified symbolic expression with affine scaling applied."""
    simplified_model = simplify(individual)
    return simplified_model * individual.coef.values[0] + individual.coef.values[1]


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
        
    for gen in range(prior_generations, prior_generations + n_generations + 1):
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


        if gen == prior_generations + n_generations:
            break

        # selection with elitism
        elites = deap.tools.selBest(population, k=n_elites)
        offspring = toolbox.select(population, len(population) - n_elites)

        # replication
        offspring = [toolbox.clone(ind) for ind in offspring]

        # mutation
        for op in toolbox.pbs:
            if op.startswith('mut'):
                offspring = _apply_modification(offspring, getattr(toolbox, op), toolbox.pbs[op])

        # crossover
        for op in toolbox.pbs:
            if op.startswith('cx'):
                offspring = _apply_crossover(offspring, getattr(toolbox, op), toolbox.pbs[op])

        population = elites + offspring
        if generation_of_fame is not None and gen != prior_generations + n_generations:
            generation_of_fame.clear()
            

    return (
        population,
        logbook,
        convergence_history,
        all_history,
        accumulated_history,
        dict(sorted(candidate_records.items(), key=lambda item: item[1][1])),
    )
