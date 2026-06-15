"""Offline single-objective GEP evolution with local constant optimization."""
import deap
import random
import warnings
from ..support.simplification import simplify_for_report

__all__ = ['gep_local_optimize', 'gep_local_optimize_linear_scaling']


def _primary_fitness_value(fit):
    """Normalize evaluation output to a scalar fitness value."""
    if isinstance(fit, (tuple, list)):
        if len(fit) == 0:
            return 1e30
        return fit[0]
    return fit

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


def _validate_local_optimizer_config(population, opt_period, opt_selector):
    """Validate local optimizer scheduling parameters."""
    if opt_period < 1:
        raise ValueError("opt_period must be at least 1.")
    if opt_selector < 1:
        raise ValueError("opt_selector must be at least 1.")
    if len(population) <= opt_selector:
        raise ValueError("population size must be larger than opt_selector.")


def _evaluate_invalid(population, toolbox, evaluate, *, linear_scaling=False):
    """Evaluate invalid individuals and return the number evaluated."""
    invalid_individuals = [ind for ind in population if not ind.fitness.valid]
    fitnesses = toolbox.map(evaluate, invalid_individuals)

    for ind, fit in zip(invalid_individuals, fitnesses):
        if linear_scaling:
            ind.fitness.values = tuple(fit[0] * abs(weight) for weight in ind.fitness.weights)
            ind.coef.values = fit[1]
        else:
            fit0 = _primary_fitness_value(fit)
            ind.fitness.values = tuple(fit0 * abs(weight) for weight in ind.fitness.weights)

    return len(invalid_individuals)


def _apply_local_optimizer(population, toolbox, evaluate, opt_selector, *, linear_scaling=False):
    """Optimize cloned elites and evaluate any invalid optimized individuals."""
    best_one = deap.tools.selBest(population, k=1)
    elites = deap.tools.selBest(population, k=opt_selector)
    elites_for_optimizing = [toolbox.clone(ind) for ind in elites]
    optimized_elites = [toolbox.clone(toolbox.optimizer(ind)) for ind in elites_for_optimizing]

    offspring = toolbox.select(population, len(population) - len(optimized_elites) - 1)
    offspring = [toolbox.clone(ind) for ind in offspring]
    population = best_one + optimized_elites + offspring

    nevals = _evaluate_invalid(population, toolbox, evaluate, linear_scaling=linear_scaling)
    return population, nevals


def _update_archives(population, generation_of_fame, hall_of_fame):
    """Update per-generation and global best-individual archives."""
    if generation_of_fame is not None:
        generation_of_fame.update(population)
    if hall_of_fame is not None:
        hall_of_fame.update(population)


def gep_local_optimize(prior_generations, log, population, toolbox, evaluate, n_generations=101, n_elites=1,
            stats=None, generation_of_fame=None, hall_of_fame=None, 
            stop_cri=None, write_files=False, opt_period=30, opt_selector=2, previous_records=None, 
            verbose=__debug__,
            ):
    """Run GEP evolution with periodic local optimization of constants.

    Every ``opt_period`` generations, the best ``opt_selector`` individuals are
    cloned and passed through ``toolbox.optimizer`` before selection and
    variation continue. The function maintains convergence/history records for
    estimator reporting and updates hall-of-fame objects in place.
    """
    
    _validate_local_optimizer_config(population, opt_period, opt_selector)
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
        nevals = _evaluate_invalid(population, toolbox, evaluate)
                
        if gen >= opt_period and gen % opt_period == 0:
            if gen == opt_period and verbose:
                print(f"local optimization starts at generation {gen}")
            population, opt_nevals = _apply_local_optimizer(
                population,
                toolbox,
                evaluate,
                opt_selector,
            )
            nevals += opt_nevals

        _update_archives(population, generation_of_fame, hall_of_fame)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=nevals, **record)

        if verbose:
            print(logbook.stream)
            
        candidate_records.update({str(ind.fitness.values[0]): [ind, ind.fitness.values[0]]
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
            
            convergence_history.append([gen, exprs[0], fits[0]])
        

        if not stop_cri is None:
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

        # replace the current population with the offsprings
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
    

def gep_local_optimize_linear_scaling(prior_generations, log, population, toolbox, evaluate, n_generations=101, n_elites=1,
            stats=None, generation_of_fame=None, hall_of_fame=None,
            stop_cri=None, write_files=False, opt_period=30, opt_selector=2, previous_records=None,
            verbose=__debug__,
            ):
    """Run GEP evolution with local constant optimization and linear scaling.

    Evaluation returns both a minimized fitness value and affine scaling
    coefficients. The coefficients are stored on each individual while the
    search periodically improves ephemeral constants through
    ``toolbox.optimizer``.
    """
    
    _validate_local_optimizer_config(population, opt_period, opt_selector)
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
        nevals = _evaluate_invalid(population, toolbox, evaluate, linear_scaling=True)
            
        if gen >= opt_period and gen % opt_period == 0:
            if gen == opt_period and verbose:
                print(f"local optimization starts at generation {gen}")
            population, opt_nevals = _apply_local_optimizer(
                population,
                toolbox,
                evaluate,
                opt_selector,
                linear_scaling=True,
            )
            nevals += opt_nevals

        _update_archives(population, generation_of_fame, hall_of_fame)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=gen, nevals=nevals, **record)

        if verbose:
            print(logbook.stream)
        
        candidate_records.update({str(ind.fitness.values[0]): [ind, ind.fitness.values[0]]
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
            
            convergence_history.append([gen, exprs[0], fits[0]])
        

        if not stop_cri is None:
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

        # replace the current population with the offsprings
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
