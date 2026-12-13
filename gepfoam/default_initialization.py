"""Default constructor parameters for the public GEP estimators."""
import operator

default_params = {
    # Estimator mode. Scalar estimators keep this False; tensor estimators set it True.
    'TENSOR': False,

    # Enable multi-objective tensor regression.
    'NSGA2': False,
    
    # Use the canonical NSGA-II parent/offspring loop for multi-case regression.
    'canonical_nsga2': False,

    # Refine ephemeral constants in selected individuals during evolution.
    'LOCAL_OPTIMIZER': False,

    # Fit an affine correction a * expression + b during evaluation.
    'LINEAR_SCALING': False,

    # Use a homeotic linker gene instead of a fixed linker function.
    'homeotic': False,

    # Number of independent data cases used in multi-case regression.
    'number_of_case': 1,

    # Population size in each generation
    'population_size': 20,

    # Maximum replacement draws for duplicate expressions in a fresh population.
    'initial_population_max_attempts': 10000,

    # Maximum number of generations
    'generations': 200,

    # Tournament size used in tournament selection
    'tournament_size': 3,

    # Number of plasmid/scalar genes in a chromosome.
    'n_genes': 2,

    # The number of genes in a HostChromosome
    'n_genes_host': 2,

    # Linking function (e.g., operator.add)
    'linker': operator.add,

    # Main scalar-gene or tensor plasmid-gene head length.
    'head_length': 3,

    # Host gene head length, only used in tensor regression
    'head_length_host': 3,

    # Head length of homeotic gene, preferably a small value
    'head_length_homeotic': 3,

    # Local optimizer period in generations.
    'opt_period': 20,

    # Number of elite individuals locally optimized at each optimizer step.
    'opt_selector': 2,

    # Stop when the minimized fitness reaches this threshold.
    'stopping_criteria': None,

    # Functions used in scalar or tensor plasmid genes.
    'function_set': ('add', 'sub', 'mul', '_protected_div'),

    # Functions used in HostChromosome's genes
    'host_function_set': None,

    # Functions used in homeotic gene
    'homeotic_function_set': None,

    # Use ephemeral terminals to represent numeric constants.
    'ephemeral_constant': True,

    # Range for generated ephemeral constants.
    'range_gen_rnc': (-2., 2.),

    # Bounds for local optimization of ephemeral constants.
    'rng_opt_bounds': (-100, 100),

    # Public fitness metric. Supported values: 'nmse', 'nmae' and 'r2'.
    'metric': 'nmse',

    # Parsimony penalty applied to expression complexity during fitness evaluation.
    'parsimony_coefficient': 0.001,

    # Scale genetic-operation probabilities.
    'factor': 1,

    # Number of random numeric constants registered in each primitive set.
    'n_rnc': 1,

    # Scaling factor applied to the target before regression.
    'y_transform': 1,

    # Feature names. If None, generated as [x_0, x_1, ...].
    'feature_names': None,

    # Tensor-basis names. If None, generated as [T_0, T_1, ...].
    'tensor_names': None,

    # If True, resume from the newest checkpoint in the offline reporting directory.
    'warm_start': False,

    # Directory used by save_checkpoint() and warm_start. If None, checkpoints
    # are stored under the estimator's offline reporting directory.
    'checkpoint_dir': None,

    # Optional external hall-of-fame object.
    'hall_of_fame': None,

    # Reserved for lower-memory history storage where supported.
    'low_memory': False,

    # Write convergence history for offline regression.
    'write_files': False,

    # 0: quiet, 1: print logbook, 2: include detailed local-optimizer messages.
    'verbose': 0,

    # Random seed for evolution
    'random_state': 42,

    # Default output folder
    'reporting_path': 'output/'
}
