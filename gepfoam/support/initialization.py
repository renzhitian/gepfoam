"""Build fresh offline populations with distinct symbolic expressions."""

from numbers import Integral

from .simplification import _simplify_from_strs


def make_unique_population(toolbox, size, max_attempts):
    """Keep first occurrences in place and refill duplicate slots in draw order.

    The budget counts replacement candidates across all rounds. Cache each
    parsed expression for this run so a simplification timeout cannot give
    the same input two different keys. Clone accepted models individually
    to keep their mutable state independent.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, Integral) or max_attempts < 0:
        raise ValueError("initial_population_max_attempts must be a nonnegative integer")

    population = [None] * size
    expressions = [None] * size
    seen = set()
    cache = {}

    def distinct_draws(count):
        """Yield accepted draws with their original positions in the batch."""
        batch = toolbox.population(n=count)
        codes, symbols = toolbox.parse_to_strs(batch)
        if len(batch) != count or len(codes) != count:
            raise ValueError("Expected one candidate and one expression per draw.")

        for index, (candidate, code) in enumerate(zip(batch, codes)):
            if code not in cache:
                cache[code] = str(_simplify_from_strs(code, symbols)).strip()
            key = cache[code]
            if key in seen:
                continue
            seen.add(key)
            yield index, toolbox.clone(candidate), key

    for index, candidate, key in distinct_draws(size):
        population[index] = candidate
        expressions[index] = key

    pending = [i for i, model in enumerate(population) if model is None]
    initial_duplicates = len(pending)
    attempts = rounds = 0
    rejected = initial_duplicates
    while pending:
        count = min(len(pending), int(max_attempts) - attempts)
        if not count:
            raise RuntimeError(
                f"Could not initialize {size} distinct model expressions: "
                f"found {len(seen)} after {attempts} replacement draws. "
                "Increase initial_population_max_attempts or enlarge the search space."
            )
        filled = 0
        for _, candidate, key in distinct_draws(count):
            index = pending[filled]
            population[index] = candidate
            expressions[index] = key
            filled += 1
        rejected += count - filled
        pending = pending[filled:]
        attempts += count
        rounds += 1

    return population, {
        "requested_size": size,
        "unique_count": len(seen),
        "initial_duplicates": initial_duplicates,
        "duplicates_rejected": rejected,
        "replacement_draws": attempts,
        "replacement_rounds": rounds,
        "max_replacement_draws": int(max_attempts),
        "criterion": "simplified expression string",
        "simplified_expressions": expressions,
    }
