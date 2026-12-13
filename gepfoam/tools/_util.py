"""
Some utility functions used internally.
"""


import numpy as np
import numbers

import random
import copy
from ..core.symbol import EphemeralTerminal


def check_random_state(seed):
    """Turn seed into a np.random.RandomState instance

    Parameters
    ----------
    seed : None | int | instance of RandomState
        If seed is None, return the RandomState singleton used by np.random.
        If seed is an int, return a new RandomState instance seeded with seed.
        If seed is already a RandomState instance, return it.
        Otherwise raise ValueError.

    """
    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    if isinstance(seed, (numbers.Integral, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError('%r cannot be used to seed a numpy.random.RandomState'
                     ' instance' % seed)



def _choose_a_terminal(terminals):
    """
    Choose a terminal from the given list *terminals* randomly.

    :param terminals: iterable, terminal set
    :return: a terminal
    """
    terminal = random.choice(terminals)
    if isinstance(terminal, EphemeralTerminal):  # an Ephemeral
        terminal = copy.deepcopy(terminal)  # generate a new one
        terminal.update_value()
    return terminal


def _choose_a_head_symbol(functions, terminals):
    """Draw uniformly over the entries of both lists, counting repetitions."""
    n_functions = len(functions)
    total = n_functions + len(terminals)
    if not total:
        raise ValueError("Cannot sample from an empty primitive pool.")
    if random.randrange(total) < n_functions:
        return random.choice(functions)
    return _choose_a_terminal(terminals)

