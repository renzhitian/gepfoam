# coding=utf-8
"""
Genome generation utilities for scalar and tensor GEP individuals.
"""
import random
from ._util import _choose_a_terminal


def generate_genome(pset, head_length):
    """Generate a scalar gene genome for the given primitive set."""
    h = head_length
    functions = pset.functions
    terminals = pset.terminals

    n_max = max(p.arity for p in functions)  # max arity
    t = h * (n_max - 1) + 1
    expr = [None] * (h + t)
    # head part: initialized with both functions and terminals
    for i in range(h):
        if random.random() < 0.5:
            expr[i] = random.choice(functions)
        else:
            expr[i] = _choose_a_terminal(terminals)
    # tail part: only terminals are allowed
    for i in range(h, h + t):
        expr[i] = _choose_a_terminal(terminals)
    return expr

def generate_p_genome(hset, head_length):
    """Generate a plasmid mask for a tensor host gene.

    The mask contains plasmid placeholder terminals and ``None`` entries. The
    host gene later supplies tensor-basis structure at the same positions.
    """
    h = head_length
    functions = hset.host_functions
    terminals = hset.p_terminals

    n_max = max(p.arity for p in functions)  # max arity
    t = h * (n_max - 1) + 1
    expr = [None] * (h + t)
    # head part: initialized with both None and terminals
    for i in range(h):
        if random.random() < 0.5: # a bit less possibly attach a p to host gene. This is how to control the plasmid density on the host genes.
            expr[i] = random.choice(terminals)
        else:
            expr[i] = None
    # tail part: higher terminals are allowed
    for i in range(h, h + t):
        if random.random() < 0.8: # a bit more possibly attach a p to host gene.
            expr[i] = random.choice(terminals)
        else:
            expr[i] = None
    return expr

def generate_host_genome(hset, head_length):
    """Generate a tensor host-gene genome."""
    
    h = head_length
    host_functions = hset.host_functions
    host_terminals = hset.host_terminals

    n_max = max(p.arity for p in host_functions)  # max arity
    t = h * (n_max - 1) + 1
    expr = [None] * (h + t)
    # head part: initialized with both functions and terminals
    for i in range(h):
        if random.random() < 0.5:
            expr[i] = random.choice(host_functions)
        else:
            expr[i] = random.choice(host_terminals)
    # tail part: only terminals are allowed
    for i in range(h, h + t):
        expr[i] = random.choice(host_terminals)
    return expr


def generate_homeotic_genome(pset, head_length):
    """Generate a homeotic linker genome."""
    
    h = head_length
    functions = pset.homeotic_functions
    homeotic_terminals = pset.homeotic_terminals

    n_max = max(p.arity for p in functions)  # max arity
    t = h * (n_max - 1) + 1
    expr = [None] * (h + t)
    # head part: initialized with both functions and terminals
    for i in range(h):
        if random.random() < 0.5:
            expr[i] = random.choice(functions)
        else:
            expr[i] = random.choice(homeotic_terminals)
    # tail part: only terminals are allowed
    for i in range(h, h + t):
        expr[i] = random.choice(homeotic_terminals)
    return expr


def generate_dc(rnc_array_length, dc_length):
    """Generate a Dc domain indexing a random-numerical-constant array."""
    return [random.randint(0, rnc_array_length - 1) for _ in range(dc_length)]
