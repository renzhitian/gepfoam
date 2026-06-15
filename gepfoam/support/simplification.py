# coding=utf-8
"""Symbolic simplification utilities for fitted GEP individuals."""

import operator
from ..core.entity import KExpression, Chromosome, Gene, HomeoticGene, TensorChromosome
from ..core.symbol import Function, Terminal, SymbolTerminal, EphemeralTerminal, HomeoticTerminal, PTerminal
import numpy as np
import sympy as sp
from timeout_decorator import timeout
from sympy.core.function import count_ops
import re


__all__ = [
    'parse_population_to_strs',
    '_simplify_from_strs',
    'simplify',
    'simplify_for_report',
    '_simplify_host_kexpression',
    '_is_gene_like',
    '_is_chromosome_like',
    '_is_homeotic_gene_like',
    '_is_tensor_chromosome_like',
]


def _is_gene_like(genome):
    """Return whether an object behaves like a GEP gene."""
    return (
        isinstance(genome, (Gene, HomeoticGene))
        or (
            isinstance(genome, list)
            and hasattr(genome, "kexpression")
            and not hasattr(genome, "linker")
        )
    )


def _is_homeotic_gene_like(genome):
    """Return whether an object behaves like a homeotic gene."""
    return (
        isinstance(genome, HomeoticGene)
        or (
            isinstance(genome, list)
            and type(genome).__name__ == "HomeoticGene"
            and hasattr(genome, "kexpression")
        )
    )


def _has_gene_entries(genome):
    """Return whether a sequence contains gene-like objects."""
    return all(hasattr(gene, "kexpression") for gene in genome)


def _is_chromosome_like(genome):
    """Return whether an object behaves like a scalar chromosome."""
    return (
        isinstance(genome, Chromosome)
        or (
            isinstance(genome, list)
            and hasattr(genome, "linker")
            and not hasattr(genome, "host")
            and _has_gene_entries(genome)
        )
    )


def _is_tensor_chromosome_like(genome):
    """Return whether an object behaves like a tensor chromosome."""
    return (
        isinstance(genome, TensorChromosome)
        or (
            isinstance(genome, list)
            and hasattr(genome, "host")
            and hasattr(genome, "linker")
            and _has_gene_entries(genome)
        )
    )

def count_complexity(expr):
    """Return the SymPy operation count for an expression when possible."""
    try:
        @timeout(5)
        def count_(epr):
            return count_ops(epr)
        return count_(expr)

    except Exception:
        # Some generated expressions cannot be converted or counted reliably.
        return -100
        


class AQ(sp.Function):
    """SymPy representation of the analytic quotient primitive."""

    @classmethod
    def eval(cls, a, b):
        """Evaluate the analytic quotient."""
        return a/(0.0000001+b**2)**0.5
    


class protected_div(sp.Function):
    """SymPy representation of protected division."""

    @classmethod
    def eval(cls, a, b):
        """Evaluate protected division."""
        if np.isscalar(b):
            if operator.abs(b) < 1e-6:
                b = 1e-6
        # else:
        #     b[abs(b) < 1e-6] = 1e-6
        return a/b


class rdiv(sp.Function):
    """SymPy representation of regularized division."""

    @classmethod
    def eval(cls, a):
        """Regularized division - without singularity at zero."""
        return a / (1 + a**2)


class protected_log10(sp.Function):
    """SymPy representation of protected base-10 logarithm."""

    @classmethod
    def eval(cls, a):
        """Evaluate the protected base-10 logarithm."""
        try:
            if abs(a) > 0.001:
                return sp.log(np.abs(a), 10)
            else:
                return 0.
        except Exception:
            return sp.log(np.abs(a), 10)
        

class protected_log(sp.Function):
    """SymPy representation of protected natural logarithm."""

    @classmethod
    def eval(cls, a):
        """Evaluate the protected natural logarithm."""
        try:
            if abs(a) > 0.001:
                return sp.log(np.abs(a))
            else:
                return 0.
        except Exception:
            return sp.log(np.abs(a))
    
    
class protected_sqrt(sp.Function):
    """SymPy representation of protected square root."""

    @classmethod
    def eval(cls, a):
        """Evaluate the protected square root."""
        a = operator.abs(a)
        return sp.sqrt(a)
    
    
class pow_2(sp.Function):
    """SymPy representation of the square primitive."""

    @classmethod
    def eval(cls, a):
        """Evaluate the square primitive."""
        return operator.pow(a, 2)


class pow_3(sp.Function):
    """SymPy representation of the cube primitive."""

    @classmethod
    def eval(cls, a):
        """Evaluate the cube primitive."""
        return a**3
    
    
class pow_2_3(sp.Function):
    """SymPy representation of the two-thirds power primitive."""

    @classmethod
    def eval(cls, a):
        """Evaluate the two-thirds power primitive."""
        return a**(2/3)
    
class pow_3_2(sp.Function):
    """SymPy representation of the three-halves power primitive."""

    @classmethod
    def eval(cls, a):
        """Evaluate the three-halves power primitive."""
        return a**1.5
    
    
DEFAULT_SYMBOLIC_FUNCTION_MAP = {
    operator.and_.__name__: sp.And,
    operator.or_.__name__: sp.Or,
    operator.not_.__name__: sp.Not,
    'add': operator.add,
    'sub': operator.sub,
    'mul': operator.mul,
    'div': operator.truediv,
    'neg': operator.neg,
    'pow': operator.pow,
    'abs': operator.abs,
    operator.floordiv.__name__: operator.floordiv,
    operator.truediv.__name__: operator.truediv,
    np.log.__name__: sp.log,
    'sin': sp.sin,
    'cos': sp.cos,
    'tan': sp.tan,
    'tanh': sp.tanh,
    'sqrt': sp.sqrt,
    'exp': sp.exp,
    '_AQ': AQ,
    '_protected_div': protected_div,
    '_rdiv': rdiv,
    '_protected_log10': protected_log10,
    '_protected_log': protected_log,
    '_protected_sqrt': protected_sqrt,
    '_pow_two': pow_2 
}
DEFAULT_SYMBOLIC_STR_MAP = {
    '_protected_div': '_AAA_',
    '_rdiv': '_BBB_',
    '_protected_log10': '_GGG_',
    '_protected_log': '_CCC_',
    '_protected_sqrt': '_DDD_',
    '_pow_two': '_EEE_',
    'tanh': '_FFF_',
    'sqrt': 'sp.sqrt',
    'add': 'operator.add',
    'sub': 'operator.sub',
    'mul': 'operator.mul',
    'div': 'operator.truediv',
    'neg': 'operator.neg',
    'pow': 'operator.pow',
    'abs': 'operator.abs',
    'log': 'sp.log',
    'sin': 'sp.sin',
    'cos': 'sp.cos',
    'tan': 'sp.tan',
    'exp': 'sp.exp',
    '_AQ': 'AQ',
    '_AAA_': 'protected_div',
    '_BBB_': 'rdiv',
    '_GGG_': 'protected_log10',
    '_CCC_': 'protected_log',
    '_DDD_': 'protected_sqrt',
    '_EEE_': 'pow_2',
    '_FFF_': 'sp.tanh',
    
}

def parse_population_to_strs(population, pset, hset=None):
    """Convert individuals into lambda-code strings and SymPy symbols."""
    codes = []
    if hset is not None:
        symbols_ = tuple(sp.Symbol(name) for name in pset.input_names + hset.input_names)
    else:
        symbols_ = tuple(sp.Symbol(name) for name in pset.input_names)
        
    for genome in population:
        code = str(genome)
        if hasattr(genome, 'coef'):
            code = f"add(mul({code}, {genome.coef.values[0]}), {genome.coef.values[1]})"
        for old, new in DEFAULT_SYMBOLIC_STR_MAP.items():
            code = code.replace(old, new)
        if hset is not None:
            args = ', '.join(pset.input_names + hset.input_names)
        else:
            args = ', '.join(pset.input_names)
        code =  'lambda {}: {}'.format(args, code)
        codes.append(code)
    return codes, symbols_
    
def _simplify_from_strs(code, symbols):
    try:
        @timeout(5)
        def bounded_lambda(c, s):
            func = eval(c)
            sym_expr = sp.Lambda(s, func(*s)).rcall(*s)
            return sym_expr
        sym_expr = bounded_lambda(code, symbols)
    except Exception:
        # Keep a readable expression body when a full SymPy conversion times out.
        try:
            @timeout(5)
            def clean_code(code):
                expr = code.split(":")[1]
                functions = list(DEFAULT_SYMBOLIC_FUNCTION_MAP.keys())
                pattern = r'\w+\.(?:' + '|'.join(functions) + r')'
                result = re.sub(pattern, lambda x: x.group(0).split('.')[1], expr)
                return result
            result = clean_code(code)
        except Exception:
            result = 1e20
        return result

    try:
        @timeout(5)
        def bounded_simplify(r):
            return sp.simplify(r, ratio=1, inverse=True, hyperbolic=True)
        expr = bounded_simplify(sym_expr)
    except Exception:
        expr = sym_expr
    return expr


def _simplify_kexpression(expr, symbolic_function_map):
    """Convert a K-expression into a SymPy expression."""
    assert len(expr) > 0
    if len(expr) == 1:  # must be a single terminal
        t = expr[0]
        assert isinstance(t, Terminal), 'A K-expression of length 1 must only contain a terminal.'
        if isinstance(t, SymbolTerminal):
            if t.value  =='input':
                return sp.Symbol(t.name)
            else: return t.value
        elif isinstance(t, EphemeralTerminal):
            return  t.value
        elif isinstance(t, HomeoticTerminal):
            return sp.Symbol(t.name)
        else:
            raise TypeError(f"A terminal {t} must be either SymbolTerminal, HomeoticTerminal, or EphemeralTerminal.")

    expr = expr[:]  # because we need to change expr
    # K-expression is simply a level-order serialization of an expression tree.
    for i in reversed(range(len(expr))):
        p = expr[i]
        if isinstance(p, Function):
            try:
                sym_func = symbolic_function_map[p.name]
            except KeyError as e:
                raise KeyError(
                    f"Missing symbolic function mapping for {p.name!r}."
                ) from e
            args = []
            for _ in range(p.arity):
                t = expr.pop()  # t may be a terminal or a symbolic expression already
                if isinstance(t, Terminal):
                    if isinstance(t, SymbolTerminal):
                        args.append(sp.Symbol(t.name))
                    elif isinstance(t, HomeoticTerminal):
                        args.append(sp.Symbol(t.name))
                    else:
                        args.append(t.value)
                else:
                    args.append(t)
            r = sym_func(*reversed(args))
            expr[i] = r

    return expr[0]


def _simplify_host_kexpression(expr, symbolic_function_map):
    """Convert a tensor host-gene K-expression into a SymPy expression."""
    assert len(expr) > 0
    if len(expr) == 1:  # must be a single terminal
        t = expr[0]
        assert isinstance(t, Terminal), 'A K-expression of length 1 must only contain a terminal.'
        if isinstance(t, SymbolTerminal):
            if t.value  =='input':
                return sp.Symbol(t.name)
            else: return t.value
        elif isinstance(t, EphemeralTerminal):
            return  t.value
        elif isinstance(t, HomeoticTerminal):
            return sp.Symbol(t.name)
        elif isinstance(t, PTerminal):
            return sp.Symbol(t.name)
        else:
            raise TypeError(f"A terminal {t} must be either SymbolTerminal, HomeoticTerminal, or EphemeralTerminal.")
    expr = expr[:]  # because we need to change expr
    # K-expression is simply a level-order serialization of an expression tree.
    for i in reversed(range(len(expr))):
        if isinstance(expr[i], PTerminal):
            sym_func = symbolic_function_map['mul']
            args = []
            args.append(sp.Symbol(expr[i].name))
            if isinstance(expr[i+1], Terminal):
                if isinstance(expr[i+1], SymbolTerminal):
                    args.append(sp.Symbol(expr[i+1].name))
                elif isinstance(expr[i+1], HomeoticTerminal):
                    args.append(sp.Symbol(expr[i+1].name))
                else:
                    args.append(expr[i+1].value)
            else: 
                args.append(expr[i+1])   
            r = sym_func(*args)
            expr[i+1] = sp.simplify(r)
            expr.pop(i)
            
        if isinstance(expr[i], Function):
            try:
                sym_func = symbolic_function_map[expr[i].name]
            except KeyError as e:
                raise KeyError(
                    f"Missing symbolic function mapping for {expr[i].name!r}."
                ) from e
            args = []
            for _ in range(expr[i].arity):
                t = expr.pop()  # t may be a terminal or a symbolic expression already
                if isinstance(t, Terminal):
                    if isinstance(t, SymbolTerminal):
                        args.append(sp.Symbol(t.name))
                    elif isinstance(t, HomeoticTerminal):
                        args.append(sp.Symbol(t.name))
                    else:
                        args.append(t.value)
                else:
                    args.append(t)
            r = sym_func(*reversed(args))
            expr[i] = r
            
    return expr[0]   
    
    
def simplify(genome, symbolic_function_map=None):
    """Convert a GEP genome into a simplified SymPy expression.

    ``symbolic_function_map`` maps primitive names to SymPy-compatible
    callables. When omitted, ``DEFAULT_SYMBOLIC_FUNCTION_MAP`` supplies common
    arithmetic and Boolean mappings. The operation is used for reporting and
    model inspection; it does not alter the evolutionary search.
    """
    if symbolic_function_map is None:
        symbolic_function_map = DEFAULT_SYMBOLIC_FUNCTION_MAP
    if isinstance(genome, KExpression):
        return _simplify_kexpression(genome, symbolic_function_map)
    elif _is_gene_like(genome):
        return _simplify_kexpression(genome.kexpression, symbolic_function_map)
    elif _is_chromosome_like(genome):
        if _is_homeotic_gene_like(genome.linker):
            homeotic_expr = _simplify_kexpression(genome.linker.kexpression, symbolic_function_map)
            if len(genome) == 1:
                expr_conventional_gene = _simplify_kexpression(genome[0].kexpression, symbolic_function_map)
                
                homeotic_expr = homeotic_expr.subs(sp.Symbol('Gene_0'), expr_conventional_gene)
     
            else:
                expr_conventional_gene = [_simplify_kexpression(genome[i].kexpression, symbolic_function_map) for i in range(len(genome))]
                for i in range(len(genome)):
                    homeotic_expr = homeotic_expr.subs(sp.Symbol(f'Gene_{i}'), expr_conventional_gene[i])
                    
            try:
                @timeout(5)
                def bounded_simplify(r):
                    return sp.simplify(r, ratio=1, inverse=True, hyperbolic=True)
                homeotic_expr = bounded_simplify(homeotic_expr)
            except Exception:
                pass
                
            return homeotic_expr   
         
        else:
            if len(genome) == 1:
                r = _simplify_kexpression(genome[0].kexpression, symbolic_function_map)
                
                try:
                    @timeout(5)
                    def bounded_simplify(r):
                        return sp.simplify(r, ratio=1, inverse=True, hyperbolic=True)
                    r = bounded_simplify(r)
                except Exception:
                    pass
                    
                return r
            
            else:   # multigenic chromosome
                simplified_exprs = [_simplify_kexpression(
                    g.kexpression, symbolic_function_map) for g in genome]
                # combine these sub-expressions into a single one with the linking function
                try:
                    linker = symbolic_function_map[genome.linker.__name__]
                except Exception:
                    linker = genome.linker
                return sp.simplify(linker(*simplified_exprs))
            
    elif _is_tensor_chromosome_like(genome):
        assert hasattr(genome, 'host'), 'TensorChromosome must have host.'
        expr_plasmid_gene = [_simplify_kexpression(genome[i].kexpression, symbolic_function_map) for i in range(len(genome))]
        expr_host_gene = [_simplify_host_kexpression(genome.host[i].kexpression, symbolic_function_map) for i in range(len(genome.host))]
        for k in range(len(genome.host)):
            for i in range(len(genome)):
                expr_host_gene[k] = expr_host_gene[k].subs(sp.Symbol(f'Plasmid_{i}'), expr_plasmid_gene[i])

        if genome.linker is None:
            assert len(genome.host) == 1, 'TensorChromosome without a homeotic linker must have one host gene.'
            try:
                @timeout(5)
                def bounded_simplify(r):
                    return sp.simplify(r, ratio=1, inverse=True, hyperbolic=True)
                return bounded_simplify(expr_host_gene[0])
            except Exception:
                return expr_host_gene[0]

        assert _is_homeotic_gene_like(genome.linker), 'Linker of TensorChromosome must be Homeotic Gene'
        homeotic_expr = _simplify_kexpression(genome.linker.kexpression, symbolic_function_map)
        for i in range(len(genome.host)):
            homeotic_expr = homeotic_expr.subs(sp.Symbol(f'Gene_{i}'), expr_host_gene[i])
        
        try:
            @timeout(5)
            def bounded_simplify(r):
                return sp.simplify(r, ratio=1, inverse=True, hyperbolic=True)
            homeotic_expr = bounded_simplify(homeotic_expr)
        except Exception:
            pass
        return homeotic_expr 
    
    else:
        raise TypeError('Only an argument of type KExpression, Gene, Chromosome, and TensorChromosome is acceptable. The provided '
                        'genome type is {}.'.format(type(genome)))


def simplify_for_report(genome):
    """Return the final user-facing symbolic expression for reports."""
    expr = simplify(genome)
    if hasattr(genome, 'coef'):
        expr = expr * genome.coef.values[0] + genome.coef.values[1]
    return expr
