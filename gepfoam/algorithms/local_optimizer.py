"""Local optimization of ephemeral constants in symbolic GEP models."""

from ..core.entity import KExpression
from ..core.symbol import Function, Terminal, SymbolTerminal, ConstantTerminal, EphemeralTerminal
import numpy as np
import sympy as sp
import numbers
from scipy.optimize import least_squares
import timeout_decorator
from ..support.simplification import (
    DEFAULT_SYMBOLIC_FUNCTION_MAP,
    simplify,
    _simplify_host_kexpression,
    _is_gene_like,
    _is_chromosome_like,
    _is_homeotic_gene_like,
    _is_tensor_chromosome_like,
)


__all__ = ['local_optimizer']


def _active_constant_keys(expression, const_symbol_pool):
    """Return gene keys whose constants appear in the final expression."""
    free_symbols = expression.free_symbols
    return [
        key
        for key, symbols in const_symbol_pool.items()
        if any(symbol in free_symbols for symbol in symbols)
    ]


def _clip_initial_to_bounds(values, bounds):
    """Return initial constants projected into SciPy least-squares bounds."""
    x0 = np.asarray(values, dtype=float)
    lower, upper = bounds
    lower = np.broadcast_to(np.asarray(lower, dtype=float), x0.shape)
    upper = np.broadcast_to(np.asarray(upper, dtype=float), x0.shape)
    return np.clip(x0, lower, upper)


def _parse_kexpression(expr, symbolic_function_map, counts, initial, const_symbol):
    """Convert a K-expression into SymPy form and collect constants."""
    assert len(expr) > 0
    if len(expr) == 1:  # must be a single terminal
        t = expr[0]
        assert isinstance(t, Terminal), 'A K-expression of length 1 must only contain a terminal.'
        if isinstance(t, SymbolTerminal):
            if t.value  =='input':
                return sp.Symbol(t.name), counts, list(reversed(initial)), list(reversed(const_symbol))
            else:
                return t.value, counts, list(reversed(initial)), list(reversed(const_symbol))
            
        elif isinstance(t, ConstantTerminal):
            return t.value, counts, list(reversed(initial)), list(reversed(const_symbol))
        
        elif isinstance(t, EphemeralTerminal):
            const_symbol.append(sp.Symbol(f"{t.name}_{counts}"))
            initial.append(t.value)
            arg = sp.Symbol(f"{t.name}_{counts}")
            counts += 1
            return arg, counts, list(reversed(initial)), list(reversed(const_symbol))
        
        else:
            raise TypeError(f"A terminal {t} must be one of SymbolTerminal, ConstantTerminal, or EphemeralTerminal.")
            
    expr = expr[:]  # because we need to change expr
    # K-expression is simply a level-order serialization of an expression tree.
    for i in reversed(range(len(expr))):
        p = expr[i]
        if isinstance(p, Function):
            try:
                sym_func = symbolic_function_map[p.name]
            except KeyError as e:
                raise KeyError(
                    f"Missing symbolic function mapping for primitive '{p.name}'."
                ) from e
            args = []

            for _ in range(p.arity):
                t = expr.pop()  # t may be a terminal or a symbolic expression already
                if isinstance(t, Terminal):
                    if isinstance(t, SymbolTerminal):
                        args.append(t.value if isinstance(t.value, numbers.Number) else sp.Symbol(t.name))
                    elif isinstance(t, EphemeralTerminal):
                        args.append(sp.Symbol(f"{t.name}_{counts}"))
                        const_symbol.append(sp.Symbol(f"{t.name}_{counts}"))
                        initial.append(t.value)
                        counts += 1
                    else:
                        args.append(t.value)
                else:
                    args.append(t)
            # evaluate this function node symbolically
            r = sym_func(*reversed(args))
            expr[i] = sp.simplify(r)
    return expr[0], counts, list(reversed(initial)), list(reversed(const_symbol))


def _parse_individual(genome, symbolic_function_map=None, counts=0, initial=None, const_symbol=None):
    """Convert a GEP individual into a SymPy expression for local fitting.

    The return value is ``(expression, initial_values, constant_symbols)``.
    Scalar chromosomes return lists for constants; tensor chromosomes return
    dictionaries keyed by plasmid or gene identifier so that optimized values
    can be written back to the correct ephemeral terminals.
    """
    if symbolic_function_map is None:
        symbolic_function_map = DEFAULT_SYMBOLIC_FUNCTION_MAP
    if initial is None:
        initial = []
    if const_symbol is None:
        const_symbol = []
    if isinstance(genome, KExpression):
        sim, _, ini, con = _parse_kexpression(genome, symbolic_function_map, counts, initial, const_symbol)
        return sim, ini, con
    elif _is_gene_like(genome):
        sim, _, ini, con = _parse_kexpression(genome.kexpression, symbolic_function_map, counts, initial, const_symbol)
        return sim, ini, con
    elif _is_chromosome_like(genome):
        if len(genome) == 1:
            sim, _, ini, con =_parse_kexpression(genome[0].kexpression, symbolic_function_map, counts, initial=[], const_symbol=[])
            return sim, ini, con
        else:   # multigenic chromosome
            simplified_expr_pool = {}
            initial_pool = {}
            const_symbol_pool = {}
            for i, g in enumerate(genome):
                sim, cou, ini, con =_parse_kexpression(g.kexpression, symbolic_function_map, counts, initial=[], const_symbol=[])
                simplified_expr_pool.update({f'Gene_{i}': sim})
                counts = cou
                initial_pool.update({f'Gene_{i}': ini})
                const_symbol_pool.update({f'Gene_{i}': con})
                
            if _is_homeotic_gene_like(genome.linker):
                code = simplify(genome.linker, DEFAULT_SYMBOLIC_FUNCTION_MAP)
                for i in range(len(genome)):
                    code = code.subs(sp.Symbol(f'Gene_{i}'), simplified_expr_pool[f'Gene_{i}'])

                code = sp.simplify(code)
                active_keys = _active_constant_keys(code, const_symbol_pool)
                const_symbol_pool = {key: const_symbol_pool[key] for key in active_keys}
                initial_pool = {key: initial_pool[key] for key in active_keys}
                return code, initial_pool, const_symbol_pool
            
            else:
                # Combine sub-expressions with the configured fixed linker.
                try:
                    linker = symbolic_function_map[genome.linker.__name__]
                except Exception:
                    linker = genome.linker
                return sp.simplify(linker(*list(simplified_expr_pool.values()))), initial_pool, const_symbol_pool
    else:
        assert _is_tensor_chromosome_like(genome), \
        f"Only an argument of type KExpression, Gene, Chromosome, and TensorChromosome is acceptable. The provided genome type is {type(genome)}."
        simplified_expr_pool = {}
        initial_pool = {}
        const_symbol_pool = {}
        for i, g in enumerate(genome):
            sim, cou, ini, con =_parse_kexpression(g.kexpression, symbolic_function_map, counts, initial=[], const_symbol=[])
            simplified_expr_pool.update({f'Plasmid_{i}': sim})
            counts = cou
            initial_pool.update({f'Plasmid_{i}': ini})
            const_symbol_pool.update({f'Plasmid_{i}': con})
        
        expr_host_gene = [_simplify_host_kexpression(genome.host[i].kexpression, symbolic_function_map) for i in range(len(genome.host))]
        for k in range(len(genome.host)):
            for i in range(len(genome)):
                expr_host_gene[k] = expr_host_gene[k].subs(sp.Symbol(f'Plasmid_{i}'), simplified_expr_pool[f'Plasmid_{i}'])

        if genome.linker is None:
            assert len(genome.host) == 1, "A TensorChromosome without a homeotic linker must have one host gene."
            code = sp.simplify(expr_host_gene[0])
            active_keys = _active_constant_keys(code, const_symbol_pool)
            const_symbol_pool = {key: const_symbol_pool[key] for key in active_keys}
            initial_pool = {key: initial_pool[key] for key in active_keys}
            return code, initial_pool, const_symbol_pool

        assert _is_homeotic_gene_like(genome.linker), "The linker of a TensorChromosome must be HomeoticGene"
        code = simplify(genome.linker, symbolic_function_map)
        for i in range(len(genome.host)):
            code = code.subs(sp.Symbol(f'Gene_{i}'), expr_host_gene[i])
        
        code = sp.simplify(code)
        active_keys = _active_constant_keys(code, const_symbol_pool)
        const_symbol_pool = {key: const_symbol_pool[key] for key in active_keys}
        initial_pool = {key: initial_pool[key] for key in active_keys}
        return code, initial_pool, const_symbol_pool


def _replace_ephemeral_terminal_value(genome, symbols, consts):
    """Write optimized constant values back to ephemeral terminals."""
    def replace_in_gene(gene, gene_symbols):
        for terminal, symbol in zip(
            (node for node in gene.kexpression if isinstance(node, EphemeralTerminal)),
            gene_symbols,
        ):
            if symbol in consts:
                terminal.value = consts[symbol]

    if isinstance(genome, KExpression):
        for terminal, symbol in zip(
            (node for node in genome if isinstance(node, EphemeralTerminal)),
            symbols,
        ):
            if symbol in consts:
                terminal.value = consts[symbol]
    elif _is_gene_like(genome):
        replace_in_gene(genome, symbols)
    elif _is_chromosome_like(genome):

        if len(genome) == 1:
            replace_in_gene(genome[0], symbols)
                    
        elif _is_homeotic_gene_like(genome.linker):
            for i, g in enumerate(genome):
                replace_in_gene(g, symbols.get(f"Gene_{i}", []))
                                    
       
        else:
            for i, g in enumerate(genome):
                replace_in_gene(g, symbols.get(f"Gene_{i}", []))
    
    else:
        assert _is_tensor_chromosome_like(genome), \
        f"Only an argument of type KExpression, Gene, Chromosome, and TensorChromosome is acceptable. The provided genome type is {type(genome)}."
        assert genome.linker is None or _is_homeotic_gene_like(genome.linker), "The linker of a TensorChromosome must be HomeoticGene or None." 
        for i, g in enumerate(genome):
            replace_in_gene(g, symbols.get(f"Plasmid_{i}", []))
    
    if hasattr(genome, 'fitness'):
        del genome.fitness.values
    if hasattr(genome, 'coef'):
        del genome.coef.values 
    return genome   
    
    
def local_optimizer(genome, features=None, objects=None, jac='2-point', bounds=(-100, 100), method='trf', loss='linear', f_scale=1.0, verbose=0):
    """Optimize ephemeral constants for one fitted symbolic objective.

    Multi-objective local optimization is intentionally not implemented in the
    first public release. Future versions can add a separate optimizer that
    pools residuals across cases or uses an explicit Pareto scalarization
    strategy before re-evaluating the individual with vector fitness.
    """
    if verbose:
        print("\n\n")
        print("local_optimizer is running")
    if features is None or objects is None:
        raise ValueError("features and objects must be provided.")
    if len(objects) != 1:
        raise ValueError("local_optimizer supports exactly one objective.")

    fun, values, symbols = _parse_individual(genome) 
    if isinstance(values, dict):
        const_values = [i for subset in values.values() for i in subset]
        const_symbols = [i for subset in symbols.values() for i in subset]
    else:
        const_values = list(values)
        const_symbols = list(symbols)
    fea_name = [sp.Symbol(fe.name) for fe in features]
    obj_name = [sp.Symbol(ob.name) for ob in objects]
    fea_values = [np.asarray(fe.value) for fe in features]
    obj_value = np.asarray(objects[0].value)
    feas = dict(zip(fea_name, fea_values))
    if len(const_values) == 0:
        if verbose:
            print(f"No EphemeralTerminal found in genome {str(genome)}; skipping local optimization.")
            print('**************'*5)
        return genome
    try:
        func = fun - obj_name[0]
        free_symbol = func.free_symbols
        fea_name = [name for name in fea_name if name in free_symbol]
        f = sp.lambdify(const_symbols + obj_name + fea_name, func, modules='numpy', cse=True)
        feature_args = [feas[name] for name in fea_name]
        x0 = _clip_initial_to_bounds(const_values, bounds)

        def fun_final(x):
            return f(*x, obj_value, *feature_args)
        
        @timeout_decorator.timeout(20)
        def optimize():
            res_lst = least_squares(
                fun_final,
                x0,
                jac=jac,
                bounds=bounds,
                method=method,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                loss=loss,
                f_scale=f_scale,
                verbose=verbose,
            )
            consts = dict(zip(const_symbols, res_lst.x))
            return consts
        consts = optimize()
        return _replace_ephemeral_terminal_value(genome, symbols, consts)
    except Exception as e:
        if verbose:
            print(e)
            print(f"Local optimization failed for genome {str(genome)}; keeping the original constants.")
            print('**************'*5)
        return genome
    
