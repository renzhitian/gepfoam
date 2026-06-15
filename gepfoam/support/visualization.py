"""Graph utilities for visualizing GEP expression trees."""

from ..core.entity import KExpression, HostChromosome
from ..core.symbol import Function, Terminal, PTerminal
from .simplification import (
    _is_chromosome_like,
    _is_gene_like,
    _is_homeotic_gene_like,
    _is_tensor_chromosome_like,
)
import os.path


def _is_host_chromosome_like(genome):
    """Return whether an object behaves like a tensor host chromosome."""
    return (
        isinstance(genome, HostChromosome)
        or (
            isinstance(genome, list)
            and not hasattr(genome, "linker")
            and not hasattr(genome, "host")
            and all(hasattr(gene, "kexpression") and hasattr(gene, "host_gene") for gene in genome)
        )
    )


def _graph_kexpression(expr, starting_index):
    """Create graph nodes, edges, and labels for a K-expression."""
    assert len(expr) > 0
    nodes = [starting_index + i for i in range(len(expr))]
    edges = []
    labels = {}
    for i, p in enumerate(expr):
        if isinstance(p, Function):
            labels[starting_index + i] = p.name
        elif isinstance(p, Terminal):
            labels[starting_index + i] = p.format()
        else:
            raise RuntimeError('Unrecognized symbol. Normally, a symbol in the K-expression is either a function '
                               'or a terminal')
    i = 0
    j = 0
    while i < len(expr):
        for _ in range(expr[i].arity):
            j += 1
            edges.append((i + starting_index, j + starting_index))
        i += 1
    return nodes, edges, labels


def _graph_kexpression_host(expr, starting_index):
    """Create graph data for a tensor host-gene K-expression."""
    assert len(expr) > 0
    nodes = [starting_index + i for i in range(len(expr))]
    edges = []
    labels = {}
    for i, p in enumerate(expr):
        if isinstance(p, Function):
            labels[starting_index + i] = p.name
        elif isinstance(p, Terminal):
            labels[starting_index + i] = p.format()
        else:
            raise RuntimeError('Unrecognized symbol. Normally, a symbol in the K-expression is either a function '
                               'or a terminal')
    i = 0
    j = 0
    while i < len(expr):
        if i == 0 and isinstance(expr[i], PTerminal):
            j += 1
            edges.append((i + starting_index, j + starting_index))
        for _ in range(expr[i].arity):
            j += 1
            while isinstance(expr[j], PTerminal):
                edges.append((j + starting_index, 1 + j + starting_index))
                j += 1 
            edges.append((i + starting_index, j + starting_index))
        i += 1
    return nodes, edges, labels


def _linear_scaling_coefficients(genome):
    """Return affine scaling coefficients stored on a fitted individual."""
    if not hasattr(genome, "coef"):
        return None
    try:
        a, b = genome.coef.values
    except (AttributeError, TypeError, ValueError):
        return None
    return a, b


def _format_constant(value):
    """Format a numeric coefficient for a compact tree node label."""
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def _is_zero(value):
    """Return whether a coefficient is numerically zero."""
    try:
        return abs(float(value)) < 1e-14
    except (TypeError, ValueError):
        return False


def _add_linear_scaling_wrapper(g, genome, root_node):
    """Add ``a * expression + b`` wrapper nodes around a rendered tree."""
    coefficients = _linear_scaling_coefficients(genome)
    if coefficients is None:
        return

    a, b = coefficients
    mul_node = "__linear_scaling_mul"
    a_node = "__linear_scaling_a"

    g.node(mul_node, "*")
    g.node(a_node, _format_constant(a))
    g.edge(mul_node, a_node)
    g.edge(mul_node, root_node)

    if not _is_zero(b):
        add_node = "__linear_scaling_add"
        b_node = "__linear_scaling_b"
        g.node(add_node, "+")
        g.node(b_node, _format_constant(b))
        g.edge(add_node, mul_node)
        g.edge(add_node, b_node)


def _save_and_render_graph(g, file_name):
    """Save DOT source and render the graph with Graphviz."""
    g.save(filename=f"{file_name}.dot")
    try:
        g.render(file_name, cleanup=True)
    except Exception:
        if os.path.exists(file_name):
            os.remove(file_name)
        raise


def graph(genome, label_renaming_map=None):
    """Construct graph data for a genome expression tree.

    Returns ``(nodes, edges, labels)`` where nodes are integer identifiers,
    edges are ``(parent, child)`` tuples, and labels maps node identifiers to
    display text. Use :func:`export_expression_tree` to render the graph.
    """
    nodes = []
    edges = []
    labels = {}
    if isinstance(genome, KExpression):
        nodes, edges, labels = _graph_kexpression(genome, 0)
    elif _is_gene_like(genome):
        nodes, edges, labels = _graph_kexpression(genome.kexpression, 0)
    elif _is_chromosome_like(genome) or _is_tensor_chromosome_like(genome):
        if len(genome) == 1 and not _is_homeotic_gene_like(genome.linker):
            nodes, edges, labels = _graph_kexpression(genome[0].kexpression, 0)
        else:   # multigenic chromosome, we need to concatenate multiple trees
            starting_index = 1
            sub_roots = []
            for gene in genome:
                expr = gene.kexpression
                sub_roots.append(starting_index)
                sub_nodes, sub_edges, sub_labels = _graph_kexpression(
                    expr, starting_index)
                nodes.extend(sub_nodes)
                edges.extend(sub_edges)
                labels.update(sub_labels)
                starting_index += len(expr)
            # connect subtrees by inserting the linker node as 0
            nodes.append(0)
            for indx, root in enumerate(sub_roots):
                edges.append((0, root))
                
            if not _is_homeotic_gene_like(genome.linker):
                labels[0] = genome.linker.__name__
                
            elif _is_tensor_chromosome_like(genome):
                labels[0] = 'PlasmidGene'

            else:
                labels[0] = 'MainGene'
            
    elif _is_host_chromosome_like(genome):
        if len(genome) == 1:
            nodes, edges, labels = _graph_kexpression_host(genome[0].kexpression, 0)
        else:
            starting_index = 1
            sub_roots = []
            for gene in genome:
                expr = gene.kexpression
                sub_roots.append(starting_index)
                sub_nodes, sub_edges, sub_labels = _graph_kexpression_host(
                    expr, starting_index)
                nodes.extend(sub_nodes)
                edges.extend(sub_edges)
                labels.update(sub_labels)
                starting_index += len(expr)
            # connect subtrees by inserting the linker node as 0
            nodes.append(0)
            for indx, root in enumerate(sub_roots):
                edges.append((0, root))
            labels[0] = 'HostGene'
    else:
        raise TypeError('Only an argument of type KExpression, Gene, Chromosome, HostChromosome, and TensorChromosome is acceptable. The provided '
                        'genome type is {}.'.format(type(genome)))
    # rename_labels labels
    if label_renaming_map is not None:
        for k, v in labels.items():
            if v in label_renaming_map:
                labels[k] = label_renaming_map[v]
    return nodes, edges, labels


def export_expression_tree(genome, label_renaming_map=None, file='tree.pdf'):
    """Render a fitted individual's expression tree to a file.

    If the individual stores linear-scaling coefficients, the exported tree
    includes the final affine wrapper around the raw GEP expression. The
    lower-level :func:`graph` helper still returns the raw genome graph. A DOT
    source file is saved next to the rendered file before Graphviz rendering.
    """
    import graphviz as gv


    if hasattr(genome, 'host'):
        has_homeotic_linker = _is_homeotic_gene_like(genome.linker)
        has_host_linker = len(genome.host) > 1
        has_plasmid_linker = len(genome) > 1 or has_homeotic_linker

        file_name, ext = os.path.splitext(file)
        ext = ext.lstrip('.')
        g = gv.Graph(format=ext)

        _, edges_plasmid, labels_plasmid = graph(genome, label_renaming_map)
        _, edges_host, labels_host = graph(genome.host, label_renaming_map)

        if has_homeotic_linker:
            _, edges_homeotic, labels_homeotic = graph(genome.linker, label_renaming_map)
            with g.subgraph(name='cluster_0', graph_attr={'pos': '10,2!'},
                            node_attr={'shape': 'box'}) as h:
                h.attr(style='filled', color='lightgreen')
                for name, label in labels_homeotic.items():
                    h.node(str(name)+'h', str(label))
                for name1, name2 in edges_homeotic:
                    h.edge(str(name1)+'h', str(name2)+'h')
                h.attr(label='Homeotic Gene')

        with g.subgraph(name='cluster_1', graph_attr={'style': 'solid', 'pos': '6,2!'}) as ho:
            ho.attr(style='filled', color='lightgrey')
            for name, label in labels_host.items():
                ho.node(str(name)+'ho', str(label))
            gene_count = 0
            for name1, name2 in edges_host:
                if name1 == 0 and has_host_linker:
                    ho.edge(str(name1)+'ho', str(name2)+'ho', label=f"Host_{gene_count}")
                    gene_count += 1
                else:
                    ho.edge(str(name1)+'ho', str(name2)+'ho')
            ho.attr(label='Host Gene')

        with g.subgraph(name='cluster_2', graph_attr={'style': 'solid',  'pos': '2,2!'}) as c:
            for name, label in labels_plasmid.items():
                c.node(str(name)+'c', str(label))
            gene_count = 0
            for name1, name2 in edges_plasmid:
                if name1 == 0 and has_plasmid_linker:
                    c.edge(str(name1)+'c', str(name2)+'c', label=f"Plasmid_{gene_count}")
                    gene_count += 1
                else:
                    c.edge(str(name1)+'c', str(name2)+'c')
            c.attr(label='Plasmid Genes')
        _add_linear_scaling_wrapper(g, genome, "0c")
        _save_and_render_graph(g, file_name)



    elif not hasattr(genome, "linker") or not _is_homeotic_gene_like(genome.linker):
        _, edges, labels = graph(genome, label_renaming_map)
        file_name, ext = os.path.splitext(file)
        ext = ext.lstrip('.')
        g = gv.Graph(format=ext)
        for name, label in labels.items():
            g.node(str(name), str(label))  # add node
        for name1, name2 in edges:
            g.edge(str(name1), str(name2))  # add edge
        _add_linear_scaling_wrapper(g, genome, "0")
        _save_and_render_graph(g, file_name)
        
    else:
        file_name, ext = os.path.splitext(file)
        ext = ext.lstrip('.')
        g = gv.Graph(format=ext)
        _, edges_h, labels_h = graph(genome.linker, label_renaming_map)
        _, edges, labels = graph(genome, label_renaming_map)
        with g.subgraph(name='cluster_0', node_attr={'shape': 'box'}) as h:
            h.attr(style='filled', color='lightgreen')
            for name, label in labels_h.items():
                h.node(str(name)+'h', str(label))
            for name1, name2 in edges_h:
                if name1 == 0:
                    if len(genome) > 1 or _is_homeotic_gene_like(genome.linker):
                        h.edge(str(name1)+'h', str(name2)+'h')
                else:
                    h.edge(str(name1)+'h', str(name2)+'h')
            h.attr(label='Homeotic Gene')

        with g.subgraph(name='cluster_1') as c:
            for name, label in labels.items():
                c.node(str(name)+'c', str(label))
            gene_count = 0
            for name1, name2 in edges:
                if name1 == 0:
                    if len(genome) > 1 or _is_homeotic_gene_like(genome.linker):
                        c.edge(str(name1)+'c', str(name2)+'c', label=f"Gene_{gene_count}")
                        gene_count += 1
                else:
                    c.edge(str(name1)+'c', str(name2)+'c')
            c.attr(label='Conventional Gene')
        _add_linear_scaling_wrapper(g, genome, "0c")
        _save_and_render_graph(g, file_name)

__all__ = ['graph', 'export_expression_tree']
