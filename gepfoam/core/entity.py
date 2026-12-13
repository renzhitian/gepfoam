# coding=utf-8
"""
The module :mod:`entity` defines the core data structures used in GEP, including the gene, the chromosome, the
K-expression and the expression tree. We use primitives (functions and terminals) to build genes and then compose
a chromosome with one or multiple genes. Refer to the :mod:`gepfoam.core.symbol` module for information on primitives.

A chromosome composed of only one gene is called a *monogenic* chromosome, while one composed of more than one genes
is named a *multigenic* chromosome. A multigenic chromosome can be assigned a linking function to combine the results
from multiple genes into a single result.
"""
import copy
import re
import types
import numpy as np
import functools
from ..tools.generator import (
    generate_dc,
    generate_genome,
    generate_homeotic_genome,
    generate_host_genome,
    generate_p_genome,
)
from ..core.symbol import Function, RNCTerminal, Terminal, PTerminal


_DEBUG = True


class KExpression(list):
    """
    Class representing the K-expression, or the open reading frame (ORF), of a gene in GEP. A K-expression is actually
    a linear form of an expression tree obtained by level-order traversal.
    """
    def __init__(self, content):
        """
        Initialize a K-expression.

        :param content: iterable, each element is a primitive (function or terminal)
        """
        list.__init__(self, content)

    def __str__(self):
        """
        Get a string representation of this expression by joining the name of each primitive.
        :return:
        """
        return '[' + ', '.join(ele.name for ele in self) + ']'

    def __repr__(self):
        return str(self.__class__) + '[{}]'.format(', '.join(repr(p) for p in self))


class ExpressionTree:
    """
    Class representing an expression tree (ET) in GEP, which may be obtained by translating a K-expression, a
    gene, or a chromosome, i.e., genotype-phenotype mapping.
    """
    def __init__(self, root):
        """
        Initialize a tree with the given *root* node.

        :param root: :class:`ExpressionTree.Node`, the root node
        """
        self._root = root

    @property
    def root(self):
        """
        Get the root node of this expression tree.
        """
        return self._root

    class Node:
        """
        Class representing a node in the expression tree. Each node has a variable number of children, depending on
        the arity of the primitive at this node.
        """
        def __init__(self, name):
            self._children = []
            self._name = name

        @property
        def children(self):
            """
            Get the children of this node.
            """
            return self._children

        @property
        def name(self):
            """
            Get the name (label) of this node.
            """
            return self._name

    @classmethod
    def from_genotype(cls, genome):
        """
        Create an expression tree by translating *genome*, which may be a K-expression, a gene, or a chromosome.

        :param genome: :class:`KExpression`, :class:`Gene`, or :class:`Chromosome`, the genotype of an individual
        :return: :class:`ExpressionTree`, an expression tree
        """
        if isinstance(genome, Gene) or (
            isinstance(genome, list)
            and hasattr(genome, "kexpression")
            and not hasattr(genome, "linker")
        ):
            return cls._from_kexpression(genome.kexpression)
        elif isinstance(genome, KExpression):
            return cls._from_kexpression(genome)
        elif isinstance(genome, Chromosome) or (
            isinstance(genome, list)
            and hasattr(genome, "linker")
            and not hasattr(genome, "host")
            and all(hasattr(gene, "kexpression") for gene in genome)
        ):
            if len(genome) == 1:
                return cls._from_kexpression(genome[0].kexpression)
            sub_trees = [cls._from_kexpression(gene.kexpression) for gene in genome]
            # combine the sub_trees with the linking function
            root = cls.Node(genome.linker.__name__)
            root.children[:] = sub_trees
            return cls(root)
        raise TypeError('Only an argument of type KExpression, Gene, and Chromosome is acceptable. The provided '
                        'genome type is {}.'.format(type(genome)))

    @classmethod
    def _from_kexpression(cls, expr):
        """
        Create an expression tree from a K-expression.

        :param expr: a K-expression
        :return: :class:`ExpressionTree`, an expression tree
        """
        if len(expr) == 0:
            return None
        # first build a node for each primitive
        nodes = [cls.Node(p.name) for p in expr]
        # connect each node to its children if any
        i = 0
        j = 0
        while i < len(nodes):
            for _ in range(expr[i].arity):
                j += 1
                nodes[i].children.append(nodes[j])
            i += 1
        return cls(nodes[0])
    

class Gene(list):
    """
    A single gene in GEP, which is a fixed-length linear sequence composed of functions and terminals.
    """
    def __init__(self, pset, head_length):
        """
        Instantiate a gene.
        :param head_length: length of the head domain
        :param pset: a primitive set including functions and terminals for genome construction.

        Supposing the maximum arity of functions in *pset* is *max_arity*, then the tail length is automatically
        determined to be ``tail_length = head_length * (max_arity - 1) + 1``. The genome, i.e., list of symbols in
        the instantiated gene is formed randomly from *pset*.
        """
        self._head_length = head_length
        genome = generate_genome(pset, head_length)
        list.__init__(self, genome)
        
    @property
    def __name__(self):
        return self.__class__.__name__
    
    @classmethod
    def from_genome(cls, genome, head_length):
        """
        Build a gene directly from the given *genome*.

        :param genome: iterable, a list of symbols representing functions and terminals
        :param head_length: length of the head domain
        :return: :class:`Gene`, a gene
        """
        g = super().__new__(cls)
        super().__init__(g, genome)
        g._head_length = head_length
        return g

    def __str__(self):
        """
        Return the expression in a human readable string, which is also a legal python code that can be evaluated.

        :return: string form of the expression
        """
        expr = self.kexpression
        i = len(expr) - 1
        while i >= 0:
            if expr[i].arity > 0:  # a function
                f = expr[i]
                args = []
                for _ in range(f.arity):
                    ele = expr.pop()
                    if isinstance(ele, str):
                        args.append(ele)
                    else:  # a terminal or an ephemeral class
                        args.append(ele.format())
                expr[i] = f.format(*reversed(args))  # replace the operator with its result (str)
            i -= 1

        # the final result is at the root. It may happen that the K-expression contains only one terminal at its root.
        return expr[0] if isinstance(expr[0], str) else expr[0].format()

    @property
    def kexpression(self):
        """Get the K-expression of type :class:`KExpression` represented by this gene.
        """
        # get the level-order K expression
        expr = KExpression([self[0]])
        i = 0
        j = 1
        while i < len(expr):
            for _ in range(expr[i].arity):
                expr.append(self[j])
                j += 1
            i += 1
        return expr

    @property
    def head_length(self):
        """
        Get the length of the head domain.
        """
        return self._head_length

    @property
    def tail_length(self):
        """
        Get the length of the tail domain.
        """
        return len(self) - self.head_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which the gene is built.
        """
        return (len(self) - 1) // self.head_length

    @property
    def head(self):
        """
        Get the head domain of the gene.
        """
        return self[0: self.head_length]

    @property
    def tail(self):
        """
        Get the tail domain of the gene.
        """
        return self[self.head_length: self.head_length + self.tail_length]
    
    @property
    def size(self):
        """
        Get the length of the nodes of the gene.
        """
        return len(self.kexpression)

    def __repr__(self):
        """
        Return a string representation of a gene including all the symbols. Mainly for debugging purpose.

        :return: a string
        """
        info = [str(p) for p in self]
        return '{} ['.format(self.__class__) + ', '.join(info) + ']'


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

    
# class HomeoticTerminal(Gene):
#     """
#     A single homeotic terminal in GEP, which is in essence a conventional gene.
#     """
#     def __init__(self, pset, head_length, name):
#         assert isinstance(name, numbers.Integral), \
#             'The name of a HomeoticTerminal must be integer'
#         self._name = name
#         self.arity = 1
#         super.__init__(self, pset, head_length)
    
#     @property
#     def name(self):
#         return self._name
    
#     @property
#     def arity(self):
#         return self._arity
    
class PGene(list):
    """Plasmid mask paired with a tensor host gene.

    Entries are either plasmid placeholder terminals or ``None``. The mask has
    the same length as the corresponding :class:`HostGene`.
    """
    def __init__(self, hset, head_length):
        """Initialize a random plasmid mask from the tensor primitive set."""
        self._head_length = head_length
        genome = generate_p_genome(hset, head_length)
        list.__init__(self, genome)
        
    @property
    def __name__(self):
        return self.__class__.__name__
    
    @classmethod
    def from_genome(cls, genome, head_length):
        """Build a plasmid mask directly from an existing genome."""
        g = super().__new__(cls)
        super().__init__(g, genome)
        g._head_length = head_length
        return g
    
    @property
    def head_length(self):
        """
        Get the length of the head domain.
        """
        return self._head_length

    @property
    def tail_length(self):
        """
        Get the length of the tail domain.
        """
        return len(self) - self.head_length


class HostGene(list):
    """Tensor host gene containing host functions and tensor terminals."""

    def __init__(self, hset, head_length):
        """Initialize a random tensor host gene."""
        self._head_length = head_length
        genome = generate_host_genome(hset, head_length)
        list.__init__(self, genome) 
        
    @property
    def __name__(self):
        return self.__class__.__name__
    
    @classmethod
    def from_genome(cls, genome, head_length):
        """Build a tensor host gene directly from an existing genome."""
        g = super().__new__(cls)
        super().__init__(g, genome)
        g._head_length = head_length
        return g
    
    @property
    def head_length(self):
        """
        Get the length of the head domain.
        """
        return self._head_length

    @property
    def tail_length(self):
        """
        Get the length of the tail domain.
        """
        return len(self) - self.head_length
    
    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which the gene is built.
        """
        return (len(self) - 1) // self.head_length

    @property
    def head(self):
        """
        Get the head domain of the gene.
        """
        return self[0: self.head_length]

    @property
    def tail(self):
        """
        Get the tail domain of the gene.
        """
        return self[self.head_length: self.head_length + self.tail_length]


class MainGene(list):
    """Tensor main gene composed of a plasmid mask and a host gene."""
    def __init__(self, p_gene_gen, host_gene_gen):
        """Initialize a random tensor main gene."""
        list.__init__(self, (p_gene_gen(), host_gene_gen()))
        self._p_gene = self[0]
        self._host_gene = self[1]
        self._head_length = self._host_gene.head_length

    @property
    def p_gene(self):
        """Return the plasmid mask component."""
        return self._p_gene
    
    @property
    def host_gene(self):
        """Return the tensor host-gene component."""
        return self._host_gene
    
    @property
    def __name__(self):
        return self.__class__.__name__
    
    @classmethod
    def from_genome(cls, genome, head_length, n_genes):
        """Build a tensor main gene directly from an existing genome."""
        g = super().__new__(cls)
        super().__init__(g, genome)
        g._head_length = head_length
        return g

    def __str__(self):
        """Return a Python expression string for this tensor main gene."""
        expr = self.kexpression
        i = len(expr) - 1
        while i >= 0:
            if isinstance(expr[i], PTerminal):
                expr[i+1] = "mul({0}, {1})".format(str(expr[i]), str(expr[i+1]))
                expr.pop(i)

            elif expr[i].arity > 0:  # a function
                f = expr[i]
                args = []
                for _ in range(f.arity):
                    ele = expr.pop()
                    if isinstance(ele, str):
                        args.append(ele)
                    else:  # a terminal or an ephemeral class
                        args.append(str(ele))
                expr[i] = f.format(*reversed(args))  # replace the operator with its result (str)
            i -= 1

        # the final result is at the root. It may happen that the K-expression contains only one terminal at its root.
        return expr[0] if isinstance(expr[0], str) else expr[0].format()
    
    @property
    def extended_gene(self):
        """Interleave plasmid placeholders with the host-gene sequence."""
        extend = [item for pair in zip(self.p_gene, self.host_gene) for item in pair]
        extended_gene = [item for item in extend if item is not None]
        return extended_gene
    
    @property
    def kexpression(self):
        """Get the K-expression of type :class:`KExpression` represented by this gene.
        """        
        # get the level-order K expression
        expr = KExpression([self.extended_gene[0]])
        i = 0
        j = 1
        while isinstance(self.extended_gene[i], PTerminal):
            expr.append(self.extended_gene[j])
            i += 1
            j += 1
        while i < len(expr):
            for _ in range(expr[i].arity):
                while isinstance(self.extended_gene[j], PTerminal):
                    expr.append(self.extended_gene[j])
                    j += 1
                expr.append(self.extended_gene[j])
                j += 1
            i += 1
        return expr
    
    @property
    def head_length(self):
        """
        Get the length of the head domain.
        """
        return self._head_length

    @property
    def tail_length(self):
        """
        Get the length of the tail domain.
        """
        return len(self.host_gene) - self.head_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which the gene is built.
        """
        return (len(self.host_gene) - 1) // self.head_length

    @property
    def head(self):
        """
        Get the head domain of the gene.
        """
        return self[0: self.head_length]

    @property
    def tail(self):
        """
        Get the tail domain of the gene.
        """
        return self[self.head_length: self.head_length + self.tail_length]
    
    @property
    def size(self):
        """
        Get the length of the nodes of the gene.
        """
        return len(self.kexpression)

    def __repr__(self):
        """
        Return a string representation of a gene including all the symbols. Mainly for debugging purpose.

        :return: a string
        """
        p_gene_info = [str(p) for p in self[0]]
        host_gene_info = [str(p) for p in self[1]]
        return '{}'.format(self.__class__) + '\n\t' + \
               '{} ['.format(self[0].__class__) + ', '.join(p_gene_info) + ']\n\t' + \
               '{} ['.format(self[1].__class__) + ', '.join(host_gene_info) + ']\n'


class HostChromosome(list): 
    """Collection of tensor main genes used by a tensor chromosome host."""
    def __init__(self, gene_gen, n_hosts):
        """Initialize a host chromosome with ``n_hosts`` main genes."""
        self.n_genes = n_hosts
        list.__init__(self, (gene_gen() for _ in range(self.n_genes)))

    @property
    def head_length(self):
        """
        Get the length of the head domain. All genes in a chromosome should have the same head length.
        """
        return self[0].host_gene.head_length

    @property
    def tail_length(self):
        """Get the shared tail-domain length of host genes."""
        return self[0].host_gene.tail_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which all genes are built. Note that all genes
        in a chromosome should share the same primitive set.
        """
        return self[0].host_gene.max_arity

    def __str__(self):
        """
        Return the expressions in a human readable strings.
        """
        return [str(self[i]) for i in range(self._n_genes)]
    
    @property
    def kexpressions(self):
        """
        Get a list of K-expressions for all the genes in this chromosome.
        """
        return [g.kexpression for g in self]
    
    @property
    def sizes(self):
        """
        Get the size of the nodes of the chromosome.
        """
        sizes = [g.size for g in self]
        return sum(sizes) + 1

    def __repr__(self):
        """
        Return a string representation of the chromosome including all the symbols in all the genes.
        Mainly for debugging purpose.

        :return: a string
        """
        return '{}[\n\t'.format(self.__class__) + ',\n\t'.join(repr(g) for g in self)
        
    
class HomeoticGene(list):
    """
    A single homeotic gene in GEP, which is a fixed-length linear sequence
    composed of functions and conventional genes.
    """
    def __init__(self, pset, head_length):
        self._head_length = head_length
        genome = generate_homeotic_genome(pset, head_length)
        list.__init__(self, genome)
    
    @property
    def __name__(self):
        return self.__class__.__name__
    
    @classmethod
    def from_genome(cls, genome, head_length, n_genes):
        """
        Build a gene directly from the given *genome*.

        :param genome: iterable, a list of symbols representing functions and terminals
        :param head_length: length of the head domain
        :return: :class:`Gene`, a gene
        """
        g = super().__new__(cls)
        super().__init__(g, genome)
        g._head_length = head_length
        return g

    def __str__(self):
        """
        Return the expression in a human readable string, which is also a legal python code that can be evaluated.

        :return: string form of the expression
        """
        expr = self.kexpression
        i = len(expr) - 1
        while i >= 0:
            if expr[i].arity > 0:  # a function
                f = expr[i]
                args = []
                for _ in range(f.arity):
                    ele = expr.pop()
                    if isinstance(ele, str):
                        args.append(ele)
                    else:  # a HomeoticTerminal, a terminal or an ephemeral class
                        args.append(str(ele))
                expr[i] = f.format(*reversed(args))  # replace the operator with its result (str)
            i -= 1

        # the final result is at the root. It may happen that the K-expression contains only one terminal at its root.
        return expr[0] if isinstance(expr[0], str) else expr[0].format()

    @property
    def kexpression(self):
        """Get the K-expression of type :class:`KExpression` represented by this gene.
        """
        # get the level-order K expression
        expr = KExpression([self[0]])
        i = 0
        j = 1
        while i < len(expr):
            for _ in range(expr[i].arity):
                expr.append(self[j])
                j += 1
            i += 1
        return expr

    @property
    def head_length(self):
        """
        Get the length of the head domain.
        """
        return self._head_length

    @property
    def tail_length(self):
        """
        Get the length of the tail domain.
        """
        return len(self) - self.head_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which the gene is built.
        """
        return (len(self) - 1) // self.head_length

    @property
    def head(self):
        """
        Get the head domain of the gene.
        """
        return self[0: self.head_length]

    @property
    def tail(self):
        """
        Get the tail domain of the gene.
        """
        return self[self.head_length: self.head_length + self.tail_length]
    
    @property
    def size(self):
        """
        Get the length of the nodes of the gene.
        """
        return len(self.kexpression)

    def __repr__(self):
        """
        Return a string representation of a gene including all the symbols. Mainly for debugging purpose.

        :return: a string
        """
        info = [str(p) for p in self]
        return '{} ['.format(self.__class__) + ', '.join(info) + ']'
    




class GeneDc(Gene):
    """Gene with an additional Dc domain for numerical constants.

    The basic :class:`Gene`
    has two domains, a head and a tail, while this :class:`GeneDc` class introduces another domain called *Dc*
    after the tail. The length of the Dc domain is equal to the length of the tail domain. The Dc domain only stores
    the indices of numbers present in a separate array :meth:`rnc_array`, which collects a group of candidate
    random numerical constants (RNCs). Thus, each :class:`GeneDc` instance comes with a *rnc_array*, which are
    generally different among different instances.

    In addition to the operators of the basic gene expression algorithm (mutation, inversion, transposition, and
    recombination), Dc-specific operators in GEP-RNC are also created to better evolve the Dc domain and to manipulate
    the attached set of constants *rnc_array*. Such operators are all suffixed with '_dc' in
    :mod:`~gepfoam.tools.crossover` and :mod:`~gepfoam.tools.mutation` modules, for example, the method
    :func:`~gepfoam.tools.mutation.invert_dc`.

    The *rnc_array* associated with each :class:`GeneDc` instance can be provided explicitly when creating
    a :class:`GeneDc` instance. See :meth:`from_genome`. Or more generally, a
    random number generator *rnc_gen* can be provided, with which a specified number of RNCs are generated during the
    creation of gene instances.

    A special terminal of type :class:`~gepfoam.core.symbol.TerminalRNC` is used internally to represent the RNCs.
    """
    def __init__(self, pset, head_length, rnc_gen, rnc_array_length):
        """
        Initialize a gene with a Dc domain.

        :param head_length: length of the head domain
        :param pset: a primitive set including functions and terminals for genome construction.
        :param rnc_gen: callable, which should generate a random number when called by ``rnc_gen()``.
        :param rnc_array_length: int, number of random numerical constant candidates associated with this gene,
            usually 10 is enough

        Supposing the maximum arity of functions in *pset* is *max_arity*, then the tail length is automatically
        determined to be ``tail_length = head_length * (max_arity - 1) + 1``. The genome, i.e., list of symbols in
        the instantiated gene is formed randomly from *pset*. The length of Dc domain is equal to *tail_length*, i.e.,
        the tail domain and the Dc domain share the same length.
        """
        # first generate the gene without Dc
        super().__init__(pset, head_length)
        t = head_length * (pset.max_arity - 1) + 1
        d = t
        # complement it with a Dc domain
        self._rnc_gen = rnc_gen
        dc = generate_dc(rnc_array_length, dc_length=d)
        self.extend(dc)
        # generate the rnc array
        self._rnc_array = [self._rnc_gen() for _ in range(rnc_array_length)]

    @classmethod
    def from_genome(cls, genome, head_length, rnc_array):
        """
        Build a gene directly from the given *genome* and the random numerical constant (RNC) array *rnc_array*.

        :param genome: iterable, a list of symbols representing functions and terminals (especially the special RNC
            terminal of type :class:`~gepfoam.core.symbol.TerminalRNC`). This genome should have three
            domains: head, tail and Dc. The Dc domain should be composed only of integers representing indices into the
            *rnc_array*.
        :param head_length: length of the head domain. The length of the tail and Dc domain should follow the rule and
            can be determined from the head_length: ``dc_length = tail_length = (len(genome) - head_length) / 2``.
        :param rnc_array: the RNC array associated with the gene, which contains random constant candidates
        :return: :class:`GeneDc`, a gene
        """
        g = super().from_genome(genome, head_length)  # the genome is copied and the head-length is fixed
        g._rnc_array = copy.deepcopy(rnc_array)
        return g

    @property
    def dc_length(self):
        """
        Get the length of the Dc domain, which is equal to :meth:`GeneDc.tail_length`
        """
        return self.tail_length

    @property
    def rnc_array(self):
        """
        Get the random numerical array (RNC) associated with this gene.
        """
        return self._rnc_array

    @property
    def tail_length(self):
        """
        Get the tail domain length.
        """
        return (len(self) - self.head_length) // 2

    @property
    def max_arity(self):
        """
        Get the max arity of functions in the primitive set used to build this gene.
        """
        # determine from the head-tail-Dc length relations
        return (len(self) - 2 + self.head_length) // (2 * self.head_length)

    @property
    def dc(self):
        """
        Get the Dc domain of this gene.
        :return:
        """
        return self[self.head_length + self.tail_length: self.head_length + self.tail_length + self.dc_length]

    # def __deepcopy__(self, memodict):
    #     return self.__class__.from_genome(self, self.head_length, self.rnc_array)

    def __str__(self):
        """
        Return the expression in a human readable string, which is also a legal python code that can be evaluated.
        The special terminal representing a RNC will be replaced by their true values retrieved from the array
        :meth:`rnc_array`.

        :return: string form of the expression
        """
        expr = self.kexpression
        n_total_rncs = sum(1 if isinstance(p, RNCTerminal) else 0 for p in expr)  # how many RNCs in total?
        n_encountered_rncs = 0  # how many RNCs we have encountered in reverse order?
        i = len(expr) - 1
        while i >= 0:
            if expr[i].arity > 0:  # a function
                f = expr[i]
                args = []
                for _ in range(f.arity):
                    ele = expr.pop()
                    if isinstance(ele, str):
                        args.append(ele)
                    else:  # a terminal or a RNC terminal
                        if isinstance(ele, RNCTerminal):
                            # retrieve its true value
                            which = n_total_rncs - n_encountered_rncs - 1
                            index = self.dc[which]
                            value = self.rnc_array[index]
                            args.append(str(value))
                            n_encountered_rncs += 1
                        else:   # a normal terminal
                            args.append(ele.format())
                expr[i] = f.format(*reversed(args))  # replace the operator with its result (str)
            i -= 1

        # the final result is at the root
        if isinstance(expr[0], str):
            return expr[0]
        if isinstance(expr[0], RNCTerminal):  # only contains a single RNC, let's retrieve its value
            return str(self.rnc_array[self.dc[0]])
        return expr[0].format()    # only contains a normal terminal

    @property
    def kexpression(self):
        """
        Get the K-expression of type :class:`KExpression` represented by this gene. The involved RNC terminal will be
        replaced by a constant terminal with its value retrived from the :meth:`rnc_array` according to the GEP-RNC
        algorithm.
        """
        n_rnc = 0

        def convert_RNC(p):
            nonlocal n_rnc
            if isinstance(p, RNCTerminal):
                index = self.dc[n_rnc]
                value = self.rnc_array[index]
                n_rnc += 1
                t = Terminal(str(value), value)
                return t
            return p

        # level-order
        expr = KExpression([convert_RNC(self[0])])
        i = 0
        j = 1
        while i < len(expr):
            for _ in range(expr[i].arity):
                expr.append(convert_RNC(self[j]))
                j += 1
            i += 1
        return expr

    def __repr__(self):
        return super().__repr__() + ', rnc_array=[' + ', '.join(str(num) for num in self.rnc_array) + ']'


def _default_linker(*args): 
    return tuple(args)


class Chromosome(list):
    """
    Individual representation in gene expression programming (GEP), which may contain one or more genes. Note that in a
    multigenic chromosome, all genes must share the same head length and the same primitive set. Each element of
    :class:`Chromosome` is of type :class:`Gene`.
    """

    def __init__(self, gene_gen, n_genes, linker=None):
        """
        Initialize an individual in GEP.

        :param gene_gen: callable, a gene generator, i.e., ``gene_gen()`` should return a gene
        :param n_genes: number of genes
        :param linker: callable, a linking function

        .. note::
            If a linker is specified, then it must accept *n_genes* arguments, each produced by one gene. If the
            *linker* parameter is the default value ``None``, then for a monogenic chromosome, no linking is applied,
            while for a multigenic chromosome, the ``tuple`` function is used, i.e., a tuple of values of all genes 
            is returned.
        """
        list.__init__(self, (gene_gen() for _ in range(n_genes)))
        

            
        if isinstance(linker, functools.partial):
            self._linker = linker()
            
        elif isinstance(linker, (types.BuiltinFunctionType, np.ufunc)): # linker is a function
            self._linker = linker   
            
        elif linker == None:
            self._linker = linker  
            
        else:
            raise TypeError(f"The type of linker is {linker.__class__}, Unacceptable!")
            

    @classmethod
    def from_genes(cls, genes, linker=None):
        """
        Create a chromosome instance by providing a list of genes directly. The number of genes is implicitly specified
        by ``len(genes)``.

        :param genes: iterable, a list of genes
        :param linker: callable, a linking function. Refer to :meth:`Chromosome.__init__` for more details.
        :return: :class:`Chromosome`, a chromosome

        .. caution:
            Every gene of type :class:`Gene` in *genes* should be an independent object. That is, for any two genes
            *g1* and *g2*, the assertion ``g1 is g2`` should return ``False``. Otherwise, unexpected results may happen
            in following evolution.

        """
        c = super().__new__(cls)
        super().__init__(c, genes)
        c._linker = linker
        return c

    @property
    def head_length(self):
        """
        Get the length of the head domain. All genes in a chromosome should have the same head length.
        """
        return self[0].head_length

    @property
    def tail_length(self):
        """Get the shared tail-domain length of all genes."""
        return self[0].tail_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which all genes are built. Note that all genes
        in a chromosome should share the same primitive set.
        """
        return self[0].max_arity

    def __str__(self):
        """
        Return the expressions in a human readable string. This string can also
        be potentially used in eval().
        """
        if self._linker is not None:
            if _is_homeotic_gene_like(self._linker): 
                code = str(self._linker)
                homeos = ['Gene_0', 'Gene_1', 'Gene_2', 'Gene_3', 'Gene_4', 
                          'Gene_5', 'Gene_6', 'Gene_7', 'Gene_8', 'Gene_9']
                for i, j in enumerate(homeos):
                    if i >= len(self):
                        break
                    code = re.sub(j, str(self[i]), code)
                
                return code
            
            else:
                return '{0}({1})'.format(self.linker.__name__, ', '.join(str(g) for g in self))
        else:
            assert len(self) == 1
            return str(self[0])

    @property
    def kexpressions(self):
        """
        Get a list of K-expressions for all the genes in this chromosome.
        """
        return [g.kexpression for g in self]
    
    @property
    def sizes(self):
        """
        Get the size of the nodes of the chromosome.
        """
        sizes = [g.size for g in self]
        return sum(sizes) + 1
    
    @property
    def linker(self):
        """
        Get the linking function. 

        .. note:
            If linker is `None`, then the actual linking function during evaluation of an individual
            returns the value of the single gene for a single-gene (monogenic) chromosome or a tuple of values of all 
            genes for a multi-gene chromosome.
        """
        # the default linker for a multi-gene chromosome
        if self._linker is None and len(self) > 1:
            return _default_linker
        return self._linker

    def __repr__(self):
        """
        Return a string representation of the chromosome including all the symbols in all the genes.
        Mainly for debugging purpose.

        :return: a string
        """
        return '{}[\n\t'.format(self.__class__) + ',\n\t'.join(repr(g) for g in self) + \
               '\n], linker={}'.format(repr(self.linker))


class TensorChromosome(list): 
    """
    The chromosome suited for tensor GEP incorporate plasmid_gene, host_gene, 
    and homeotic gene (the name comes for the sake of consistency with scalar GEP)
    and treats them as TensorChromosome instance itself, TensorChromosome.host, and TensorChromosome.linker.
    
    """

    def __init__(self, gene_gen, n_genes, host=None, linker=None):
        """
        Initialize an individual in tensor-based GEP.

        :param gene_gen: callable, a gene generator, i.e., ``gene_gen()`` should return a gene
        :param n_genes: number of genes
        :param linker: callable, a linking function

        .. note::
            If a linker is specified, then it must accept *n_genes* arguments, each produced by one gene. If the
            *linker* parameter is the default value ``None``, then for a monogenic chromosome, no linking is applied,
            while for a multigenic chromosome, the ``tuple`` function is used, i.e., a tuple of values of all genes 
            is returned.
        """
        list.__init__(self, (gene_gen() for _ in range(n_genes)))
        
        if isinstance(linker, functools.partial):
            self._linker = linker()
            
        elif isinstance(linker, (types.BuiltinFunctionType, np.ufunc)): # linker is a function
            self._linker = linker   
            
        elif linker == None:
            self._linker = linker  
            
        elif _is_homeotic_gene_like(linker):
            self._linker = linker    
        else:
            raise TypeError(f"The type of linker is {linker.__class__}, Unacceptable!")
            
        if isinstance(host, functools.partial):
            self._host = host()
        else:
            raise TypeError(f"The type of host is {host.__class__}, Unacceptable!. It should be HostChromosome.")
            

    @classmethod
    def from_genes(cls, genes, linker=None):
        """
        Create a chromosome instance by providing a list of genes directly. The number of genes is implicitly specified
        by ``len(genes)``.

        :param genes: iterable, a list of genes
        :param linker: callable, a linking function. Refer to :meth:`Chromosome.__init__` for more details.
        :return: :class:`Chromosome`, a chromosome

        .. caution:
            Every gene of type :class:`Gene` in *genes* should be an independent object. That is, for any two genes
            *g1* and *g2*, the assertion ``g1 is g2`` should return ``False``. Otherwise, unexpected results may happen
            in following evolution.

        """
        c = super().__new__(cls)
        super().__init__(c, genes)
        c._linker = linker
        return c

    @property
    def head_length(self):
        """
        Get the length of the head domain. All genes in a chromosome should have the same head length.
        """
        return self[0].head_length

    @property
    def tail_length(self):
        """Get the shared tail-domain length of all genes."""
        return self[0].tail_length

    @property
    def max_arity(self):
        """
        Get the max arity of the functions in the primitive set with which all genes are built. Note that all genes
        in a chromosome should share the same primitive set.
        """
        return self[0].max_arity

    def __str__(self):
        """
        Return the expressions in a human readable string. This string can also
        be potentially used in eval().
        """
        assert self.host is not None, "The host of TensorChromosome instance must not be None!!!"
        
        code_plasmid = [str(self[i]) for i in range(len(self))]
        
        code_host = [str(host_gene) for host_gene in self.host]

        for k in range(len(self.host)):
            hosts =  ['Plasmid_0', 'Plasmid_1', 'Plasmid_2', 'Plasmid_3', 'Plasmid_4', 
                      'Plasmid_5', 'Plasmid_6', 'Plasmid_7', 'Plasmid_8', 'Plasmid_9']
            for i, j in enumerate(hosts):
                if i >= len(self):
                    break
                code_host[k] = re.sub(j, code_plasmid[i], code_host[k])

        if self.linker is None:
            assert len(self.host) == 1
            return code_host[0]

        code = str(self.linker)

        homeos = ['Gene_0', 'Gene_1', 'Gene_2', 'Gene_3', 'Gene_4', 
                  'Gene_5', 'Gene_6', 'Gene_7', 'Gene_8', 'Gene_9']
        for i, j in enumerate(homeos):
            if i >= len(self.host):
                break
            code = re.sub(j, code_host[i], code)    
        
        return code

    @property
    def kexpressions(self):
        """
        Get a list of K-expressions for all the genes in this chromosome.
        """     
        return '{0}[\n\t'.format('kexpression_plasmid') + ',\n\t'.join(p.kexpression for p in self) + '\n]' + \
                        '\n\n' + '*****'*3 + '\n\n' \
               '{0}[\n\t'.format('kexpression_host') + ',\n\t'.join(h.kexpression for h in self._host) + '\n]' + \
                        '\n\n' + '*****'*3 + '\n\n' \
               '{0}[\n\t'.format('kexpression_homeotic') + self._linker.kexpression + '\n\n\n]' 
                        
    @property
    def sizes(self):
        """
        Get the size of the nodes of the chromosome.
        """
        sizes = [g.size for g in self]
        return sum(sizes) + 1
    
    @property 
    def host(self):
        """Return the tensor host chromosome."""
        return self._host
    
    @property
    def linker(self):
        """
        Get the linking function. 

        .. note:
            If linker is `None`, then the actual linking function during evaluation of an individual
            returns the value of the single gene for a single-gene (monogenic) chromosome or a tuple of values of all 
            genes for a multi-gene chromosome.
        """
        return self._linker

    def __repr__(self):
        """
        Return a string representation of the chromosome including all the symbols in all the genes.
        Mainly for debugging purpose.

        :return: a string
        """
        # return '{}[\n\t'.format(self.__class__) + ',\n\t'.join(repr(g) for g in self) + \
        #        '\n], linker={}'.format(repr(self.linker))
        
        return '{}'.format(self.__class__) +'\n\t' + \
               '{}[\n\t'.format(self[0].__class__) + ',\n\t'.join(repr(p) for p in self) + '\n]' + \
                        '\n' + '*****'*3 + '\n' +\
               '{}[\n\t'.format(self._host.__class__) + ',\n\t'.join(repr(h) for h in self._host) + '\n]' + \
                        '\n' + '*****'*3 + '\n' +\
               'linker={}'.format(repr(self.linker)) +'\n\n\n'

# =============================================================================

class Organism:
    """A pair of tensor chromosomes selected and varied as one individual.

    The evolutionary toolbox attaches fitness to the pair. Neither the
    anisotropy correction (bij) nor the energy deficit (k) is ranked alone.
    """

    def __init__(self, bij_gen=None, k_gen=None, bij=None, k=None):
        self.bij = bij_gen() if bij is None and callable(bij_gen) else bij
        self.k = k_gen() if k is None and callable(k_gen) else k
        if self.bij is None or self.k is None:
            raise TypeError("Provide both bij and k chromosomes or their generators.")

    @classmethod
    def from_components(cls, bij, k):
        """Pair two existing chromosomes without copying them."""
        return cls(bij=bij, k=k)

    @property
    def components(self):
        """Return the two named chromosomes in evaluation order."""
        return {"bij": self.bij, "k": self.k}

    @property
    def expressions(self):
        """Return the raw expression for each target."""
        return {name: str(component) for name, component in self.components.items()}

    @property
    def sizes(self):
        """Return the chromosome size measure for each target."""
        return {name: component.sizes for name, component in self.components.items()}

    @property
    def total_size(self):
        """Return the sum of both chromosome sizes."""
        return sum(self.sizes.values())

    complexity = total_size

    def __str__(self):
        return f"Organism(\n  bij = {self.bij},\n  k   = {self.k}\n)"

    def __repr__(self):
        return f"Organism(bij={self.bij!r}, k={self.k!r})"


class CandidateProperty:
    """Mutable metadata field attached to a GEP individual.

    DEAP's ``creator`` can attach classes to each generated individual. This
    lightweight container provides the small interface needed by the package:
    ``values`` stores arbitrary metadata, ``valid`` reports whether metadata is
    currently available, and ``del obj.values`` clears the field.
    """

    def __init__(self, values=None):
        self._values = values

    @property
    def values(self):
        """Return the stored metadata value."""
        return self._values

    @values.setter
    def values(self, values):
        """Store a metadata value."""
        self._values = values

    @values.deleter
    def values(self):
        """Clear the stored metadata value."""
        self._values = None

    @property
    def valid(self):
        """Return ``True`` when this field currently stores a value."""
        return self._values is not None

    def clear(self):
        """Clear the stored metadata value."""
        self._values = None

    def __deepcopy__(self, memo):
        """Return a deep copy of this metadata field."""
        copy_ = self.__class__()
        memo[id(self)] = copy_
        copy_._values = copy.deepcopy(self._values, memo)
        return copy_

    def __str__(self):
        """Return the stored value as a string."""
        return str(self._values if self.valid else tuple())

    def __repr__(self):
        """Return a constructor-style representation."""
        if self.valid:
            return f"{self.__module__}.{self.__class__.__name__}({self._values!r})"
        return f"{self.__module__}.{self.__class__.__name__}()"


class Property(CandidateProperty):
    """Backward-compatible name for candidate metadata fields."""

# =============================================================================
