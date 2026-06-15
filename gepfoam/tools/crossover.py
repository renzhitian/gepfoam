# coding=utf-8
"""Crossover operators for scalar and tensor GEP individuals.

The module includes standard chromosome recombination and host-gene
recombination used by tensor chromosomes.
"""
import random


_DEBUG = False


def crossover_one_point(ind1, ind2):
    """
    Execute one-point recombination of two individuals. The two individuals are modified in place, and the two children
    are returned.

    :param ind1: The first individual (chromosome) participating in the crossover.
    :param ind2: The second individual (chromosome) participating in the crossover.
    :return: A tuple of two children individuals.

    Note the crossover can happen at any point across the whole chromosome and thus entire genes may be also exchanged
    between the two parents if they are multigenic chromosomes.
    """
    assert len(ind1) == len(ind2)
    # the gene containing the recombination point, and the point index in the gene
    which_gene = random.randint(0, len(ind1) - 1)
    which_point = random.randint(0, len(ind1[which_gene]) - 1)
    # exchange the upstream materials
    ind1[:which_gene], ind2[:which_gene] = ind2[:which_gene], ind1[:which_gene]
    ind1[which_gene][:which_point + 1], ind2[which_gene][:which_point + 1] = \
        ind2[which_gene][:which_point + 1], ind1[which_gene][:which_point + 1]
    if _DEBUG:
        print('cxOnePoint: g{}[{}]'.format(which_gene, which_point))
    return ind1, ind2


def crossover_one_point_host(ind1, ind2):
    """
    Execute one-point recombination of two individuals' hosts. The two individuals's hosts are modified in place, 
    and the two children individuals are returned.
    """
    assert len(ind1.host) == len(ind2.host)
    # the gene containing the recombination point, and the point index in the gene
    which_gene = random.randint(0, len(ind1.host) - 1)
    which_point = random.randint(0, len(ind1.host[which_gene].host_gene) - 1)
    # exchange the upstream materials
    ind1.host[:which_gene], ind2.host[:which_gene] = \
        ind2.host[:which_gene], ind1.host[:which_gene]

            
    ind1.host[which_gene].host_gene[:which_point + 1], ind2.host[which_gene].host_gene[:which_point + 1] = \
        ind2.host[which_gene].host_gene[:which_point + 1], ind1.host[which_gene].host_gene[:which_point + 1]
        
    ind1.host[which_gene].p_gene[:which_point + 1], ind2.host[which_gene].p_gene[:which_point + 1] = \
        ind2.host[which_gene].p_gene[:which_point + 1], ind1.host[which_gene].p_gene[:which_point + 1]
        
    if _DEBUG:
        print('cxOnePoint: h{}[{}]'.format(which_gene, which_point))
    return ind1, ind2


def crossover_two_point(ind1, ind2):
    """
    Execute two-point recombination of two individuals. The two individuals are modified in place, and the two children
    are returned. The materials between two randomly chosen points are swapped to generate two children.

    :param ind1: The first individual (chromosome) participating in the crossover.
    :param ind2: The second individual (chromosome) participating in the crossover.
    :return: A tuple of two individuals.

    Note the crossover can happen at any point across the whole chromosome and thus entire genes may be also exchanged
    between the two parents if they are multigenic chromosomes.
    """
    assert len(ind1) == len(ind2)
    # the two genes containing the two recombination points
    g1, g2 = random.choices(range(len(ind1)), k=2)  # with replacement, thus g1 may be equal to g2
    if g2 < g1:
        g1, g2 = g2, g1
    # the two points in g1 and g2
    p1 = random.randint(0, len(ind1[g1]) - 1)
    p2 = random.randint(0, len(ind1[g2]) - 1)
    # change the materials between g1->p1 and g2->p2: first exchange entire genes, then change partial genes at g1, g2
    if g1 == g2:
        if p1 > p2:
            p1, p2 = p2, p1
        ind1[g1][p1: p2+1], ind2[g2][p1: p2+1] = ind2[g2][p1: p2+1], ind1[g1][p1: p2+1]
    else:
        ind1[g1 + 1: g2], ind2[g1 + 1: g2] = ind2[g1 + 1: g2], ind1[g1 + 1: g2]
        ind1[g1][p1:], ind2[g1][p1:] = ind2[g1][p1:], ind1[g1][p1:]
        ind1[g2][:p2 + 1], ind2[g2][:p2 + 1] = ind2[g2][:p2 + 1], ind1[g2][:p2 + 1]
    if _DEBUG:
        print('cxTwoPoint: g{}[{}], g{}[{}]'.format(g1, p1, g2, p2))
    return ind1, ind2


def crossover_two_point_host(ind1, ind2):
    """
    Execute two-point recombination of two individuals' hosts. The two individuals' hosts are modified in place, and the two children hosts
    are returned. The materials between two randomly chosen points are swapped to generate two children.
    """
    assert len(ind1.host) == len(ind2.host)
    # the two genes containing the two recombination points
    g1, g2 = random.choices(range(len(ind1.host)), k=2)  # with replacement, thus g1 may be equal to g2
    if g2 < g1:
        g1, g2 = g2, g1
    # the two points in g1 and g2
    p1 = random.randint(0, len(ind1.host[g1]) - 1)
    p2 = random.randint(0, len(ind1.host[g2]) - 1)
    # change the materials between g1->p1 and g2->p2: first exchange entire genes, then change partial genes at g1, g2
    if g1 == g2:
        if p1 > p2:
            p1, p2 = p2, p1
        ind1.host[g1].host_gene[p1: p2+1], ind2.host[g2].host_gene[p1: p2+1] = \
            ind2.host[g2].host_gene[p1: p2+1], ind1.host[g1].host_gene[p1: p2+1]
        ind1.host[g1].p_gene[p1: p2+1], ind2.host[g2].p_gene[p1: p2+1] = \
            ind2.host[g2].p_gene[p1: p2+1], ind1.host[g1].p_gene[p1: p2+1]
    else:
        ind1.host[g1 + 1: g2], ind2.host[g1 + 1: g2] = \
            ind2.host[g1 + 1: g2], ind1.host[g1 + 1: g2]
                  
        
        ind1.host[g1].host_gene[p1:], ind2.host[g1].host_gene[p1:] = \
            ind2.host[g1].host_gene[p1:], ind1.host[g1].host_gene[p1:]
        ind1.host[g2].host_gene[:p2 + 1], ind2.host[g2].host_gene[:p2 + 1] = \
            ind2.host[g2].host_gene[:p2 + 1], ind1.host[g2].host_gene[:p2 + 1]
            
        ind1.host[g1].p_gene[p1:], ind2.host[g1].p_gene[p1:] = \
            ind2.host[g1].p_gene[p1:], ind1.host[g1].p_gene[p1:]
        ind1.host[g2].p_gene[:p2 + 1], ind2.host[g2].p_gene[:p2 + 1] = \
            ind2.host[g2].p_gene[:p2 + 1], ind1.host[g2].p_gene[:p2 + 1]
        
    if _DEBUG:
        print('cxTwoPoint: g{}[{}], g{}[{}]'.format(g1, p1, g2, p2))
    return ind1, ind2


def crossover_gene(ind1, ind2):
    """
    Entire genes are exchanged between two parent chromosomes. The two individuals are modified in place, and the two
    children are returned.

    :param ind1: The first individual (chromosome) participating in the crossover.
    :param ind2: The second individual (chromosome) participating in the crossover.
    :return: a tuple of two children individuals

    This operation has no effect if the chromosome has only one gene. Typically, a gene recombination rate
    around 0.2 is used.
    """
    assert len(ind1) == len(ind2)
    pos1, pos2 = random.choices(range(len(ind1)), k=2)
    ind1[pos1], ind2[pos2] = ind2[pos2], ind1[pos1]
    if _DEBUG:
        print('cxGene: ind1[{}] <--> ind2[{}]'.format(pos1, pos2))
    return ind1, ind2


def crossover_host(ind1, ind2):
    """
    Entire hosts are exchanged between two parent HostChromosomes. The two individuals' hosts are modified in place, and the two
    children's hosts are returned.
    """
    assert len(ind1.host) == len(ind2.host)
    pos1, pos2 = random.choices(range(len(ind1.host)), k=2)
    ind1.host[pos1], ind2.host[pos2] = \
        ind2.host[pos2], ind1.host[pos1]

        
    if _DEBUG:
        print('cxGene: ind1.host[{}] <--> ind2.host[{}]'.format(pos1, pos2))
    return ind1, ind2
