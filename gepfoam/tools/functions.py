#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive mathematical functions available to GEP primitive sets."""
import numpy as np
import operator
from ..core.symbol import Function


def _AQ(a, b):
    """Analytic quotient division used as a protected ratio primitive."""
    return a/(0.0000001+b**2)**0.5

def _protected_div(a, b):
    """Closure of division (x1/x2) for zero denominator."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(b) > 1e-6, np.divide(a, b), a/1e-6)


def pow_two(a):
    """Return ``a`` squared."""
    return a**2


def pow_3(a):
    """Return ``a`` cubed."""
    return a**3


def pow_2_3(a):
    """Return ``a`` raised to the two-thirds power."""
    return a**(2/3)

def pow_3_2(a):
    """Return ``a`` raised to the three-halves power."""
    return a**1.5

def _rdiv(x):
    """Regularized division - without singularity at zero."""
    return x / (1 + x**2)

def _protected_sqrt(x1):
    """Closure of square root for negative arguments."""
    return np.sqrt(np.abs(x1))

def _protected_log10(x1):
    """Closure of log for zero and negative arguments."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x1) > 0.001, np.log10(np.abs(x1)), 0.)

def _protected_log(x1):
    """Closure of log for zero and negative arguments."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x1) > 0.001, np.log(np.abs(x1)), 0.)
    
def _protected_inverse(x1):
    """Closure of inverse for zero arguments."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(x1) > 0.001, 1. / x1, 0.)


add2 = Function(func=np.add, name='add', arity=2)
sub2 = Function(func=np.subtract, name='sub', arity=2)
mul2 = Function(func=np.multiply, name='mul', arity=2)
div2 = Function(func=operator.truediv, name='div', arity=2)
pow2 = Function(func=np.power, name='pow', arity=2)
p_div2 = Function(func=_protected_div, name='_protected_div', arity=2)
AQ2 = Function(func=_AQ, name='_AQ', arity=2)
rdiv1 = Function(func=_rdiv, name='_rdiv', arity=1)
log101 = Function(func=_protected_log, name='_protected_log10', arity=1)
log1 = Function(func=_protected_log, name='_protected_log', arity=1)
exp1 = Function(func=np.exp, name='exp', arity=1)
neg1 = Function(func=np.negative, name='neg', arity=1)
inv1 = Function(func=_protected_inverse, name='_protected_inverse', arity=1)
abs1 = Function(func=np.abs, name='abs', arity=1)
max2 = Function(func=np.maximum, name='max', arity=2)
min2 = Function(func=np.minimum, name='min', arity=2)
sin1 = Function(func=np.sin, name='sin', arity=1)
cos1 = Function(func=np.cos, name='cos', arity=1)
tan1 = Function(func=np.tan, name='tan', arity=1)
tanh1 = Function(func=np.tanh, name='tanh', arity=1)
pow21 = Function(func=pow_two, name='_pow_two', arity=1)
sqrt1 = Function(func=_protected_sqrt, name='_protected_sqrt', arity=1)
# sqrt1 = Function(func=np.sqrt, name='sqrt', arity=1) # abs has been added in symbol, so do have to abs again here.
# sig1 = Function(func=_sigmoid, name='sig', arity=1)

_function_map = {'add': add2,
                 'sub': sub2,
                 'mul': mul2,
                 'div': div2,
                 'pow': pow2,
                 '_rdiv': rdiv1,
                 '_protected_div': p_div2,
                 '_AQ': AQ2,
                 # 'sqrt': sqrt1,
                 '_protected_sqrt': sqrt1,
                 '_protected_log10': log101,
                 '_protected_log': log1,
                 'exp': exp1,
                 'abs': abs1,
                 'neg': neg1,
                 '_protected_inverse': inv1,
                 'max': max2,
                 'min': min2,
                 'sin': sin1,
                 'cos': cos1,
                 'tan': tan1,
                 'tanh': tanh1,
                 '_pow_two': pow21}






    
    
