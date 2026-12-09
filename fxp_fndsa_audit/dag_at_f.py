#!/usr/bin/env python3
"""Build the tracer DAG at fractional width f from a quantized tree."""

import math
from .tracer.dyadic import D, P
from .tracer.dag import build_dag
from . import engine as E

TAG_L10 = 62


def to_dag_tree(node, f):
    if len(node) == 3 and isinstance(node[1], list):
        return [[(D(int(re), f), D(int(im), f), TAG_L10) for re, im in node[0]],
                to_dag_tree(node[1], f), to_dag_tree(node[2], f)]
    if isinstance(node[1], tuple):
        return [[(D(int(re), f), D(int(im), f), TAG_L10) for re, im in node[0]],
                None, None]
    raise TypeError(type(node))


def roots_at_f(n, f):
    out = {}
    size = n
    while size >= 2:
        out[size] = [(D(int(re), f), D(int(im), f))
                     for re, im in E.quant_roots(size, f)]
        size //= 2
    return out


def build_dag_at_f(tree_q, n, f):
    m_sign = P - f
    return build_dag(roots_at_f(n, f), to_dag_tree(tree_q, f), m_sign, n), m_sign


def l2_logs(dag, f):
    var_site = -2.0 * f - math.log2(12.0)
    n_nodes = len(dag.parents)
    logS = [None] * n_nodes
    for i in range(n_nodes):
        acc = None
        for p, c in dag.parents[i]:
            if logS[p] is None:
                continue
            lc = math.log2(abs(c.n)) - c.e
            v = 2 * lc + logS[p]
            if acc is None:
                acc = v
            else:
                m = max(acc, v)
                acc = m + math.log2(1 + 2 ** (min(acc, v) - m))
        if dag.resq[i] is not None:
            if acc is None:
                acc = var_site
            else:
                m = max(acc, var_site)
                acc = m + math.log2(1 + 2 ** (min(acc, var_site) - m))
        logS[i] = acc
    return [0.5 * x if x is not None else None for x in logS]
