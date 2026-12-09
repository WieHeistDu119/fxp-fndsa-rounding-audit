#!/usr/bin/env python3
"""Provable independent-ULP (l1) box bound per DAG leaf."""

import math


def site_half_ulp_log2(dag, i, m_sign, P=63):
    delta = P - m_sign
    shift = dag.resq[i].e - delta
    return float((shift - 1) - dag.resq[i].e)


def log2_add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    m = max(a, b)
    return m + math.log2(1.0 + 2.0 ** (min(a, b) - m))


def box_logs(dag, classes, m_sign=18, P=63):
    n = len(dag.parents)
    logc = [None] * n
    for i in range(n):
        acc = None
        for p, c in dag.parents[i]:
            if logc[p] is None:
                continue
            lc = math.log2(abs(c.n)) - c.e
            acc = log2_add(acc, lc + logc[p])
        if dag.resq[i] is not None:
            acc = log2_add(acc, site_half_ulp_log2(dag, i, m_sign, P))
        logc[i] = acc
    per_class = {}
    for cl in classes:
        R = [None] * n
        for i in range(n):
            acc = None
            for p, c in dag.parents[i]:
                if R[p] is None:
                    continue
                acc = log2_add(acc, (math.log2(abs(c.n)) - c.e) + R[p])
            if dag.resq[i] is not None and dag.meta[i].get("class") == cl:
                acc = log2_add(acc, site_half_ulp_log2(dag, i, m_sign, P))
            R[i] = acc
        per_class[cl] = R
    return logc, per_class
