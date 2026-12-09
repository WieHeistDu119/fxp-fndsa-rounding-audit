"""Gate-23 non-invasive source-level fixed-point tracer for Falcon ffSampling.

Reusable entry points:

    from fxp_tracer import build_dag, Executor, twiddles_from_source
    roots = twiddles_from_source(63)
    dag   = build_dag(roots, tree, m_sign=18)      # 74753/160256/36864
    ex    = Executor(roots, 18).run(dag, tree, prefix, zsel, 1024)

The tracer never imports or mutates the audited repository: the repo is only
read for its constant tables (twiddles) and, optionally, its own keygen.
"""

from .dyadic import D, P, ZERO, ONE, HALF, bankers_shift, residual
from .dag import DAG, build_dag, ccoef
from .executor import Executor, DV
from .projection import (row_coefficients, d2a, project, block_rows, phi_from_mus)

__all__ = [
    "D", "P", "ZERO", "ONE", "HALF", "bankers_shift", "residual",
    "DAG", "build_dag", "ccoef", "Executor", "DV",
    "row_coefficients", "d2a", "project", "block_rows", "phi_from_mus",
]
