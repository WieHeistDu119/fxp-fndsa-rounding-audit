"""Block projection: map rounding sites to Smith coordinates of a 4-row block.

For a target node ``t`` the exact linear coefficient of the residual of site
``s`` is obtained by reverse propagation of weight 1 through the DAG (the same
adjoint sweep as the frozen Phase-2X ``row_q`` but returning the full
coefficient map rather than a single exponent).  Coefficients are exact
dyadics; they are lifted into the ambient ``A = (Z/2**H)^4`` and projected with
the block's ``P_I`` matrix to give ``q_r^proj``.
"""

from .dyadic import D, P, ZERO, ONE


def row_coefficients(dag, target):
    """{site_id: D coefficient} for the rounding residuals feeding ``target``."""
    adj = {target: ONE}
    out = {}
    for i in range(target, -1, -1):
        w = adj.pop(i, None)
        if w is None:
            continue
        rq = dag.resq[i]
        if rq is not None:
            z = w * rq
            if z.n:
                out[i] = z
        for p, c in dag.parents[i]:
            z = w * c
            if z.n == 0:
                continue
            t = adj.get(p, ZERO) + z
            if t.n:
                adj[p] = t
            elif p in adj:
                del adj[p]
    return out


def d2a(d, ambient_H):
    """Exact dyadic -> ambient coordinate ``(n << (H-e)) mod 2**H``."""
    assert d.e <= ambient_H, ("ambient overflow", d.e, ambient_H)
    return (int(d.n) << (ambient_H - int(d.e))) & ((1 << ambient_H) - 1)


def project(x, Pmat, mods):
    return tuple(sum(int(Pmat[i][k]) * int(x[k]) for k in range(4)) % mods[i]
                 for i in range(len(mods)))


def block_rows(dag, calls, Pmat, mods, ambient_H):
    """Return (site_ids, qproj, rowmaps) for one 4-row block."""
    maps = [row_coefficients(dag, dag.targets[c]) for c in calls]
    ids = sorted(set().union(*[set(m) for m in maps]))
    qproj = {}
    for r in ids:
        phys = [d2a(m.get(r, ZERO), ambient_H) for m in maps]
        qproj[r] = project(phys, Pmat, mods)
    return ids, qproj, maps


def phi_from_mus(mus, calls, Pmat, mods, ambient_H, p=P):
    """Route-A of Gate 19B/21B: project the exact leaf-target residual."""
    E = []
    for c in calls:
        mu = mus[c]
        dc = D.make(int(mu.rx), p - int(mu.m))
        de = mu.rd
        e = (dc - de) if (dc.n or de.n) else ZERO
        E.append(d2a(e, ambient_H))
    return project(E, Pmat, mods)
