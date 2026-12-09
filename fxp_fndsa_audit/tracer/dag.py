"""Instrumented scalar-arithmetic DAG of the fixed-point ``ffsampling``.

The graph is the exact linear DAG over the banker's-rounding residuals: every
rounding site is a node with a rounding quantum ``resq = 2**(-e_r)`` and every
other node is an exact dyadic linear combination of its parents.  The
construction mirrors ``fxp/ffsampling_fxp.py`` at the frozen commit:

    split -> recurse(right) -> merge -> mul_const -> t0' -> recurse(left) -> merge

and labels every rounding node with ``(kind, fft_n, butterfly_idx, tree_path,
depth)`` so that a site can be tied back to the source expression and to the
block/word coordinates of the Phase-2Z bridge.

Node/edge normalisation is deliberate: duplicate parents are summed and
zero coefficients are dropped, which is what makes the edge count of the
Stage-I archive reproducible.
"""

from .dyadic import D, P, ZERO, ONE, NEGONE, HALF


def ccoef(x: int, mconst: int) -> D:
    """A source twiddle/constant (mantissa x at tag mconst) as an exact dyadic."""
    return D.make(int(x), P - int(mconst))


class DAG:
    def __init__(self, m_sign: int):
        self.m_sign = int(m_sign)
        self.parents = []          # list[tuple[(node_id, D), ...]]
        self.resq = []             # list[D | None]
        self.meta = []             # list[dict | None]
        self.targets = []          # 1024 leaf target node ids, call order
        self.path_of_call = []     # tree path per sampler call
        self.call_sources = []     # source node id per sampler call
        self.calls = 0
        self.source0 = self.node([], None, {"kind": "source"})
        self._sites = None

    # -- node creation -----------------------------------------------------
    def node(self, parents, resq, meta):
        dd = {}
        for i, c in parents:
            if i < 0 or c.n == 0:
                continue
            dd[i] = dd.get(i, ZERO) + c
        idx = len(self.parents)
        self.parents.append(tuple((i, c) for i, c in dd.items() if c.n))
        self.resq.append(resq)
        self.meta.append(meta)
        return idx

    def src(self):
        return self.node([], None, {"kind": "source"})

    def exact_add(self, a, b, sgn=1):
        return self.node([(a, ONE), (b, ONE if sgn == 1 else NEGONE)], None,
                         {"kind": "exact_add"})

    def lin(self, parents, resq, meta):
        return self.node(parents, resq, meta)

    # -- counts ------------------------------------------------------------
    def n_nodes(self):
        return len(self.parents)

    def n_edges(self):
        return sum(len(p) for p in self.parents)

    def n_sites(self):
        return sum(1 for r in self.resq if r is not None)

    def site_ids(self):
        if self._sites is None:
            self._sites = [i for i, r in enumerate(self.resq) if r is not None]
        return self._sites


def build_dag(roots, tree, m_sign: int, n: int = 512) -> DAG:
    """Build the labelled DAG for one signing tag.

    ``roots[n]`` is the frozen FFT twiddle table for vector length ``n`` as a
    list of ``(D_re, D_im)``; ``tree`` is the ffLDL tree (``[L10, left, right]``
    recursively, leaves unused).
    """
    m = int(m_sign)
    dag = DAG(m)
    q0 = D(1, P + 1 - m)          # split, first output
    q1 = D(1, 2 * P - m)          # split, second output
    qmul = D(1, 2 * P - 1 - m)    # merge product

    def split_vec(vec, path, depth):
        n = len(vec)
        o0 = [None] * (n // 2)
        o1 = [None] * (n // 2)
        ws = roots[n]
        for i in range(n // 2):
            ar, ai = vec[2 * i]
            br, bi = vec[2 * i + 1]
            base = {"n": n, "k": i, "path": path, "depth": depth, "group": None}
            r0 = dag.lin([(ar, HALF), (br, HALF)], q0,
                         dict(base, kind="split_0_re"))
            i0 = dag.lin([(ai, HALF), (bi, HALF)], q0,
                         dict(base, kind="split_0_im"))
            w = ws[2 * i]
            wr, wi = w[0], w[1]
            r1 = dag.lin([(ar, HALF * wr), (br, NEGONE * HALF * wr),
                          (ai, HALF * wi), (bi, NEGONE * HALF * wi)], q1,
                         dict(base, kind="split_1_re"))
            i1 = dag.lin([(ar, NEGONE * HALF * wi), (br, HALF * wi),
                          (ai, HALF * wr), (bi, NEGONE * HALF * wr)], q1,
                         dict(base, kind="split_1_im"))
            o0[i] = (r0, i0)
            o1[i] = (r1, i1)
        return o0, o1

    def merge_vec(a, b, path, depth):
        n = 2 * len(a)
        out = [None] * n
        ws = roots[n]
        for i in range(n // 2):
            ar, ai = a[i]
            br, bi = b[i]
            w = ws[2 * i]
            wr, wi = w[0], w[1]
            base = {"n": n, "k": i, "path": path, "depth": depth, "group": None}
            pr = dag.lin([(br, wr), (bi, -wi)], qmul,
                         dict(base, kind="merge_re"))
            pi = dag.lin([(br, wi), (bi, wr)], qmul,
                         dict(base, kind="merge_im"))
            out[2 * i] = (dag.exact_add(ar, pr, 1), dag.exact_add(ai, pi, 1))
            out[2 * i + 1] = (dag.exact_add(ar, pr, -1), dag.exact_add(ai, pi, -1))
        return out

    def mul_const_vec(diff, l10, path, depth):
        out = []
        for i, ((ar, ai), l) in enumerate(zip(diff, l10)):
            lr = l[0]
            li = l[1]
            lm = l[2]
            q = D(1, 2 * P - m - lm)
            base = {"n": len(diff), "k": i, "path": path, "depth": depth,
                    "group": None}
            out.append((dag.lin([(ar, lr), (ai, -li)], q,
                                dict(base, kind="mul_const_re")),
                        dag.lin([(ar, li), (ai, lr)], q,
                                dict(base, kind="mul_const_im"))))
        return out

    def vec_add(a, b, sgn=1):
        return [(dag.exact_add(xr, yr, sgn), dag.exact_add(xi, yi, sgn))
                for (xr, xi), (yr, yi) in zip(a, b)]

    zero = (dag.source0, dag.source0)

    def rec(t0, t1, tr, path):
        depth = len(path)
        if len(t0) == 1:
            out = []
            for t in (t0, t1):
                dag.targets.append(t[0][0])
                dag.path_of_call.append(path)
                src = dag.src()
                out.append([(src, dag.source0)])
                dag.call_sources.append(src)
                dag.calls += 1
            return out
        l10, tl, trr = tr
        a, b = split_vec(t1, path, depth)
        p = rec(a, b, trr, path + "1")
        z1 = merge_vec(p[0], p[1], path, depth)
        diff = vec_add(t1, z1, -1)
        prod = mul_const_vec(diff, l10, path, depth)
        t0p = vec_add(t0, prod, 1)
        a, b = split_vec(t0p, path, depth)
        p = rec(a, b, tl, path + "0")
        z0 = merge_vec(p[0], p[1], path, depth)
        return [z0, z1]

    rec([zero] * n, [zero] * n, tree, "")
    assert dag.calls == 2 * n
    return dag
