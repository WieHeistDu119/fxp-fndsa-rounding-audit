"""Dual (concrete + exact-dyadic) executor of the fixed-point ffsampling.

Both arithmetics run along the same traversal as
``fxp/ffsampling_fxp.py``::

    z1 = Recurse(Split(t1), tree1)
    t0' = t0 + (t1 - z1) * L10
    z0 = Recurse(Split(t0'), tree0)
    return [z0, z1]

The *concrete* path reproduces the source mantissas and its banker's rounding;
the *exact* path carries the unrounded dyadic value in parallel.  Every
banker-rounded operation is recorded as ``(dag_site, rho, kind, raw, shift,
path, n, k)`` and asserted to line up 1:1 with the DAG's rounding nodes.
"""

from .dyadic import D, P, ZERO, bankers_shift


class DV:
    """One complex scalar: concrete mantissas, exact dyadic value, u-mask."""

    __slots__ = ("rx", "ix", "m", "rd", "id_", "mask")

    def __init__(self, rx, ix, m, rd, id_, mask=0):
        self.rx = int(rx)
        self.ix = int(ix)
        self.m = int(m)
        self.rd = rd
        self.id_ = id_
        self.mask = mask


def _val_d(x, m):
    return D.make(int(x), P - int(m)) if int(x) else ZERO


class Executor:
    def __init__(self, roots, m_sign):
        self.roots = roots
        self.msign = int(m_sign)
        self.delta = 63 - self.msign
        self._sites = None

    # -- recording ---------------------------------------------------------
    def reset(self):
        self.op = 0
        self.rho = []
        self.op_site = []
        self.op_kind = []
        self.op_raw = []
        self.op_shift = []
        self.op_path = []
        self.op_n = []
        self.op_k = []
        self.call = 0
        self.mus = {}
        self.leaf_records = []

    def _bs(self, dag, raw, shift, box_e, kind, path, n, k):
        if self._sites is None:
            self._sites = dag.site_ids()
        site = self._sites[self.op]
        e = dag.resq[site].e
        assert e - self.delta == shift == box_e - self.delta, \
            ("op/DAG misalignment", self.op, site, e, shift, box_e)
        q = bankers_shift(int(raw), shift)
        self.rho.append((q << shift) - int(raw))
        self.op_site.append(site)
        self.op_kind.append(kind)
        self.op_raw.append(int(raw))
        self.op_shift.append(int(shift))
        self.op_path.append(path)
        self.op_n.append(int(n))
        self.op_k.append(int(k))
        self.op += 1
        return q

    # -- vector primitives (order mirrors the DAG and the source) ----------
    def split(self, dag, ff, path):
        n = len(ff)
        w = self.roots[n]
        m = ff[0].m
        q0e = P + 1 - self.msign
        q1e = 2 * P - self.msign
        half = D(1, 1)
        out0 = [None] * (n // 2)
        out1 = [None] * (n // 2)
        for i in range(n // 2):
            A, B = ff[2 * i], ff[2 * i + 1]
            qr0 = self._bs(dag, A.rx + B.rx, 1, q0e, "split_0_re", path, n, i)
            qi0 = self._bs(dag, A.ix + B.ix, 1, q0e, "split_0_im", path, n, i)
            wc = w[2 * i]
            ur, ui = int(wc[3]), -int(wc[4])
            dr, di = A.rx - B.rx, A.ix - B.ix
            qr1 = self._bs(dag, dr * ur - di * ui, P, q1e, "split_1_re", path, n, i)
            qi1 = self._bs(dag, dr * ui + di * ur, P, q1e, "split_1_im", path, n, i)
            er0 = A.rd + B.rd
            ei0 = A.id_ + B.id_
            edr = A.rd - B.rd
            edi = A.id_ - B.id_
            wr = _val_d(ur, int(wc[2]))
            wi = _val_d(ui, int(wc[2]))
            er1 = ZERO
            if edr.n and wr.n:
                er1 = edr * wr
            if edi.n and wi.n:
                er1 = er1 - edi * wi
            ei1 = ZERO
            if edr.n and wi.n:
                ei1 = edr * wi
            if edi.n and wr.n:
                ei1 = ei1 + edi * wr
            er1 = er1 * half if er1.n else ZERO
            ei1 = ei1 * half if ei1.n else ZERO
            out0[i] = DV(qr0, qi0, m, er0 * half if er0.n else ZERO,
                         ei0 * half if ei0.n else ZERO)
            out1[i] = DV(qr1, qi1, m, er1, ei1)
        return out0, out1

    def merge(self, dag, a, b, path):
        n = 2 * len(a)
        w = self.roots[n]
        m = a[0].m
        qe = 2 * P - 1 - self.msign
        out = [None] * n
        for i in range(n // 2):
            A = a[i]
            Bv = b[i]
            wc = w[2 * i]
            qpr = self._bs(dag, Bv.rx * int(wc[3]) - Bv.ix * int(wc[4]),
                           P - 1, qe, "merge_re", path, n, i)
            qpi = self._bs(dag, Bv.rx * int(wc[4]) + Bv.ix * int(wc[3]),
                           P - 1, qe, "merge_im", path, n, i)
            wr = _val_d(int(wc[3]), int(wc[2]))
            wi = _val_d(int(wc[4]), int(wc[2]))
            epr = ZERO
            if Bv.rd.n and wr.n:
                epr = Bv.rd * wr
            if Bv.id_.n and wi.n:
                epr = epr - Bv.id_ * wi
            epi = ZERO
            if Bv.rd.n and wi.n:
                epi = Bv.rd * wi
            if Bv.id_.n and wr.n:
                epi = epi + Bv.id_ * wr
            out[2 * i] = DV(A.rx + qpr, A.ix + qpi, m, A.rd + epr, A.id_ + epi)
            out[2 * i + 1] = DV(A.rx - qpr, A.ix - qpi, m, A.rd - epr, A.id_ - epi)
        return out

    def mul_const(self, dag, diff, l10, path):
        out = []
        m = self.msign
        for i in range(len(diff)):
            a = diff[i]
            l = l10[i]
            lm = int(l[2])
            shift = P + m - a.m - lm
            qe = 2 * P - m - lm
            lrx, lix = int(l[3]), int(l[4])
            qr = self._bs(dag, a.rx * lrx - a.ix * lix, shift, qe,
                          "mul_const_re", path, len(diff), i)
            qi = self._bs(dag, a.rx * lix + a.ix * lrx, shift, qe,
                          "mul_const_im", path, len(diff), i)
            lr = D.make(lrx, P - lm) if lrx else ZERO
            li = D.make(lix, P - lm) if lix else ZERO
            er = ZERO
            if a.rd.n and lr.n:
                er = a.rd * lr
            if a.id_.n and li.n:
                er = er - a.id_ * li
            ei = ZERO
            if a.rd.n and li.n:
                ei = a.rd * li
            if a.id_.n and lr.n:
                ei = ei + a.id_ * lr
            out.append(DV(qr, qi, m, er, ei))
        return out

    # -- recursion ---------------------------------------------------------
    def run(self, dag, tree, prefix, zsel, stop_call, resume=None,
            cap_path=None, cap_fn=None, root_t=None):
        """Execute the recursion; supports boundary capture / resume."""
        self.reset()
        self.cap_path = cap_path
        self.cap_fn = cap_fn
        self.capture = None
        if resume is not None:
            self.call = int(resume["call"])
            self.op = int(resume["op"])
            self.rho = list(resume["rho"])
            self.op_site = list(resume["op_site"])
            self.op_kind = list(resume["op_kind"])
            self.op_raw = list(resume["op_raw"])
            self.op_shift = list(resume["op_shift"])
            self.op_path = list(resume["op_path"])
            self.op_n = list(resume["op_n"])
            self.op_k = list(resume["op_k"])
            self.leaf_records = list(resume["leaf_records"])
            self._sites = dag.site_ids()
        msign = self.msign
        ex = self

        class Halt(Exception):
            pass

        def rec(tp, tr, path):
            if ex.cap_fn is not None and path == ex.cap_path:
                ex.capture = {
                    "tp": tp, "tr": tr, "path": path, "call": ex.call,
                    "op": ex.op, "rho": list(ex.rho),
                    "op_site": list(ex.op_site), "op_kind": list(ex.op_kind),
                    "op_raw": list(ex.op_raw), "op_shift": list(ex.op_shift),
                    "op_path": list(ex.op_path), "op_n": list(ex.op_n),
                    "op_k": list(ex.op_k),
                    "leaf_records": list(ex.leaf_records)}
                ex.cap_fn = None
            if len(tp[0]) == 1:
                outs = []
                for slot in (0, 1):
                    mu = tp[slot][0]
                    ex.mus[ex.call] = mu
                    if ex.call >= stop_call:
                        raise Halt
                    z = zsel(ex.call, mu, tr)
                    ex.leaf_records.append((ex.call, path, slot, int(z)))
                    ex.call += 1
                    outs.append([DV(int(z) << (P - msign), 0, msign,
                                    D.make(int(z), 0), ZERO)])
                return outs
            l10, t0, t1 = tr
            a, b = ex.split(dag, tp[1], path)
            z1 = rec([a, b], t1, path + "1")
            z1 = ex.merge(dag, z1[0], z1[1], path)
            diff = [DV(x.rx - y.rx, x.ix - y.ix, x.m, x.rd - y.rd, x.id_ - y.id_)
                    for x, y in zip(tp[1], z1)]
            prod = ex.mul_const(dag, diff, l10, path)
            t0p = [DV(x.rx + y.rx, x.ix + y.ix, x.m, x.rd + y.rd, x.id_ + y.id_)
                   for x, y in zip(tp[0], prod)]
            a, b = ex.split(dag, t0p, path)
            z0 = rec([a, b], t0, path + "0")
            z0 = ex.merge(dag, z0[0], z0[1], path)
            return [z0, z1]

        if resume is not None:
            start = (resume["tp"], resume["tr"], resume["path"])
        elif root_t is not None:
            start = (root_t, tree, "")
        else:
            zero = DV(0, 0, msign, ZERO, ZERO)
            n = len(dag.targets) // 2
            start = (([zero for _ in range(n)], [zero for _ in range(n)]),
                     tree, "")
        try:
            rec(start[0], start[1], start[2])
        except Halt:
            pass
        return self
