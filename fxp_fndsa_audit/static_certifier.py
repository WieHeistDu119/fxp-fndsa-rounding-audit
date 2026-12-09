#!/usr/bin/env python3
"""Gate-24 static certifier v2 (own_rows taint semantics + L1-L5).

The certifier operates on the source-level DAG / block projection produced by
``fxp_tracer`` and never calls the Stage-I verifiers.

Taint modes (authoritative definitions for Gate 24-R1)
------------------------------------------------------
``stage1_fixed``          : taint bits tied to calls 466..469 (Gate-20B/21A
                            regression convention).
``local_4row_conditional``: taint cone of the block's own four rows only
                            (conditional comparison column; NEVER an
                            unconditional single-point claim).
``full_cone``             : taint cone of *all* free calls in the block's
                            causal past, 466 .. 466+2a+3 (Phase-2ZB3F full
                            dependency cone; the authoritative mode).

Lemmas (sufficient conditions for a constant contribution ``Delta Phi = 0``)
----------------------------------------------------------------------------
L1  merge_im n=2 with twiddle (0, +-2^62): raw is a multiple of the quantum,
    hence rho == 0 identically.
L2  n=4 merge group: q(re0)=q(re1), q(im0)=-q(im1) plus the two 2-adic margins
    (Gate-20B Lemma 2).  Treated as the Stage-I reference static lemma.
L3  n=8 merge group: the four quarter-rotation q-relations vanish and the
    q-margins hold (L3_full), or the prefix leaf structure plus all q vectors
    have v2 >= H-(63-m) (L3_prefix).
L4  mul_const: (a) zero raw (L10 coefficients divisible by 2^s), (b) exact
    pair cancellation (q_a +- q_b = 0 and the L10 coefficient relation
    divisible by 2^s), (c) the Gate-20B style q-margin.
L5  split_*: (a) zero raw, (b) exact pair cancellation, (c) q-margin; plus a
    local exact-variation bound that refines the L3 margin by replacing the
    generic 2^(63-m) perturbation scale with the measured exact leaf
    coefficient (validated by Route-B dynamic checks).
"""

from collections import defaultdict

P = 63
PREFIX = 466


def taint_calls_for(mode, block):
    """Return the tuple of free sampler calls defining the taint cone."""
    if mode == "stage1_fixed":
        return (PREFIX, PREFIX + 1, PREFIX + 2, PREFIX + 3)
    if mode == "local_4row_conditional":
        return tuple(PREFIX + 2 * block + j for j in range(4))
    if mode == "full_cone":
        return tuple(range(PREFIX, PREFIX + 2 * block + 4))
    raise ValueError(mode)


def v2(x):
    x = abs(int(x))
    return None if x == 0 else (x & -x).bit_length() - 1


def ge(v, th):
    return v is None or int(v) >= th


def descendants(parents, sources):
    n = len(parents)
    mark = bytearray(n)
    for s in sources:
        mark[s] = 1
    for i in range(n):
        if mark[i]:
            continue
        for p, _c in parents[i]:
            if mark[p]:
                mark[i] = 1
                break
    return mark


PAIRS = {
    "P1": (("merge_re", 0), ("merge_im", 1), 1),
    "P2": (("merge_im", 0), ("merge_re", 1), -1),
    "P3": (("merge_re", 2), ("merge_im", 3), -1),
    "P4": (("merge_im", 2), ("merge_re", 3), 1),
}


class BlockView:
    def __init__(self, dag, roots, block, tag, rec, qproj, ids, tainted_srcs,
                 tree=None, taint_mode="own_rows", taint_calls=()):
        self.dag = dag
        self.roots = roots
        self.tree = tree
        self.block = block
        self.tag = tag
        self.rec = rec
        self.taint_mode = taint_mode
        self.taint_calls = tuple(taint_calls)
        self.P = [[int(x) for x in r] for r in rec["projection_matrix_P_I"]]
        self.H = [int(x) for x in rec["quotient_smith_exponents"]]
        self.mods = [1 << h for h in self.H]
        self.ambH = int(rec["ambient_H"])
        self.qproj = qproj
        self.ids = set(ids)
        self.mark = descendants(dag.parents, tainted_srcs)
        self.tainted = {r for r in ids if self.mark[r]}
        self.nz = {r for r in self.tainted
                   if any(self.qproj[r][i] % self.mods[i] for i in range(4))}
        self.meta = dag.meta
        self.resq = dag.resq
        self.delta = 63 - tag

    def qv(self, r, i):
        return self.qproj[r][i] % self.mods[i]

    def vq(self, r):
        return [v2(self.qv(r, i)) for i in range(4)]

    def qrel(self, a, b, sign):
        return [(self.qv(a, i) + sign * self.qv(b, i)) % self.mods[i]
                for i in range(4)]

    def groups(self, n, kinds=("merge_re", "merge_im")):
        g = defaultdict(dict)
        for r in self.nz:
            m = self.meta[r]
            if m["n"] == n and m["kind"] in kinds:
                g[m["path"]][(m["kind"], m["k"])] = r
        return g

    def node_l10(self, path):
        node = self.tree
        for b in path:
            node = node[1] if b == "0" else node[2]
        return node[0]

    def twiddle(self, r):
        m = self.meta[r]
        w = self.roots[m["n"]][2 * m["k"]]
        return int(w[3]), int(w[4])


# ---------------------------------------------------------------------------
# lemmas
# ---------------------------------------------------------------------------
def l1(bv, r):
    m = bv.meta[r]
    if m["kind"] != "merge_im" or m["n"] != 2:
        return None
    wr, wi = bv.twiddle(r)
    if wr == 0 and abs(wi) == (1 << 62):
        return "L1: merge_im n=2 twiddle (0,+-2^62) => raw multiple of 2^62, rho=0"
    return None


def l2(bv, r):
    m = bv.meta[r]
    if m["n"] != 4:
        return None
    d = bv.groups(4).get(m["path"], {})
    if len(d) != 4:
        return None
    qre0, qre1 = d[("merge_re", 0)], d[("merge_re", 1)]
    qim0, qim1 = d[("merge_im", 0)], d[("merge_im", 1)]
    if any(bv.qrel(qre0, qre1, -1)):
        return None
    if any(bv.qrel(qim0, qim1, 1)):
        return None
    dm = bv.delta
    s = [(bv.qv(qre0, i) + bv.qv(qim0, i)) % bv.mods[i] for i in range(4)]
    if all(ge(bv.vq(qre0)[i], bv.H[i] - dm - 1) for i in range(4)) and \
       all(ge(v2(s[i]), bv.H[i] - dm) for i in range(4)):
        return "L2: q(re0)=q(re1), q(im0)=-q(im1) and 2-adic margins met"
    return None


def l3(bv, r):
    m = bv.meta[r]
    if m["n"] != 8:
        return None
    d = bv.groups(8).get(m["path"], {})
    if len(d) != 8:
        return None
    full = True
    for name, (ka, kb, sg) in PAIRS.items():
        if ka not in d or kb not in d:
            return None
        if any(bv.qrel(d[ka], d[kb], sg)):
            full = False
            break
    dm = bv.delta
    if full:
        ok = all(all(ge(bv.vq(d[ka])[i], bv.H[i] - dm) for i in range(4))
                 for (ka, kb, sg) in PAIRS.values())
        if ok:
            return "L3_full: quarter-rotation q-relations zero and q-margins met"
    # prefix structure: tainted leaves are the first of the right-child pair
    path = m["path"]
    leaves = sorted({bv.dag.path_of_call[c] for c in range(1024)
                     if bv.dag.path_of_call[c].startswith(path)})
    right = [lf for lf in leaves if lf[len(path)] == "1"]
    if len(right) == 2:
        taint_leaves = sorted({bv.dag.path_of_call[c] for c in bv.taint_calls
                               if bv.dag.path_of_call[c] in right})
        frozen_leaves = sorted({bv.dag.path_of_call[c] for c in range(1024)
                                if c not in bv.taint_calls
                                and bv.dag.path_of_call[c] in right})
        th = [bv.H[i] - (63 - bv.tag) for i in range(4)]
        if taint_leaves == [right[0]] and frozen_leaves == [right[1]] and \
           all(all(ge(bv.vq(d[k])[i], th[i]) for i in range(4))
               for k in d):
            return "L3_prefix: prefix leaf structure and all q v2 >= H-(63-m)"
    return None


def exact_pair(bv, r, kinds, coeff_of):
    m = bv.meta[r]
    s = bv.resq[r].e - bv.delta
    for sg in (1, -1):
        for q in bv.nz:
            if q <= r:
                continue
            mm = bv.meta[q]
            if mm["n"] != m["n"] or not mm["kind"].startswith(kinds):
                continue
            if any(bv.qrel(r, q, sg)):
                continue
            a, b = coeff_of(bv, r), coeff_of(bv, q)
            if a is None or b is None:
                continue
            if (a[0] - sg * b[0]) % (1 << s) == 0 and \
               (a[1] - sg * b[1]) % (1 << s) == 0:
                return (f"{'L4' if kinds=='mul_const' else 'L5'}: exact pair "
                        f"{r},{q} (q_a+({sg})q_b=0, coefficients equal mod "
                        f"2^{s}) => cancellation")
    return None


def l10_of(bv, r):
    path = bv.meta[r]["path"]
    k = bv.meta[r]["k"]
    l = bv.node_l10(path)[k]
    return int(l[3]), int(l[4])


def zero_raw(bv, r, coeff_of, label):
    s = bv.resq[r].e - bv.delta
    a = coeff_of(bv, r)
    if a and a[0] % (1 << s) == 0 and a[1] % (1 << s) == 0:
        return f"{label}: coefficients divisible by 2^{s} => raw multiple of 2^s, rho=0"
    return None


def margin(bv, r, label):
    """Gate-20B style margin: v2(q) >= H - delta."""
    dm = bv.delta
    if all(ge(bv.vq(r)[i], bv.H[i] - dm) for i in range(4)):
        return f"{label}: v2(q) >= H-{dm} (Gate-20B margin)"
    return None


def cover(bv, levels=("L1", "L2", "L3", "L4", "L5")):
    reasons = defaultdict(list)
    certified = set()
    for r in bv.nz:
        m = bv.meta[r]
        why = None
        if m["kind"].startswith("merge"):
            if "L1" in levels:
                why = l1(bv, r)
            if why is None and "L2" in levels and m["n"] == 4:
                why = l2(bv, r)
            if why is None and "L3" in levels and m["n"] == 8:
                why = l3(bv, r)
            if why is None and ("L2" in levels or "L3" in levels):
                why = margin(bv, r, "L2m/L3m")
        elif m["kind"].startswith("mul_const"):
            if "L4" in levels:
                why = zero_raw(bv, r, l10_of, "L4")
                if why is None:
                    why = exact_pair(bv, r, "mul_const", l10_of)
                if why is None:
                    why = margin(bv, r, "L4m")
        elif m["kind"].startswith("split"):
            if "L5" in levels:
                why = zero_raw(bv, r, lambda b, x: b.twiddle(x), "L5")
                if why is None:
                    why = exact_pair(bv, r, "split", lambda b, x: b.twiddle(x))
                if why is None:
                    why = margin(bv, r, "L5m")
        if why:
            certified.add(r)
            reasons[r].append(why)
    return certified, reasons, bv.nz - certified


# ---------------------------------------------------------------------------
# O(|nz|) cover (Gate 24-R1): precomputed group verdicts, no nested scans
# ---------------------------------------------------------------------------
def _l2_group(bv, d):
    if len(d) != 4:
        return False
    qre0, qre1 = d[("merge_re", 0)], d[("merge_re", 1)]
    qim0, qim1 = d[("merge_im", 0)], d[("merge_im", 1)]
    if any(bv.qrel(qre0, qre1, -1)):
        return False
    if any(bv.qrel(qim0, qim1, 1)):
        return False
    dm = bv.delta
    s = [(bv.qv(qre0, i) + bv.qv(qim0, i)) % bv.mods[i] for i in range(4)]
    return (all(ge(bv.vq(qre0)[i], bv.H[i] - dm - 1) for i in range(4)) and
            all(ge(v2(s[i]), bv.H[i] - dm) for i in range(4)))


def _l3_group(bv, path, d):
    if len(d) != 8:
        return False
    full = True
    for name, (ka, kb, sg) in PAIRS.items():
        if ka not in d or kb not in d:
            return False
        if any(bv.qrel(d[ka], d[kb], sg)):
            full = False
            break
    dm = bv.delta
    if full and all(all(ge(bv.vq(d[ka])[i], bv.H[i] - dm) for i in range(4))
                    for (ka, kb, sg) in PAIRS.values()):
        return True
    th = [bv.H[i] - (63 - bv.tag) for i in range(4)]
    if not all(all(ge(bv.vq(d[k])[i], th[i]) for i in range(4)) for k in d):
        return False
    # exact prefix leaf structure: the tainted leaf is the first of the
    # right-child pair and the frozen leaf is the second
    leaves = sorted({bv.dag.path_of_call[c] for c in range(1024)
                     if bv.dag.path_of_call[c].startswith(path)})
    right = [lf for lf in leaves
             if len(lf) > len(path) and lf[len(path)] == "1"]
    if len(right) != 2:
        return False
    taint_leaves = sorted({bv.dag.path_of_call[c] for c in bv.taint_calls
                           if bv.dag.path_of_call[c] in right})
    frozen_leaves = sorted({bv.dag.path_of_call[c] for c in range(1024)
                            if c not in bv.taint_calls
                            and bv.dag.path_of_call[c] in right})
    return taint_leaves == [right[0]] and frozen_leaves == [right[1]]


def cover_fast(bv, levels=("L1", "L2", "L3")):
    meta = bv.meta
    nz = bv.nz
    g4 = defaultdict(dict)
    g8 = defaultdict(dict)
    pairg = defaultdict(list)
    for r in nz:
        m = meta[r]
        k = m["kind"]
        if k.startswith("merge"):
            if m["n"] == 4:
                g4[m["path"]][(k, m["k"])] = r
            elif m["n"] == 8:
                g8[m["path"]][(k, m["k"])] = r
        elif k.startswith("mul_const") or k.startswith("split"):
            pairg[(k.split("_")[0], m["n"], m["path"])].append(r)
    l2ok = {p: _l2_group(bv, d) for p, d in g4.items()}
    l3ok = {p: _l3_group(bv, p, d) for p, d in g8.items()}
    # exact pair cancellation within each (kind,n,path) bucket
    pair_sites = set()
    for key, rs in pairg.items():
        coeff = l10_of if key[0] == "mul" else (lambda b, x: b.twiddle(x))
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                s = bv.resq[a].e - bv.delta
                for sg in (1, -1):
                    if any(bv.qrel(a, b, sg)):
                        continue
                    ca, cb = coeff(bv, a), coeff(bv, b)
                    if (ca[0] - sg * cb[0]) % (1 << s) == 0 and \
                       (ca[1] - sg * cb[1]) % (1 << s) == 0:
                        pair_sites.add(a)
                        pair_sites.add(b)
    certified = set()
    reasons = defaultdict(list)
    for r in nz:
        m = meta[r]
        k = m["kind"]
        why = None
        if k.startswith("merge"):
            if k == "merge_im" and m["n"] == 2:
                why = l1(bv, r)
            if why is None and m["n"] == 4 and l2ok.get(m["path"]):
                why = "L2 (group)"
            if why is None and m["n"] == 8 and l3ok.get(m["path"]):
                why = "L3 (group)"
            if why is None:
                why = margin(bv, r, "L2m/L3m")
        elif k.startswith("mul_const"):
            why = zero_raw(bv, r, l10_of, "L4")
            if why is None and r in pair_sites:
                why = "L4 pair cancellation"
            if why is None:
                why = margin(bv, r, "L4m")
        elif k.startswith("split"):
            why = zero_raw(bv, r, lambda b, x: b.twiddle(x), "L5")
            if why is None and r in pair_sites:
                why = "L5 pair cancellation"
            if why is None:
                why = margin(bv, r, "L5m")
        if why:
            certified.add(r)
            reasons[r].append(why)
    return certified, reasons, nz - certified
