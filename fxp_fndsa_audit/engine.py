#!/usr/bin/env python3
"""Arbitrary fractional-width Falcon ffSampling engine (integer mantissas).

A value is a complex pair of Python ints at scale 2**(-f).  Tree L10 values are
stored at f_tree; FFT twiddles at the runtime width.  Rounding is banker's
rounding (ties to even), the source primitive.
"""

from decimal import Decimal, ROUND_HALF_EVEN
from . import hpmath, hp_tree


def bs(x, s):
    if s <= 0:
        return x << (-s)
    q, r = divmod(x, 1 << s)
    half = 1 << (s - 1)
    if r > half or (r == half and (q & 1)):
        q += 1
    return q


def cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def cconj(a):
    return (a[0], -a[1])


def quant_roots(n, f):
    """Source-convention FFT roots at scale 2**f."""
    out = []
    for z in hpmath.roots_src(n):
        re = int((z.re * (Decimal(2) ** f)).to_integral_value(rounding=ROUND_HALF_EVEN))
        im = int((z.im * (Decimal(2) ** f)).to_integral_value(rounding=ROUND_HALF_EVEN))
        out.append((re, im))
    return out


def quant_target(sk, point, n, f):
    """t = FFT(q*t_frac)/q at scale f (point is the integer c vector)."""
    q = 12289
    # qt = (-c*F mod q, c*f mod q) centered, over Z[x]/(x^n+1) via NTT-free conv
    from . import repo as G
    F = [int(x) for x in sk.F]
    ff = [int(x) for x in sk.f]
    cF = G.negconv(point, F, n)
    cf = G.negconv(point, ff, n)
    def ctr(v):
        return [x % q - q if x % q > q // 2 else x % q for x in v]
    qt0 = ctr([-x for x in cF])
    qt1 = ctr(cf)
    t0 = hpmath.fft_int(qt0)
    t1 = hpmath.fft_int(qt1)
    two = Decimal(2) ** f
    def quant(z):
        v = z / Decimal(q)
        return (int((v.re * two).to_integral_value(rounding=ROUND_HALF_EVEN)),
                int((v.im * two).to_integral_value(rounding=ROUND_HALF_EVEN)))
    return [quant(z) for z in t0], [quant(z) for z in t1]


class Runner:
    def __init__(self, tree, f_tree, f_sign, n, rounding=True, Wtab=None):
        self.node = tree
        self.ft = f_tree
        self.f = f_sign
        self.n = n
        self.rounding = rounding
        if Wtab is not None:
            self.W = Wtab
        else:
            self.W = {}
            size = n
            while size >= 2:
                self.W[size] = quant_roots(size, f_sign)
                size //= 2
        self.calls = 0
        self.sig_log2 = [None] * (2 * n)
        self.mu = [None] * (2 * n)

    def _split(self, vec, size):
        W = self.W[size]
        f = self.f
        out0 = [None] * (size // 2)
        out1 = [None] * (size // 2)
        for i in range(size // 2):
            A, B = vec[2 * i], vec[2 * i + 1]
            if self.rounding:
                out0[i] = (bs(A[0] + B[0], 1), bs(A[1] + B[1], 1))
            else:
                out0[i] = ((A[0] + B[0]) >> 1, (A[1] + B[1]) >> 1)
            d = (A[0] - B[0], A[1] - B[1])
            num = cmul(d, cconj(W[2 * i]))
            sh = f + 1
            if self.rounding:
                out1[i] = (bs(num[0], sh), bs(num[1], sh))
            else:
                out1[i] = (num[0] >> sh, num[1] >> sh)
        return out0, out1

    def _merge(self, a, b, size):
        W = self.W[size]
        f = self.f
        out = [None] * size
        for i in range(size // 2):
            B = b[i]
            num = cmul(B, W[2 * i])
            if self.rounding:
                t = (bs(num[0], f), bs(num[1], f))
            else:
                t = (num[0] >> f, num[1] >> f)
            A = a[i]
            out[2 * i] = (A[0] + t[0], A[1] + t[1])
            out[2 * i + 1] = (A[0] - t[0], A[1] - t[1])
        return out

    def _mul_const(self, diff, L):
        ft = self.ft
        out = []
        for d, l in zip(diff, L):
            num = cmul(d, l)
            if self.rounding:
                out.append((bs(num[0], ft), bs(num[1], ft)))
            else:
                out.append((num[0] >> ft, num[1] >> ft))
        return out

    def run(self, t0, t1, zs):
        self.calls = 0
        zs = list(zs)

        def rec(a, b, node):
            if len(a) == 1:
                sig = node[1] if isinstance(node[1], int) else None
                # node is ("leaf", sigma)
                sig = node[1]
                i0 = self.calls
                self.sig_log2[i0] = sig
                self.sig_log2[i0 + 1] = sig
                self.mu[i0] = a[0]
                self.mu[i0 + 1] = b[0]
                z0 = zs[i0]
                z1 = zs[i0 + 1]
                self.calls += 2
                return [[(z0 << self.f, 0)], [(z1 << self.f, 0)]]
            L = node[0]
            left, right = node[1], node[2]
            size = len(a)
            a0, a1 = self._split(b, size)
            zr = rec(a0, a1, right)
            z1 = self._merge(zr[0], zr[1], size)
            diff = [(b[i][0] - z1[i][0], b[i][1] - z1[i][1]) for i in range(size)]
            prod = self._mul_const(diff, L)
            t0p = [(a[i][0] + prod[i][0], a[i][1] + prod[i][1]) for i in range(size)]
            c0, c1 = self._split(t0p, size)
            zl = rec(c0, c1, left)
            z0 = self._merge(zl[0], zl[1], size)
            return [z0, z1]

        self.out = rec(t0, t1, self.node)
        return self


def tree_scale(node, f_from, f_to):
    """Upsample a quantized tree from f_from to f_to (integer shift)."""
    sh = f_to - f_from
    if isinstance(node, tuple):
        return node
    if isinstance(node[1], list):
        return [[(z[0] << sh, z[1] << sh) for z in node[0]],
                tree_scale(node[1], f_from, f_to),
                tree_scale(node[2], f_from, f_to)]
    return [[(z[0] << sh, z[1] << sh) for z in node[0]], node[1], node[2]]
