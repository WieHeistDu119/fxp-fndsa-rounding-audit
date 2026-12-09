#!/usr/bin/env python3
"""High-precision (Decimal) ffLDL tree for Falcon-512/1024.

Returns, per node, the complex L10 and the two real diagonals D00/D11 at
~2^-120 precision, plus the leaf sigma values.
"""

from decimal import Decimal, getcontext, ROUND_HALF_EVEN
from .hpmath import C, fft_int, roots_src

getcontext().prec = 130
TWO = Decimal(2)


def _half(x):
    return x / TWO


def split_real(d, n):
    """Source split_real_fxp: (d_even, conj-twiddle odd)."""
    w = roots_src(n)
    f0 = [None] * (n // 2)
    f1 = [None] * (n // 2)
    for i in range(n // 2):
        a, b = d[2 * i], d[2 * i + 1]
        f0[i] = _half(a + b)
        f1[i] = C(_half(a - b)) * w[2 * i].conj()
    return f0, f1


def ldl(g00, g10):
    """L10 = g10/g00, D00 = g00, D11 = g00 - |g10|^2/g00 (real)."""
    L = [g10[i].div(g00[i]) for i in range(len(g00))]
    D11 = [g00[i] - (g10[i].abs2() / g00[i]) for i in range(len(g00))]
    return L, g00, D11


def build_tree(f, g, F, G):
    n = len(f)
    a = fft_int(g)
    b = fft_int([-x for x in f])
    c = fft_int(G)
    d = fft_int([-x for x in F])
    G00 = [None] * n
    G01 = [None] * n
    for i in range(n):
        G00[i] = a[i].abs2() + b[i].abs2()
        G01[i] = a[i] * c[i].conj() + b[i] * d[i].conj()
    G10 = [z.conj() for z in G01]
    L, D00, D11 = ldl(G00, G10)

    leaves = []
    tq = []

    def rec(L, D0, D1, size):
        if size == 2:
            tq.append((L, D0[0], D1[0]))
            leaves.append(D0[0])
            leaves.append(D1[0])
            return
        a0, a1 = split_real(D0, size)
        b0, b1 = split_real(D1, size)
        L0, x0, x1 = ldl(a0, [z.conj() for z in a1])
        L1, y0, y1 = ldl(b0, [z.conj() for z in b1])
        tq.append((L, D0[0], D1[0]))
        rec(L0, x0, x1, size // 2)
        rec(L1, y0, y1, size // 2)

    rec(L, D00, D11, n)
    return {"n": n, "leaves": leaves, "nodes": tq}


def sqrt_dec(x):
    from decimal import Decimal
    if x <= 0:
        return Decimal(0)
    return x.sqrt()


def build_nested(f, g, F, G):
    """Nested tree: internal [L, left, right]; n=2 node [L, sigma0, sigma1]."""
    n = len(f)
    T = build_tree(f, g, F, G)
    nodes = T["nodes"]
    idx = [0]

    def rec(size):
        L, d00, d11 = nodes[idx[0]]
        idx[0] += 1
        if size == 2:
            return [L, sqrt_dec(d00), sqrt_dec(d11)]
        left = rec(size // 2)
        right = rec(size // 2)
        return [L, left, right]

    return rec(n)


def quantize_complex(L, f):
    """Quantize a complex Decimal list to integer mantissas at f fractional bits."""
    from decimal import Decimal, ROUND_HALF_EVEN
    two = Decimal(2) ** f
    out = []
    for z in L:
        re = int((z.re * two).to_integral_value(rounding=ROUND_HALF_EVEN))
        im = int((z.im * two).to_integral_value(rounding=ROUND_HALF_EVEN))
        out.append((re, im))
    return out


def quantize_tree(node, f):
    from decimal import Decimal, ROUND_HALF_EVEN
    two = Decimal(2) ** f
    if isinstance(node[1], list):
        return [quantize_complex(node[0], f), quantize_tree(node[1], f),
                quantize_tree(node[2], f)]
    return [quantize_complex(node[0], f),
            ("leaf", int((node[1] * two).to_integral_value(rounding=ROUND_HALF_EVEN))),
            ("leaf", int((node[2] * two).to_integral_value(rounding=ROUND_HALF_EVEN)))]
