#!/usr/bin/env python3
"""High-precision complex arithmetic + FFT with decimal.Decimal (prec=130)."""

from decimal import Decimal, getcontext, ROUND_HALF_EVEN
import math

getcontext().prec = 130
PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117067982148086513282306647093844609550582231725359408128481")

TWO_PI = PI * 2


class C:
    __slots__ = ("re", "im")

    def __init__(self, re=Decimal(0), im=Decimal(0)):
        self.re = Decimal(re)
        self.im = Decimal(im)

    def __add__(self, o):
        return C(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return C(self.re - o.re, self.im - o.im)

    def __neg__(self):
        return C(-self.re, -self.im)

    def __mul__(self, o):
        if isinstance(o, Decimal):
            return C(self.re * o, self.im * o)
        return C(self.re * o.re - self.im * o.im,
                 self.re * o.im + self.im * o.re)

    def conj(self):
        return C(self.re, -self.im)

    def __truediv__(self, o):
        return self.div(o)

    def div(self, o):
        if isinstance(o, Decimal):
            return C(self.re / o, self.im / o)
        d = o.re * o.re + o.im * o.im
        return C((self.re * o.re + self.im * o.im) / d,
                 (self.im * o.re - self.re * o.im) / d)

    def abs2(self):
        return self.re * self.re + self.im * self.im


def _sin_cos(x):
    """Taylor series sin/cos of Decimal x in [-pi, pi], prec 130."""
    x = Decimal(x)
    # reduce to [-pi, pi]
    k = int((x / TWO_PI).to_integral_value(rounding=ROUND_HALF_EVEN))
    x = x - TWO_PI * k
    term = Decimal(1)
    c = Decimal(1)
    n = 0
    eps = Decimal(10) ** -128
    while True:
        n += 2
        term = -term * x * x / (Decimal(n - 1) * Decimal(n))
        c += term
        if abs(term) < eps:
            break
    term = Decimal(x)
    s = Decimal(x)
    n = 1
    while True:
        n += 2
        term = -term * x * x / (Decimal(n - 1) * Decimal(n))
        s += term
        if abs(term) < eps:
            break
    return s, c


def roots_of_unity(n):
    out = []
    for k in range(n):
        s, c = _sin_cos(TWO_PI * Decimal(k) / Decimal(n))
        out.append(C(c, s))
    return out


_ROOT_CACHE = {}


def roots(n):
    if n not in _ROOT_CACHE:
        _ROOT_CACHE[n] = roots_of_unity(n)
    return _ROOT_CACHE[n]


_SRC_ROOTS = {}


def roots_src(n):
    """Frozen p=127 FFT roots converted to Decimal (source convention)."""
    if n in _SRC_ROOTS:
        return _SRC_ROOTS[n]
    import fxp_constants_p127 as k127
    arr = k127.roots_dict_fxp[n]
    out = []
    for c in arr:
        out.append(C(Decimal(int(c.re.x)) * (Decimal(2) ** (int(c.re.m) - 127)),
                     Decimal(int(c.im.x)) * (Decimal(2) ** (int(c.im.m) - 127))))
    _SRC_ROOTS[n] = out
    return out


I = C(Decimal(0), Decimal(1))


def fft_int(poly):
    """Source-convention FFT (split coefficients, merge with odd roots)."""
    n = len(poly)
    if n == 1:
        return [C(poly[0])]
    if n == 2:
        return [C(poly[0], poly[1]), C(poly[0], -poly[1])]
    fe = fft_int(poly[0::2])
    fo = fft_int(poly[1::2])
    w = roots_src(n)
    out = [None] * n
    for i in range(n // 2):
        t = w[2 * i] * fo[i]
        out[2 * i] = fe[i] + t
        out[2 * i + 1] = fe[i] - t
    return out
