"""Exact dyadic arithmetic and the banker's-rounding residual primitive.

Independent Gate-23 re-implementation of the fixed-point convention used by
``fxp-falcon-py`` at commit 84002969906f4ec97964bc1eccc3f252e29b77d8:

  * a store value ``x`` tagged with m bits represents the real number
    ``x * 2**(m - P)`` with ``P = 63`` (``fxtypes.FxR`` / ``verify_phase2r.R``);
  * a right shift by ``s`` rounds to nearest, ties to even
    (``fxtypes._bankers_shift``).

The exact dyadic ``D(n, e)`` below carries the real value ``n * 2**(-e)`` with
``n`` odd (normal form).  This is the same object as ``D`` in the frozen
Phase-2X verifier; it makes the *ideal* (unrounded) arithmetic exact.
"""

P = 63


def v2int(x: int) -> int:
    x = abs(int(x))
    if x == 0:
        return 0
    return (x & -x).bit_length() - 1


class D:
    """Exact dyadic rational ``n * 2**(-e)`` with ``n`` odd (or n == 0)."""

    __slots__ = ("n", "e")

    def __init__(self, n: int, e: int):
        self.n = int(n)
        self.e = int(e)

    @staticmethod
    def make(n: int, e: int) -> "D":
        n = int(n)
        e = int(e)
        if n == 0:
            return ZERO
        t = v2int(n)
        return D(n >> t, e - t)

    def __add__(self, o: "D") -> "D":
        if self.n == 0:
            return o
        if o.n == 0:
            return self
        E = max(self.e, o.e)
        return D.make((self.n << (E - self.e)) + (o.n << (E - o.e)), E)

    def __neg__(self) -> "D":
        return D(-self.n, self.e)

    def __sub__(self, o: "D") -> "D":
        return self + (-o)

    def __mul__(self, o: "D") -> "D":
        if self.n == 0 or o.n == 0:
            return ZERO
        return D.make(self.n * o.n, self.e + o.e)

    def __eq__(self, o) -> bool:
        return isinstance(o, D) and self.n == o.n and self.e == o.e

    def __hash__(self) -> int:
        return hash((self.n, self.e))

    def __repr__(self) -> str:
        return f"D({self.n}, {self.e})"


ZERO = D(0, 0)
ONE = D(1, 0)
NEGONE = D(-1, 0)
HALF = D(1, 1)


def bankers_shift(x: int, s: int) -> int:
    """Round ``x / 2**s`` to nearest integer, ties to even (source primitive)."""
    assert s >= 1, "banker's shift is defined for s >= 1"
    q, r = divmod(int(x), 1 << s)
    half = 1 << (s - 1)
    if r > half or (r == half and (q & 1)):
        q += 1
    return q


def residual(x: int, s: int) -> int:
    """Exact integer residual rho with ``2**s * bankers_shift(x, s) = x + rho``."""
    q = bankers_shift(x, s)
    return (q << s) - int(x)


def residual_from_parts(r: int, q: int, s: int) -> int:
    """Theorem-A1 residual for already-computed quotient and remainder."""
    half = 1 << (s - 1)
    if r < half:
        return -r
    if r == half:
        return half if (q & 1) else -half
    return (1 << s) - r
