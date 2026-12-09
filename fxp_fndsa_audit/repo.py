#!/usr/bin/env python3
"""Loader for the frozen fxp-falcon-py implementation (no hard-coded paths)."""

import os
import sys
from pathlib import Path
from decimal import Decimal

Q = 12289


def add_repo(path=None):
    root = Path(path or os.environ.get("FXP_REPO_DIR", ""))
    if not root or not (root / "fxp").is_dir():
        raise SystemExit("set FXP_REPO_DIR to the fxp-falcon-py checkout")
    for p in (root / "fxp", root / "falcon_ref", root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    pylibs = root.parent / "pylibs"
    if pylibs.is_dir() and str(pylibs) not in sys.path:
        sys.path.insert(0, str(pylibs))
    stub = Path(__file__).resolve().parent / "stubs"
    if stub.is_dir() and str(stub) not in sys.path:
        sys.path.append(str(stub))
    return root


def negconv(a, b, n):
    tmp = [0] * (2 * n - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    tmp[i + j] += int(x) * int(y)
    out = tmp[:n]
    for k in range(n, 2 * n - 1):
        out[k - n] -= tmp[k]
    return out


def generate_key(n, seed):
    import hashlib
    import ntrugen
    import falcon
    ctr = [0]

    def urandom(k):
        ctr[0] += 1
        return hashlib.shake_256(f"{seed}:key:{ctr[0]}".encode()).digest(int(k))
    ntrugen.urandom = urandom
    sk = falcon.SecretKey(n)
    fg = ntrugen.karamul(sk.f, sk.G)
    gf = ntrugen.karamul(sk.g, sk.F)
    ok = all((a - b) == (Q if i == 0 else 0) for i, (a, b) in enumerate(zip(fg, gf)))
    return sk, ok
