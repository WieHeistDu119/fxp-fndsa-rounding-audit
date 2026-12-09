#!/usr/bin/env python3
"""Command line entry point: audit-key / sweep-precision / selftest."""

import argparse
import json
import sys
from decimal import Decimal


def _selftest():
    from . import engine
    assert engine.bs(3, 1) == 2 and engine.bs(5, 1) == 2
    assert engine.bs(1, 1) == 0 and engine.bs(-3, 1) == -2
    from .box import box_logs
    from .tracer.dyadic import D
    class Fake:
        pass
    d = Fake()
    d.parents = [()]
    d.resq = [D.make(1, 108)]
    d.meta = [{"class": "s"}]
    lg, _ = box_logs(d, ["s"], 18)
    assert lg[0] == -46.0, lg[0]
    from .tracer.dyadic import D as DD
    assert (DD.make(3, 2) + DD.make(1, 2)).n == 1
    print("SELFTEST: OK")
    return 0


def _audit_key(args):
    from . import repo, hp_tree, dag_at_f
    from .box import box_logs
    root = repo.add_repo(args.repo)
    sk, ok = repo.generate_key(args.n, args.seed)
    tree = hp_tree.build_nested(sk.f, sk.g, sk.F, sk.G)
    q = hp_tree.quantize_tree(tree, args.f)
    dag, ms = dag_at_f.build_dag_at_f(q, args.n, args.f)
    for i in range(dag.n_nodes()):
        if dag.resq[i] is not None:
            m = dag.meta[i]
            m["class"] = m["kind"] + "|" + str(m["n"])
    classes = sorted({dag.meta[i]["class"] for i in range(dag.n_nodes())
                      if dag.resq[i] is not None})
    logc, _ = box_logs(dag, classes, ms)
    eb = sorted(logc[t] for t in dag.targets)
    out = {"n": args.n, "seed": args.seed, "f": args.f,
           "key_identity_fG_minus_gF_q": ok,
           "nodes": dag.n_nodes(), "edges": dag.n_edges(), "rounding_sites": dag.n_sites(),
           "Ebox_log2_median": eb[len(eb) // 2]}
    print(json.dumps(out, indent=1))
    return 0


def _sweep(args):
    from . import repo, hp_tree, dag_at_f
    from .box import box_logs
    repo.add_repo(args.repo)
    sk, ok = repo.generate_key(args.n, args.seed)
    tree = hp_tree.build_nested(sk.f, sk.g, sk.F, sk.G)
    widths = [int(x) for x in args.widths.split(",")]
    rows = []
    for f in widths:
        q = hp_tree.quantize_tree(tree, f)
        dag, ms = dag_at_f.build_dag_at_f(q, args.n, f)
        for i in range(dag.n_nodes()):
            if dag.resq[i] is not None:
                m = dag.meta[i]
                m["class"] = m["kind"] + "|" + str(m["n"])
        classes = sorted({dag.meta[i]["class"] for i in range(dag.n_nodes())
                          if dag.resq[i] is not None})
        logc, _ = box_logs(dag, classes, ms)
        eb = sorted(logc[t] for t in dag.targets)
        rows.append({"f": f, "Ebox_log2_median": eb[len(eb) // 2]})
        del dag
    print(json.dumps({"n": args.n, "seed": args.seed, "rows": rows}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fxp-fndsa-audit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="pure-Python self test (no repo needed)")
    a = sub.add_parser("audit-key", help="keygen + DAG + box bound")
    a.add_argument("--n", type=int, default=512)
    a.add_argument("--seed", type=int, default=25051201)
    a.add_argument("--f", type=int, default=45)
    a.add_argument("--repo", default=None)
    s = sub.add_parser("sweep-precision", help="box bound across widths")
    s.add_argument("--n", type=int, default=512)
    s.add_argument("--seed", type=int, default=25051201)
    s.add_argument("--widths", default="32,40,45,48,53,60,64")
    s.add_argument("--repo", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return _selftest()
    if args.cmd == "audit-key":
        return _audit_key(args)
    return _sweep(args)


if __name__ == "__main__":
    sys.exit(main())
