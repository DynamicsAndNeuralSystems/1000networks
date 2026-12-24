"""n1000 manifest | build | verify"""
from __future__ import annotations

import argparse
from pathlib import Path

from .build import DATA, build, select, verify
from .registry import CLASSES


def main(argv=None):
    p = argparse.ArgumentParser(prog="n1000")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("manifest", "build", "verify"):
        q = sub.add_parser(name)
        q.add_argument("--out", type=Path, default=DATA)
        q.add_argument("--classes", help="class letters, e.g. AC")
        q.add_argument("--families", nargs="*", help="e.g. A.gnp B.price")
        q.add_argument("--workers", type=int, default=10)
        q.add_argument("--fraction", type=float, default=1.0, help="verify: share of networks to regenerate")
        q.add_argument("--allow-failures", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "manifest":
        fams = select(a.classes, a.families)
        for c, (code, title, n) in CLASSES.items():
            fs = [f for f in fams if f.cls == c]
            if fs:
                print(f"{c} {code:5s} {title}: {sum(f.n for f in fs)}/{n} networks, {len(fs)} families")
                for f in fs:
                    print(f"    {f.name:30s} {f.n:3d} {f.kind:3s} {f.size:7s} {f.title}{'  [variant of ' + f.variant_of + ']' if f.variant_of else ''}")
        print("total", sum(f.n for f in fams), "networks,", len(fams), "families,", sum(f.variant_of is None for f in fams), "mechanisms")
    elif a.cmd == "build":
        build(a.out, a.classes, a.families, a.workers, a.allow_failures)
    else:
        bad = verify(a.out, a.fraction, workers=a.workers)
        print("all hashes match" if not bad else f"{len(bad)} networks differ: {bad[:20]}")
        raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
