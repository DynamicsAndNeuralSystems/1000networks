"""Quick look at some families: one line of facts per network, and a contact sheet.

    python scripts/try_family.py A.gnp A.ergm -o /tmp/sheet.png      (or a class letter: python scripts/try_family.py A)
"""
import argparse, time
from n1000.build import generate, run, select

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("names", nargs="+"); p.add_argument("-o", default=None); p.add_argument("-j", type=int, default=3); p.add_argument("--matrix", action="store_true")
    a = p.parse_args()
    cl, fam = "".join(x for x in a.names if len(x) == 1), [x for x in a.names if len(x) > 1]
    fams = (select(cl) if cl else []) + (select(None, fam) if fam else [])
    t = time.time(); nets, fail, secs = run([(f.name, i) for f in fams for i in range(f.n)], a.j)
    for n, m in nets:
        f = m["facts"]
        print(f"{m['family']:26s}{m['index']:3d} m={f['n_edges']:6d} k={f['mean_degree']:6.1f} kmax={f['max_degree']:4d} giant={f['giant_fraction']:.2f} T={f['transitivity']:.3f} try={m['attempt']} {m['params']}"[:210])
    print(f"{time.time()-t:.0f}s wall;", {k: round(v, 1) for k, v in sorted(secs.items(), key=lambda kv: -kv[1])[:6]})
    if a.o:
        from n1000.draw import contact_sheet
        contact_sheet(nets, a.o, matrices=a.matrix, workers=a.j); print(a.o)
