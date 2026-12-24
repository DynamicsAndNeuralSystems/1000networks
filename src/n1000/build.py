"""Generate the corpus, or any part of it, from names alone."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import CORPUS, N
from .net import Net
from .qc import facts, gate
from .registry import CLASSES, DOMAINS, TAG_NAMES, TRUTH_NAMES, Family, load_all
from .rng import Strat, name_of, rng_for, seed_of

MAX_ATTEMPTS = 8
DATA = Path(os.environ.get("N1000_DATA", Path(__file__).resolve().parents[2] / "data" / "corpus"))


def net_id(fam: Family, i: int) -> str:
    return f"N1000_{CLASSES[fam.cls][0]}_{fam.key}_{i:02d}"


def generate(fam: Family, i: int) -> tuple[Net, dict]:
    """(network in canonical form, metadata) for instance ``i`` of a family."""
    reasons = []
    for attempt in range(MAX_ATTEMPTS):
        parts = (fam.cls, fam.key, i) if attempt == 0 else (fam.cls, fam.key, i, "retry", attempt)
        rng = rng_for(*parts)
        try:
            net = fam.gen(i, rng, Strat(fam.name, i, fam.n, rng)).canonical()
            f = facts(net) if len(net.edges) and net.edges.min() >= 0 and net.edges.max() < N else None
            reason = gate(fam, net, f)
        except Exception as e:  # a generator that blew up is a failed attempt
            reason = f"{type(e).__name__}: {e}"
        if reason is None:
            f = {k: v for k, v in f.items() if not k.startswith("_")}
            meta = dict(id=net_id(fam, i), cls=CLASSES[fam.cls][0], family=fam.name, title=fam.title, index=i, kind=fam.kind,
                        size_rule=fam.size, node_order=fam.order, domain=fam.domain, seed_name=name_of(CORPUS, *parts),
                        seed=str(seed_of(CORPUS, *parts)), attempt=attempt, reasons=reasons, sha256=net.sha(),
                        tags={t: fam.tags.get(t, "no") for t in TAG_NAMES}, facts=f, params=jsonable(net.params), truth=jsonable(net.truth))
            return net, meta
        reasons.append(reason)
    raise RuntimeError(f"{net_id(fam, i)}: no valid network in {MAX_ATTEMPTS} attempts: {reasons}")


def jsonable(v):
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    return float(f"{v:.6g}") if isinstance(v, float) else v


def _job(arg):
    name, i = arg
    fam = load_all(name[0])[name]
    t = time.time()
    try:
        net, meta = generate(fam, i)
    except Exception as e:
        return name, i, None, str(e), time.time() - t
    return name, i, net, meta, time.time() - t


def run(jobs: list[tuple[str, int]], workers: int = 10, verbose: bool = True):
    """Generate (family name, index) jobs in parallel. Returns ([(net, meta)] in job order, failures, seconds per family)."""
    for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[v] = "1"    # one thread each: no oversubscription, and no thread-dependent rounding
    out, failures, secs = [], [], {}
    with ProcessPoolExecutor(max(1, min(workers, 12))) as ex:
        for name, i, net, meta, dt in ex.map(_job, jobs):
            secs[name] = secs.get(name, 0) + dt
            if net is None:
                failures.append(f"{name}[{i}]: {meta}")
            else:
                out.append((net, meta))
    if verbose:
        for f in failures:
            print("FAILED", f, file=sys.stderr)
    return out, failures, secs


def select(classes: str | None = None, families: list[str] | None = None) -> list[Family]:
    fams = [f for f in load_all().values() if (not classes or f.cls in classes) and (not families or f.name in families)]
    return sorted(fams, key=lambda f: (f.cls, f.rank))


def build(out: Path = DATA, classes=None, families=None, workers: int = 10, allow_failures: bool = False):
    t0 = time.time()
    fams = select(classes, families)
    nets, failures, secs = run([(f.name, i) for f in fams for i in range(f.n)], workers)
    if failures and not allow_failures:
        raise SystemExit(f"{len(failures)} networks failed; nothing written")
    save(out, nets)
    slow = sorted(secs.items(), key=lambda kv: -kv[1])[:5]
    print(f"built {len(nets)} networks, {sum(n.m for n, _ in nets):,} edges, in {time.time() - t0:.0f}s -> {out}; "
          f"slowest: {', '.join(f'{k} {v:.0f}s' for k, v in slow)}", file=sys.stderr)
    return nets, failures


def save(out: Path, nets):
    """networks.npz (edge lists end to end), nodes.npz (node-level truth), metadata.json / .csv, manifest.json."""
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    metas = [m for _, m in nets]
    np.savez_compressed(
        out / "networks.npz", ids=np.array([m["id"] for m in metas]), directed=np.array([n.directed for n, _ in nets]),
        weighted=np.array([n.w is not None for n, _ in nets]), offsets=np.cumsum([0] + [n.m for n, _ in nets]).astype(np.int64),
        edges=np.concatenate([n.edges for n, _ in nets]).astype(np.uint16),
        weights=np.concatenate([n.w if n.w is not None else np.ones(n.m) for n, _ in nets]))
    node = {}
    for n, m in nets:
        for k, v in n.node.items():
            node[f"{m['id']}/{k}"] = _small(np.asarray(v))
        if n.pos is not None:
            node[f"{m['id']}/pos"] = np.asarray(n.pos, dtype=np.float32)
    np.savez_compressed(out / "nodes.npz", **node)
    (out / "metadata.json").write_text(json.dumps(metas, ensure_ascii=False))
    flat = []
    for m in metas:
        r = {k: v for k, v in m.items() if k not in ("tags", "facts", "params", "truth", "reasons")}
        r |= m["tags"] | m["facts"] | {f"truth_{k}": m["truth"].get(k) for k in TRUTH_NAMES} | {"params": json.dumps(m["params"])}
        flat.append(r)
    pd.DataFrame(flat).dropna(axis=1, how="all").to_csv(out / "metadata.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(dict(corpus=CORPUS, N=N, n=len(nets), versions=versions(),
                                                       hashes={m["id"]: m["sha256"] for m in metas}), indent=1))


def _small(v: np.ndarray) -> np.ndarray:
    if v.dtype.kind in "iub":
        v = v.astype(np.int64)
        return v.astype(np.int16) if np.abs(v).max(initial=0) < 2 ** 15 else v.astype(np.int32) if np.abs(v).max() < 2 ** 31 else v
    return v.astype(np.float32) if v.dtype.kind == "f" else v


def versions() -> dict:
    import platform
    import networkx, scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, networkx=networkx.__version__, platform=platform.platform())


def verify(out: Path = DATA, fraction: float = 1.0, seed: int = 0, workers: int = 10) -> list[str]:
    """Regenerate a random subset from names and compare hashes. Returns the ids that differ."""
    hashes = json.loads((out / "manifest.json").read_text())["hashes"]
    where = {net_id(f, i): (f.name, i) for f in load_all().values() for i in range(f.n)}
    ids = sorted(hashes)
    pick = sorted(np.random.default_rng(seed).choice(len(ids), max(1, round(fraction * len(ids))), replace=False))
    known = [ids[j] for j in pick if ids[j] in where]
    nets, _, _ = run([where[k] for k in known], workers)
    got = {m["id"]: m["sha256"] for _, m in nets}
    return [ids[j] for j in pick if got.get(ids[j]) != hashes[ids[j]]]
