"""Facts measured on every network, and the gates a network must pass.

A network that fails is regenerated under a named retry seed and the attempt number is recorded, so the corpus stays a
pure function of names. Nothing is ever repaired: no node is added, no component is wired up.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import M, N
from .net import Net
from .registry import TRUTH_NAMES, Family

M_TOLERANCE = 0.01     # every network has M links within this share
GIANT_MIN = 0.9        # share of nodes in the largest component unless the family is ``fragmented``


def facts(net: Net) -> dict:
    """Measured structure: these are observations, unlike ``truth`` which comes from the model."""
    A = net.matrix()
    B = sp.csr_array(((A + A.T) > 0).astype(float))        # symmetrised, binary
    k = np.asarray(B.sum(1)).ravel()
    nc, lab = connected_components(B, directed=False)
    sizes = np.bincount(lab)
    m_und = int(B.nnz // 2)
    tri = np.asarray((B @ B).multiply(B).sum(1)).ravel() / 2
    wedges = float((k * (k - 1) / 2).sum())
    f = dict(n_edges=net.m, density=net.m / (N * (N - 1) / (1 if net.directed else 2)), mean_degree=2 * m_und / N, max_degree=int(k.max()),
             n_components=int(nc), giant_fraction=float(sizes.max() / N), n_isolated=int((k == 0).sum()),
             transitivity=float(tri.sum() / wedges) if wedges else 0.0, connected=nc == 1, regular=bool(k.min() == k.max()), triangle_free=bool(tri.sum() == 0))
    f["bipartite"] = _two_colour(B, np.ones(B.nnz)) is not None
    f["signed"] = bool(net.w is not None and (net.w < 0).any())
    if net.directed:
        nscc = connected_components(A, directed=True, connection="strong")[0]
        f["acyclic"] = bool(nscc == N)
        f["reciprocity"] = float((A.multiply(A.T)).sum() / net.m) if net.m else 0.0
    f["_k"], f["_tri"] = k, tri
    return f


def _two_colour(B: sp.csr_array, sign: np.ndarray):
    """A +-1 labelling s with s_u s_v = -sign_uv on every edge, or None. All sign = +1 tests bipartiteness."""
    s = np.zeros(N, dtype=int)
    ptr, idx = B.indptr, B.indices
    for r in range(N):
        if s[r]:
            continue
        s[r], stack = 1, [r]
        while stack:
            u = stack.pop()
            for p in range(ptr[u], ptr[u + 1]):
                v, want = idx[p], -s[u] if sign[p] > 0 else s[u]
                if s[v] == 0:
                    s[v] = want
                    stack.append(v)
                elif s[v] != want:
                    return None
    return s


def _holds(name: str, net: Net, f: dict) -> bool:
    if name == "balanced":     # signed graph: two camps, + inside, - between
        A = net.matrix(weighted=True)
        return _two_colour(A, -A.data) is not None
    if name == "vertex_transitive":
        return f["regular"] and np.ptp(f["_tri"]) == 0
    return bool(f[name])


def gate(fam: Family, net: Net, f: dict | None = None) -> str | None:
    """None if the network passes, else the reason."""
    e = np.asarray(net.edges)
    if e.ndim != 2 or e.shape[1] != 2 or not np.issubdtype(e.dtype, np.integer):
        return "edges must be an (m, 2) integer array"
    if net.directed != fam.directed:
        return f"directed={net.directed} but the family kind is {fam.kind}"
    if (net.w is not None) != fam.weighted:
        return f"weights {'present' if net.w is not None else 'missing'} but the family kind is {fam.kind}"
    if not len(e):
        return "no edges"
    if e.min() < 0 or e.max() >= N:
        return f"node index outside 0..{N - 1}"
    if (e[:, 0] == e[:, 1]).any():
        return "self-loop"
    c = e if net.directed else np.sort(e, axis=1)
    if np.unique(c[:, 0] * N + c[:, 1]).size != len(e):
        return "repeated edge"
    if abs(len(e) - M) > M_TOLERANCE * M:
        return f"{len(e)} links, not {M}"
    if net.w is not None:
        w = np.asarray(net.w)
        if w.shape != (len(e),) or not np.isfinite(w).all() or (w == 0).any():
            return "weights must be finite, non-zero and aligned with edges"
        if np.unique(w).size < 2:
            return "all weights equal"
    for name, v in net.node.items():
        if np.shape(v) != (N,):
            return f"node attribute {name!r} has shape {np.shape(v)}"
    if net.pos is not None and (np.ndim(net.pos) != 2 or net.pos.shape[0] != N or net.pos.shape[1] not in (2, 3) or not np.isfinite(net.pos).all()):
        return "pos must be a finite (N, 2) or (N, 3) array"
    bad = set(net.truth) - set(TRUTH_NAMES)
    if bad:
        return f"unknown truth names {sorted(bad)}"
    if fam.size == "trim" and "n_natural" not in net.truth:
        return "a trimmed network must record truth['n_natural']"
    f = f or facts(net)
    if f["giant_fraction"] < GIANT_MIN and not fam.fragmented:
        return f"largest component holds {f['giant_fraction']:.0%} of nodes"
    for g in fam.guarantees:
        if not _holds(g, net, f):
            return f"guarantee broken: not {g}"
    return None
