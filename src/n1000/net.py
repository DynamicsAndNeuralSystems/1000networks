"""The network container every generator returns, and its canonical form."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import N


@dataclass
class Net:
    """A simple graph on nodes 0..N-1.

    ``edges``   (m, 2) integer array; u -> v if directed. No self-loops, no repeats (the build gate rejects both;
                use ``Net.simple`` when the model naturally makes them and say so in the card).
    ``w``       (m,) weights aligned with ``edges``, or None. Weights are strengths, not lengths: larger = stronger.
    ``params``  the parameters drawn for this instance (JSON-able scalars, short lists).
    ``truth``   numbers the model guarantees or theory predicts (names from ``registry.TRUTH_NAMES``).
    ``node``    node-level ground truth: name -> length-N array. Reserved names: ``block`` (planted partition, ints).
    ``pos``     (N, 2) or (N, 3) coordinates if the model has them (what the website draws by default).
    """
    edges: np.ndarray
    w: np.ndarray | None = None
    directed: bool = False
    params: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)
    node: dict = field(default_factory=dict)
    pos: np.ndarray | None = None

    # -- constructors ------------------------------------------------------------------------------------------------
    @classmethod
    def simple(cls, edges, w=None, directed=False, **kw):
        """Drop self-loops and merge repeated edges (weights of repeats are summed)."""
        e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        w = None if w is None else np.asarray(w, dtype=float)
        keep = e[:, 0] != e[:, 1]
        e = e[keep]
        w = None if w is None else w[keep]
        if not directed:
            e = np.sort(e, axis=1)
        key, inv = np.unique(e[:, 0] * (1 << 32) + e[:, 1], return_inverse=True)
        if w is not None:
            w = np.bincount(inv, weights=w, minlength=key.size)
        return cls(np.stack([key >> 32, key & 0xFFFFFFFF], axis=1), w, directed, **kw)

    @classmethod
    def from_matrix(cls, A, directed=False, weighted=False, **kw):
        """From a dense or sparse adjacency matrix, A[u, v] = u -> v. Undirected: the upper triangle is used."""
        A = sp.coo_array(A)
        u, v, d = A.row, A.col, A.data
        k = (u != v) if directed else (u < v)
        k &= d != 0
        return cls(np.stack([u[k], v[k]], axis=1), d[k].astype(float) if weighted else None, directed, **kw)

    @classmethod
    def from_nx(cls, G, nodelist=None, weight=None, **kw):
        idx = {u: j for j, u in enumerate(nodelist if nodelist is not None else G)}
        e = np.array([(idx[u], idx[v]) for u, v in G.edges()], dtype=np.int64).reshape(-1, 2)
        w = None if weight is None else np.array([d[weight] for *_, d in G.edges(data=True)], dtype=float)
        return cls(e, w, G.is_directed(), **kw)

    # -- canonical form ----------------------------------------------------------------------------------------------
    def canonical(self) -> "Net":
        """Sorted integer edges (u < v if undirected), weights rounded to 9 significant digits.

        The rounding keeps last-bit differences between maths libraries out of the hash."""
        e = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
        if not self.directed:
            e = np.sort(e, axis=1)
        o = np.lexsort((e[:, 1], e[:, 0]))
        w = None if self.w is None else round_sig(np.asarray(self.w, dtype=float)[o])
        return Net(e[o].astype(np.int32), w, self.directed, self.params, self.truth, self.node, self.pos)

    def sha(self) -> str:
        c = self.canonical()
        h = hashlib.sha256(b"D" if c.directed else b"U")
        h.update(np.ascontiguousarray(c.edges, dtype="<i4").tobytes())
        if c.w is not None:
            h.update(b"W" + np.ascontiguousarray(c.w, dtype="<f8").tobytes())
        return h.hexdigest()

    # -- views -------------------------------------------------------------------------------------------------------
    @property
    def m(self) -> int:
        return len(self.edges)

    def matrix(self, weighted: bool = False) -> sp.csr_array:
        """Sparse adjacency A[u, v] = 1 (or weight) for u -> v; symmetric if undirected."""
        e = self.edges
        d = self.w if weighted and self.w is not None else np.ones(len(e))
        A = sp.csr_array((d, (e[:, 0], e[:, 1])), shape=(N, N))
        return A if self.directed else sp.csr_array(A + A.T)

    def to_nx(self):
        import networkx as nx
        G = nx.DiGraph() if self.directed else nx.Graph()
        G.add_nodes_from(range(N))
        if self.w is None:
            G.add_edges_from(map(tuple, self.edges.tolist()))
        else:
            G.add_weighted_edges_from((u, v, x) for (u, v), x in zip(self.edges.tolist(), self.w.tolist()))
        return G

    def degrees(self) -> np.ndarray:
        """Total degree (in + out if directed)."""
        return np.bincount(np.asarray(self.edges).ravel(), minlength=N)


def round_sig(x: np.ndarray, digits: int = 9) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.array([float(f"{v:.{digits - 1}e}") for v in x.ravel()]) if x.size else x
    return out.reshape(x.shape)
