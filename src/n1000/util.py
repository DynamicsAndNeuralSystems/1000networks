"""Shared machinery for the family modules: degree sequences, configuration graphs, edge swaps, points, crops."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import M, N

# -- edges from probabilities ------------------------------------------------------------------------------------------


def edges_from_prob(P: np.ndarray, rng, directed: bool = False) -> np.ndarray:
    """Independent edges with probabilities P[u, v] (undirected: the upper triangle is used)."""
    hit = rng.random(P.shape) < P
    np.fill_diagonal(hit, False)
    return np.argwhere(hit if directed else np.triu(hit, 1))


def exact_edges(P: np.ndarray, rng, m: int = M, directed: bool = False) -> np.ndarray:
    """Exactly m edges from independent-edge weights: P[u, v] is proportional to the edge probability.

    Each pair gets an exponential clock with rate P and the first m to ring are the edges.
    For small probabilities this is the independent-edge model with probabilities c * P, conditioned on m edges."""
    n = len(P)
    u, v = np.nonzero(~np.eye(n, dtype=bool)) if directed else np.triu_indices(n, 1)
    p = np.asarray(P, dtype=float)[u, v]
    with np.errstate(divide="ignore"):
        t = np.where(p > 0, rng.exponential(size=p.size) / p, np.inf)
    if np.isfinite(t).sum() < m:
        raise ValueError("fewer than m pairs have positive probability")
    k = np.argpartition(t, m - 1)[:m]
    return np.stack([u[k], v[k]], 1)


def closest_pairs(D: np.ndarray, m: int = M) -> np.ndarray:
    """The m pairs with the smallest entries of a symmetric matrix: a threshold graph with exactly m edges."""
    u, v = np.triu_indices(len(D), 1)
    k = np.argpartition(D[u, v], m - 1)[:m]
    return np.stack([u[k], v[k]], 1)


def until_matched(make, m: int = M, tol: float = 0.01, tries: int = 400):
    """Call ``make()`` until its first return value (an edge array) has m edges within tol: conditioning on the count."""
    for _ in range(tries):
        out = make()
        if abs(len(out[0] if isinstance(out, tuple) else out) - m) <= tol * m:
            return out
    raise ValueError(f"no draw within {tol:.0%} of {m} edges in {tries} tries")


# -- degree sequences --------------------------------------------------------------------------------------------------


def scaled_degrees(x: np.ndarray, total: int = 2 * M, kmin: int = 1, kmax: int = N // 3) -> np.ndarray:
    """Integer degrees proportional to the positive sample x, clipped to [kmin, kmax], with exactly the given sum."""
    lo, hi = 0.0, total * 4 / x.sum()
    for _ in range(80):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.clip(np.rint(c * x), kmin, kmax).sum() < total else (lo, c)
    k = np.clip(np.rint(hi * x), kmin, kmax).astype(int)
    frac = hi * x - k
    while (gap := total - int(k.sum())) != 0:                       # settle the last few by largest remainder
        ok = np.flatnonzero((k < kmax) if gap > 0 else (k > kmin))
        j = ok[np.argsort(-np.sign(gap) * frac[ok], kind="stable")[: abs(gap)]]
        k[j] += int(np.sign(gap))
        frac[j] -= np.sign(gap)
    return k


def pareto(gamma: float, rng, n: int = N) -> np.ndarray:
    """Continuous power-law sample with density ~ x^-gamma for x >= 1; feed it to ``scaled_degrees``."""
    return rng.random(n) ** (-1 / (gamma - 1))


def graphical(deg: np.ndarray, rng) -> np.ndarray:
    """Make the sum even (add one stub to a random node) and check the sequence is graphical (Erdos-Gallai)."""
    d = np.array(deg, dtype=int)
    if d.sum() % 2:
        d[rng.integers(len(d))] += 1
    s = np.sort(d)[::-1]
    r = np.arange(1, len(s) + 1)
    rhs = r * (r - 1) + np.array([np.minimum(s[j:], j).sum() for j in r])
    if (np.cumsum(s) > rhs).any():
        raise ValueError("degree sequence is not graphical")
    return d


def configuration(deg: np.ndarray, rng, sweeps: int = 10) -> np.ndarray:
    """Edges of a simple graph with exactly these degrees, randomised by ``sweeps`` swap attempts per edge.

    Havel-Hakimi construction followed by degree-preserving double-edge swaps."""
    import heapq
    heap = [(-int(d), u) for u, d in enumerate(deg) if d > 0]
    heapq.heapify(heap)
    edges = []
    while heap:
        d, u = heapq.heappop(heap)
        take = [heapq.heappop(heap) for _ in range(-d)]
        for dv, v in take:
            edges.append((u, v))
            if dv + 1 < 0:
                heapq.heappush(heap, (dv + 1, v))
    return swap_edges(np.array(edges), rng, sweeps)


def swap_edges(edges: np.ndarray, rng, sweeps: float = 10, directed: bool = False) -> np.ndarray:
    """Degree-preserving randomisation: (a-b, c-d) -> (a-d, c-b), rejecting self-loops and repeats."""
    E = [tuple(e) for e in np.asarray(edges).tolist()]
    key = (lambda a, b: (a, b)) if directed else (lambda a, b: (a, b) if a < b else (b, a))
    have = {key(a, b) for a, b in E}
    T = int(sweeps * len(E))
    I, J, flip = rng.integers(len(E), size=T).tolist(), rng.integers(len(E), size=T).tolist(), (rng.random(T) < .5).tolist()
    for i, j, f in zip(I, J, flip):
        (a, b), (c, d) = E[i], E[j]
        if f and not directed:
            c, d = d, c
        if i == j or a == d or c == b or key(a, d) in have or key(c, b) in have:
            continue
        have -= {key(a, b), key(c, d)}
        have |= {key(a, d), key(c, b)}
        E[i], E[j] = (a, d), (c, b)
    return np.array(E)


# -- geometry ----------------------------------------------------------------------------------------------------------


def radius_graph(x: np.ndarray, r: float, box: float | None = None) -> np.ndarray:
    """Edges between points closer than r (``box``: periodic box side)."""
    return cKDTree(x, boxsize=box).query_pairs(r, output_type="ndarray")


def radius_for_degree(x: np.ndarray, k: float, box: float | None = None) -> float:
    """The radius at which the graph on these points has exactly k*n/2 edges."""
    from scipy.spatial.distance import pdist
    if box is None:
        d = pdist(x)
    else:
        D = np.abs(x[:, None] - x[None])
        D = np.sqrt((np.minimum(D, box - D) ** 2).sum(-1))
        d = D[np.triu_indices(len(x), 1)]
    m = int(round(k * len(x) / 2))
    a, b = np.partition(d, [m - 1, m])[[m - 1, m]]
    return float((a + b) / 2)


# -- size rules --------------------------------------------------------------------------------------------------------


def bfs_ball(edges: np.ndarray, n: int, centre: int, size: int = N) -> np.ndarray:
    """The ``size`` nodes nearest to ``centre`` (ties by index), in increasing index order: a connected crop."""
    A = sp.csr_array((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    from scipy.sparse.csgraph import dijkstra
    d = dijkstra(A, directed=False, indices=centre, unweighted=True)
    return np.sort(np.lexsort((np.arange(n), d))[:size])


def induced(edges: np.ndarray, keep: np.ndarray, n: int, w: np.ndarray | None = None):
    """Edges among the nodes ``keep`` (relabelled 0..len(keep)-1 in the given order), and their weights."""
    new = np.full(n, -1)
    new[np.asarray(keep)] = np.arange(len(keep))
    e = new[np.asarray(edges)]
    ok = (e >= 0).all(1)
    return (e[ok], None if w is None else np.asarray(w)[ok])


def largest_component(edges: np.ndarray, n: int) -> np.ndarray:
    """Indices of the nodes in the largest (weakly) connected component."""
    from scipy.sparse.csgraph import connected_components
    lab = connected_components(sp.coo_array((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)), directed=False)[1]
    return np.flatnonzero(lab == np.bincount(lab).argmax())


def equal_blocks(n_blocks: int, n: int = N) -> np.ndarray:
    """Block labels 0..n_blocks-1 in order, sizes as equal as possible."""
    return np.sort(np.arange(n) % n_blocks)


def random_blocks(n_blocks: int, rng, alpha: float = 5.0, smallest: int = 10, n: int = N) -> np.ndarray:
    """Block labels in order, with Dirichlet(alpha) sizes of at least ``smallest`` nodes."""
    size = smallest + rng.multinomial(n - smallest * n_blocks, rng.dirichlet(np.full(n_blocks, alpha)))
    return np.repeat(np.arange(n_blocks), size)
