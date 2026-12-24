"""Class L: other networks after something has happened to them: errors, sampling, thinning, shuffling, mixing."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree

from .. import M, N
from ..net import Net
from ..registry import family, load_all
from ..rng import rng_for
from ..util import configuration, equal_blocks, exact_edges, graphical, induced, pareto, radius_for_degree, radius_graph, scaled_degrees, swap_edges


def _parent(name, i):
    """A network of the corpus itself, so that the original and the altered version can be compared."""
    from ..build import generate, net_id
    fam = load_all(name[0])[name]
    return generate(fam, i)[0], net_id(fam, i)


def _keys(e):
    e = np.sort(e, axis=1)
    return e[:, 0] * N + e[:, 1]


def _attach(n, m, rng, start=None):
    """Plain preferential attachment on n nodes with m links per new node (used for parts and large parents)."""
    start = start or 2 * m + 1
    ends = [u for a in range(start) for b in range(a) for u in (a, b)]
    out = [(a, b) for a in range(start) for b in range(a)]
    for v in range(start, n):
        t = set()
        while len(t) < m:
            t.add(ends[int(rng.integers(len(ends)))])
        for u in sorted(t):
            out.append((v, u))
            ends += [v, u]
    return np.array(out)


PARENTS = [("E.caveman", 0), ("D.eight_neighbour", 1), ("C.rgg", 0), ("E.sbm_assortative", 7), ("B.barabasi_albert", 0), ("F.extremal_shapes", 3),
           ("D.circulant", 1), ("E.nested_bipartite", 0)]


@family("L", "measurement_error", "False and missing links", 8, order="parent")
def measurement_error(i, rng, S):
    """A network from the collection, observed with errors: some links are missed and as many false ones are reported."""
    parent, pid = _parent(*PARENTS[i])
    f = [0.1, 0.25, 0.4, 0.2, 0.5, 0.05, 0.1, 0.3][i]
    m, lost = parent.m, round(f * parent.m)
    have = _keys(parent.edges)
    keep = rng.permutation(m)[lost:]
    iu = np.stack(np.triu_indices(N, 1), 1)
    empty = iu[~np.isin(_keys(iu), have)]
    e = np.concatenate([parent.edges[keep], empty[rng.choice(len(empty), lost, replace=False)]])
    return Net(e, params=dict(parent=pid, share_wrong=f), node=parent.node, pos=parent.pos)


@family("L", "partly_rewired", "Partly randomised networks", 7, order="parent")
def partly_rewired(i, rng, S):
    """A network from the collection in which some links have swapped partners, which keeps every degree."""
    (name, j), f = [(("D.eight_neighbour", 6), .1), (("C.rgg", 0), .3), (("E.caveman", 0), .5), (("D.circulant", 0), .03), (("E.nested_bipartite", 0), 1.0),
                    (("F.extremal_shapes", 3), .6), (("C.hyperbolic", 0), 1.0)][i]
    parent, pid = _parent(name, j)
    old = set(_keys(parent.edges).tolist())
    e = parent.edges
    tries = 0
    while f < 1 and len(old & set(_keys(e).tolist())) > (1 - f) * parent.m and tries < 4000:
        e = swap_edges(e, rng, sweeps=.004)
        tries += 1
    if f == 1:
        e = swap_edges(e, rng, sweeps=20)
    kept = len(old & set(_keys(e).tolist())) / parent.m
    return Net(e, params=dict(parent=pid, share_rewired=f, share_of_links_unchanged=round(kept, 3)), node=parent.node, pos=parent.pos)


# -- sampling ------------------------------------------------------------------------------------------------------------


def _world(kind, n, k, rng):
    """A large parent network with n nodes and mean degree about k, plus node labels."""
    if kind == "attachment":
        m = int(k // 2)
        e = np.concatenate([_attach(n, m, rng), rng.integers(n, size=(int((k / 2 - m) * n), 2))])
        return e, None
    if kind == "communities":
        b = equal_blocks(n // 100, n)
        inner, outer = int(.8 * k * n / 2), int(.2 * k * n / 2)
        u = rng.integers(n, size=inner)
        return np.concatenate([np.stack([u, b[u] * 100 + rng.integers(100, size=inner)], 1), rng.integers(n, size=(outer, 2))]), b
    x = rng.random((n, 2))
    from scipy.spatial import cKDTree
    return cKDTree(x, boxsize=1).query_pairs(math.sqrt(k / (math.pi * n)), output_type="ndarray"), None


def _sample(how, A, rng):
    """1000 nodes of a large network, in the order in which they are reached."""
    n = A.shape[0]
    nb = lambda u: A.indices[A.indptr[u]:A.indptr[u + 1]]
    if how == "random nodes":
        return rng.choice(n, N, replace=False)
    if how == "random links":
        seen = {}
        rows = np.repeat(np.arange(n), np.diff(A.indptr))
        while len(seen) < N:
            j = int(rng.integers(A.nnz))
            for u in (int(rows[j]), int(A.indices[j])):
                if len(seen) < N:
                    seen.setdefault(u)
        return np.array(list(seen))
    start = int(rng.integers(n))
    seen, u = {start: None}, start
    if how == "random walk":
        for _ in range(10 ** 6):
            v = nb(u)
            u = int(v[rng.integers(len(v))]) if len(v) and rng.random() > .15 else start
            seen.setdefault(u)
            if len(seen) == N:
                break
    else:                                                            # snowball: everyone's neighbours, wave after wave
        queue, j = [start], 0
        while len(seen) < N and j < len(queue):
            for v in rng.permutation(nb(queue[j])).tolist():
                if v not in seen and len(seen) < N:
                    seen[v] = None
                    queue.append(v)
            j += 1
    return np.array(list(seen))


@family("L", "sampled", "Crawled and sampled networks", 6, size="trim", order="time")
def sampled(i, rng, S):
    """1000 nodes drawn from a network of 8000 by a crawler or a survey, with all links among them."""
    world, how = [("attachment", "snowball"), ("attachment", "random walk"), ("attachment", "random links"),
                  ("communities", "random walk"), ("communities", "random nodes"), ("space", "snowball")][i]
    n = 8000

    def draw(k):
        e, b = _world(world, n, k, rng)
        e = np.sort(e[e[:, 0] != e[:, 1]], 1)
        e = np.unique(e, axis=0)
        A = sp.csr_array((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
        keep = _sample(how, A, rng)
        return (induced(e, keep, n)[0], b, keep) if len(keep) == N else (np.zeros((0, 2), int), b, keep)

    lo, hi = 1.0, 80.0                                               # the parent's mean degree is solved for
    for _ in range(9):
        k = math.sqrt(lo * hi)
        c = np.mean([len(draw(k)[0]) for _ in range(3)])
        lo, hi = (k, hi) if c < M else (lo, k)
    for _ in range(300):
        e, b, keep = draw(k)
        if abs(len(e) - M) <= .0075 * M:
            return Net(e, params=dict(parent=world, sampling=how, parent_mean_degree=k), truth=dict(n_natural=n), node={} if b is None else dict(block=b[keep]))
        k *= (M / max(len(e), 500)) ** .3
    raise ValueError("no sample with 4000 links")


# -- thinning ------------------------------------------------------------------------------------------------------------


@family("L", "sparsified", "Five backbones of one dense network", 5, kind="W", order="block")
def sparsified(i, rng, S):
    """The same weighted network of 20,000 links, cut down to 4000 by five different rules."""
    g = rng_for("L", "sparsified", "parent")                          # one parent for all five
    b = equal_blocks(10)
    s = g.lognormal(0, .5, N)                                         # how strongly each node links in general
    e = exact_edges(np.where(b[:, None] == b, 6.0, 1.0) * np.sqrt(np.outer(s, s)), g, 5 * M)
    u, v = e.T
    w = s[u] * s[v] * np.where(b[u] == b[v], 3.0, 1.0) * g.lognormal(0, .5, len(e))
    k, st = np.bincount(e.ravel(), minlength=N), np.bincount(e.ravel(), weights=np.repeat(w, 2), minlength=N)
    rule = ["strongest links", "disparity filter", "each node's strongest links", "effective resistance", "maximum spanning trees"][i]
    new = w
    if i == 0:
        keep = np.argsort(-w, kind="stable")[:M]
    elif i == 1:                                                      # small p: more weight than an even split over the node's links would give
        p = np.minimum((1 - w / st[u]) ** (k[u] - 1), (1 - w / st[v]) ** (k[v] - 1))
        keep = np.argsort(p, kind="stable")[:M]
    elif i == 2:                                                      # rank of the link at its better end
        o = np.lexsort((-np.r_[w, w], np.r_[u, v]))
        ends = np.r_[u, v][o]
        rank = np.empty(2 * len(w))
        rank[o] = np.arange(2 * len(w)) - np.r_[0, np.cumsum(k)[:-1]][ends]
        keep = np.lexsort((-w, np.minimum(rank[:len(w)], rank[len(w):])))[:M]
    elif i == 3:                                                      # sampled with probability ~ weight x resistance, then reweighted
        L = -sp.coo_array((np.r_[w, w], (np.r_[u, v], np.r_[v, u])), shape=(N, N)).toarray()
        np.fill_diagonal(L, st)
        P = np.linalg.pinv(L, hermitian=True)
        q = np.round(w * (P[u, u] + P[v, v] - 2 * P[u, v]), 9)
        keep = np.argpartition(rng.exponential(size=len(q)) / q, M)[:M]
        new = w / np.minimum(1, q / q.sum() * M)
    else:                                                             # union of successive maximum spanning trees
        left, keep = np.ones(len(w), bool), []
        while len(keep) < M:
            j = np.flatnonzero(left)
            T = minimum_spanning_tree(sp.csr_array((1 / w[j], (u[j], v[j])), shape=(N, N))).tocoo()
            at = {(a, c): x for a, c, x in zip(u[j].tolist(), v[j].tolist(), j.tolist())}
            t = np.array([at.get((a, c), at.get((c, a))) for a, c in zip(T.row.tolist(), T.col.tolist())])
            t = t[np.argsort(-w[t], kind="stable")][: M - len(keep)]
            keep += t.tolist()
            left[t] = False
    return Net(e[keep], new[keep], params=dict(rule=rule, links_before=5 * M), truth=dict(n_blocks=10), node=dict(block=b, activity=s))


# -- mixing --------------------------------------------------------------------------------------------------------------


def _ring(k, n=N):
    return np.concatenate([np.stack([np.arange(n), (np.arange(n) + s) % n], 1) for s in range(1, k + 1)])


def _grid(r, c):
    x = np.arange(r * c).reshape(r, c)
    return np.concatenate([np.stack([x.ravel(), np.roll(x, -1, a).ravel()], 1) for a in (0, 1)])


def _hubs(m, rng):
    return configuration(graphical(scaled_degrees(pareto(2.3, rng), 2 * m), rng), rng)


def _groups(m, rng, b):
    return exact_edges((b[:, None] == b).astype(float), rng, m)


@family("L", "union", "Two mechanisms on the same nodes", 6)
def union(i, rng, S):
    """Two networks with about 2000 links each, made in different ways on the same nodes, laid on top of each other."""
    mix = rng.permutation(N)                                          # the second layer does not know the first
    b = np.sort(rng.integers(20, size=N))
    names, first, second = [
        ("ring + hubs", lambda: _ring(2), lambda m: _hubs(m, rng)),
        ("grid + groups scattered over it", lambda: _grid(25, 40), lambda m: mix[_groups(m, rng, b)]),
        ("two unrelated groupings", lambda: _groups(M // 2, rng, b), lambda m: mix[_groups(m, rng, b)]),
        ("two unrelated grids", lambda: _grid(25, 40), lambda m: mix[_grid(20, 50)]),
        ("neighbours in space + hubs", lambda: _space(rng, 4), lambda m: _hubs(m, rng)),
        ("ring + random", lambda: _ring(2), lambda m: exact_edges(np.ones((N, N)), rng, m)),
    ][i]
    a = first()
    ka = _keys(a)
    extra = 0
    for _ in range(200):
        c = second(M - len(a) + extra)
        both = np.unique(np.r_[ka, _keys(c)])
        if abs(len(both) - M) <= (0 if i in (0, 1, 2, 5) else .01 * M):
            break
        extra += M - len(both) if i in (0, 1, 2, 5) else 0
    else:
        raise ValueError("the layers do not add up to 4000")
    e = np.stack([both // N, both % N], 1)
    node = dict(block=b) if i == 2 else {}
    if i in (1, 2):
        node["second_grouping" if i == 2 else "block"] = b[np.argsort(mix)]
    return Net(e, params=dict(layers=names, links_in_both=int(len(a) + len(c) - len(both))), node=node)


def _space(rng, k):
    x = rng.random((N, 2))
    x = x[np.argsort(x[:, 0])]
    return radius_graph(x, radius_for_degree(x, k))


def _part(kind, n, m, rng):
    """One module: n nodes and as close to m links as the mechanism allows."""
    if kind == "random":
        return exact_edges(np.ones((n, n)), rng, m)
    if kind == "hubs":
        return _attach(n, round(m / n), rng)
    if kind == "space":
        x = rng.random((n, 2))
        x = x[np.argsort(x[:, 0])]
        return radius_graph(x, radius_for_degree(x, 2 * m / n))
    if kind == "ring":
        return _ring(round(m / n), n)
    if kind == "two-sided":
        half = np.arange(n) < n // 2
        return exact_edges((half[:, None] != half).astype(float), rng, m)
    if kind == "core":
        c = np.arange(n) < n // 8
        return exact_edges(np.where(c[:, None] & c, 12.0, np.where(c[:, None] | c, 4.0, .3)), rng, m)
    if kind == "cliques":
        s = round(2 * m / n) + 1
        g = np.arange(n) // s
        e = np.argwhere(np.triu(g[:, None] == g, 1))
        first = np.arange(0, n - s, s)
        return np.concatenate([e, np.stack([first, first + s], 1)])
    raise KeyError(kind)


PARTS = ["random", "hubs", "space", "ring", "two-sided", "core", "cliques"]


@family("L", "patchwork", "A different mechanism in every module", 8, order="block", tags=dict(communities="yes"))
def patchwork(i, rng, S):
    """Modules that were each made in a different way, joined by a few random links."""
    n_parts = [2, 2, 3, 4, 5, 5, 5, 7][i]
    kinds = {0: ["two-sided", "hubs"], 1: ["space", "random"]}.get(i) or [PARTS[j] for j in rng.permutation(7)[:n_parts]]
    b = equal_blocks(n_parts)
    bridges = [60, 200, 100, 100, 50, 150, 400, 140][i]
    size = np.bincount(b)
    off = np.r_[0, np.cumsum(size)]
    inner = np.concatenate([_part(k, n, round((M - bridges) * n / N), rng) + o for k, n, o in zip(kinds, size.tolist(), off)])
    outer = exact_edges((b[:, None] != b).astype(float), rng, M - len(np.unique(_keys(inner))))      # bridges make up the round number
    return Net(np.concatenate([inner, outer]), params=dict(modules=kinds, bridges=len(outer)), truth=dict(n_blocks=n_parts, mixing=len(outer) / M), node=dict(block=b))
