"""Class B: growing networks. Nodes arrive one at a time and stay in order of arrival, so node index is age (0 = oldest).

Density is fixed at four links per node, so families differ in *where* the links of a new node go.
Most families start from nine nodes that are all linked (36 links) and give each of the other 991 nodes four links: 4000 exactly.
A complete seed of five nodes is closer to the usual start but gives 3990; the nine-node seed raises the summed degree of the nine
largest hubs of a preferential-attachment network by about a tenth and changes nothing else that shows (docs/notes/B.md).
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import exact_edges, until_matched

K, SEED = 4, 9                                                       # links per new node; size of the seed
CLIQUE = np.array(list(combinations(range(SEED), 2)))[:, ::-1]       # younger -> older
WHEEL = np.array([(a, (a + s) % SEED) for a in range(SEED) for s in range(1, K + 1)])   # nine nodes, four arcs out of and into each


def pick(w, rng, k=K):
    """k different indices drawn one after another with probability proportional to w (the first k of independent clocks)."""
    with np.errstate(divide="ignore"):
        t = rng.exponential(size=len(w)) / w
    if k > 1 and k < len(w):
        t_k = np.argpartition(t, k - 1)[:k]
        return t_k[np.argsort(t[t_k])]
    return np.argsort(t)[:k]


def grow(weight, rng, directed=False):
    """Edges (new, old) of a network in which every new node t links to four old ones drawn with probability ~ weight(t, k[:t]).

    k is the degree, or the in-degree if ``directed``."""
    k = np.zeros(N)
    np.add.at(k, CLIQUE[:, 1] if directed else CLIQUE.ravel(), 1)
    out = [CLIQUE]
    for t in range(SEED, N):
        j = pick(weight(t, k[:t]), rng)
        k[j] += 1
        k[t] = 0 if directed else K
        out.append(np.stack([np.full(K, t), j], 1))
    return np.concatenate(out)


# -- preferential attachment and its modifications ---------------------------------------------------------------------


@family("B", "barabasi_albert", "Barabási–Albert preferential attachment", 3, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes"))
def barabasi_albert(i, rng, S):
    """Each new node links to four old ones, chosen with probability proportional to their degree."""
    return Net(grow(lambda t, k: k, rng), params=dict(m=K), truth=dict(degree_exponent=3.0))


@family("B", "price", "Price's citation model", 7, kind="D", size="stop", order="age", guarantees=("connected", "acyclic"), domain="information",
        arrow="a new paper cites an older one", tags=dict(growing="yes", heavy_tailed="yes"))
def price(i, rng, S):
    """Each new paper cites four older ones with probability proportional to citations received plus a constant a."""
    a = S.draw("a", 0.25, 16, log=True, order="i")
    return Net(grow(lambda t, k: k + a, rng, directed=True), directed=True, params=dict(a=a, m=K), truth=dict(degree_exponent_in=2 + a / K))


@family("B", "nonlinear_pa", "Nonlinear preferential attachment", 7, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="partly"))
def nonlinear_pa(i, rng, S):
    """Attachment proportional to a power of the degree: below 1 the tail is cut off, above 1 a few hubs take over."""
    a = [0.2, 0.6, 1.15, 1.3, 1.45, 1.6, 2.0][i]
    return Net(grow(lambda t, k: k ** a, rng), params=dict(alpha=a, m=K), truth=dict(critical_value=1.0, distance_to_criticality=a - 1)
               | (dict(stretching_exponent=1 - a) if a < 1 else {}))


def fitness_constant(lam):
    """C in the Bianconi–Barabási theory for fitness density (lam+1)(1-x)^lam: the integral of rho x/(C-x) equals 1. None if condensed."""
    def f(C):
        return quad(lambda z: (1 - z ** (1 / (lam + 1))) / (C - 1 + z ** (1 / (lam + 1))), 0, 1)[0] - 1
    return None if lam >= 1 else brentq(f, 1.0001, 3)


@family("B", "fitness", "Bianconi–Barabási fitness model", 4, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes"))
def fitness(i, rng, S):
    """Attachment proportional to degree times an inborn fitness; if the fittest are rare enough, one node captures a share of all links."""
    lam = [0.0, 1.5, 3.0, 8.0][i]
    x = 1 - rng.random(N) ** (1 / (lam + 1))
    C = fitness_constant(lam)
    return Net(grow(lambda t, k: k * x[:t], rng), params=dict(fitness_law_power=lam, m=K), node=dict(fitness=x),
               truth=dict(critical_value=1.0, distance_to_criticality=lam - 1) | (dict(degree_exponent=1 + C) if C else {}))


def ageing_beta(a):
    """Growth exponent beta of the ageing model for a < 1: k(s,t) = 4 kappa(s/t), d ln kappa/dx = -beta/(x (1-x)^a), and kappa averages 2."""
    v = np.linspace(0, 60 ** (1 - a), 200001) ** (1 / (1 - a))       # x = exp(-v), on a grid that takes out the singularity at x = 1
    g = np.r_[1, (-np.expm1(-v[1:]) / v[1:]) ** -a] / (1 - a)
    J = np.cumsum(np.r_[0, (g[1:] + g[:-1]) / 2]) * v[-1] ** (1 - a) / (len(v) - 1)
    return brentq(lambda b: float(np.trapezoid(np.exp(b * J - v), v)) - 2, 1e-4, 0.93)


@family("B", "ageing", "Preferential attachment with ageing", 7, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="partly"))
def ageing(i, rng, S):
    """Attachment proportional to degree times age to the power -alpha: from favouring the oldest to linking only to the most recent."""
    a = [-1.5, -0.5, 0.4, 0.8, 1.3, 2.0, 3.5][i]
    old = np.arange(N, 0, -1.0) ** -a                                # age of node j at time t is t - j
    return Net(grow(lambda t, k: k * old[N - t:], rng), params=dict(alpha=a, m=K), truth=dict(critical_value=1.0, distance_to_criticality=a - 1)
               | (dict(degree_exponent=1 + 1 / ageing_beta(a)) if a < 0.9 else {}))


@family("B", "local_world", "Local-world attachment", 2, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="partly"))
def local_world(i, rng, S):
    """Preferential attachment, but each new node only sees a random sample of the existing nodes."""
    L = [5, 50][i]

    def weight(t, k):
        w = np.zeros(t)
        s = rng.choice(t, min(L, t), replace=False)
        w[s] = k[s]
        return w

    return Net(grow(weight, rng), params=dict(local_world_size=L, m=K))


@family("B", "homophilic_pa", "Preferential attachment with homophily", 4, size="stop", order="age", domain="social",
        tags=dict(growing="yes", heavy_tailed="yes", communities="yes"))
def homophilic_pa(i, rng, S):
    """Two groups; attachment proportional to degree times h within a group and 1 - h between groups."""
    h, f = [0.05, 0.05, 0.95, 0.95][i], [0.2, 0.5, 0.2, 0.5][i]
    b = (rng.permutation(N) >= round(f * N)).astype(int)             # block 0 is the minority
    ba, bb = homophily_betas(h, f)
    return Net(grow(lambda t, k: k * np.where(b[:t] == b[t], h, 1 - h), rng),
               params=dict(homophily=h, minority_share=f, m=K, predicted_exponent_minority=1 + 1 / ba, predicted_exponent_majority=1 + 1 / bb),
               truth=dict(n_blocks=2), node=dict(block=b))


def homophily_betas(h, f):
    """Growth exponents of minority and majority degrees (Karimi et al.); C is the minority's share of the summed degree, times 2."""
    Ya, Yb = lambda C: h * C + (1 - h) * (2 - C), lambda C: (1 - h) * C + h * (2 - C)
    ba = lambda C: f * h / Ya(C) + (1 - f) * (1 - h) / Yb(C)
    C = brentq(lambda C: f + C * ba(C) - C, 1e-9, 2 - 1e-9)
    return ba(C), (1 - f) * h / Yb(C) + f * (1 - h) / Ya(C)


@family("B", "uniform_attachment", "Uniform attachment", 3, size="stop", order="age", guarantees=("connected",), tags=dict(growing="yes"))
def uniform_attachment(i, rng, S):
    """Each new node links to four old ones chosen with equal probability."""
    return Net(grow(lambda t, k: np.ones(t), rng), params=dict(m=K))


# -- local rules: triangles, copying, redirection, walks, fire ---------------------------------------------------------


def start(edges):
    """Neighbour lists for the seed."""
    nb = [[] for _ in range(N)]
    for a, b in edges.tolist():
        nb[a].append(b), nb[b].append(a)
    return nb


def arcs(out):
    return np.array([(u, v) for u, vs in enumerate(out) for v in vs])


@family("B", "holme_kim", "Holme–Kim clustered growth", 5, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", clustered="yes"))
def holme_kim(i, rng, S):
    """Preferential attachment in which a new node often also links to a neighbour of the node it has just joined, closing a triangle."""
    p = [0.3, 0.5, 0.7, 0.85, 1.0][i]
    nb, ends, E = start(CLIQUE), CLIQUE.ravel().tolist(), CLIQUE.tolist()   # drawing from ``ends`` is drawing by degree
    for t in range(SEED, N):
        new, w = [], None
        while len(new) < K:
            free = [x for x in nb[w] if x not in new] if new and rng.random() < p else []
            if free:
                new.append(free[int(rng.integers(len(free)))])
                continue
            v = ends[int(rng.integers(len(ends)))]
            if v not in new:
                new.append(v)
                w = v
        for v in new:
            nb[v].append(t)
            ends += [t, v]
            E.append((t, v))
        nb[t] = new
    return Net(np.array(E), params=dict(p_triad=p, m=K), truth=dict(degree_exponent=3.0))


@family("B", "copying", "Copying model of the web", 5, kind="D", size="stop", order="age", guarantees=("connected",), domain="information",
        arrow="a new page links to an older one", tags=dict(growing="yes", heavy_tailed="yes", clustered="partly"))
def copying(i, rng, S):
    """Each new page picks a random old page as prototype and copies each of its four links, or replaces it by a random one."""
    a = [0.05, 0.15, 0.3, 0.5, 0.8][i]
    out = [WHEEL[4 * u:4 * u + 4, 1].tolist() for u in range(SEED)]
    for t in range(SEED, N):
        new = [v for v, keep in zip(out[int(rng.integers(t))], rng.random(K) >= a) if keep]
        while len(new) < K:
            v = int(rng.integers(t))
            if v not in new:
                new.append(v)
        out.append(new)
    return Net(arcs(out), directed=True, params=dict(alpha=a, m=K), truth=dict(degree_exponent_in=(2 - a) / (1 - a)))


@family("B", "enhanced_redirection", "Enhanced redirection", 4, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", core_periphery="partly"))
def enhanced_redirection(i, rng, S):
    """A link aimed at a random node is passed on to one of its parents, more surely the more links the parent already has."""
    lam = [0.3, 0.6, 0.9, 1.5][i]
    out = [WHEEL[4 * u:4 * u + 4, 1].tolist() for u in range(SEED)]
    k = [8] * SEED + [K] * (N - SEED)
    for t in range(SEED, N):
        new = []
        while len(new) < K:
            v = int(rng.integers(t))
            up = out[v][int(rng.integers(K))]
            if rng.random() < 1 - k[up] ** -lam:
                v = up
            if v not in new:
                new.append(v)
        for v in new:
            k[v] += 1
        out.append(new)
    return Net(arcs(out), params=dict(redirection_power=lam, m=K))


@family("B", "random_walk_attachment", "Attachment by random walk", 3, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", clustered="partly"))
def random_walk_attachment(i, rng, S):
    """Each new node starts a random walk somewhere and links to the nodes found after every l steps."""
    ell = i + 1
    nb = start(CLIQUE)
    E = CLIQUE.tolist()
    for t in range(SEED, N):
        x, new = int(rng.integers(t)), []
        while len(new) < K:
            for u in rng.random(ell).tolist():
                x = nb[x][int(u * len(nb[x]))]
            if x not in new:
                new.append(x)
        for v in new:
            nb[v].append(t)
            E.append((t, v))
        nb[t] = new
    return Net(np.array(E), params=dict(walk_length=ell, m=K), truth=dict(degree_exponent=3.0))


# Forward burning probability at which the median number of links is 4000, for backward ratios r (docs/notes/B.md).
FIRE_R = [0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4]
FIRE_P = [0.77, 0.663, 0.591, 0.518, 0.462, 0.4055, 0.343, 0.282]


@family("B", "forest_fire", "Forest fire model", 7, kind="D", size="stop", order="age", guarantees=("connected", "acyclic"), domain="information",
        arrow="a new node links to an older one that its fire reached", tags=dict(growing="yes", heavy_tailed="yes", clustered="yes"))
def forest_fire(i, rng, S):
    """Each new node links to a random node and then spreads like a fire along the links it finds, linking to every node it burns."""
    r = S.draw("backward_ratio", 0.0, 1.4, order="i")
    p = float(np.interp(r, FIRE_R, FIRE_P))
    return Net(until_matched(lambda: burn(p, r, rng)), directed=True, params=dict(p_forward=p, backward_ratio=r))


def burn(p, r, rng, stop=2 * M):
    """One forest fire network; gives up once it has ``stop`` links."""
    out, into, m = [[]], [[]], 0
    for v in range(1, N):
        w = int(rng.integers(v))
        seen, todo = {w}, [w]                                        # membership only: order is kept in ``todo``
        for u in todo:
            for near, n in ((out[u], rng.geometric(1 - p) - 1), (into[u], rng.geometric(1 - r * p) - 1)):
                free = [x for x in near if x not in seen] if n else []
                if len(free) > n:
                    free = [free[j] for j in rng.permutation(len(free))[:n]]
                seen.update(free)
                todo += free                                         # the loop goes on through what is appended
        out.append(todo), into.append([])
        for u in todo:
            into[u].append(v)
        m += len(todo)
        if m > stop:
            break
    return arcs(out)


@family("B", "jackson_rogers", "Jackson–Rogers strangers and friends of friends", 5, kind="D", size="stop", order="age", domain="social",
        arrow="a new person names someone already there", tags=dict(growing="yes", heavy_tailed="partly", clustered="partly"))
def jackson_rogers(i, rng, S):
    """Each new person meets some people at random and some among the friends of those, and links to each with a given probability."""
    mr, pr, ms, ps = [(4, .1, 4, .9), (1, 1, 3, 1), (2, 1, 2, 1), (3, 1, 1, 1), (4, .9, 4, .1)][i]

    def make():
        out = [WHEEL[4 * u:4 * u + 4, 1].tolist() for u in range(SEED)]
        for t in range(SEED, N):
            parents = rng.permutation(t)[:mr].tolist()
            pool = [x for x in dict.fromkeys(x for q in parents for x in out[q]) if x not in parents]
            found = [pool[j] for j in rng.permutation(len(pool))[:ms]]
            out.append([x for x, u in zip(parents, rng.random(mr)) if u < pr] + [x for x, u in zip(found, rng.random(ms)) if u < ps])
        return arcs(out)

    r = mr * pr / (ms * ps)
    return Net(until_matched(make), directed=True, params=dict(strangers_met=mr, p_stranger=pr, friends_met=ms, p_friend=ps, ratio=r),
               truth=dict(degree_exponent_in=2 + r))


# -- duplication, deletion, merging, deactivation ----------------------------------------------------------------------

# Loss probability at which the median number of links is 4000, for ancestor-link probabilities p (docs/notes/B.md).
DUP_P = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DUP_Q = [0.479, 0.502, 0.523, 0.5445, 0.565, 0.582]


@family("B", "duplication_divergence", "Duplication and divergence", 8, size="stop", order="age", domain="biology",
        tags=dict(growing="yes", heavy_tailed="yes", clustered="partly"))
def duplication_divergence(i, rng, S):
    """A random node is copied with all its links, some of which are then lost, by the copy alone or by either of the pair."""
    if i < 3:                                                        # only the copy loses links and it never joins its ancestor
        both, p, q = False, 0.0, 0.484
    else:
        both, p = True, [0.55, 0.65, 0.75, 0.87, 1.0][i - 3]
        q = float(np.interp(p, DUP_P, DUP_Q))
    return Net(until_matched(lambda: duplicate(p, q, rng, both), tries=2000), params=dict(both_lose=both, p_ancestor=p, q_loss=q))


def duplicate(p, q, rng, both=True, stop=2 * M, n=N):
    """One duplication-divergence network of n nodes; gives up once it has ``stop`` links.

    ``both``: each lost link is taken from the original or the copy with equal chance (Vázquez et al.); otherwise only the copy
    loses links, and a copy left with none does not count (Ispolatov et al.)."""
    nb, m = [{1}, {0}], 1
    while len(nb) < n and m <= stop:
        t = len(nb)
        i = int(rng.integers(t))
        L = sorted(nb[i])
        u = dict(zip(L, rng.random(len(L)).tolist()))
        original = {j for j in L if both and u[j] < q / 2}            # links lost by the original
        new = {j for j in L if (j in original) or u[j] >= q}
        if rng.random() < p:
            new.add(i)
        if not both and not new:
            continue
        for j in original:
            nb[i].discard(j), nb[j].discard(i)
        for j in new:
            nb[j].add(t)
        nb.append(new)
        m += len(new) - len(original)
    return np.array([(u, v) for u in range(len(nb)) for v in sorted(nb[u]) if u < v])


@family("B", "node_deletion", "Growth with node deletion", 4, size="stop", order="age", tags=dict(growing="yes", heavy_tailed="partly"))
def node_deletion(i, rng, S):
    """Preferential attachment while randomly chosen nodes disappear, up to almost as fast as new ones arrive."""
    r = [0.25, 0.5, 0.75, 0.95][i]
    c = 4 * (1 + r)                                                  # mean degree is 2c/(1+r) = 8
    return Net(until_matched(lambda: turnover(r, c, rng)), params=dict(deletion_rate=r, links_per_new_node=c), truth=dict(degree_exponent=(3 - r) / (1 - r)))


def turnover(r, c, rng):
    """Add a node with c links (on average, if c is not whole), remove r random nodes per step, until N nodes are there."""
    A = np.zeros((N + 1, N + 1), dtype=bool)                         # rows are the living, oldest first
    A[:SEED, :SEED] = ~np.eye(SEED, dtype=bool)
    n, due = SEED, 0.0
    while n < N:
        k = A[:n, :n].sum(1)
        j = pick(k.astype(float), rng, min(int(c + rng.random()), int((k > 0).sum())))
        A[n, j] = A[j, n] = True
        n, due = n + 1, due + r
        if due >= 1:
            due -= 1
            d = int(rng.integers(n))
            A[d:n - 1, :n] = A[d + 1:n, :n]
            A[:n - 1, d:n - 1] = A[:n - 1, d + 1:n]
            A[n - 1, :] = A[:, n - 1] = False
            n -= 1
    return np.argwhere(np.triu(A[:N, :N], 1))


MERGE = [(0.0, 2.35), (0.2, 2.46), (1.0, 2.93), (4.0, 3.52)]            # growth rate; mean links of a new node that gives 4000 links


@family("B", "merging", "Merging and regeneration", 4, size="stop", order="age", tags=dict(growing="partly", heavy_tailed="yes"))
def merging(i, rng, S):
    """Again and again a node absorbs one of its neighbours, links and all, and a new node with a few random links appears."""
    g, r = MERGE[i]
    e = merge(0, r, rng, burn_in=40 * N) if g == 0 else until_matched(lambda: merge(g, r, rng))
    return Net(e, params=dict(growth_rate=g, mean_new_links=r))


def merge(g, r, rng, burn_in=0):
    """Merge-and-regenerate steps, with g extra new nodes per step until there are N, or at constant N from a random graph."""
    nb = {u: set() for u in range(SEED if g else N)}
    for a, b in (CLIQUE if g else exact_edges(np.ones((N, N)), rng)).tolist():
        nb[a].add(b), nb[b].add(a)
    m, born, due, step, live = sum(map(len, nb.values())) // 2, len(nb), 0.0, 0, list(nb)

    def join():
        nonlocal m, born
        want = min(int(rng.uniform(0, 2 * r) + .5), len(live))   # whole numbers with mean r, evenly spread
        new = set()
        while len(new) < want:
            new.add(live[int(rng.integers(len(live)))])
        nb[born] = new
        for v in new:
            nb[v].add(born)
        live.append(born)
        born, m = born + 1, m + want

    while (len(live) < N) if g else (step < burn_in or m != M):
        a = live[int(rng.integers(len(live)))]
        if nb[a]:
            L = sorted(nb[a])
            b = L[int(rng.integers(len(L)))]
            a, b = min(a, b), max(a, b)                              # the merged node keeps the older name
            for x in nb[b]:
                nb[x].discard(b)
            fresh = nb[b] - nb[a] - {a}
            m += len(fresh) - len(nb[b])
            for x in fresh:
                nb[x].add(a)
            nb[a] |= fresh
            del nb[b]
            live.remove(b)
            join()
        due, step = due + g, step + 1
        while due >= 1 and len(live) < N:
            join()
            due -= 1
        if step > 100 * N + burn_in:
            raise ValueError("4000 links never met")
    ix = {u: j for j, u in enumerate(sorted(live))}
    return np.array(sorted((ix[u], ix[v]) for u in live for v in nb[u] if u < v))


@family("B", "deactivation", "Growth with deactivation", 6, size="stop", order="age", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", clustered="yes"))
def deactivation(i, rng, S):
    """New nodes link to the four active nodes, then one active node retires; a share mu of links goes to any node by degree instead."""
    # Without random links a node survives a step with probability 1 - c/(a+k), and it receives four links on average, so
    # P(received >= k) is the product of (a - c + j)/(a + j) over j < k with c = (a + 4)/5. For large m this is the paper's 2 + a/m.
    a, mu = [(1.5, 0), (4, 0), (12, 0), (4, .01), (4, .08), (4, .35)][i]
    k = np.zeros(N)
    k[:K] = K - 1
    act, E = list(range(K)), list(combinations(range(K), 2))
    for t in range(K, N):
        new = [x for x, u in zip(act, rng.random(K)) if u >= mu]
        if len(new) < K:
            w = k[:t].copy()
            w[new] = 0
            new += pick(w, rng, K - len(new)).tolist()
        k[new] += 1
        k[t] = K
        E += [(t, x) for x in new]
        act.append(t)
        act.pop(int(pick(1 / (a + np.maximum(k[act] - K, 0)), rng, 1)[0]))   # links received from later nodes
    return Net(np.array(E), params=dict(a=a, mu=mu, m=K), truth={} if mu else dict(degree_exponent=1 + (a + K) / (K + 1)))


# -- accelerated growth, simplices -------------------------------------------------------------------------------------


@family("B", "accelerated", "Accelerated growth", 4, kind="D", size="stop", order="age", guarantees=("acyclic",), domain="technology",
        arrow="a new site links to an older one", tags=dict(growing="yes", heavy_tailed="yes"))
def accelerated(i, rng, S):
    """Later nodes bring more and more links, which go to old ones in proportion to links received plus a small constant."""
    a = S.draw("alpha", 0.1, 1.0, order="i")
    c0 = M / (np.arange(N) ** a).sum()
    goal = np.rint(np.cumsum(c0 * np.arange(N) ** a)).astype(int)
    kin, E = np.full(N, 0.1), []                                      # everyone starts with an attractiveness of 0.1
    for t in range(1, N):
        n = min(goal[t] - len(E), t)
        if n:
            j = pick(kin[:t], rng, n)
            kin[j] += 1
            E += [(t, x) for x in j.tolist()]
    return Net(np.array(E), directed=True, params=dict(alpha=a, c0=float(c0), attractiveness=0.1), truth=dict(degree_exponent_in=1 + 1 / (1 + a)))


@family("B", "simplicial_growth", "Network geometry with flavour", 6, size="stop", order="age", guarantees=("connected",), domain="physics",
        tags=dict(growing="yes", heavy_tailed="yes", clustered="yes", hierarchical="partly"))
def simplicial_growth(i, rng, S):
    """Four-dimensional simplices are glued face to face; the flavour says whether a face can be used once, any number of times, or attracts."""
    s, beta = [-1, 0, 1][i % 3], [0.0, 0.25][i // 3]
    eps = rng.integers(10, size=N)
    faces = [f for f in combinations(range(K + 1), K)]
    w = np.zeros(K * N + 1)                                          # attachment weight of each face
    w[:len(faces)] = [math.exp(-beta * int(eps[list(f)].sum())) for f in faces]
    base = w.copy()
    E = list(combinations(range(K + 1), 2))
    for t in range(K + 1, N):
        c = np.cumsum(w[:len(faces)])
        j = min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(faces) - 1)
        f = faces[j]
        w[j] += s * base[j]
        E += [(t, x) for x in f]
        for g in combinations(f, K - 1):
            w[len(faces)] = base[len(faces)] = math.exp(-beta * int(eps[list(g) + [t]].sum()))
            faces.append(g + (t,))
    return Net(np.array(E), params=dict(flavour=s, beta=beta, dimension=K), node=dict(energy=eps),
               truth=dict(dimension=K) | (dict(degree_exponent={-1: 5 / 2, 0: 7 / 3, 1: 9 / 4}[s]) if beta == 0 else {}))
