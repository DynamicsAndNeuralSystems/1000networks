"""Class A: random graphs with given statistics. No growth, no space, no groups: only what the ensemble fixes."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, configuration, exact_edges, graphical, pareto, scaled_degrees, swap_edges, until_matched


@family("A", "gnp", "Erdős–Rényi random graph", 3, tags=dict(null_model="yes"))
def gnp(i, rng, S):
    """Every pair of nodes is equally likely to be linked: G(n,p) conditioned on 4000 links, which is G(n,m)."""
    return Net(exact_edges(np.ones((N, N)), rng), params=dict(p=2 * M / (N * (N - 1))), truth=dict(expected_clustering=2 * M / (N * (N - 1))))


@family("A", "random_regular", "Random regular graph", 3, guarantees=("regular", "connected"), tags=dict(null_model="yes"))
def random_regular(i, rng, S):
    """Every node has exactly eight neighbours, otherwise uniformly random."""
    G = nx.random_regular_graph(8, N, seed=int(rng.integers(2 ** 31)))
    return Net(np.array(sorted(map(sorted, G.edges()))), params=dict(d=8), truth=dict(spectral_gap=8 - 2 * math.sqrt(7)))


@family("A", "config_powerlaw", "Configuration model, power-law degrees", 7, order="degree", tags=dict(heavy_tailed="yes", null_model="yes"))
def config_powerlaw(i, rng, S):
    """Degrees drawn from a power law, then wired at random given those degrees."""
    g = S.draw("gamma", 2.1, 3.7, order="i")
    d = scaled_degrees(np.sort(pareto(g, rng))[::-1])
    return Net(configuration(graphical(d, rng), rng), params=dict(gamma=g), truth=dict(degree_exponent=g))


@family("A", "config_lognormal", "Configuration model, lognormal degrees", 4, order="degree", variant_of="A.config_powerlaw",
        tags=dict(heavy_tailed="partly", null_model="yes"))
def config_lognormal(i, rng, S):
    """Broad but not scale-free degrees, wired at random."""
    s = S.draw("sigma", 0.3, 1.3, order="i")
    d = scaled_degrees(np.sort(rng.lognormal(0, s, N))[::-1])
    return Net(configuration(graphical(d, rng), rng), params=dict(sigma=s))


@family("A", "config_bimodal", "Configuration model, two degrees", 4, order="degree", variant_of="A.config_powerlaw", tags=dict(null_model="yes"))
def config_bimodal(i, rng, S):
    """A few hubs of one high degree among many nodes of one low degree."""
    lo, hubs = [(4, 20), (6, 16), (4, 100), (6, 200)][i]
    hi = (2 * M - lo * (N - hubs)) // hubs
    d = np.r_[np.full(hubs, hi), np.full(N - hubs, lo)]
    return Net(configuration(graphical(d, rng), rng), params=dict(k_low=lo, k_high=hi, n_hubs=hubs), node=dict(hub=(np.arange(N) < hubs).astype(int)))


@family("A", "chung_lu", "Chung–Lu expected-degree graph", 4, order="degree", variant_of="A.config_powerlaw",
        tags=dict(heavy_tailed="yes", null_model="yes"))
def chung_lu(i, rng, S):
    """Independent edges with probability proportional to the product of two node weights."""
    g = S.draw("gamma", 2.4, 3.8, order="i")
    w = ((np.arange(N) + 1) / N) ** (-1 / (g - 1))                 # deterministic power-law weights, largest first
    for _ in range(50):                                            # scale to mean 8, capped so that every probability is at most 1
        w = np.minimum(w * 2 * M / w.sum(), math.sqrt(2 * M))
    P = np.outer(w, w) / w.sum()
    return Net(exact_edges(P, rng), params=dict(gamma=g), truth=dict(degree_exponent=g), node=dict(expected_degree=w))


@family("A", "directed_config", "Directed configuration model", 7, kind="D", order="degree", tags=dict(heavy_tailed="yes", null_model="yes"),
        arrow="no meaning beyond direction: out-stub to in-stub")
def directed_config(i, rng, S):
    """Power-law in-degrees and lognormal out-degrees, aligned, independent or opposed across nodes."""
    g, rho = S.draw("gamma_in", 2.2, 3.2), [0.95, 0.95, 0.5, 0.0, 0.0, -0.95, -0.95][i]
    kin = scaled_degrees(np.sort(pareto(g, rng))[::-1], M)
    z = rho * (.5 - np.arange(N) / N) * math.sqrt(12) + math.sqrt(1 - rho ** 2) * rng.normal(size=N)
    out = np.empty(N)
    out[np.argsort(z)] = np.sort(rng.lognormal(0, 0.8, N))          # same ranks as z, so rho sets the in-out rank correlation
    kout = scaled_degrees(out, M)
    e = np.stack([np.repeat(np.arange(N), kout), rng.permutation(np.repeat(np.arange(N), kin))], 1)
    return Net(swap_edges(_repair_directed(e, rng), rng, 5, directed=True), directed=True, params=dict(gamma_in=g, in_out_alignment=rho),
               truth=dict(degree_exponent_in=g))


def _repair_directed(e, rng):
    """Swap heads of self-loops and repeated arcs with random arcs until none is left."""
    e = e.copy()
    for _ in range(1000):
        key = e[:, 0] * N + e[:, 1]
        _, first = np.unique(key, return_index=True)
        bad = np.setdiff1d(np.arange(len(e)), first)
        bad = np.union1d(bad, np.flatnonzero(e[:, 0] == e[:, 1]))
        if not len(bad):
            return e
        for b in bad:
            j = rng.integers(len(e))
            e[[b, j], 1] = e[[j, b], 1]
    raise ValueError("could not make the directed graph simple")


@family("A", "degree_correlated", "Degree-correlated rewiring", 10, order="degree", tags=dict(heavy_tailed="partly"))
def degree_correlated(i, rng, S):
    """Broad or stepped degrees, rewired until the degree assortativity reaches a target from -0.95 to 0.98."""
    target = [-0.6, -0.4, -0.2, 0.15, 0.3, 0.5, 0.7, -0.95, 0.98, 0.98][i]
    steps = [None] * 7 + [{20: 200, 5: 800}, {12: 500, 4: 500}, {12: 200, 10: 200, 8: 200, 6: 200, 4: 200}]     # degree: how many nodes
    if steps[i]:
        d = np.repeat(list(steps[i]), list(steps[i].values()))
    else:
        d = graphical(scaled_degrees(np.sort(rng.lognormal(0, 0.6, N))[::-1], kmin=2, kmax=60), rng)
    E = [tuple(e) for e in configuration(d, rng).tolist()]
    have = {(min(a, b), max(a, b)) for a, b in E}
    d = d.tolist()
    m = len(E)
    mu = sum(x * x for x in d) / (2 * m)                            # moments of the degree at an edge end
    var = sum(x ** 3 for x in d) / (2 * m) - mu * mu
    s = sum(d[a] * d[b] for a, b in E)
    sign = 1 if target > 0 else -1
    if (s / m - mu * mu) / var * sign > abs(target):
        raise ValueError("start already beyond target")
    for _ in range(4_000_000):
        i1, i2 = rng.integers(m, size=2).tolist()
        (a, b), (c, e) = E[i1], E[i2]
        if len({a, b, c, e}) < 4:
            continue
        u = sorted((a, b, c, e), key=lambda x: (d[x], x))
        new = [(u[0], u[1]), (u[2], u[3])] if sign > 0 else [(u[0], u[3]), (u[1], u[2])]
        new = [(min(x), max(x)) for x in new]
        gain = sum(d[x] * d[y] for x, y in new) - d[a] * d[b] - d[c] * d[e]
        if gain * sign <= 0 or new[0] in have or new[1] in have:
            continue
        have -= {(min(a, b), max(a, b)), (min(c, e), max(c, e))}
        have |= set(new)
        E[i1], E[i2] = new
        s += gain
        if (s / m - mu * mu) / var * sign >= abs(target):
            break
    else:
        raise ValueError("target assortativity not reached")
    return Net(np.array(E), params=dict(target_assortativity=target, degrees="lognormal" if not steps[i] else ", ".join(map(str, steps[i]))), truth=dict(expected_assortativity=target))


@family("A", "clustered_config", "Configuration model with triangles", 5, tags=dict(clustered="yes"))
def clustered_config(i, rng, S):
    """Each node gets a number of single edges and a number of triangle corners; both are matched at random."""
    share, k = S.draw("triangle_share", 0.1, 1.0, order="i"), 2 * M / N * 1.006   # a little over 8, for the edges lost to overlaps

    def make():
        s, t = rng.poisson(k * (1 - share), N), rng.poisson(k * share / 2, N)
        s[0] += s.sum() % 2
        t[1] += (-t.sum()) % 3
        single = rng.permutation(np.repeat(np.arange(N), s)).reshape(-1, 2)
        tri = rng.permutation(np.repeat(np.arange(N), t)).reshape(-1, 3)
        return Net.simple(np.concatenate([single, tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])).edges, s, t

    e, s, t = until_matched(make, tol=0, tries=20000)
    kk = s + 2 * t
    return Net(e, params=dict(triangle_share=share), node=dict(triangle_corners=t),
               truth=dict(expected_clustering=float(t.sum() / (kk * (kk - 1) / 2).sum())))


@family("A", "ergm", "Exponential random graph with shared partners", 6, tags=dict(clustered="yes"))
def ergm(i, rng, S):
    """Metropolis sampling at fixed edge count: reward for shared partners, reward or penalty for hubs."""
    theta, eta = [0.6, 1.2, 2.0, 0.4, 0.8, 1.1][i], [-1.0, 0.3][i // 3]   # shared-partner and degree-concentration parameters
    m, tau = M, 0.7
    r = 1 - math.exp(-tau)
    nb = [set() for _ in range(N)]
    E = []
    while len(E) < m:
        u, v = rng.integers(N, size=2).tolist()
        if u != v and v not in nb[u]:
            nb[u].add(v), nb[v].add(u), E.append((u, v))

    def score(u, v):
        """Change in theta*GWESP + eta*(sum of log-factorial-like degree term) on adding edge u-v (absent)."""
        common = nb[u] & nb[v]
        g = math.exp(tau) * (1 - r ** len(common))
        for c in common:                                            # edges u-c and v-c each gain one shared partner
            g += r ** len(nb[u] & nb[c]) + r ** len(nb[v] & nb[c])
        return theta * g + eta * (math.log1p(len(nb[u])) + math.log1p(len(nb[v])))

    T = 120 * m
    pick, U, V, acc = (rng.integers(m, size=T).tolist(), rng.integers(N, size=T).tolist(), rng.integers(N, size=T).tolist(), rng.random(T).tolist())
    for j, u, v, a in zip(pick, U, V, acc):
        if u == v or v in nb[u]:
            continue
        x, y = E[j]
        nb[x].remove(y), nb[y].remove(x)
        if a < math.exp(min(0.0, score(u, v) - score(x, y))):
            nb[u].add(v), nb[v].add(u)
            E[j] = (u, v)
        else:
            nb[x].add(y), nb[y].add(x)
    return Net(np.array(E), params=dict(theta_shared_partners=theta, eta_degree=eta, tau=tau, steps=T))


@family("A", "random_intersection", "Random intersection graph", 6, tags=dict(clustered="yes", communities="partly"))
def random_intersection(i, rng, S):
    """Each node picks d of M groups at random; two nodes are joined if they share a group."""
    d = [2, 2, 3, 4, 6, 10][i]
    pop = 1 / (np.arange(20000) + 10) ** .7 if i == 1 else np.ones(20000)   # the second network has groups of very unequal popularity
    n_groups = _groups_for(d, pop)

    def make():
        key = rng.exponential(size=(N, n_groups)) / pop[:n_groups]        # d picks without replacement, in proportion to popularity
        B = np.zeros((N, n_groups))
        np.put_along_axis(B, np.argpartition(key, d, axis=1)[:, :d], 1, axis=1)
        return np.argwhere(np.triu(B @ B.T, 1) > 0), np.argmax(B, 1)

    return Net(until_matched(make)[0], params=dict(groups_per_node=d, n_groups=n_groups, equal_groups=i != 1),
               truth=dict(expected_clustering=1 / d) if i != 1 else {})


def _groups_for(d, pop):
    """Number of groups giving mean degree 8: solves N * sum_g q_g^2 = 8 with q_g the chance that a node is in group g."""
    for G in range(d * d * 60, 20000):
        q = d * pop[:G] / pop[:G].sum()
        if (N - 1) * (1 - np.exp(-(q ** 2).sum())) <= 2 * M / N:
            return G
    raise ValueError("no group count fits")


@family("A", "dot_product", "Random dot product graph", 5, order="block", tags=dict(communities="partly"))
def dot_product(i, rng, S):
    """Each node has a hidden vector; the probability of an edge is proportional to the dot product of the two."""
    dim, conc = [(1, None), (2, .1), (3, .1), (5, .05), (3, 1.0)][i]
    if dim == 1:
        x = np.sort(rng.beta(1, 2, N).clip(0.1))[::-1, None]
    else:
        x = rng.dirichlet(np.full(dim, conc), N)
        x = x / np.linalg.norm(x, axis=1, keepdims=True) * rng.beta(2, 2, (N, 1)).clip(0.2)
        x = x[np.lexsort((-x.max(1), x.argmax(1)))]
    return Net(exact_edges(x @ x.T, rng), params=dict(dimension=dim, concentration=conc), node={f"x{j}": x[:, j] for j in range(dim)})


GRAPHONS = {
    "ring band": lambda x, y: np.exp(-(np.minimum(np.abs(x - y), 1 - np.abs(x - y)) / .06) ** 2),
    "uniform attachment": lambda x, y: 1 - np.maximum(x, y),
    "far apart": lambda x, y: np.abs(x - y) ** 2,
    "waves": lambda x, y: (1 + np.sin(4 * np.pi * x) * np.sin(4 * np.pi * y)) / 2,
    "saddle": lambda x, y: 1 / (1 + np.exp(-14 * ((x - .5) * (y - .5)) + 1)),
}


@family("A", "graphon", "Graph sampled from a smooth graphon", 5, order="position")
def graphon(i, rng, S):
    """Nodes at uniform positions u in [0, 1]; edge probability proportional to W(u, v), for five choices of W."""
    name = list(GRAPHONS)[i]
    u = np.sort(rng.random(N))
    return Net(exact_edges(GRAPHONS[name](u[:, None], u[None, :]), rng), params=dict(graphon=name), node=dict(u=u))


@family("A", "fitness_threshold", "Hidden-fitness threshold graph", 4, order="degree", tags=dict(heavy_tailed="yes", core_periphery="yes"))
def fitness_threshold(i, rng, S):
    """Nodes have random fitness; two are joined if their fitnesses add up to more than a threshold, sharp or smooth."""
    law, T = [("exponential", 0.0), ("gamma", 0.0), ("exponential", 0.5), ("exponential", 1.0)][i]
    x = np.sort({"exponential": lambda: rng.exponential(size=N), "gamma": lambda: rng.gamma(3, size=N)}[law]())[::-1]
    s = np.add.outer(x, x)
    if T:                                                            # logistic noise on each pair = connection probability 1/(1+exp(-(s-z)/T))
        s = s + T * np.triu(rng.logistic(size=(N, N)), 1)
    return Net(closest_pairs(-s), params=dict(fitness_law=law, smoothing=T), node=dict(fitness=x),
               truth=dict(degree_exponent=2.0) if law == "exponential" and T == 0 else {})


@family("A", "onion", "Onion network", 5, order="degree", tags=dict(heavy_tailed="yes", core_periphery="yes"))
def onion(i, rng, S):
    """Power-law degrees, wired so that nodes of similar degree link to each other: a core of hubs wrapped in thinner and thinner layers."""
    g, a = [(2.4, 3.0), (2.8, 0.3), (2.8, 3.0), (3.4, 1.0), (3.4, 10.0)][i]
    d = graphical(scaled_degrees(np.sort(pareto(g, rng))[::-1], kmin=2, kmax=120), rng)
    layer = np.unique(d, return_inverse=True)[1]                    # 0 for the lowest degree, one more for each higher degree present
    E = [tuple(e) for e in configuration(d, rng).tolist()]
    have = {(min(e), max(e)) for e in E}
    m, f = len(E), 1 / (1 + a * np.arange(layer.max() + 1))         # a link across k layers has weight 1 / (1 + a k)
    f, L, T = f.tolist(), layer.tolist(), 60 * len(E)
    for x, y, flip, u in zip(rng.integers(m, size=T).tolist(), rng.integers(m, size=T).tolist(), (rng.random(T) < .5).tolist(), rng.random(T).tolist()):
        (p, q), (r, t) = E[x], E[y]
        if flip:
            r, t = t, r
        new = (min(p, t), max(p, t)), (min(r, q), max(r, q))
        if len({p, q, r, t}) < 4 or new[0] in have or new[1] in have:
            continue
        if u < f[abs(L[p] - L[t])] * f[abs(L[r] - L[q])] / (f[abs(L[p] - L[q])] * f[abs(L[r] - L[t])]):
            have -= {(min(p, q), max(p, q)), (min(r, t), max(r, t))}
            have |= set(new)
            E[x], E[y] = new
    return Net(np.array(E), params=dict(gamma=g, layer_preference=a, swap_attempts=T), truth=dict(degree_exponent=g), node=dict(layer=layer))


@family("A", "lattice_scale_free", "Scale-free network on a lattice", 4, order="position", size="factor",
        tags=dict(heavy_tailed="yes", spatial="yes", clustered="yes"))
def lattice_scale_free(i, rng, S):
    """Lattice sites are given power-law degrees, and each links to the nearest sites that still have room."""
    g, dim, reach = [(2.5, 2, 3.0), (3.2, 2, 3.0), (2.5, 1, 3.0), (3.2, 1, 1.5)][i]
    L = (25, 40) if dim == 2 else (N,)
    x = np.stack(np.unravel_index(np.arange(N), L), 1)
    d0 = pareto(g, rng)
    gap = np.abs(x[:, None] - x[None])
    dist = np.sqrt((np.minimum(gap, np.array(L) - gap) ** 2).sum(-1)) + 1e-6 * rng.random((N, N))      # ties in random order
    near = np.argsort(dist, axis=1)[:, 1:]
    order = rng.permutation(N)

    def wire(total):
        want = scaled_degrees(d0, total, kmin=3, kmax=150)
        left, have = want.copy(), set()
        for u in order.tolist():
            r = reach * want[u] ** (1 / dim)                        # a site with degree k may look as far as reach * k^(1/dim)
            for v in near[u].tolist():
                if left[u] == 0 or dist[u, v] > r:
                    break
                key = (min(u, v), max(u, v))
                if left[v] > 0 and key not in have:
                    have.add(key)
                    left[u] -= 1
                    left[v] -= 1
        return np.array(sorted(have)), want

    lo, hi = 2 * M, 4 * M                                           # some sites stay unsatisfied, so more is asked for than is wanted
    for _ in range(12):
        t = (lo + hi) // 2
        e, want = wire(t)
        if abs(len(e) - M) <= 8:
            break
        lo, hi = (t, hi) if len(e) < M else (lo, t)
    pos = x[:, ::-1].astype(float) if dim == 2 else np.stack([np.sin(2 * np.pi * np.arange(N) / N), np.cos(2 * np.pi * np.arange(N) / N)], 1)
    return Net(e, params=dict(gamma=g, lattice=f"{dim}-D", reach=reach), truth=dict(degree_exponent=g), node=dict(wanted_degree=want), pos=pos)
