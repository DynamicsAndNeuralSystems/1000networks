"""Class H: weighted and signed networks. The information is in where the weights sit; often the bare links say nothing."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, configuration, equal_blocks, exact_edges, graphical, pareto, scaled_degrees


# -- bare topologies ---------------------------------------------------------------------------------------------------


def _random(rng):
    return exact_edges(np.ones((N, N)), rng)


def _regular(rng):
    return np.array(sorted(map(sorted, nx.random_regular_graph(8, N, seed=int(rng.integers(2 ** 31))).edges())))


def _powerlaw(g, rng, kmin=3):
    return configuration(graphical(scaled_degrees(np.sort(pareto(g, rng))[::-1], kmin=kmin), rng), rng)


def _planted(b, inside, rng):
    """Links among labelled nodes, with the given share inside the groups."""
    same = b[:, None] == b
    n_in = (same.sum() - N) / 2
    return exact_edges(np.where(same, inside / n_in, (1 - inside) / (N * (N - 1) / 2 - n_in)), rng)


def _static(g, rng):
    """Goh's static model: node i has weight i^(-1/(g-1)); pairs are drawn by weight until there are M distinct links."""
    p = np.arange(1, N + 1) ** (-1 / (g - 1))
    e = np.sort(rng.choice(N, (12 * M, 2), p=p / p.sum()), 1)
    e = e[e[:, 0] != e[:, 1]]
    _, first = np.unique(e[:, 0] * N + e[:, 1], return_index=True)
    return e[np.sort(first)[:M]]


def _torus(dims):
    """Periodic lattice with nearest-neighbour links."""
    x = np.stack(np.unravel_index(np.arange(N), dims), 1)
    out = []
    for a, n in enumerate(dims):
        y = x.copy()
        y[:, a] = (y[:, a] + 1) % n
        out.append(np.stack([np.arange(N), np.ravel_multi_index(y.T, dims)], 1))
    return np.concatenate(out)


# -- weights and structure ---------------------------------------------------------------------------------------------


@family("H", "strength_degree", "Weights tied to degree", 7, kind="W", order="degree", tags=dict(heavy_tailed="yes"))
def strength_degree(i, rng, S):
    """A random network with broad degrees; a link's weight is a power of the product of the degrees at its two ends."""
    th, g, noise = S.draw("theta", -1., 1.2, order="i"), S.draw("gamma", 2.4, 3.4), .25
    e = _powerlaw(g, rng)
    k = np.bincount(e.ravel(), minlength=N).astype(float)
    w = (k[e[:, 0]] * k[e[:, 1]]) ** th * rng.lognormal(0, noise, len(e))
    return Net(e, w / w.mean(), params=dict(theta=th, gamma=g, noise=noise), truth=dict(strength_degree_exponent=1 + th, degree_exponent=g))


@family("H", "bbv", "Barrat–Barthélemy–Vespignani growth", 6, kind="W", size="stop", order="age", tags=dict(growing="yes", heavy_tailed="yes"))
def bbv(i, rng, S):
    """New nodes attach to strong nodes, and every arrival makes the existing links of its target stronger."""
    d, m, m0 = S.draw("delta", .15, 6, log=True, order="i"), 4, 9
    nb, wt = [[] for _ in range(N)], []                             # link numbers at each node, link weights
    E, s = [], np.zeros(N)
    for u in range(m0):
        for v in range(u):
            nb[u].append(len(E)), nb[v].append(len(E))
            E.append((v, u)), wt.append(1.)
    s[:m0] = m0 - 1
    wt += [0.] * (M - len(E))
    wt = np.array(wt)
    ends = np.zeros((M, 2), int)
    ends[:len(E)] = E
    c = len(E)
    for n in range(m0, N):
        p = s[:n] / s[:n].sum()
        for t in rng.choice(n, m, replace=False, p=p).tolist():
            L = nb[t]
            add = d * wt[L] / s[t]
            wt[L] += add
            np.add.at(s, ends[L].sum(1) - t, add)                   # each neighbour's strength grows with the shared link
            s[t] += d + 1
            s[n] += 1
            wt[c], ends[c] = 1, (t, n)
            nb[t].append(c), nb[n].append(c)
            c += 1
    g = (4 * d + 3) / (2 * d + 1)
    return Net(ends, wt, params=dict(delta=d, m=m, seed_clique=m0), node=dict(age=np.arange(N)),
               truth=dict(degree_exponent=g, weight_exponent=2 + 1 / d, strength_degree_exponent=1.0))


P_LINK = {.05: .0162, .1: .0193, .2: .0228, .35: .0257, .5: .027, .75: .0272, 1.0: .030}   # reinforcement: chance of closing a triangle that gives mean degree 8


@family("H", "weak_ties", "Strong communities, weak bridges", 7, kind="W", domain="social", tags=dict(communities="yes", clustered="yes", adaptive="yes"))
def weak_ties(i, rng, S):
    """People meet friends of friends along strong ties, and ties that are used grow stronger."""
    delta = list(P_LINK)[i]
    e, w, steps = _kumpula(delta, P_LINK[delta], rng)
    return Net(e, w, params=dict(delta=delta, p_link=P_LINK[delta], p_random=5e-4, p_death=1e-3, steps=steps))


def _kumpula(delta, p_link, rng, p_random=5e-4, p_death=1e-3, steps=12000, stop=True):
    """All nodes search at once in each step, on the network as it stood at the start of the step."""
    key, w = np.zeros(0, int), np.zeros(0)                          # both directions of every link, sorted by u * N + v
    for t in range(steps + 20000):
        new = []
        u, v = key // N, key % N
        first = np.searchsorted(u, np.arange(N + 1))
        cum = np.r_[0., np.cumsum(w)]
        s = cum[first[1:]] - cum[first[:-1]]
        i = np.flatnonzero(first[1:] > first[:-1])
        if len(i):
            a = np.clip(np.searchsorted(cum, cum[first[i]] + rng.random(len(i)) * s[i], "right") - 1, first[i], first[i + 1] - 1)
            j = v[a]
            back = np.searchsorted(key, j * N + i)                  # the entry j -> i, which is skipped in the second choice
            ok = first[j + 1] - first[j] > 1
            i, j, a, back = i[ok], j[ok], a[ok], back[ok]
            x = rng.random(len(i)) * (s[j] - w[back])
            x = cum[first[j]] + x + np.where(x >= cum[back] - cum[first[j]], w[back], 0)
            b = np.clip(np.searchsorted(cum, x, "right") - 1, first[j], first[j + 1] - 1)
            good = b != back                                        # a rounding tie can land on the skipped entry
            i, j, a, back, b = i[good], j[good], a[good], back[good], b[good]
            k = v[b]
            pos = np.searchsorted(key, i * N + k)
            have = key[np.minimum(pos, len(key) - 1)] == i * N + k
            used = np.concatenate([a, back, b, np.searchsorted(key, k * N + j), pos[have], np.searchsorted(key, k[have] * N + i[have])])
            w = w + delta * np.bincount(used, minlength=len(w))
            make = ~have & (rng.random(len(i)) < p_link)
            new.append(np.stack([i[make], k[make]], 1))
        lonely = first[1:] == first[:-1]
        g = np.flatnonzero(lonely | (rng.random(N) < p_random))
        new = np.concatenate(new + [np.stack([g, rng.integers(N, size=len(g))], 1)])
        new = new[new[:, 0] != new[:, 1]]
        nk = np.unique(np.concatenate([new[:, 0] * N + new[:, 1], new[:, 1] * N + new[:, 0]]))
        nk = nk[~np.isin(nk, key, assume_unique=True)]
        at = np.searchsorted(key, nk)
        key, w = np.insert(key, at, nk), np.insert(w, at, 1.)
        dead = rng.random(N) < p_death
        if dead.any():
            keep = ~(dead[key // N] | dead[key % N])
            key, w = key[keep], w[keep]
        if t >= steps and stop and len(key) == 2 * M:
            half = key // N < key % N
            return np.stack([key[half] // N, key[half] % N], 1), w[half], t + 1
        if t >= steps and not stop:
            return len(key) // 2, w.sum() / 2
    raise ValueError("the number of links never passed 4000")


@family("H", "distance_weights", "Weights that decay with distance", 6, kind="W", order="position", tags=dict(spatial="yes"))
def distance_weights(i, rng, S):
    """Nodes in a square; a link's strength falls off exponentially with its length, whether or not links prefer to be short."""
    ell, reach = [.5, .15, .05, .3, .1, .05][i], [None, None, None, .12, .12, .05][i]
    x = rng.random((N, 2))
    x = x[np.lexsort((x[:, 0], np.floor(x[:, 1] * 10)))]            # stored strip by strip
    D = np.linalg.norm(x[:, None] - x, axis=2)
    e = _random(rng) if reach is None else exact_edges(np.exp(-D / reach), rng)
    w = np.exp(-D[e[:, 0], e[:, 1]] / ell) * rng.lognormal(0, .2, len(e))
    return Net(e, w, params=dict(decay_length=ell, link_range=reach, links="random" if reach is None else "mostly short", noise=.2), pos=x)


@family("H", "hidden_groups", "Groups visible only in the weights", 8, kind="W", order="block", tags=dict(communities="yes"))
def hidden_groups(i, rng, S):
    """Links are placed blindly, but links inside a hidden group are stronger (or weaker, or more variable) than the others."""
    q, gap, spread, kind, regular = [(2, .6, 1, "inside stronger", 0), (2, 1.2, 1, "inside stronger", 1), (2, 2.5, 1, "inside stronger", 0), (3, 5., 1, "inside stronger", 0),
                                     (2, -2.5, 1, "inside weaker", 1), (3, -4., 1, "inside weaker", 0), (2, 0, 8, "same median, inside more variable", 1),
                                     (2, 3., 1, "one strong group", 0)][i]
    e = _regular(rng) if regular else _random(rng)
    b = np.repeat([0, 1], [200, 800]) if i == 7 else equal_blocks(q)
    in_ = (b[e[:, 0]] == b[e[:, 1]]) & ((b[e[:, 0]] == 0) | (i != 7))
    sd = .5
    w = np.exp(sd * (gap * in_ + np.where(in_, spread, 1) * rng.normal(size=len(e))))
    truth = dict(n_blocks=q)
    if i != 7:
        truth |= dict(mixing=(q - 1) * (N / q) / (N - 1), detectability=weight_detectability(q, gap, spread, 7 if regular else 8))
    return Net(e, w, params=dict(pattern=kind, n_blocks=q, log_weight_gap_in_sd=gap, spread_ratio=spread, log_sd=sd, links="random regular" if regular else "random"),
               node=dict(block=b), truth=truth)


def weight_detectability(q, gap, spread, branching):
    """sqrt(branching * E[lambda(w)^2]) for q equal groups and weights with normal logs: unit spread and mean 0 between groups,
    mean ``gap`` and the given spread inside. lambda(w) is the second eigenvalue of the group-to-group chain across a link of weight w.
    For two weights (link, no link) the same formula gives |c_in - c_out| / (q sqrt(c))."""
    z = np.linspace(-60, 60, 240001)
    f = np.exp(-((z - gap) / spread) ** 2 / 2) / spread / math.sqrt(2 * math.pi)
    g = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    tot = f + (q - 1) * g
    return float(math.sqrt(branching * np.sum(np.divide((f - g) ** 2, tot, out=np.zeros_like(z), where=tot > 0)) / q * (z[1] - z[0])))


@family("H", "random_weights", "Independent weights, light to heavy tails", 6, kind="W", tags=dict(null_model="yes"))
def random_weights(i, rng, S):
    """A random network whose weights are drawn independently of everything else, from narrow to wildly unequal."""
    law, a = [("uniform", .5), ("exponential", 1.), ("lognormal", 1.), ("lognormal", 2.), ("power law", 2.8), ("power law", 1.8)][i]
    w = {"uniform": lambda: rng.uniform(1 - a, 1 + a, M), "exponential": lambda: rng.exponential(size=M), "lognormal": lambda: rng.lognormal(0, a, M),
         "power law": lambda: pareto(a, rng, M)}[law]()
    return Net(_random(rng), w, params=dict(weight_law=law, shape=a), truth=dict(weight_exponent=a) if law == "power law" else {})


# -- maximum entropy given strengths and degrees -----------------------------------------------------------------------


def _ecm_solve(k, s, tol=1e-8):
    """Multipliers of the enhanced configuration model: expected degrees k and strengths s (Newton steps on the concave likelihood).

    Returns the matrices p (chance of a link) and z (y_i y_j, the geometric parameter of its weight)."""
    n = len(k)
    th, et = np.log(k / math.sqrt(k.sum())), .5 * np.log(1 - k / s)

    def moments(th, et):
        z = np.exp(np.add.outer(et, et))
        a = np.exp(np.add.outer(th, th)) * z
        p = a / (1 - z + a)
        np.fill_diagonal(p, 0)
        return p, z

    def loglik(th, et):
        if np.sort(et)[-2:].sum() >= -1e-12:
            return -np.inf
        z = np.exp(np.add.outer(et, et))
        np.fill_diagonal(z, 0)                                      # only distinct pairs count, and y_i^2 may exceed 1
        return k @ th + s @ et - np.log1p(np.exp(np.add.outer(th, th)) * z / (1 - z)).sum() / 2

    th = th + .5 * np.log((1 - np.exp(2 * et)) / np.exp(2 * et))
    now = loglik(th, et)
    for _ in range(100):
        p, z = moments(th, et)
        mw = p / (1 - z)
        g = np.r_[k - p.sum(1), s - mw.sum(1)]
        if np.abs(g / np.r_[k, s]).max() < tol:
            return p, z
        kk, ks, ss = p * (1 - p), mw * (1 - p), p * (1 + z) / (1 - z) ** 2 - mw ** 2
        H = np.block([[kk + np.diag(kk.sum(1)), ks + np.diag(ks.sum(1))], [ks + np.diag(ks.sum(1)), ss + np.diag(ss.sum(1))]])
        step = np.linalg.solve(H + 1e-10 * np.diag(np.diag(H)), g)
        t = 1.
        while (new := loglik(th + t * step[:n], et + t * step[n:])) < now + 1e-4 * t * (g @ step) - 1e-7 * abs(now) and t > 1e-8:
            t /= 2
        th, et, now = th + t * step[:n], et + t * step[n:], new
    raise ValueError("the equations did not converge")


@family("H", "weighted_config", "Given strengths and degrees", 4, kind="W", order="degree", tags=dict(null_model="yes", heavy_tailed="partly"))
def weighted_config(i, rng, S):
    """The most random network in which every node has, on average, a given degree and a given total weight."""
    name = ["strength follows degree", "strength independent of degree", "equal degrees, unequal strengths", "small nodes have the strong links"][i]
    k = np.full(N, 8) if i == 2 else scaled_degrees(np.sort(pareto(2.8, rng) if i == 3 else rng.lognormal(0, .6, N))[::-1], kmin=3, kmax=90)
    per = [np.full(N, 6.), rng.lognormal(math.log(6), .7, N), np.sort(rng.lognormal(math.log(6), .8, N))[::-1], 30 / k][i]   # mean weight per link
    s = np.maximum(np.rint(k * np.maximum(per, 1.3)), k + 1)
    p, z = _ecm_solve(k.astype(float), s)
    u, v = np.triu_indices(N, 1)
    pu = p[u, v]
    for _ in range(6000):
        hit = rng.random(len(u)) < pu
        if hit.sum() == M:
            break
    else:
        raise ValueError("no draw with exactly M links")
    u, v = u[hit], v[hit]
    w = rng.geometric(1 - z[u, v]).astype(float)                    # 1, 2, 3, ... with ratio y_i y_j
    return Net(np.stack([u, v], 1), w, params=dict(design=name, mean_weight=float(s.sum() / k.sum())), node=dict(given_degree=k, given_strength=s),
               truth=dict(strength_degree_exponent=1.0) if i == 0 else {})


# -- strong structure in weak surroundings -----------------------------------------------------------------------------


@family("H", "embedded_backbone", "Strong backbone in weak noise", 6, kind="DW", order="position", arrow="flow from sender to receiver", tags=dict(hierarchical="partly"))
def embedded_backbone(i, rng, S):
    """A simple pattern of strong links is buried among random weak ones, and each sender has its own scale of weights."""
    name = ["loop", "branching tree", "grid", "layers", "dense core", "stars"][i]
    ratio, uneven = [10, 20, 8, 6, 5, 15][i], [0, 1.5, 0, 1.0, .5, 1.5][i]
    a, b = np.arange(N), np.zeros(N, int)
    if name == "loop":
        B = np.stack([a, (a + 1) % N], 1)
    elif name == "branching tree":                                  # each node feeds up to three later ones
        B = np.stack([(a[1:] - 1) // 3, a[1:]], 1)
        b = np.array([int(math.log(2 * x + 1, 3) + 1e-9) for x in a])
    elif name == "grid":
        x = a.reshape(25, 40)
        B = np.concatenate([np.stack([x[:, :-1].ravel(), x[:, 1:].ravel()], 1), np.stack([x[:-1].ravel(), x[1:].ravel()], 1)])
    elif name == "layers":                                          # ten layers of 100, two arcs per node to the next
        b = a // 100
        B = np.concatenate([np.stack([a[:900], a[:900] // 100 * 100 + 100 + np.concatenate([rng.permutation(100) for _ in range(9)])], 1) for _ in range(2)])
        B = np.unique(B, axis=0)
    elif name == "dense core":
        b = (a >= 80).astype(int)
        J = np.argwhere(~np.eye(80, dtype=bool))
        B = J[rng.permutation(len(J))[:1200]]
    else:
        b = a // 50                                                 # twenty hubs, each feeding the 49 nodes after it
        B = np.stack([a // 50 * 50, a], 1)[a % 50 > 0]
    P = np.ones((N, N))
    P[B[:, 0], B[:, 1]] = 0
    W = exact_edges(P, rng, M - len(B), directed=True)
    e = np.concatenate([B, W])
    strong = np.arange(M) < len(B)
    scale = rng.lognormal(0, uneven, N)
    w = scale[e[:, 0]] * np.where(strong, ratio, 1) * rng.lognormal(0, .3, M)
    return Net(e, w, directed=True, params=dict(backbone=name, n_backbone=len(B), strong_over_weak=ratio, spread_of_sender_scale=uneven),
               node=dict(block=b, sender_scale=scale, backbone_out=np.bincount(B[:, 0], minlength=N), backbone_in=np.bincount(B[:, 1], minlength=N)))


@family("H", "traffic", "Shortest-path traffic as weight", 6, kind="W", domain="transport", tags=dict(heavy_tailed="partly"))
def traffic(i, rng, S):
    """Every pair of nodes exchanges one unit along its shortest paths; a link's weight is what passes over it."""
    base = ["scale-free, 2.2", "scale-free, 3", "random regular", "ten groups", "points in a square", "ring with shortcuts"][i]
    pos = None
    if i < 2:
        e = _static([2.2, 3.0][i], rng)
    elif i == 2:
        e = _regular(rng)
    elif i == 3:
        e = _planted(equal_blocks(10), .97, rng)
    elif i == 4:
        pos = rng.random((N, 2))
        pos = pos[np.argsort(pos[:, 0])]
        e = closest_pairs(np.linalg.norm(pos[:, None] - pos, axis=2))
    else:                                                           # ring lattice with 40 of its links redirected at random
        e = np.concatenate([np.stack([np.arange(N), (np.arange(N) + d) % N], 1) for d in (1, 2, 3, 4)])
        J = rng.choice(M, 40, replace=False)
        e[J, 1] = (e[J, 0] + rng.integers(5, N - 4, len(J))) % N
        e = np.unique(np.sort(e, 1), axis=0)
    node = dict(block=equal_blocks(10)) if i == 3 else {}
    return Net(e, edge_load(e), params=dict(network=base), pos=pos, node=node, truth=dict(degree_exponent=[2.2, 3.0][i]) if i < 2 else {})


def edge_load(e):
    """Shortest-path betweenness of every link, each unordered pair of nodes counted once and equal paths sharing the unit.

    Brandes' recursion for all sources at once, one distance level at a time."""
    A = sp.csr_array((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(N, N))
    dist, paths, front, d = np.full((N, N), -1), np.eye(N), np.eye(N), 0
    np.fill_diagonal(dist, 0)
    while True:                                                     # columns are sources
        d += 1
        reach = (A @ front) * (dist < 0)
        if not reach.any():
            break
        dist[reach > 0] = d
        paths += reach
        front = reach
    dep = np.zeros((N, N))                                          # dependency of every source on every node
    safe = np.where(paths > 0, paths, 1)
    for x in range(d - 1, 0, -1):
        dep += (A @ np.where(dist == x, (1 + dep) / safe, 0)) * (dist == x - 1) * paths
    load = np.zeros(len(e))
    for a, b in ((0, 1), (1, 0)):
        near, far = e[:, a], e[:, b]
        load += np.where(dist[far] == dist[near] + 1, paths[near] / safe[far] * (1 + dep[far]), 0).sum(1)
    return load / 2


# -- signs -------------------------------------------------------------------------------------------------------------


@family("H", "signed_balanced", "Balanced signed network", 5, kind="W", order="block", guarantees=("balanced",), domain="social", tags=dict(communities="yes"))
def signed_balanced(i, rng, S):
    """Two camps: friends inside, enemies across, so every cycle has an even number of hostile links."""
    first, links, sized = [(500, "random", False), (800, "random", True), (500, "mostly within camps", False), (500, "mostly between camps", True), (650, "broad degrees", False)][i]
    b = (np.arange(N) >= first).astype(int)
    if links == "random":
        e = _random(rng)
    elif links == "broad degrees":
        e = rng.permutation(N)[_powerlaw(2.4, rng)]
    else:
        e = _planted(b, .9 if "within" in links else .1, rng)
    sign = np.where(b[e[:, 0]] == b[e[:, 1]], 1., -1.)
    w = sign * (rng.lognormal(0, .8, len(e)) if sized else 1)
    return Net(e, w, params=dict(camp_sizes=[first, N - first], links=links, magnitudes="lognormal" if sized else "one"), node=dict(block=b),
               truth=dict(n_blocks=2, frustration=0.0))


@family("H", "signed_factions", "Several mutually hostile factions", 3, kind="W", order="block", variant_of="H.signed_balanced", domain="social", tags=dict(communities="yes"))
def signed_factions(i, rng, S):
    """Three or more camps, friendly inside and hostile to all others: no cycle has exactly one hostile link."""
    q, inside, sized = [(3, None, False), (5, .7, True), (10, .4, False)][i]
    b = equal_blocks(q)
    e = _random(rng) if inside is None else _planted(b, inside, rng)
    w = np.where(b[e[:, 0]] == b[e[:, 1]], 1., -1.) * (rng.lognormal(0, .8, len(e)) if sized else 1)
    return Net(e, w, params=dict(n_factions=q, share_inside=inside, links="random" if inside is None else "partly within factions", magnitudes="lognormal" if sized else "one"),
               node=dict(block=b), truth=dict(n_blocks=q))


@family("H", "signed_frustrated", "Spin-glass couplings", 5, kind="W", domain="physics", order="position", tags=dict(null_model="partly"))
def signed_frustrated(i, rng, S):
    """Random attractive and repulsive couplings that no assignment of two states can satisfy all at once."""
    graph, law, p = [("4-d lattice 5x5x5x8", "plus or minus one", .5), ("4-d lattice 5x5x5x8", "Gaussian", .5), ("random regular", "Gaussian", .5),
                     ("random", "plus or minus one", .5), ("4-d lattice 4x5x5x10", "plus or minus one", .1)][i]
    e = _torus((5, 5, 5, 8)) if i < 2 else _torus((4, 5, 5, 10)) if i == 4 else _regular(rng) if i == 2 else _random(rng)
    node = {}
    if law == "Gaussian":
        w = rng.normal(size=len(e))
    else:
        w = np.where(rng.random(len(e)) < p, -1., 1.)
        if i == 4:                                                  # hidden by a random relabelling of the two states at every node
            t = rng.choice([-1, 1], N)
            w, node = w * t[e[:, 0]] * t[e[:, 1]], dict(block=(t < 0).astype(int))
    return Net(e, w, params=dict(network=graph, couplings=law, share_broken=p), node=node, truth=dict(dimension=4) if "4-d" in graph else {})


# -- weights and signs from a process ----------------------------------------------------------------------------------

THETA = {.52: 4.8, .45: 33., .35: 80., .2: 164., 0.: 302.}          # concentration at which the 4000th distinct link finds 1000 nodes on average


@family("H", "hollywood", "Edge-exchangeable interaction network", 5, kind="W", size="stop", order="age", tags=dict(growing="yes", heavy_tailed="yes"))
def hollywood(i, rng, S):
    """A stream of two-party interactions: each party is a newcomer, or someone picked by how often they took part before."""
    a = list(THETA)[i]
    for tries in range(1, 4001):
        links, D, n_int, n_self = interactions(a, THETA[a], rng)
        if len(D) == N:                                             # stop at the 4000th distinct link; keep the run if exactly 1000 nodes have appeared
            return Net(np.array(list(links)), np.array(list(links.values()), dtype=float), node=dict(age=np.arange(N)),
                       params=dict(discount=a, concentration=THETA[a], n_interactions=n_int, n_with_oneself=n_self, runs=tries, strength_exponent=1 + a if a else None))
    raise ValueError("no run had exactly 1000 nodes")


def interactions(a, th, rng, m=M, most=200_000):
    """The sequential urn, until m distinct links: next party new with chance (th + a n) / (th + t), else node j with (D_j - a) / (th + t).

    n nodes and t parties so far, D_j appearances of j. Returns link -> count, D, interactions, self-interactions."""
    party, D, links, n_self = [], [], {}, 0
    for _ in range(most // 4096 + 1):
        r = iter(rng.random(4096 * 8).tolist())
        for _ in range(2048):                                       # each pair needs four numbers or slightly more; the rest are spare
            pair = []
            for _ in (0, 1):
                t = len(party)
                if not t or next(r) * (th + t) < th + a * len(D):
                    j = len(D)
                    D.append(0)
                else:
                    while True:                                     # an earlier party at random is j with chance D_j / t; thin it to D_j - a
                        j = party[int(next(r) * t)]
                        if next(r) * D[j] >= a:
                            break
                D[j] += 1
                party.append(j)
                pair.append(j)
            u, v = min(pair), max(pair)
            if u == v:
                n_self += 1
            else:
                links[u, v] = links.get((u, v), 0) + 1
                if len(links) == m:
                    return links, D, len(party) // 2, n_self
    return links, [], len(party) // 2, n_self


@family("H", "balance_dynamics", "Signed links that seek balance", 4, kind="W", order="position", domain="social", tags=dict(adaptive="yes", clustered="yes"))
def balance_dynamics(i, rng, S):
    """Friends and enemies on a fixed network change sides when a triangle is unbalanced; seen at four stages."""
    rule, p, rounds = [("none", None, 0), ("local", 1 / 3, 200), ("constrained", None, 300), ("local", .5, 1000)][i]
    x = rng.random((N, 2))
    x = x[np.lexsort((x[:, 0], np.floor(x[:, 1] * 10)))]
    e = closest_pairs(np.linalg.norm(x[:, None] - x, axis=2))
    s, T = np.where(rng.random(M) < .5, 1, -1), triangle_links(e)
    s, done = triad_dynamics(s, T, rule, p, rounds, rng)
    prod = s[T].prod(1)
    return Net(e, s.astype(float), pos=x, params=dict(rule=rule, p_make_friends=p, rounds=done, n_triangles=len(T), share_balanced_triangles=float((prod > 0).mean()),
                                                     share_friendly=float((s > 0).mean())))


def triangle_links(e):
    """The three link numbers of every triangle."""
    nb = [{} for _ in range(N)]
    for j, (u, v) in enumerate(e.tolist()):
        nb[u][v] = nb[v][u] = j
    return np.array(sorted((j, nb[u][x], nb[v][x]) for j, (u, v) in enumerate(e.tolist()) for x in nb[u] if x in nb[v] and x > max(u, v)))


def triad_dynamics(s, T, rule, p, rounds, rng):
    """Antal, Krapivsky and Redner's rules on given triangles; a round is one attempt per link. Stops early at full balance."""
    s, T, at = s.tolist(), T.tolist(), [[] for _ in range(len(s))]
    for t, x in enumerate(T):
        for j in x:
            at[j].append(t)
    prod = [s[a] * s[b] * s[c] for a, b, c in T]
    m = len(s)
    for done in range(rounds):
        if min(prod) > 0:
            return np.array(s), done
        pick, r, q = rng.integers(m if rule == "constrained" else len(T), size=m).tolist(), rng.random(m).tolist(), rng.random(m).tolist()
        for j, a, b in zip(pick, r, q):
            if rule == "constrained":                               # flip a random link if that leaves fewer unbalanced triangles; toss a coin if as many
                gain = sum(prod[t] for t in at[j])
                if not at[j] or gain > 0 or (gain == 0 and a < .5):
                    continue
            else:                                                   # repair a random unbalanced triangle
                if prod[j] > 0:
                    continue
                neg, pos = [k for k in T[j] if s[k] < 0], [k for k in T[j] if s[k] > 0]
                j = neg[int(b * 3)] if len(neg) == 3 else neg[0] if a < p else pos[int(b * 2)]
            s[j] = -s[j]
            for t in at[j]:
                prod[t] = -prod[t]
    return np.array(s), rounds


FLOOR = 1e-6                                                        # smallest conductance; the largest is 1, or less than 1 in Tero's rule


@family("H", "adaptive_transport", "Channels that grow with their flow", 4, kind="W", order="position", domain="biology", tags=dict(adaptive="yes", spatial="yes", hierarchical="partly"))
def adaptive_transport(i, rng, S):
    """Channels of a fixed mesh widen where much flows and shrink where little does, until a tree or a web of loops remains."""
    demand, g = [("steady", .5), ("steady", 1.5), ("one open sink at a time", .5), ("random pairs of food sites", 1.8)][i]
    x = np.stack(np.unravel_index(np.arange(N), (25, 40))[::-1], 1) + rng.uniform(-.4, .4, (N, 2))
    D = np.linalg.norm(x[:, None] - x, axis=2)
    e = closest_pairs(D)
    L, node = D[e[:, 0], e[:, 1]], {}
    if i < 3:
        root = int(np.argmin(np.linalg.norm(x - [0, 12], axis=1)))
        C, steps = _adapt(e, L, root, g, demand == "steady", rng)
        node = dict(source=(np.arange(N) == root).astype(int))
        pars = dict(cost_exponent=g)
    else:
        food = np.sort(rng.choice(N, 30, replace=False))
        C, steps = _physarum(e, L, food, g, rng)
        node = dict(source=np.isin(np.arange(N), food).astype(int))
        pars = dict(feedback_exponent=g, n_food_sites=30, inflow=5.)
    return Net(e, C, pos=x, node=node, params=dict(demand=demand, **pars, steps=steps, floor=FLOOR, links_above_floor=int((C > 2 * FLOOR).sum())))


def mean_square_flow(e, c, root, steady):
    """Mean Q^2 on each link for conductances per length c and a unit inflow at root: drawn off evenly by all other nodes,
    or by one of them at a time, averaged over which one."""
    u, v = e.T
    K = np.zeros((N, N))
    K[u, v] = K[v, u] = -c
    np.fill_diagonal(K, -K.sum(1))
    keep = np.delete(np.arange(N), root)
    K = K[np.ix_(keep, keep)]
    if steady:
        q = np.zeros(N)
        q[keep] = solve(K, np.full(N - 1, 1 / (N - 1)), assume_a="pos")
        return (c * (q[u] - q[v])) ** 2
    G = np.zeros((N, N))
    G[np.ix_(keep, keep)] = np.linalg.inv(K)
    return c ** 2 * ((G[u] - G[v]) ** 2).sum(1) / (N - 1)           # pressure difference on each link for a unit drawn off at each node


def _adapt(e, L, root, g, steady, rng, most=200):
    """Steady state of dC/dt = (Q^2 / C^(g+1) - nu) C, that is C ~ <Q^2>^(1/(g+1)), by damped iteration."""
    C = rng.uniform(.9, 1.1, len(e))
    for step in range(1, most + 1):
        new = mean_square_flow(e, C / L, root, steady) ** (1 / (g + 1))
        new = np.maximum(new / new.max(), FLOOR)
        change = np.abs(np.log(new / C)).max()
        C = np.sqrt(C * new)
        if change < .01:
            break
    return C, step


def _physarum(e, L, food, g, rng, inflow=5., dt=.05, steps=1500):
    """Tero's rule dD/dt = |Q|^g / (1 + |Q|^g) - D, with a new random pair of food sites as source and sink in every step."""
    from scipy.sparse.linalg import splu
    u, v = e.T
    C = rng.uniform(.5, 1, len(e))
    for _ in range(steps):
        a, b = rng.choice(food, 2, replace=False)
        c = C / L
        K = sp.csc_array((np.r_[-c, -c, c, c], (np.r_[u, v, u, v], np.r_[v, u, u, v])), shape=(N, N)) + sp.csc_array(([c.max()], ([b], [b])), shape=(N, N))
        rhs = np.zeros(N)
        rhs[a], rhs[b] = inflow, -inflow                            # the extra diagonal entry only fixes the pressure of the sink at zero
        q = splu(sp.csc_matrix(K)).solve(rhs)
        Q = np.abs(c * (q[u] - q[v])) ** g
        C = np.maximum(C + dt * (Q / (1 + Q) - C), FLOOR)
    return C, steps
