"""Class C: spatial and geometric networks. Nodes have places, and links prefer to be short, or have to be."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import betainc, gamma as gamma_fn, ndtri

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, exact_edges, pareto, radius_for_degree, radius_graph, until_matched

# -- places ------------------------------------------------------------------------------------------------------------


def curve_order(x: np.ndarray, bits: int = 8) -> np.ndarray:
    """Order of points along a Hilbert curve through their bounding box, any dimension (Skilling's transform)."""
    span = np.ptp(x, axis=0).max()
    X = np.minimum(((x - x.min(0)) / span * 2 ** bits).astype(np.int64), 2 ** bits - 1).T.copy()
    q = 1 << (bits - 1)
    while q > 1:
        for j, a in enumerate(X):                                    # flip or swap the lower bits with the first coordinate
            hit = (a & q) > 0
            t = (X[0] ^ a) & (q - 1)
            X[0] ^= np.where(hit, q - 1, t)
            if j:
                a ^= np.where(hit, 0, t)
        q >>= 1
    for j in range(1, len(X)):
        X[j] ^= X[j - 1]
    t, q = np.zeros(X.shape[1], np.int64), 1 << (bits - 1)
    while q > 1:
        t ^= np.where(X[-1] & q, q - 1, 0)
        q >>= 1
    X ^= t
    keys = [(a >> b) & 1 for b in range(bits - 1, -1, -1) for a in X]
    return np.lexsort(keys[::-1])


def on_curve(x: np.ndarray) -> np.ndarray:
    return x[curve_order(x)]


def square(rng, n: int = N, sides=(1.0, 1.0)) -> np.ndarray:
    """Uniform points in a box, in Hilbert-curve order."""
    return on_curve(rng.random((n, len(sides))) * np.asarray(sides, float))


def clusters(rng, parents: int, spread: float, d: int = 2, background: float = 0.0) -> np.ndarray:
    """Points scattered normally around random centres in the unit torus, plus a share of uniform background points."""
    c = rng.random((parents, d))
    x = (c[rng.integers(parents, size=N)] + rng.normal(0, spread, (N, d))) % 1
    return on_curve(np.where(rng.random(N)[:, None] < background, rng.random((N, d)), x))


def shaken_lattice(rng, jitter: float) -> np.ndarray:
    """A 40 x 25 square lattice of spacing 1/25 with every point displaced: evenly spread, hyperuniform points."""
    g = np.stack(np.meshgrid(np.arange(40), np.arange(25), indexing="ij"), -1).reshape(-1, 2) + .5
    return on_curve((g + rng.normal(0, jitter, g.shape)) % [40, 25] / 25)


def separations(x: np.ndarray, box=None) -> np.ndarray:
    """All coordinate differences x[v] - x[u], shortest way round if ``box`` gives the sides of a periodic domain."""
    d = x[None] - x[:, None]
    return d if box is None else d - np.asarray(box) * np.round(d / np.asarray(box))


def distances(x: np.ndarray, box=None) -> np.ndarray:
    return np.sqrt((separations(x, box) ** 2).sum(-1))


def places(x: np.ndarray) -> dict:
    """Where to keep coordinates: ``pos`` can hold two or three dimensions, more go into the node table."""
    return dict(pos=x) if x.shape[1] <= 3 else dict(node={f"x{j}": x[:, j] for j in range(x.shape[1])})


def ball_volume(d: int) -> float:
    return math.pi ** (d / 2) / gamma_fn(d / 2 + 1)


def rgg_clustering(d: int) -> float:
    """Clustering of a random geometric graph in d dimensions without boundaries: mean overlap of two unit balls."""
    r = (np.arange(4000) + .5) / 4000
    return float((d * r ** (d - 1) * betainc((d + 1) / 2, .5, 1 - r ** 2 / 4)).mean())


def smallest_arcs(D: np.ndarray, m: int = M) -> np.ndarray:
    """The m ordered pairs (u, v) with the smallest D[u, v]."""
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    k = np.argpartition(D.ravel(), m - 1)[:m]
    return np.stack([k // N, k % N], 1)


def upper(draw) -> np.ndarray:
    """A symmetric matrix of independent draws, one per pair."""
    a = np.triu(draw((N, N)), 1)
    return a + a.T


# -- hard and soft discs -----------------------------------------------------------------------------------------------


@family("C", "rgg", "Random geometric graph", 3, order="position", tags=dict(spatial="yes", clustered="yes"))
def rgg(i, rng, S):
    """Points scattered at random in a rectangle; two are linked if they are closer than a radius."""
    aspect = [1, 6, 30][i]
    x = square(rng) if aspect == 1 else rng.random((N, 2)) * [aspect, 1]
    x = x if aspect == 1 else x[np.argsort(x[:, 0])]
    r = radius_for_degree(x, 2 * M / N)
    return Net(radius_graph(x, r), params=dict(aspect_ratio=aspect, radius=r), truth=dict(dimension=2), pos=x)


def _uniform(rng, sides):
    return rng.random((N, 2)) * sides


def _surface(name, rng):
    """(distance matrix, drawing coordinates, sort key) for points spread evenly over the named surface."""
    if name == "sphere":
        x = rng.normal(size=(N, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return distances(x), x, x[:, 2]
    if name == "annulus":
        a, r = rng.random(N) * 2 * np.pi, np.sqrt(rng.uniform(.7 ** 2, 1, N))
        x = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        return distances(x), x, a
    if name == "two rooms":                                          # 1 x 1 rooms joined by a corridor 0.8 long and 0.12 wide
        x = np.empty((0, 2))
        while len(x) < N:
            p = rng.random((4 * N, 2)) * [2.8, 1]
            x = np.concatenate([x, p[(p[:, 0] < 1) | (p[:, 0] > 1.8) | (np.abs(p[:, 1] - .5) < .06)]])
        return distances(x[:N]), x[:N], x[:N, 0]
    if name == "nine holes":
        c, x = (np.arange(3) + .5) / 3, np.empty((0, 2))
        while len(x) < N:
            p = rng.random((4 * N, 2))
            hole = np.hypot(p[:, 0, None] - c[np.clip((p[:, 0] * 3).astype(int), 0, 2)][:, None],
                            p[:, 1, None] - c[np.clip((p[:, 1] * 3).astype(int), 0, 2)][:, None])[:, 0] < .12
            x = np.concatenate([x, p[~hole]])
        x = on_curve(x[:N])
        return distances(x), x, np.arange(N)
    sides = dict(torus=(2.5, 1), mobius=(6, 1), klein=(2.5, 1))[name]
    x = _uniform(rng, sides)
    s, t = 2 * np.pi * x[:, 0] / sides[0], x[:, 1]
    images = []
    for turns in (-1, 0, 1):                                         # going once round flips the strip, except on the torus
        y = np.stack([x[:, 0] + turns * sides[0], 1 - t if turns and name != "torus" else t], 1)
        for up in ((0,) if name == "mobius" else (-1, 0, 1)):
            images.append(np.sqrt(((x[:, None] - (y + [0, up])[None]) ** 2).sum(-1)))
    D = np.min(images, axis=0)
    if name == "torus":
        a = 2 * np.pi * t
        pos = np.stack([(2.5 + np.cos(a)) * np.cos(s), (2.5 + np.cos(a)) * np.sin(s), np.sin(a)], 1)
    elif name == "mobius":
        w = t - .5
        pos = np.stack([(1 + w * np.cos(s / 2)) * np.cos(s), (1 + w * np.cos(s / 2)) * np.sin(s), w * np.sin(s / 2)], 1)
    else:                                                            # figure-of-eight immersion; t = 1/2 is the centre line of the flip
        a = 2 * np.pi * (t - .5)
        q = np.cos(s / 2) * np.sin(a) - np.sin(s / 2) * np.sin(2 * a)
        pos = np.stack([(2.5 + q) * np.cos(s), (2.5 + q) * np.sin(s), np.sin(s / 2) * np.sin(a) + np.cos(s / 2) * np.sin(2 * a)], 1)
    return D, pos, x[:, 0]


# holes: number of independent closed loops on the surface that cannot be shrunk to a point (first Betti number, mod 2)
SURFACES = {"sphere": 0, "torus": 2, "annulus": 1, "mobius": 1, "klein": 2, "two rooms": 0, "nine holes": 9}


@family("C", "rgg_surface", "Random geometric graph on closed and holed surfaces", 7, order="position", variant_of="C.rgg",
        tags=dict(spatial="yes", clustered="yes"))
def rgg_surface(i, rng, S):
    """Points spread evenly over a surface, linked if they are close along it: only the surface's shape changes."""
    name = list(SURFACES)[i]
    D, pos, key = _surface(name, rng)
    o = np.argsort(key, kind="stable")
    return Net(closest_pairs(D[np.ix_(o, o)]), params=dict(surface=name), pos=pos[o],
               truth=dict(holes=SURFACES[name], dimension=2, **(dict(expected_clustering=rgg_clustering(2)) if name in ("sphere", "torus", "klein") else {})))


@family("C", "rgg_dimension", "Random geometric graph in d dimensions", 8, order="position", variant_of="C.rgg",
        tags=dict(spatial="yes", clustered="partly"))
def rgg_dimension(i, rng, S):
    """Points in a d-dimensional cube, linked if closer than a radius; opposite faces are joined in every other network."""
    d, wrap = [(3, True), (3, False), (4, True), (6, False), (7, True), (10, False), (14, True), (20, False)][i]
    x = square(rng, sides=(1,) * d)
    D = distances(x, 1.0 if wrap else None)
    return Net(closest_pairs(D), params=dict(d=d, periodic=wrap), **places(x),
               truth=dict(dimension=d, **(dict(expected_clustering=rgg_clustering(d)) if wrap and d <= 4 else {})))


def _uneven(name, rng):
    if name == "even":
        return shaken_lattice(rng, .25)
    if name == "gradient":                                           # density falls linearly from left to right, to a fifth
        u = rng.random(N)
        return on_curve(np.stack([(1 - np.sqrt(1 - .96 * u)) / .8, rng.random(N)], 1))
    if name == "many clusters":
        return clusters(rng, 60, .05, background=.4)
    if name == "few clusters":
        return clusters(rng, 6, .06, background=.75)
    if name == "old town":                                           # a central square three times as dense as the rest
        x = rng.random((N, 2))
        return on_curve(np.where(rng.random(N)[:, None] < .16, .5 + (x - .5) * math.sqrt(.1), x))
    if name == "city":                                               # density falls as r^-1/2 from the centre of a disc
        r, a = rng.random(N) ** (1 / 1.5), 2 * np.pi * rng.random(N)
        return on_curve(np.stack([r * np.cos(a), r * np.sin(a)], 1))
    a, c = 2 * np.pi * rng.random(N), rng.random(N)                  # filaments: points strewn along random line segments
    ends = rng.random((14, 2, 2))
    j = rng.integers(14, size=N)
    return on_curve(ends[j, 0] * c[:, None] + ends[j, 1] * (1 - c[:, None]) + .012 * np.stack([np.cos(a), np.sin(a)], 1))


PATTERNS = ["even", "gradient", "city", "old town", "many clusters", "few clusters"]


@family("C", "rgg_inhomogeneous", "Random geometric graph with clustered points", 6, order="position", variant_of="C.rgg",
        tags=dict(spatial="yes", clustered="yes", communities="partly"))
def rgg_inhomogeneous(i, rng, S):
    """Points spread unevenly: crowded places give many links, empty ones few. From more even than chance to clumped."""
    x = _uneven(PATTERNS[i], rng)
    r = radius_for_degree(x, 2 * M / N)
    return Net(radius_graph(x, r), params=dict(pattern=PATTERNS[i], radius=r), truth=dict(dimension=2), pos=x)


SOFT = ["quasi unit disc", "Rayleigh", "log-normal", "stretched", "soft disc", "annulus"]


@family("C", "soft_rgg", "Soft random geometric graph", 6, order="position", tags=dict(spatial="yes", clustered="partly"))
def soft_rgg(i, rng, S):
    """The chance of a link depends on distance through one of six connection functions, sharp to fuzzy."""
    x = square(rng)
    D, U = distances(x), upper(rng.random)
    with np.errstate(divide="ignore", invalid="ignore"):             # D / reach < scale is the event U < H(D / scale)
        name = SOFT[i]
        if name == "quasi unit disc":
            e, p = closest_pairs(D / (1 - .7 * U)), dict(inner_share=.3)
        elif name == "Rayleigh":
            e, p = closest_pairs(D / (-np.log(U)) ** .5), dict(eta=2)
        elif name == "log-normal":
            e, p = closest_pairs(np.log10(D) + 8 / 30 * upper(rng.standard_normal)), dict(eta=3, sigma_dB=8)
        elif name == "stretched":
            e, p = closest_pairs(D / (-np.log(U)) ** 2.5), dict(eta=.4)
        elif name == "soft disc":
            e, p = closest_pairs(np.where(U < .15, D, np.inf)), dict(a=.15)
        else:
            d = np.sort(D[np.triu_indices(N, 1)])
            lo, hi = 0.0, 1.0
            for _ in range(60):
                r = (lo + hi) / 2
                lo, hi = (r, hi) if np.diff(np.searchsorted(d, [.85 * r, r]))[0] < M else (lo, r)
            e, p = np.argwhere(np.triu((D >= .85 * hi) & (D < hi), 1)), dict(inner_share=.85, radius=hi)
    return Net(e, params=dict(connection=name, **p), pos=x)


@family("C", "waxman", "Waxman graph", 3, order="position", variant_of="C.soft_rgg", tags=dict(spatial="yes"), domain="technology")
def waxman(i, rng, S):
    """The chance of a link falls exponentially with distance: from mostly local links to links of every length."""
    beta = [1.0, .2, .03][i]
    x = square(rng)
    D, U, L = distances(x), upper(rng.random), math.sqrt(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        need = np.where(U < beta, D / (L * np.log(beta / U)), np.inf)  # the smallest alpha at which this pair is linked
    np.fill_diagonal(need, np.inf)
    e = closest_pairs(need)
    return Net(e, params=dict(beta=beta, alpha=float(need[e[:, 0], e[:, 1]].max())), pos=x)


@family("C", "hyperbolic", "Hyperbolic random graph", 8, order="position", tags=dict(spatial="yes", clustered="yes", heavy_tailed="yes", hierarchical="partly"))
def hyperbolic(i, rng, S):
    """Points in a disc of the hyperbolic plane, linked if close: hubs near the centre, clustering by angle."""
    g, T = S.draw("gamma", 2.1, 3.5, order="i"), [0, .6, .2, .8, 0, .5, .15, .7][i]
    a = (g - 1) / 2
    th, u, noise = np.sort(rng.random(N)) * 2 * np.pi, rng.random(N), upper(lambda size: rng.logistic(size=size))
    dth = np.pi - np.abs(np.pi - np.abs(th[:, None] - th[None]))

    def build(R):
        r = np.arccosh(1 + u * (math.cosh(a * R) - 1)) / a
        c = np.cosh(r[:, None] - r[None]) + np.outer(np.sinh(r), np.sinh(r)) * (1 - np.cos(dth))
        return r, np.triu(np.arccosh(np.maximum(c, 1)) + 2 * T * noise < R, 1)

    lo, hi = 2.0, 40.0
    for _ in range(45):
        R = (lo + hi) / 2
        r, A = build(R)
        if A.sum() == M:
            break
        lo, hi = (R, hi) if A.sum() > M else (lo, R)
    return Net(np.argwhere(A), params=dict(gamma=g, T=T, R=R), node=dict(r=r, angle=th), pos=np.stack([r * np.cos(th), r * np.sin(th)], 1) / R,
               truth=dict(degree_exponent=g, temperature=T, curvature=-1.0))


@family("C", "gravity", "Gravity-model network", 6, kind="W", order="position", tags=dict(spatial="yes", heavy_tailed="partly"), domain="transport")
def gravity(i, rng, S):
    """Trips between towns, more between large ones and fewer between distant ones; weight is the number of trips."""
    law, c = [("power", 1.5), ("power", 2.0), ("power", 3.0), ("exponential", .12), ("exponential", .07), ("exponential", .04)][i]
    s = S.draw("sigma", .6, 1.2)
    x, P = square(rng), rng.lognormal(0, s, N)
    D = distances(x)
    np.fill_diagonal(D, np.inf)
    q = np.outer(P, P) * (D ** -c if law == "power" else np.exp(-D / c))
    u, v = np.triu_indices(N, 1)
    first = rng.exponential(size=len(u)) / q[u, v]                   # trips are Poisson in time: when does each pair get its first?
    k = np.argsort(first)[:M]
    stop = first[k[-1]]                                              # stop at the first trip of the 4000th pair
    w = 1 + rng.poisson(q[u[k], v[k]] * (stop - first[k]))
    return Net(np.stack([u[k], v[k]], 1), w.astype(float), params={"deterrence": law, "exponent" if law == "power" else "range": c, "sigma": s},
               node=dict(population=P), pos=x)


# -- proximity graphs --------------------------------------------------------------------------------------------------


def neighbours(x, K, box=None):
    """Indices of the K nearest points of each point, and their relative positions."""
    p = x if box is None else x % box
    nb = cKDTree(p, boxsize=box).query(p, K + 1)[1]
    nb = np.stack([row[row != j][:K] for j, row in enumerate(nb)])
    V = x[nb] - x[:, None]
    return nb, V if box is None else V - box * np.round(V / box)


def gabriel_edges(x, k, box=None, K=120):
    """Pairs whose diameter ball holds at most k other points. K near neighbours are enough: see the test."""
    nb, V = neighbours(x, K, box)
    G = np.einsum("nad,nbd->nab", V, V)
    inside = (np.einsum("naa->na", G)[:, :, None] < G * (1 - 1e-12)).sum(1)   # |z|^2 < z.q: z sees the pair at more than 90 degrees
    u, j = np.nonzero(inside <= k)
    e = np.stack([u, nb[u, j]], 1)
    return e[e[:, 0] < e[:, 1]]


@family("C", "gabriel", "Gabriel graphs with mean degree 8", 6, order="position", tags=dict(spatial="yes", clustered="partly"))
def gabriel(i, rng, S):
    """Two points are linked if the ball between them is empty (3-D), or holds at most one other point (2-D)."""
    k, sides, kind = [(0, (1, 1, 1), "random"), (0, (5, .5, .5), "random"), (1, (1, 1), "random"), (1, (5, .3), "random"),
                      (1, (1, 1), "clustered"), (1, (1.6, 1), "near-lattice")][i]
    d, box = len(sides), np.array(sides, float)

    def make():
        if kind == "clustered":
            x = clusters(rng, 6, .13)
        elif kind == "near-lattice":
            x = shaken_lattice(rng, .04)
        else:
            x = square(rng, sides=sides)
            x = x[np.argsort(x[:, 0])] if sides[0] == 5 else x
        return gabriel_edges(x, k, box), x

    e, x = until_matched(make, tol=.0025)
    return Net(e, params=dict(d=d, k=k, points=kind, sides=list(sides), periodic=True), pos=x,
               truth=dict(dimension=d, **(dict(expected_mean_degree=2 ** d * (k + 1)) if kind == "random" else {})))


@family("C", "beta_skeleton", "Beta-skeleton with a generous beta", 3, order="position", variant_of="C.gabriel", tags=dict(spatial="yes", clustered="partly"))
def beta_skeleton(i, rng, S):
    """Two points are linked if no third point sees them at too wide an angle, that is if a lens between them is empty."""
    kind = ["random", "clustered", "even"][i]
    x = {"random": lambda: square(rng), "clustered": lambda: clusters(rng, 6, .07), "even": lambda: shaken_lattice(rng, .2)}[kind]()
    K = 150
    nb, V = neighbours(x, K)
    crit = np.full((N, N), -1.0)
    for u in range(N):                                               # sin of the widest angle at which any point sees the pair
        W = V[u][:, None] - V[u][None]                               # W[q, z] = q - z
        dot = -(W * V[u][None]).sum(-1)                              # (u - z).(q - z)
        nz, nq = np.linalg.norm(V[u], axis=1), np.linalg.norm(W, axis=-1)
        np.fill_diagonal(nq, 1), np.fill_diagonal(dot, 0)
        c = np.minimum((dot / (nz * nq)).min(1), 0)
        crit[u, nb[u]] = np.sqrt(1 - c * c) - 1e-6 * nz              # the tiny distance term only breaks ties among pairs seen at under 90 degrees
    crit = np.minimum(crit, crit.T)
    e = closest_pairs(-crit)
    return Net(e, params=dict(beta=float(crit[e[:, 0], e[:, 1]].min()), points=kind), pos=x, truth=dict(dimension=2))


@family("C", "knn", "k-nearest-neighbour graph", 8, kind="D", order="position", tags=dict(spatial="yes", clustered="yes"),
        arrow="from a point to one of its four nearest points")
def knn(i, rng, S):
    """Every point sends an arrow to each of its four nearest points, in 2 to 30 dimensions and for several point patterns."""
    d, kind = [(2, "random"), (2, "clustered"), (2, "filaments"), (3, "random"), (5, "random"), (10, "random"), (10, "gaussian"), (30, "gaussian")][i]
    if kind == "clustered":
        x = clusters(rng, 25, .05)
    elif kind == "filaments":
        x = _uneven("filaments", rng)
    else:
        x = square(rng, sides=(1,) * d) if kind == "random" else on_curve(rng.normal(size=(N, d)))
    nb = neighbours(x, 4)[0]
    return Net(np.stack([np.repeat(np.arange(N), 4), nb.ravel()], 1), directed=True, params=dict(k=4, d=d, points=kind),
               truth=dict(dimension=d), **places(x))


@family("C", "yao", "Yao graph (nearest neighbour in each sector)", 4, kind="D", order="position", tags=dict(spatial="yes"),
        arrow="from a point to the nearest point in one of its four sectors", domain="technology")
def yao(i, rng, S):
    """Space around each point is cut into four equal sectors; the point sends an arrow to the nearest point in each."""
    kind, d = [("random", 2), ("clustered", 2), ("near-lattice", 2), ("random", 3)][i]
    x = {"random": lambda: square(rng, sides=(1,) * d), "clustered": lambda: clusters(rng, 12, .04), "near-lattice": lambda: shaken_lattice(rng, .12)}[kind]()
    box = np.array([1.6, 1]) if kind == "near-lattice" else np.ones(d)
    sep = separations(x, box)
    axes = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) if d == 2 else np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    sector, D = (sep @ axes.T).argmax(-1), distances(x, box)
    np.fill_diagonal(D, np.inf)
    to = np.stack([np.where(sector == s, D, np.inf).argmin(1) for s in range(4)], 1)
    return Net(np.stack([np.repeat(np.arange(N), 4), to.ravel()], 1), directed=True, params=dict(sectors=4, d=d, points=kind, periodic=True), pos=x, truth=dict(dimension=d))


# -- growth and design under a distance cost ---------------------------------------------------------------------------


def seeded(rng):
    """Points in Hilbert order, and an order of arrival that starts with the nine points nearest to a random one."""
    x = square(rng)
    first = np.argsort(np.linalg.norm(x - x[rng.integers(N)], axis=1), kind="stable")[:9]
    return x, np.r_[first, rng.permutation(np.setdiff1d(np.arange(N), first))]


def grow_in_space(x, arrival, choose):
    """Nine linked nodes, then each arrival makes four links; ``choose(d, k, new)`` scores the nodes present (largest win)."""
    p, k, E = x[arrival], np.zeros(N), [(a, b) for a in range(9) for b in range(a)]
    k[:9] = 8
    for t in range(9, N):
        to = np.argpartition(-choose(np.linalg.norm(p[:t] - p[t], axis=1), k[:t], t), 3)[:4]
        k[to] += 1
        k[t] = 4
        E += [(t, int(j)) for j in to]
        yield t, to
    yield E


@family("C", "spatial_pa", "Preferential attachment with a distance cost", 6, size="stop", order="position",
        tags=dict(growing="yes", spatial="yes", heavy_tailed="partly"), domain="transport")
def spatial_pa(i, rng, S):
    """New nodes prefer well-connected nodes, but only within a certain range: from local networks to free-ranging hubs."""
    rc = [.008, .018, .04, .08, .15, .5][i]
    x, arrival = seeded(rng)
    *_, E = grow_in_space(x, arrival, lambda d, k, t: np.log(k + 1) - d / rc + rng.gumbel(size=t))   # four draws without replacement
    age = np.empty(N, int)
    age[arrival] = np.arange(N)
    return Net(arrival[np.array(E)], params=dict(range=rc, points_in_range=math.pi * rc ** 2 * N), node=dict(age=age), pos=x)


@family("C", "fkp", "Heuristically optimised trade-offs", 6, size="stop", order="position",
        tags=dict(growing="yes", spatial="yes", heavy_tailed="partly", hierarchical="partly"), domain="technology")
def fkp(i, rng, S):
    """Each new node links to the four nodes with the best balance of being near and being few steps from the root."""
    alpha = [.7, 5, 12, 25, 50, 120][i]
    x, arrival = seeded(rng)
    h, nb, E = np.full(N, N), [[] for _ in range(N)], None
    h[0], h[1:9] = 0, 1
    for a in range(9):
        nb[a] = [b for b in range(9) if b != a]
    for step in grow_in_space(x, arrival, lambda d, k, t: -(alpha * d + h[:t])):
        if isinstance(step, list):
            E = step
            break
        t, to = step
        h[t] = h[to].min() + 1
        nb[t] = to.tolist()
        for j in nb[t]:
            nb[j].append(t)
        queue = [t]                                                  # a new node can be a short cut for older ones
        while queue:
            a = queue.pop(0)
            for b in nb[a]:
                if h[b] > h[a] + 1:
                    h[b] = h[a] + 1
                    queue.append(b)
    age, steps = np.empty(N, int), np.empty(N, int)
    age[arrival], steps[arrival] = np.arange(N), h
    return Net(arrival[np.array(E)], params=dict(alpha=alpha), node=dict(age=age, steps_to_root=steps), pos=x)


WORD = np.zeros((N, 16), np.uint64)
WORD[np.arange(N), np.arange(N) // 64] = np.uint64(1) << (np.arange(N) % 64).astype(np.uint64)


def mean_legs(u, v) -> float:
    """Mean number of links on the shortest route between two nodes; pairs with no route count as 50."""
    s, t = np.r_[u, v, np.arange(N)], np.r_[v, u, np.arange(N)]
    nb, start = t[np.argsort(s, kind="stable")], np.r_[0, np.cumsum(np.bincount(s, minlength=N))[:-1]]
    R, seen, total, legs = WORD, N, 0, 0
    while seen < N * N:
        R = np.bitwise_or.reduceat(R[nb], start, axis=0)             # one bit per source: who has been reached after one more leg
        c, legs = int(np.bitwise_count(R).sum()), legs + 1
        if c == seen:
            total += 50 * (N * N - c)
            break
        total, seen = total + legs * (c - seen), c
    return total / (N * (N - 1))


def hub_design(x, D, h, centre):
    """A start for the search: h spread-out hubs, linked all to all or only to the most central one; every node linked to
    its nearest hub; the rest of the links as short as possible."""
    if h == 0:
        return closest_pairs(D)
    c = x[np.linspace(0, N - 1, 2 * h + 1).astype(int)[1::2]]
    for _ in range(30):                                              # k-means, started from points spaced along the curve
        lab = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        c = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(h)])
    hub = np.unique(((x[:, None] - c[None]) ** 2).sum(-1).argmin(0))
    B = D.copy()
    to = hub[[((x[hub] - .5) ** 2).sum(1).argmin()]] if centre else hub
    B[np.ix_(hub, to)] -= 100
    B[np.ix_(to, hub)] = B[np.ix_(hub, to)].T
    near = hub[D[:, hub].argmin(1)]
    B[np.arange(N), near] -= 100
    B[near, np.arange(N)] = B[np.arange(N), near]
    return closest_pairs(B)


@family("C", "optimal_distribution", "Optimal spatial distribution network", 4, order="position",
        tags=dict(spatial="yes", heavy_tailed="partly", hierarchical="partly"), domain="transport")
def optimal_distribution(i, rng, S):
    """4000 links laid out to minimise total length plus the cost of travel, counted in legs: one hub, several, or none."""
    price = [.002, .008, .05, .5][i]                                 # cost of a unit of link length relative to one leg of the average trip
    x = square(rng)
    D = distances(x)
    near = np.argsort(D, 1)[:, 1:30]
    cost = lambda e: price * D[e[:, 0], e[:, 1]].sum() + mean_legs(e[:, 0], e[:, 1])
    designs = [(h, False) for h in (0, 1, 2, 3, 5, 8, 12, 18, 27)] + [(h, True) for h in (5, 8, 12, 18, 27, 40, 60, 90)]
    starts = [np.sort(hub_design(x, D, *g), 1) for g in designs]
    costs = [cost(s) for s in starts]
    best = int(np.argmin(costs))
    C, e, batch = costs[best], starts[best], 32.0
    have = set((e[:, 0] * N + e[:, 1]).tolist())
    for _ in range(3500):                                            # local search: move a few links at a time, keep what lowers the cost
        m = max(1, int(batch))
        j = rng.choice(M, m, replace=False)
        a = np.where(rng.random(m) < .7, e[j, rng.integers(2, size=m)], rng.integers(N, size=m))
        b = np.where(rng.random(m) < .5, e[rng.integers(M, size=m), rng.integers(2, size=m)], near[a, rng.integers(29, size=m)])
        new = np.sort(np.stack([a, b], 1), 1)
        key = new[:, 0] * N + new[:, 1]
        ok = (a != b) & np.array([z not in have for z in key.tolist()])
        ok[np.setdiff1d(np.arange(m), np.unique(key, return_index=True)[1])] = False
        if not ok.any():
            continue
        f = e.copy()
        f[j[ok]] = new[ok]
        c = cost(f)
        if c < C:
            have -= set((e[j[ok], 0] * N + e[j[ok], 1]).tolist())
            have |= set(key[ok].tolist())
            e, C, batch = f, c, min(batch * 1.3, 128)
        else:
            batch = max(1, batch * .93)
    return Net(e, params=dict(length_price=price, hubs_at_start=designs[best][0], linked_through_centre=designs[best][1], cost_at_start=costs[best], final_cost=C), pos=x)


# -- ranges, shapes and contacts ---------------------------------------------------------------------------------------


@family("C", "range_directed", "Directed random geometric graph", 6, kind="D", order="position",
        tags=dict(spatial="yes", clustered="yes", heavy_tailed="yes"), arrow="from a point to one whose circle it lies in", domain="information")
def range_directed(i, rng, S):
    """Every point has a circle of its own, with power-law radii, and receives an arrow from each point inside it."""
    g, d = S.draw("gamma_in", 2.1, 3.3, order="i"), [2, 2, 3, 2, 3, 2][i]
    a = d * (g - 1) + 1                                              # exponent of the radii
    x, u = square(rng, sides=(1,) * d), rng.random(N)
    D = distances(x, 1.0)

    def radii(r0):                                                   # density r^-a between r0 and 1/2
        top = (2 * r0) ** (a - 1)
        return r0 * (1 - u * (1 - top)) ** (-1 / (a - 1))

    np.fill_diagonal(D, np.inf)
    lo, hi = 1e-4, .49
    for _ in range(60):
        r0 = (lo + hi) / 2
        lo, hi = (r0, hi) if (D <= radii(r0)[None]).sum() < M else (lo, r0)
    r = radii(hi)
    return Net(np.argwhere(D <= r[None]), directed=True, params=dict(d=d, radius_exponent=a, smallest_radius=hi, periodic=True), node=dict(radius=r), pos=x,
               truth=dict(degree_exponent_in=g, dimension=d))


@family("C", "spatial_scale_free", "Scale-free percolation in space", 5, size="factor", order="position", tags=dict(spatial="yes", heavy_tailed="yes"))
def spatial_scale_free(i, rng, S):
    """Lattice sites with random weights; heavy sites and close sites are more likely to be linked, whatever the distance."""
    d, alpha, g = [(1, 1.3, 2.3), (2, 2.6, 2.3), (1, 2.5, 2.8), (2, 5.0, 2.8), (2, 3.0, 3.6)][i]
    tau = 1 + d * (g - 1) / alpha
    W = pareto(tau, rng)
    if d == 1:
        t = 2 * np.pi * np.arange(N) / N
        D, pos = distances(np.arange(N)[:, None], N), np.stack([np.cos(t), np.sin(t)], 1)
    else:
        pos = np.stack(np.divmod(np.arange(N), 25), 1).astype(float)
        pos = on_curve(pos)
        D = distances(pos)
    np.fill_diagonal(D, np.inf)
    rate = np.outer(W, W) / D ** alpha                               # exponential clocks at these rates: linked by time lambda with 1 - exp(-lambda rate)
    return Net(exact_edges(rate, rng), params=dict(d=d, alpha=alpha, tau=tau), node=dict(weight=W), pos=pos, truth=dict(degree_exponent=g, dimension=d))


@family("C", "line_of_sight", "Line-of-sight network", 4, order="position", tags=dict(spatial="yes", clustered="yes"), domain="technology")
def line_of_sight(i, rng, S):
    """Points on random crossings of a street grid see each other along streets and avenues, up to a fixed distance."""
    reach, a, b = [(3, 30, 50), (8, 50, 80), (20, 100, 100), (50, 156, 160)][i]

    def make():
        p = np.stack(np.divmod(np.sort(rng.choice(a * b, N, replace=False)), b), 1)
        s = np.abs(separations(p, (a, b)))
        return np.argwhere(np.triu((s.min(-1) == 0) & (s.max(-1) <= reach), 1)), p

    e, p = until_matched(make, tol=0, tries=3000)
    return Net(e, params=dict(reach=reach, streets=a, avenues=b, occupied=N / (a * b), periodic=True), pos=p[:, ::-1].astype(float),
               truth=dict(expected_clustering=1.5 * (reach - 1) / (4 * reach - 1)))


def _discs_meet(x, z, size):
    """For each pair of thin discs in space (centre x, normal z, relative radius), the scale at which they first touch."""
    u, v = np.triu_indices(N, 1)
    far = np.linalg.norm(x[u] - x[v], axis=1) / (size[u] + size[v])
    k = np.flatnonzero(far < .5)                                     # no pair can touch below this scale, and .5 is far more than needed
    a, b = u[k], v[k]
    line = np.cross(z[a], z[b])                                      # the two planes meet along this line
    sine = np.linalg.norm(line, axis=1)
    sep = x[b] - x[a]
    gap = np.abs((sep * line).sum(1)) / sine                         # distance between the centres, measured along the line
    off_a, off_b = np.abs((sep * z[b]).sum(1)) / sine, np.abs((sep * z[a]).sum(1)) / sine
    lo, hi = far[k], np.full(len(k), 1e3)
    for _ in range(50):                                              # each disc cuts the line in a chord: do the chords overlap?
        s = (lo + hi) / 2
        ca, cb = s * size[a], s * size[b]
        meet = (ca >= off_a) & (cb >= off_b) & (np.sqrt(np.maximum(ca ** 2 - off_a ** 2, 0)) + np.sqrt(np.maximum(cb ** 2 - off_b ** 2, 0)) >= gap)
        lo, hi = np.where(meet, lo, s), np.where(meet, s, hi)
    S = np.full((N, N), np.inf)
    S[a, b] = hi
    return S


SHAPES = ["sticks", "crossed sticks", "uneven sticks", "discs", "boxes", "rings", "discs in rock"]


@family("C", "shape_intersection", "Intersection graph of random shapes", 7, order="position", tags=dict(spatial="yes", clustered="partly"), domain="physics")
def shape_intersection(i, rng, S):
    """Shapes thrown at random; two are linked if they touch. Sticks, discs, boxes, rings, and thin discs in three dimensions."""
    name = SHAPES[i]
    x, size, more, p = square(rng), np.ones(N), {}, {}
    if name in ("sticks", "crossed sticks", "uneven sticks"):
        angle = rng.random(N) * np.pi if name != "crossed sticks" else rng.integers(2, size=N) * np.pi / 2
        if name == "uneven sticks":                                      # power-law lengths, at most 30 times the shortest
            p, size = dict(length_exponent=2.5), np.minimum(pareto(2.5, rng), 30)
        c, s, more = np.cos(angle), np.sin(angle), dict(angle=angle)
        sep, cross = separations(x), np.outer(c, s) - np.outer(s, c)  # cross[u, v] = sin(angle v - angle u)
        with np.errstate(divide="ignore", invalid="ignore"):
            along = np.abs((sep[..., 0] * s[None] - sep[..., 1] * c[None]) / cross)   # distance from the middle of u to where the two lines cross
            need = np.maximum(along / size[:, None], along.T / size[None])
        e = closest_pairs(np.where(np.abs(cross) < 1e-9, np.inf, need))
    elif name == "discs":
        p, size = dict(radius_exponent=3.6), np.minimum(pareto(3.6, rng), 30)
        e = closest_pairs(distances(x) / np.add.outer(size, size))
    elif name == "boxes":                                            # equal areas, very different proportions
        q = np.exp(rng.uniform(-1.6, 1.6, N))
        sep, p, size = np.abs(separations(x)), dict(max_proportion=math.exp(3.2)), q
        e = closest_pairs(np.maximum(sep[..., 0] / np.add.outer(q, q), sep[..., 1] / np.add.outer(1 / q, 1 / q)))
    elif name == "discs in rock":                                    # thin circular discs at random angles in three dimensions, like cracks
        x, z = square(rng, sides=(1, 1, 1)), rng.normal(size=(N, 3))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        size = rng.lognormal(0, .5, N)
        need, more = _discs_meet(x, z, size), dict(normal_x=z[:, 0], normal_y=z[:, 1], normal_z=z[:, 2])
        e = closest_pairs(need)
        p = dict(sigma=.5, d=3, scale=float(need[e[:, 0], e[:, 1]].max()))
    else:                                                            # outlines only: a small ring inside a large one does not touch it
        size, D = rng.lognormal(0, .8, N), distances(x)
        far, gap = np.add.outer(size, size), np.abs(np.subtract.outer(size, size))
        lo, hi, p = 0.0, .2, dict(sigma=.8)
        for _ in range(60):
            c = (lo + hi) / 2
            A = np.triu((D < c * far) & (D > c * gap), 1)
            lo, hi = (c, hi) if A.sum() < M else (lo, c)
        e = np.argwhere(A)
    return Net(e, params=dict(shape=name, **p), node=dict(size=size, **more), pos=x)


# -- packings ----------------------------------------------------------------------------------------------------------


def _touching(x, size, L, skin):
    e = np.sort(cKDTree(x % L, boxsize=L).query_pairs(2 * size.max() + skin, output_type="ndarray"), 1)
    e = e[np.lexsort((e[:, 1], e[:, 0]))]
    d = x[e[:, 0]] - x[e[:, 1]]
    return e[np.sqrt(((d - L * np.round(d / L)) ** 2).sum(1)) < size[e].sum(1) + skin]


def settle(x, size, L, steps=4000, tol=3e-5):
    """Push overlapping balls apart until all forces balance (harmonic repulsion, FIRE minimiser).

    Returns positions, contacts, the largest net force on a ball as a share of the mean contact force, and the mean overlap
    as a share of the distance at which two balls touch."""
    v, dt, a, good, ref, skin = np.zeros_like(x), .1, .1, 0, None, .3 if x.shape[1] == 3 else .12
    for step in range(steps):
        if ref is None or ((x - ref) ** 2).sum(1).max() > (skin / 2) ** 2:
            ref, e = x.copy(), _touching(x, size, L, skin)
            reach = size[e].sum(1)
        d = x[e[:, 0]] - x[e[:, 1]]
        d -= L * np.round(d / L)
        r = np.sqrt((d * d).sum(1))
        push = np.maximum(reach - r, 0)
        f = d * (push / r)[:, None]
        F = np.stack([np.bincount(e[:, 0], f[:, c], N) - np.bincount(e[:, 1], f[:, c], N) for c in range(x.shape[1])], 1)
        size_f, power = math.sqrt((F * F).sum()), (F * v).sum()
        if size_f / math.sqrt(N) <= tol * push.sum() / max((push > 0).sum(), 1):
            break
        if power > 0:
            v, good = (1 - a) * v + a * F * math.sqrt((v * v).sum()) / size_f, good + 1
            if good > 5:
                dt, a = min(dt * 1.1, .6), a * .99
        else:
            v, dt, a, good = np.zeros_like(x), dt * .5, .1, 0
        v = v + dt * F
        x = x + dt * v
    on = push > 0
    if not on.any():
        return x, e[on], np.inf, 0.0
    return x, e[on], float(np.sqrt((F * F).sum(1)).max() / push[on].mean()), float((push / reach)[on].mean())


PACKINGS = [("equal", 3, .69, .006), ("two sizes, 1 to 1.4", 3, .705, .006), ("broad", 3, .73, .006), ("a few large", 3, .778, .004), ("equal, 4-D", 4, .456, .003)]


@family("C", "sphere_packing", "Contact network of packed spheres", 5, order="position", tags=dict(spatial="yes", clustered="partly"), domain="physics")
def sphere_packing(i, rng, S):
    """Soft balls squeezed into a box until each touches eight others on average; links are contacts."""
    name, d, phi, step = PACKINGS[i]                                 # phi: a first guess at the packing fraction
    size = {"equal": lambda: np.ones(N), "equal, 4-D": lambda: np.ones(N), "two sizes, 1 to 1.4": lambda: np.repeat([1, 1.4], N // 2),
            "broad": lambda: rng.lognormal(0, .3, N), "a few large": lambda: np.repeat([1, 3.5], [970, 30])}[name]()
    size = size / size.mean() / 2
    volume = ball_volume(d) * (size ** d).sum()
    L = (volume / phi) ** (1 / d)
    x, lo, hi = rng.random((N, d)) * L, None, None
    for _ in range(14):                                              # squeeze or relax a little and settle again, until 4000 contacts
        L_new = (volume / phi) ** (1 / d)
        x, e, unbalanced, overlap = settle(x * (L_new / L), size, L_new)
        L = L_new
        if abs(len(e) - M) <= 20:
            if unbalanced < 1e-3:
                break
            continue                                                 # right number of contacts, not yet at rest: go on settling
        lo, hi = (phi, hi) if len(e) < M else (lo, phi)
        phi = (lo + hi) / 2 if lo and hi else phi + (step if len(e) < M else -step)
    if unbalanced > 1e-3 or abs(len(e) - M) > 20:
        raise ValueError(f"packing not in balance: {unbalanced:.2g}")
    o = np.argsort((x % L)[:, 0])
    new = np.argsort(o)
    at = places((x % L)[o])
    at["node"] = dict(radius=size[o], **at.get("node", {}))
    return Net(new[e], **at, params=dict(sizes=name, d=d, periodic=True, packing_fraction=phi, contacts_at_jamming=2 * d, mean_overlap=overlap, largest_net_force=unbalanced),
               truth=dict(dimension=d))


# -- aggregates --------------------------------------------------------------------------------------------------------


def _direction(rng, d):
    v = rng.normal(size=d)
    return v / math.sqrt(v @ v)


def _return(y, R, rng):
    """Where a random walker at y, outside a circle or sphere of radius R, first meets it (the exact law, in one step).
    In three dimensions it may never come back; a new walker then starts from a random place on the sphere."""
    r = math.sqrt(y @ y)
    q = R / r
    if len(y) == 2:
        t = 2 * math.atan((1 - q) / (1 + q) * math.tan(math.pi * (rng.random() - .5)))
        return q * np.array([math.cos(t) * y[0] - math.sin(t) * y[1], math.sin(t) * y[0] + math.cos(t) * y[1]])
    if rng.random() > q:
        return R * _direction(rng, 3)
    mu = float(np.clip((1 + q * q - rng.uniform(1 / (1 + q), 1 / (1 - q)) ** -2) / (2 * q), -1, 1))
    axis, side = y / r, _direction(rng, 3)
    side -= (side @ axis) * axis
    return R * (mu * axis + math.sqrt(1 - mu * mu) * side / math.sqrt(side @ side))


def _walk_until_contact(A, B, R, rng):
    """Move the rigid cluster B at random, from a distance R, until it touches A. Particles have diameter 1.
    Returns B in place and the touching pair. Each step goes to a random point of the largest circle that is free."""
    y = R * _direction(rng, A.shape[1])
    while True:
        if y @ y > 4 * R * R:
            y = _return(y, R, rng)
        D = np.sqrt((((B + y)[:, None] - A[None]) ** 2).sum(-1))
        b, a = np.unravel_index(D.argmin(), D.shape)
        gap = D[b, a] - 1
        if gap < 1e-4:
            return B + y - (B[b] + y - A[a]) * (gap / D[b, a]), int(a), int(b)
        y = y + gap * _direction(rng, len(y))


def grow_aggregate(d, rng, n=N):
    """Diffusion-limited aggregation: one particle at a time wanders in from far away and stays where it first touches."""
    x, contacts, far = np.zeros((n, d)), [], 0.0
    for t in range(1, n):
        p, a, _ = _walk_until_contact(x[:t], np.zeros((1, d)), far + 2, rng)
        x[t] = p[0]
        contacts.append((t, a))
        far = max(far, math.sqrt(x[t] @ x[t]))
    return x, np.array(contacts)


def merge_clusters(rng, n=N):
    """Cluster-cluster aggregation in the plane: clusters of about equal size meet by diffusion and stick, until one is left."""
    queue = [(np.zeros((1, 2)), np.array([j]), []) for j in range(n)]
    while len(queue) > 1:
        (A, ia, ca), (B, ib, cb) = queue.pop(0), queue.pop(0)
        turn = []
        for X in (A, B):
            t = 2 * math.pi * rng.random()
            X = X - X.mean(0)
            turn.append(X @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]))
        A, B = turn
        reach = sum(math.sqrt((X ** 2).sum(1).max()) for X in turn)
        B, a, b = _walk_until_contact(A, B, reach + 2, rng)
        queue.append((np.concatenate([A, B]), np.r_[ia, ib], ca + cb + [(int(ia[a]), int(ib[b]))]))
    X, idx, contacts = queue[0]
    x = np.empty((n, 2))
    x[idx] = X
    return x, np.array(contacts)


def along_branches(contacts, root, n=N):
    """Particles in the order of a walk along the tree of contacts that finishes each branch before the next; and their depth."""
    nb = [[] for _ in range(n)]
    for a, b in contacts.tolist():
        nb[a].append(b), nb[b].append(a)
    order, depth, stack = [], np.full(n, -1), [root]
    depth[root] = 0
    while stack:
        a = stack.pop()
        order.append(a)
        for b in sorted(nb[a], reverse=True):
            if depth[b] < 0:
                depth[b] = depth[a] + 1
                stack.append(b)
    return np.array(order), depth


@family("C", "aggregate", "Diffusion-limited aggregates", 3, size="stop", order="position", guarantees=("connected",),
        tags=dict(growing="yes", spatial="yes", fractal="yes", clustered="yes"), domain="physics")
def aggregate(i, rng, S):
    """Wandering particles stick where they first touch and build a branching cluster; near particles are linked."""
    kind, d, D = [("particle by particle", 2, 1.71), ("particle by particle", 3, 2.5), ("cluster by cluster", 2, None)][i]
    x, contacts = merge_clusters(rng) if kind == "cluster by cluster" else grow_aggregate(d, rng)
    root = int(((x - x.mean(0)) ** 2).sum(1).argmin()) if kind == "cluster by cluster" else 0
    o, depth = along_branches(contacts, root)
    x, more = x[o], {} if kind == "cluster by cluster" else dict(age=o)
    r = radius_for_degree(x, 2 * M / N)
    return Net(radius_graph(x, r), params=dict(growth=kind, d=d, radius=r), node=dict(steps_to_root=depth[o], **more), pos=x,
               truth=dict(fractal_dimension=D) if D else {})
