"""Class D: lattices and small worlds. Order, order with shortcuts, order with holes."""
from __future__ import annotations

import heapq
import math
from itertools import combinations, product

import numpy as np
from scipy.spatial import cKDTree

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import exact_edges, until_matched

# -- lattices on a torus ------------------------------------------------------------------------------------------------


def sites(shape) -> np.ndarray:
    """All integer points of a box, last coordinate fastest."""
    return np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1).reshape(-1, len(shape))


def torus(shape, steps, x=None) -> np.ndarray:
    """Links x -> x + s for every site and step s, with periodic boundaries. Give one of each pair s, -s."""
    x = sites(shape) if x is None else x
    code = np.full(int(np.prod(shape)), -1)
    code[np.ravel_multi_index(x.T, shape)] = np.arange(len(x))
    return np.concatenate([np.stack([np.arange(len(x)), code[np.ravel_multi_index(((x + s) % shape).T, shape)]], 1) for s in np.array(steps)])


def half_steps(dim: int, square_lengths) -> list:
    """One of each pair of opposite integer vectors whose squared length is in the given set."""
    r = math.isqrt(max(square_lengths))
    return [v for v in product(range(-r, r + 1), repeat=dim) if sum(c * c for c in v) in square_lengths and v > (0,) * dim]


KING = [(1, 0), (0, 1), (1, 1), (1, -1)]
SKEW = np.array([[1, 0], [.5, math.sqrt(3) / 2]])                    # triangular lattice: x1 * (1, 0) + x2 * (1/2, sqrt(3)/2)
FLAT4 = np.array([[1, 0], [0, 1], [.33, .12], [-.1, .27]])          # a flat view of four dimensions


def bcc(shape=(5, 10, 10)):
    """Body-centred cubic lattice: corners and centres of a periodic box of cubes; every corner touches eight centres."""
    x = sites(shape)
    a = np.arange(len(x))
    e = np.concatenate([np.stack([2 * a, 2 * np.ravel_multi_index(((x - c) % shape).T, shape) + 1], 1) for c in np.array(list(product((0, 1), repeat=3)))])
    return e, np.stack([x, x + .5], 1).reshape(-1, 3)


def ring_pos(n: int = N) -> np.ndarray:
    t = 2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(t), np.sin(t)], 1)


def _eight(name):
    """(edges, positions, dimension, clustering) of a lattice in which every site has eight neighbours."""
    if name in BCC:
        cells, dim = BCC[name]
        return *bcc(cells), dim, 0.0
    shape, steps, to_plane, dim, C = {
        "four-dimensional cubic": ((5, 5, 5, 8), np.eye(4, dtype=int), FLAT4, 4, 0.0),
        "stacked triangular layers": ((10, 10, 10), [(0, 1, 0), (0, 0, 1), (0, 1, -1), (1, 0, 0)], np.array([[0, 0, 1], [1, 0, 0], [.5, math.sqrt(3) / 2, 0]]), 3, 6 / 28),
        "king's moves": ((25, 40), KING, np.eye(2), 2, 12 / 28),
        "knight's moves": ((25, 40), [(1, 2), (2, 1), (1, -2), (2, -1)], np.eye(2), 2, 0.0),
        "square, first and third neighbours": ((25, 40), [(1, 0), (0, 1), (2, 0), (0, 2)], np.eye(2), 2, 6 / 28),
        "king's moves on a thin tube": ((5, 200), KING, np.eye(2), 1, 12 / 28),
        "knight's moves on a tube": ((8, 125), [(1, 2), (2, 1), (1, -2), (2, -1)], np.eye(2), 1, 0.0),
    }[name]
    return torus(shape, steps), sites(shape) @ to_plane, dim, C


BCC = {  # cells along each side, dimension on large scales. Across a side of two cells a site and its image have the same eight neighbours.
    "body-centred cubic": ((5, 10, 10), 3), "body-centred cubic, bar": ((5, 5, 20), 3), "body-centred cubic, film": ((2, 10, 25), 2),
    "body-centred cubic, ribbon": ((2, 5, 50), 1), "body-centred cubic, wire": ((2, 2, 125), 1)}
EIGHT = ["king's moves on a thin tube", "king's moves", "square, first and third neighbours", "knight's moves", "stacked triangular layers",
         "body-centred cubic", "four-dimensional cubic", "body-centred cubic, bar", "body-centred cubic, film", "knight's moves on a tube",
         "body-centred cubic, ribbon", "body-centred cubic, wire"]    # the last five: hardly any triangles and long distances


@family("D", "eight_neighbour", "Lattices where every site has eight neighbours", 12, size="factor", order="position", domain="physics",
        guarantees=("connected", "regular", "vertex_transitive"), tags=dict(spatial="yes", deterministic="yes", clustered="partly"))
def eight_neighbour(i, rng, S):
    """Twelve periodic lattices with eight links per site, from thin wires to four dimensions."""
    e, p, dim, C = _eight(EIGHT[i])
    return Net(e, params=dict(lattice=EIGHT[i]), truth=dict(dimension=dim, expected_clustering=C), pos=p)


CIRCULANT = [(1, 2, 3, 4), (1, 99, 101, 301), (1, 2, 31, 32), (1, 10, 100, 111), (1, 6, 36, 216), (1, 311, 318, 449)]      # in order of increasing spectral gap


@family("D", "circulant", "Circulant graphs", 6, order="position", guarantees=("connected", "regular", "vertex_transitive"), tags=dict(deterministic="yes"))
def circulant(i, rng, S):
    """Nodes on a ring, each linked to the nodes a fixed set of four distances away in both directions."""
    s = CIRCULANT[i]
    gap = (2 - 2 * np.cos(2 * np.pi * np.outer(np.arange(1, N), s) / N)).sum(1).min()
    return Net(torus((N,), [(d,) for d in s]), params=dict(steps=list(s)), truth=dict(spectral_gap=float(gap)))


# -- shortcuts ------------------------------------------------------------------------------------------------------------


def rewire(e, p, rng):
    """Watts-Strogatz rewiring: each link keeps its first end and, with probability p, gets a new random second end."""
    e = np.array(e)
    have = set(map(tuple, np.sort(e, 1).tolist()))
    for j in np.flatnonzero(rng.random(len(e)) < p).tolist():
        u, v = e[j].tolist()
        while True:
            w = int(rng.integers(N))
            if w != u and (min(u, w), max(u, w)) not in have:
                break
        have.remove((min(u, v), max(u, v)))
        have.add((min(u, w), max(u, w)))
        e[j, 1] = w
    return e


@family("D", "watts_strogatz", "Watts–Strogatz small world", 10, order="position", domain="social", tags=dict(small_world="yes", clustered="yes"))
def watts_strogatz(i, rng, S):
    """A ring in which every node knows its eight nearest, with a share p of the links rewired at random."""
    p = S.draw("p", 1 / M, 1.0, log=True, order="i")
    return Net(rewire(torus((N,), [(1,), (2,), (3,), (4,)]), p, rng), params=dict(p=p, k=8), truth=dict(expected_clustering=9 / 14 * (1 - p) ** 3), pos=ring_pos())


@family("D", "newman_watts", "Newman–Watts small world", 3, order="position", variant_of="D.watts_strogatz", domain="social",
        guarantees=("connected",), tags=dict(small_world="yes", clustered="partly"))
def newman_watts(i, rng, S):
    """A ring of reach 3, 2 or 1 that is left intact, with random shortcuts added on top until there are 4000 links."""
    r = 3 - i
    P = np.ones((N, N))
    ring = torus((N,), [(d,) for d in range(1, r + 1)])
    P[ring[:, 0], ring[:, 1]] = P[ring[:, 1], ring[:, 0]] = 0
    return Net(np.concatenate([ring, exact_edges(P, rng, M - r * N)]), params=dict(reach=r, shortcuts=M - r * N), pos=ring_pos())


@family("D", "lattice_rewired", "Rewired lattices in two, three and four dimensions", 6, size="factor", order="position", variant_of="D.watts_strogatz",
        domain="physics", tags=dict(small_world="yes", spatial="partly"))
def lattice_rewired(i, rng, S):
    """Watts-Strogatz rewiring, lightly and then heavily, of eight-neighbour lattices in 2, 3 and 4 dimensions."""
    name = ["king's moves", "body-centred cubic", "four-dimensional cubic"][i // 2]
    p = [.01, .15][i % 2] * float(np.exp(rng.uniform(-.3, .3)))
    e, x, dim, C = _eight(name)
    return Net(rewire(e, p, rng), params=dict(lattice=name, p=p), truth=dict(dimension=dim, expected_clustering=C * (1 - p) ** 3), pos=x)


def torus_distance(shape) -> np.ndarray:
    """City-block distance between all pairs of sites of a periodic box."""
    x = sites(shape)
    d = np.abs(x[:, None] - x[None])
    return np.minimum(d, np.array(shape) - d).sum(-1)


@family("D", "kleinberg", "Kleinberg navigable grid", 8, size="factor", order="position", domain="social", guarantees=("connected",),
        tags=dict(small_world="yes", spatial="yes"))
def kleinberg(i, rng, S):
    """A square grid in which every node also has two long-range contacts, chosen with probability falling as distance^-alpha."""
    a, shape = S.draw("alpha", 0, 4, order="i"), (25, 40)
    d = torus_distance(shape)
    free = d > 1
    out = []
    for u in np.repeat(rng.permutation(N), 2):
        q = np.where(free[u], np.maximum(d[u], 1.0) ** -a, 0)
        v = int(np.searchsorted(np.cumsum(q), rng.random() * q.sum(), side="right"))
        free[u, v] = free[v, u] = False
        out.append((u, v))
    return Net(np.concatenate([torus(shape, [(1, 0), (0, 1)]), out]), params=dict(alpha=a, long_range_per_node=2),
               truth=dict(dimension=2, critical_value=2.0, distance_to_criticality=a - 2), pos=sites(shape).astype(float))


@family("D", "long_range_percolation", "Long-range percolation on a ring", 7, order="position", domain="physics", guarantees=("connected",),
        tags=dict(small_world="partly", spatial="yes"))
def long_range_percolation(i, rng, S):
    """Ring neighbours are always linked; other pairs with a probability falling as a power s of their distance."""
    s = S.draw("s", .4, 3.9, order="i")
    d = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    d = np.minimum(d, N - d)
    P = np.where(d > 1, np.maximum(d, 1.0) ** -s, 0)
    return Net(np.concatenate([torus((N,), [(1,)]), exact_edges(P, rng, M - N)]), params=dict(s=s), truth=dict(critical_value=2.0, distance_to_criticality=s - 2), pos=ring_pos())


# -- disorder -------------------------------------------------------------------------------------------------------------

FCC = [(0, 1, 1), (0, 1, -1), (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0)]
D4 = half_steps(4, {2})
TRI2, TRI3 = [(1, 0), (0, 1), (1, -1), (1, 1), (2, -1), (1, -2)], [(2, 0), (0, 2), (2, -2)]
DILUTED = [  # name, what is removed, box, steps, checkerboard sublattice only, flat view, dimension
    ("ring, reach 20", "links", (1000,), [(d,) for d in range(1, 21)], False, None, 1),
    ("triangular, first and second neighbours", "links", (25, 40), TRI2, False, SKEW, 2),
    ("square, 5 by 5 neighbourhood", "links", (25, 40), half_steps(2, {1, 2, 4, 5, 8}), False, np.eye(2), 2),
    ("triangular, first to third neighbours", "sites", (45, 50), TRI2 + TRI3, False, SKEW, 2),
    ("face-centred cubic", "links", (10, 10, 20), FCC, True, np.eye(3), 3),
    ("face-centred cubic", "sites", (10, 10, 30), FCC, True, np.eye(3), 3),
    ("four-dimensional checkerboard (D4)", "sites", (6, 10, 10, 10), D4, True, FLAT4, 4),
]


@family("D", "diluted_lattice", "Diluted high-coordination lattices", 7, size="factor", order="position", domain="physics", tags=dict(spatial="yes"))
def diluted_lattice(i, rng, S):
    """A lattice with 12 to 40 neighbours per site from which links, or whole sites, are removed at random until the mean degree is 8."""
    name, gone, shape, steps, checker, view, dim = DILUTED[i]
    x = sites(shape)
    x = x[x.sum(1) % 2 == 0] if checker else x
    if gone == "links":
        e = torus(shape, steps, x)
        e = e[np.sort(rng.permutation(len(e))[:M])]
    else:
        def make():
            keep = np.sort(rng.permutation(len(x))[:N])
            f = torus(shape, steps, x[keep])
            return f[f[:, 1] >= 0], keep
        e, keep = until_matched(make, tol=.0025)
        x_all, x = x, x[keep]
    z = 2 * len(steps)
    share = M / (N * z / 2) if gone == "links" else N / len(x_all)
    return Net(e, params=dict(lattice=name, removed=gone, coordination=z, share_kept=share), truth=dict(dimension=dim), pos=ring_pos() if view is None else x @ view)


def bcc_displacement(shape=(5, 10, 10)) -> np.ndarray:
    """Squared periodic distance between all sites of the body-centred lattice, in units of the nearest-neighbour distance."""
    _, x = bcc(shape)
    d = np.abs(x[:, None] - x[None])
    return (np.minimum(d, np.array(shape) - d) ** 2).sum(-1) / .75


@family("D", "bond_switched", "Bond-switched lattice", 5, size="factor", order="position", domain="physics", guarantees=("regular", "connected"), tags=dict(spatial="partly"))
def bond_switched(i, rng, S):
    """A perfect lattice scrambled by local bond switches at a given temperature: every site keeps its eight links, order is lost."""
    T, sweeps = .15 * 50 ** (i / 4) * float(np.exp(rng.uniform(-.15, .15))), 60
    e, x = bcc()
    D = bcc_displacement().tolist()
    nb = [[] for _ in range(N)]
    for u, v in e.tolist():
        nb[u].append(v), nb[v].append(u)
    steps = sweeps * M
    done = 0
    for b, r1, r2, r3, a in zip(rng.integers(N, size=steps).tolist(), *rng.integers(8, size=(3, steps)).tolist(), rng.random(steps).tolist()):
        c = nb[b][r1]                                                 # the chain a - b - c - d becomes a - c - b - d
        A, d = nb[b][r2], nb[c][r3]
        if A == c or d == b or A == d or A in nb[c] or d in nb[b]:
            continue
        dE = D[A][c] + D[b][d] - D[A][b] - D[c][d]
        if dE > 0 and a >= math.exp(-dE / T):
            continue
        nb[b][r2], nb[c][r3] = d, A
        nb[A][nb[A].index(b)], nb[d][nb[d].index(c)] = c, b
        done += 1
    e = np.array([(u, v) for u in range(N) for v in nb[u] if u < v])
    return Net(e, params=dict(temperature=T, sweeps=sweeps, switches_accepted=done), pos=x)


def _grains(n, dim, rng, a):
    """Lattice points of spacing a in the n periodic Voronoi cells of random seeds, each grain turned at random, overlaps removed."""
    seeds = rng.random((n, dim))
    if dim == 2:
        t = rng.random(n) * np.pi / 2
        turn, cell = [np.array([[math.cos(u), -math.sin(u)], [math.sin(u), math.cos(u)]]) for u in t], np.zeros((1, 2))
    else:
        turn = []
        for _ in range(n):                                            # uniform rotations from random unit quaternions
            q = rng.normal(size=4)
            w, x, y, z = q / np.linalg.norm(q)
            turn.append(np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]))
        cell = np.array([[0, 0, 0], [.5, .5, .5]])
    shift, noise = rng.random((n, dim)), rng.normal(size=(6 * N, dim))
    tree = cKDTree(seeds, boxsize=1)
    R = math.ceil(.9 / a)
    base = (np.stack(np.meshgrid(*[np.arange(-R, R + 1)] * dim, indexing="ij"), -1).reshape(-1, dim)[:, None] + cell).reshape(-1, dim)
    X, G = [], []
    for g in range(n):
        y = (base + shift[g]) @ turn[g].T * a
        y = (y[(np.abs(y) < .5).all(1)] + seeds[g]) % 1.0
        y = y[tree.query(y)[1] == g]
        X.append(y), G.append(np.full(len(y), g))
    X, G = np.concatenate(X), np.concatenate(G)
    near = a * (1 if dim == 2 else math.sqrt(3) / 2)
    X = (X + .015 * near * noise[: len(X)]) % 1.0                     # a little thermal motion, so that no two distances are equal
    alive = np.ones(len(X), bool)
    for u, v in np.sort(cKDTree(X, boxsize=1).query_pairs(.75 * near, output_type="ndarray"), 1).tolist():
        if alive[u] and alive[v]:
            alive[v] = False
    return X[alive], G[alive], near


@family("D", "polycrystal", "Polycrystal with grain boundaries", 4, order="block", domain="physics", tags=dict(spatial="yes", clustered="yes", communities="partly"))
def polycrystal(i, rng, S):
    """Patches of one crystal, each turned at a random angle, joined within a cutoff distance: ordered inside, disordered at the seams."""
    n, dim = [(2, 2), (12, 2), (80, 2), (8, 3)][i]
    state = rng.bit_generator.state
    a0 = (1 / N) ** .5 if dim == 2 else (2 / N) ** (1 / 3)
    for a in a0 * np.linspace(1.02, .86, 400):                       # the same grains with ever finer spacing until 1000 atoms fit
        rng.bit_generator.state = state
        X, G, near = _grains(n, dim, rng, a)
        if len(X) >= N:
            break
    if len(X) != N:
        raise ValueError(f"{len(X)} atoms")
    G = np.unique(G, return_inverse=True)[1]                          # a tiny grain may hold no atom
    pairs = cKDTree(X, boxsize=1).query_pairs(2.1 * near, output_type="ndarray")
    L = np.abs(X[pairs[:, 0]] - X[pairs[:, 1]])
    L = np.linalg.norm(np.minimum(L, 1 - L), axis=1)
    o = np.argsort(L)[: M + 1]
    return Net(pairs[o[:M]], params=dict(n_grains=int(G.max()) + 1, dimension=dim, cutoff_in_spacings=float(L[o[M - 1]] / near)), truth=dict(dimension=dim), node=dict(block=G), pos=X)


# -- clusters at the percolation threshold ----------------------------------------------------------------------------------


def odd_steps(dim, lengths) -> list:
    """All integer steps with an odd coordinate sum and a squared length in the set. They never close a triangle."""
    r = math.isqrt(max(lengths))
    return [v for v in product(range(-r, r + 1), repeat=dim) if sum(c * c for c in v) in lengths and sum(v) % 2]


def grow_cluster(dim, rng, rule="invasion", around=None, smooth=0.0, n=N):
    """Sites of a cluster grown from one seed on the square or cubic lattice, in order of arrival, and the number that let each in.

    Invasion: every site carries a random number, and the site on the edge of the cluster with the smallest one is next.
    Eden: every site on the edge is equally likely to be next (each has an exponential clock that starts when it joins the edge). ``around``: the first coordinate wraps round. ``smooth``: neighbouring sites have
    similar numbers (Gaussian smoothing of independent ones)."""
    if smooth:
        from scipy.ndimage import gaussian_filter
        field = gaussian_filter(rng.normal(size=(512,) * dim), smooth, mode="wrap")
    steps = [tuple(int(c) for c in v) for v in np.concatenate([np.eye(dim, dtype=int), -np.eye(dim, dtype=int)])]
    seed = (0,) * dim
    edge, seen, out, value = [(0.0, 0, seed)], {seed}, [], []
    while len(out) < n:
        key, _, x = heapq.heappop(edge)
        out.append(x), value.append(key)
        for s in steps:
            y = tuple(a + b for a, b in zip(x, s))
            if around:
                y = (y[0] % around, *y[1:])
            if y not in seen:
                seen.add(y)
                r = key + rng.exponential() if rule == "Eden" else float(field[tuple(c % 512 for c in y)]) if smooth else rng.random()
                heapq.heappush(edge, (r, len(seen), y))
    return np.array(out), np.array(value)


def cluster_links(x, steps, around=None) -> np.ndarray:
    """Links between all pairs of cluster sites that differ by one of the steps."""
    at = {v: j for j, v in enumerate(map(tuple, x.tolist()))}
    e = set()
    for v, j in at.items():
        for s in steps:
            y = tuple(a + b for a, b in zip(v, s))
            k = at.get((y[0] % around, *y[1:]) if around else y)
            if k is not None and k > j:
                e.add((j, k))
    return np.array(sorted(e))


CUBE3 = [v for v in odd_steps(3, {1, 5, 9}) if 0 in v]                # steps of 1 or 3 in all, within a coordinate plane
CLUSTERS = [  # name, dimension, rule, circumference, smoothing, steps that make a link, truth
    ("compact (Eden) growth, cubic lattice", 3, "Eden", None, 0, odd_steps(3, {1, 3}), dict(fractal_dimension=3.0)),
    ("invasion, cubic lattice", 3, "invasion", None, 0, CUBE3, dict(fractal_dimension=2.52, critical_value=.3116)),
    ("invasion, square lattice", 2, "invasion", None, 0, odd_steps(2, {1, 5, 9}), dict(fractal_dimension=91 / 48, critical_value=.5927)),
    ("invasion, square lattice, correlated rock", 2, "invasion", None, 1.0, odd_steps(2, {1, 5}), dict(fractal_dimension=91 / 48)),
    ("invasion along a pipe", 2, "invasion", 10, 0, odd_steps(2, {1, 5}), {}),
]


@family("D", "percolation_cluster", "Clusters at the percolation threshold", 5, size="stop", order="age", domain="physics",
        guarantees=("connected", "bipartite", "triangle_free"), tags=dict(growing="yes", spatial="yes", fractal="yes"))
def percolation_cluster(i, rng, S):
    """A fluid creeps through rock, always taking the easiest pore next to it; pores within reach of each other are linked."""
    name, dim, rule, around, smooth, steps, truth = CLUSTERS[i]

    def make():
        x, _ = grow_cluster(dim, rng, rule, around, smooth)
        return cluster_links(x, steps, around), x
    e, x = until_matched(make, tol=.005)
    return Net(e, params=dict(cluster=name, neighbours_in_reach=len(steps), circumference=around, smoothing=smooth), truth=dict(truth, dimension=dim), pos=x.astype(float))


# -- quasicrystals ----------------------------------------------------------------------------------------------------------

STARS = {  # number of line directions: integer line counts across the two sides of a periodic cell (found by search: smallest strain)
    4: [[-9, 2, 11, 14], [-14, -14, -6, 5]],                          # 1000 vertices
    5: [[4, 8, 9, 7, 2], [-13, -7, 1, 9, 14]],                        # 1002
    7: [[2, 5, 7, 8, 7, 5, 2], [-9, -9, -7, -4, 0, 4, 7]],            # 1000
}


def multigrid(g, phase):
    """Periodic rhombus tiling dual to n families of parallel lines (de Bruijn). g: (2, n) integers, lines g.s + phase in Z.

    Returns the tiles as (tiles, 4) vertex indices in cyclic order, vertex positions, and the two periods."""
    g = np.array(g)
    n = g.shape[1]
    star = np.exp(1j * np.pi * np.arange(n) / n)
    det01 = int(g[0, 0] * g[1, 1] - g[1, 0] * g[0, 1])
    tiles = []
    for i, j in combinations(range(n), 2):
        A = g[:, [i, j]].T                                            # rows: the two line families
        corner = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) @ A.T
        lo, hi = np.floor(corner.min(0) + phase[[i, j]]), np.ceil(corner.max(0) + phase[[i, j]])
        m = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij"), -1).reshape(-1, 2)
        s = np.linalg.solve(A.astype(float), (m - phase[[i, j]]).T).T
        ok = ((s >= 0) & (s < 1)).all(1)
        K = np.ceil(s[ok] @ g + phase).astype(int)
        K[:, [i, j]] = m[ok]
        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
            V = K.copy()
            V[:, i] += di
            V[:, j] += dj
            tiles.append(V)
    V = np.stack([np.concatenate(tiles[c::4]) for c in range(4)], 1).reshape(-1, n)
    p = (V[:, 0] * g[1, 1] - V[:, 1] * g[1, 0]) // det01              # reduce modulo the two periods, in integers
    q = (V[:, 1] * g[0, 0] - V[:, 0] * g[0, 1]) // det01
    V = V - np.outer(p, g[0]) - np.outer(q, g[1])
    U, idx = np.unique(V, axis=0, return_inverse=True)
    z, per = U @ star, g @ star
    B = np.array([per.real, per.imag])
    c = np.linalg.solve(B, np.array([z.real, z.imag])) % 1.0
    return idx.reshape(-1, 4), (B @ c).T, B


@family("D", "quasicrystal", "Quasicrystal tilings, tiles crossed by both diagonals", 3, size="trim", order="position", domain="physics", tags=dict(spatial="yes", clustered="yes"))
def quasicrystal(i, rng, S):
    """Rhombus tilings with 8-, 10- and 14-fold symmetry, in which every tile is a group of four mutually linked corners."""
    n = list(STARS)[i]
    phase = rng.random(n)
    if n % 2:
        phase[-1] = -((-1.0) ** np.arange(n - 1) * phase[:-1]).sum()  # the star of an odd grid sums to zero, and so do the phases of a Penrose tiling
    tile, x, _ = multigrid(STARS[n], phase)
    n0 = len(x)
    drop = np.argsort(np.linalg.norm(x - x.mean(0), axis=1), kind="stable")[: n0 - N]   # none, or two
    keep = np.setdiff1d(np.arange(n0), drop)
    keep = keep[np.lexsort((x[keep, 0], np.floor(x[keep, 1])))]
    new = np.full(n0, -1)
    new[keep] = np.arange(N)
    e = new[np.concatenate([tile[:, [a, b]] for a, b in combinations(range(4), 2)])]
    return Net.simple(e[(e >= 0).all(1)], params=dict(symmetry=2 * n), truth=dict(n_natural=n0, dimension=2), pos=x[keep])


# -- one-way streets ----------------------------------------------------------------------------------------------------------

ONE_WAY = ["all the same way", "alternating streets", "vortices", "closed tours", "coin flips", "downhill"]


@family("D", "oriented_lattice", "One-way lattices", 6, kind="D", size="factor", order="position", domain="transport", arrow="u -> v: the street from u to v is one-way",
        guarantees=("connected",), tags=dict(spatial="yes", clustered="yes"))
def oriented_lattice(i, rng, S):
    """King's moves on a 20 x 50 torus with every link made one-way: by a common direction, alternation, a flow, tours, chance or height."""
    rule, shape = ONE_WAY[i], np.array((20, 50))
    x, e = sites(shape), torus(shape, KING)
    step, node = np.repeat(np.array(KING), N, axis=0), {}
    if rule == "all the same way":
        flip = np.zeros(M, bool)
    elif rule == "alternating streets":                               # neighbouring parallel streets run in opposite directions
        y = x[e[:, 0]]
        flip = np.concatenate([y[:N, 1], y[N:2 * N, 0], y[2 * N:3 * N, 0] - y[2 * N:3 * N, 1], y[3 * N:, 0] + y[3 * N:, 1]]) % 2 == 1
    elif rule == "coin flips":
        flip = rng.random(M) < .5
    elif rule == "vortices":                                          # two by four counter-rotating cells: the flow of a stream function
        t = 2 * np.pi * ((x[e[:, 0]] + step / 2 + rng.random(2)) / shape) * (1, 2)
        v = np.stack([np.sin(t[:, 0]) * np.cos(t[:, 1]) * 2 / shape[1], -np.cos(t[:, 0]) * np.sin(t[:, 1]) / shape[0]], 1)
        flip = (v * step).sum(1) < 0
    elif rule == "closed tours":
        flip = _tours(e, rng)
    else:                                                             # a random smooth landscape on the torus
        h = np.zeros(N)
        for k in product(range(-3, 4), range(-3, 4)):
            if k > (0, 0):
                h += rng.normal() / (k[0] ** 2 + k[1] ** 2) * np.cos(2 * np.pi * (x / shape) @ k + rng.uniform(0, 2 * np.pi))
        flip, node = h[e[:, 0]] < h[e[:, 1]], dict(height=h)
    return Net(np.where(flip[:, None], e[:, ::-1], e), directed=True, params=dict(rule=rule), truth=dict(dimension=2, expected_reciprocity=0.0), node=node, pos=x.astype(float))


def _tours(e, rng):
    """Orient links along random closed walks that use each link once, so that as many arrows enter each node as leave it."""
    at = [[] for _ in range(N)]
    for j, (u, v) in enumerate(e.tolist()):
        at[u].append((j, v, False)), at[v].append((j, u, True))
    at = [[a[k] for k in rng.permutation(len(a))] for a in at]
    flip, used = np.zeros(len(e), bool), np.zeros(len(e), bool)
    for s in rng.permutation(N).tolist():
        u = s
        while at[u]:
            j, v, back = at[u].pop()
            if not used[j]:
                used[j], flip[j], u = True, back, v
    return flip
