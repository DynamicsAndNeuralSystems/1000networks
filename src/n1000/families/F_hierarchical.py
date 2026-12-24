"""Class F: hierarchical, fractal and algebraic networks. Recursion, number theory, groups and extreme shapes."""
from __future__ import annotations

import heapq
import math
from itertools import combinations, product

import networkx as nx
import numpy as np

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, exact_edges, induced, until_matched

# -- self-similar matrices ----------------------------------------------------------------------------------------------

KRON = [  # name, initiator (relative sizes; scaled to the right number of links), levels
    ("two groups, moderate", [[.80, .43], [.43, .80]], 10),
    ("two groups, strong", [[.97, .258], [.258, .97]], 10),
    ("core and periphery, mild", [[.75, .62], [.62, .47]], 10),
    ("core and periphery, strong", [[.99, .55], [.55, .35]], 10),
    ("opposites attract", [[.35, .85], [.85, .35]], 10),
    ("nested", [[.90, .72], [.72, .12]], 10),
    ("chain of four", [[1, 1, .08, .08], [1, 1, 1, .08], [.08, 1, 1, 1], [.08, .08, 1, 1]], 5),
    ("star of four", [[1, 1, 1, 1], [1, .7, .12, .12], [1, .12, .7, .12], [1, .12, .12, .7]], 5),
]


def kron_power(T, levels) -> np.ndarray:
    P = np.ones((1, 1))
    for _ in range(levels):
        P = np.kron(P, T)
    return P


@family("F", "kronecker", "Stochastic Kronecker graph", 8, size="trim", order="block", domain="information", tags=dict(hierarchical="yes", fractal="yes"))
def kronecker(i, rng, S):
    """A small matrix of probabilities is multiplied by itself, Kronecker fashion, until it covers 1024 nodes; each link is then drawn."""
    name, T, levels = KRON[i]
    T = np.array(T)
    T = T * ((2 * M * 1.02) ** (1 / levels) / T.sum())                 # 1.02: roughly what the diagonal and the 24 lost nodes take
    P = kron_power(np.minimum(T, 1), levels)
    keep = np.sort(np.argsort(-P.sum(1), kind="stable")[:N])
    P = P[np.ix_(keep, keep)]
    e = exact_edges(-np.log1p(-np.minimum(P, 1 - 1e-12)), rng)        # these rates make the exponential clocks exact for large P too
    return Net(e, params=dict(initiator_name=name, initiator=T.ravel().tolist()), truth=dict(n_levels=levels, n_natural=len(T) ** levels), node=dict(address=keep))


RMAT = [(.30, .27, .27, .16), (.41, .24, .24, .11), (.44, .06, .06, .44), (.12, .38, .38, .12), (.28, .44, .10, .18), (.36, .08, .38, .18)]


@family("F", "rmat", "R-MAT", 6, kind="D", size="trim", order="block", variant_of="F.kronecker", domain="information", arrow="row to column of the matrix",
        tags=dict(hierarchical="yes", fractal="yes"))
def rmat(i, rng, S):
    """Each arc falls into one quarter of the adjacency matrix, then a quarter of that quarter, ten times over."""
    q = np.array(RMAT[i])
    row, col = q[2] + q[3], q[1] + q[3]                               # chance of a 1 bit in the row and in the column index
    ones = np.array([bin(u).count("1") for u in range(1024)])
    k = row ** ones * (1 - row) ** (10 - ones) + col ** ones * (1 - col) ** (10 - ones)
    keep = np.sort(np.argsort(-k, kind="stable")[:N])
    new = np.full(1024, -1)
    new[keep] = np.arange(N)
    seen = np.zeros(0, dtype=np.int64)
    while len(seen) < M:
        z = q * (1 + .1 * (2 * rng.random((2 * M, 10, 4)) - 1))       # fresh noise of up to 10% at every level smooths the degrees
        c = np.cumsum(z / z.sum(-1, keepdims=True), -1)
        quarter = np.minimum((rng.random((2 * M, 10, 1)) > c).sum(-1), 3)
        w = 1 << np.arange(9, -1, -1)
        u, v = new[(quarter >> 1) @ w], new[(quarter & 1) @ w]
        ok = (u >= 0) & (v >= 0) & (u != v)
        seen = np.concatenate([seen, (u * N + v)[ok]])
        seen = seen[np.sort(np.unique(seen, return_index=True)[1])]
    seen = seen[:M]
    return Net(np.stack([seen // N, seen % N], 1), directed=True, params=dict(a=q[0], b=q[1], c=q[2], d=q[3]), truth=dict(n_levels=10, n_natural=1024),
               node=dict(address=keep))


MULTIFRACTAL = [  # name, relative widths of the intervals, relative link probabilities between them, levels
    ("groups of unequal size", [.55, .30, .15], [[.27, .008, .008], [.008, .45, .008], [.008, .008, .70]], 3),
    ("dense and sparse regions", [.30, .70], [[1, .05], [.05, .18]], 2),
    ("go-betweens", [.46, .08, .46], [[.6, 1, 0], [1, .3, 1], [0, 1, .6]], 3),
    ("three kinds that avoid their own", [.5, .3, .2], [[0, .6, 1], [.6, 0, 1.6], [1, 1.6, 0]], 3),
    ("few leaders, many followers", [.08, .92], [[.1, 1], [1, .03]], 2),
]


def multifractal_measure(x, widths, p, levels) -> np.ndarray:
    """Product over the levels of p[a, b], where a and b are the intervals that hold the two nodes, zooming in each time."""
    cut, y, P = np.r_[0, np.cumsum(widths)], np.array(x), np.ones((len(x), len(x)))
    for _ in range(levels):
        a = np.minimum(np.searchsorted(cut, y, side="right") - 1, len(widths) - 1)
        P *= np.array(p, float)[np.ix_(a, a)]
        y = (y - cut[a]) / np.array(widths)[a]
    return P


@family("F", "multifractal", "Multifractal network generator", 5, order="position", variant_of="F.kronecker", tags=dict(hierarchical="yes", fractal="yes"))
def multifractal(i, rng, S):
    """Nodes land at random on a line cut into unequal intervals, each cut again in the same way; the intervals set who links to whom."""
    name, widths, p, levels = MULTIFRACTAL[i]
    x = np.sort(rng.random(N))
    P = multifractal_measure(x, widths, p, levels)
    np.fill_diagonal(P, 0)
    for _ in range(50):                                               # scale to 4000 expected links, with no probability above 1
        P = np.minimum(P * 2 * M / P.sum(), 1)
    return Net(exact_edges(-np.log1p(-np.minimum(P, 1 - 1e-12)), rng), params=dict(measure=name, widths=widths, p=np.ravel(p).tolist(), levels=levels),
               truth=dict(n_levels=levels), node=dict(x=x, block=np.searchsorted(np.cumsum(widths)[:-1], x, side="right"), expected_degree=P.sum(1)))


# -- recursive growth ----------------------------------------------------------------------------------------------------


@family("F", "apollonian", "Three-dimensional Apollonian networks", 2, size="stop", order="age", guarantees=("connected",), variant_of="B.simplicial_growth",
        tags=dict(growing="yes", hierarchical="yes", heavy_tailed="yes", clustered="yes"))
def apollonian(i, rng, S):
    """Every tetrahedron of mutually linked nodes gets a new node in its middle, all at once or a random share q at a time."""
    q = [1.0, .3][i]
    edges, born = fill_tetrahedra(q, rng)
    return Net(np.array(edges), params=dict(q=q, steps=born[-1]), truth=dict(dimension=3, degree_exponent=1 + math.log(1 + 3 * q) / math.log(1 + 2 * q)), node=dict(birth_step=np.array(born)))


def fill_tetrahedra(q, rng):
    """Links and birth steps when every empty tetrahedron is filled with probability q at each step."""
    edges, active = list(combinations(range(5), 2)), list(combinations(range(5), 4))
    n, born, step = 5, [0] * 5, 0
    while n < N:
        step += 1
        hit = rng.random(len(active)) < q
        filled = [active[j] for j in rng.permutation(np.flatnonzero(hit))]
        active = [t for t, h in zip(active, hit) if not h]
        for t in filled[: N - n]:
            edges += [(v, n) for v in t]
            active += [(*f, n) for f in combinations(t, 3)]
            born.append(step)
            n += 1
    return edges, born


def _ravasz_links(x, s, j, p):
    """Expected number of links among the first x nodes of the hierarchy with modules of s and j levels."""
    if j == 1:
        return x * (x - 1) / 2
    b = s ** (j - 1)
    if x <= b:
        return _ravasz_links(x, s, j - 1, p)
    return x // b * _ravasz_links(b, s, j - 1, p) + _ravasz_links(x % b, s, j - 1, p) + p ** (j - 1) * (x - b)


@family("F", "ravasz", "Ravasz–Barabási hierarchical network", 4, size="trim", order="block", domain="biology", guarantees=("connected",),
        tags=dict(hierarchical="yes", communities="yes", heavy_tailed="partly", clustered="yes"))
def ravasz(i, rng, S):
    """A clique is copied, some nodes of the copies are wired to the original, and the whole is copied again, several times over."""
    s, levels = [(4, 5), (5, 5), (6, 4), (7, 4)][i]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if _ravasz_links(N, s, levels, p) < M else (lo, p)

    def make():
        e, n = np.array(list(combinations(range(s), 2))), s
        for step in range(1, levels):
            k = np.bincount(e.ravel(), minlength=n)
            new = n + rng.permutation((s - 1) * n)[: round(p ** step * (s - 1) * n)]
            to = np.searchsorted(np.cumsum(k), rng.random(len(new)) * k.sum(), side="right")
            e = np.concatenate([e + c * n for c in range(s)] + [np.stack([to, new], 1)])
            n *= s
        return e[(e < N).all(1)]
    return Net(until_matched(make, tol=.002), params=dict(module_size=s, levels=levels, p=p), truth=dict(n_levels=levels, n_natural=s ** levels),
               node=dict(block=np.arange(N) // s ** 2, clique=np.arange(N) // s))


SHM = [  # share of hub-hub links kept, y links inside a box per new node, x links between boxes, size of the box that is cut away
    (1, 3, 1, 7), (0, 3, 1, 7), (0, 2, 18, 9), (0, 1.5, 27, 11)]


def _sprout(edges, n, m, y, x, e, rng):
    """One step of growth: node u gets a box of m k_u new nodes, and every old link becomes x links between two boxes."""
    k = np.bincount(edges.ravel(), minlength=n)
    first = n + np.r_[0, np.cumsum(m * k)]                            # the box of node u is first[u] .. first[u + 1] - 1
    out = []
    for u, size in enumerate((m * k).tolist()):
        box = first[u] + np.arange(size)
        a, b = np.triu_indices(size, 1)
        c = rng.permutation(len(a))[: round(y * size)]
        out += [np.stack([np.full(size, u), box], 1), np.stack([box[a[c]], box[b[c]]], 1)]
    for u, v in edges.tolist():
        hub = rng.random() < e                                        # Mode I keeps the link between the hubs, Mode II moves it to the new nodes
        c = rng.permutation(m * m * k[u] * k[v])[: x - hub]
        out.append(np.stack([first[u] + c // (m * k[v]), first[v] + c % (m * k[v])], 1))
        if hub:
            out.append(np.array([[u, v]]))
    return np.concatenate(out), int(first[-1]), np.concatenate([np.arange(n), np.repeat(np.arange(n), m * k)]), k


@family("F", "song_havlin_makse", "Song–Havlin–Makse fractal growth", 4, size="trim", order="block",
        tags=dict(growing="yes", hierarchical="yes", fractal="partly", clustered="yes", communities="yes"))
def song_havlin_makse(i, rng, S):
    """Every node sprouts a box of new nodes in proportion to its degree; old links stay between hubs or move to the sprouts."""
    (e, y, x, cut), m = SHM[i], 8
    for _ in range(300):
        edges, n1, _, _ = _sprout(np.array([[0, 1]]), 2, m, y, x, e, rng)
        if (np.bincount(edges.ravel())[2:] == cut).any():
            break
    edges, n, parent, k = _sprout(edges, n1, m, y, x, e, rng)
    gone = np.flatnonzero(k == cut)[-1]                               # one whole box goes (its hub and 8 k sprouts), and the last node
    keep = np.setdiff1d(np.arange(n - 1), np.flatnonzero(parent == gone))
    keep = keep[np.lexsort((keep, parent[keep]))]
    if len(keep) != N:
        raise ValueError(f"{len(keep)} nodes")
    return Net(induced(edges, keep, n)[0], params=dict(m=m, y=y, x=x, e=e), truth=dict(n_levels=2, n_natural=n), node=dict(block=np.unique(parent[keep], return_inverse=True)[1]))


# -- fractal sets ----------------------------------------------------------------------------------------------------------


def _grid_ifs(b, dim, keep):
    c = np.array([x for x in product(range(b), repeat=dim) if keep(x)], float)
    return [(np.eye(dim) / b, x / b) for x in c]


def _koch():
    out, at = [], 0j
    for t in (0, 60, -60, 0):
        z = np.exp(1j * math.radians(t)) / 3
        out.append((np.array([[z.real, -z.imag], [z.imag, z.real]]), np.array([at.real, at.imag])))
        at += z
    return out


def _corners(*c):
    return [(np.eye(len(x)) / 2, np.array(x) / 2) for x in c]


FRACTALS = [  # name, maps of the iterated function system, similarity dimension
    ("Koch curve", _koch(), math.log(4) / math.log(3)),
    ("Vicsek cross", _grid_ifs(3, 2, lambda x: 1 in x), math.log(5) / math.log(3)),
    ("Sierpinski gasket", _corners((0, 0), (1, 0), (.5, math.sqrt(3) / 2)), math.log(3) / math.log(2)),
    ("Sierpinski carpet", _grid_ifs(3, 2, lambda x: x != (1, 1)), math.log(8) / math.log(3)),
    ("Sierpinski tetrahedron", _corners((0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)), 2.0),
    ("random cascade", None, math.log(5) / math.log(2)),
    ("Menger sponge", _grid_ifs(3, 3, lambda x: x.count(1) < 2), math.log(20) / math.log(3)),
]


def fractal_sample(maps, rng, n=N, depth=12):
    """n points spread evenly over the attractor: the address of point j is (j + noise) / n written in base len(maps)."""
    s = len(maps)
    A, b = np.array([m[0] for m in maps]), np.array([m[1] for m in maps])
    t = (np.arange(n) + rng.random(n)) / n
    x = np.full((n, b.shape[1]), .5)
    digits = []
    for _ in range(depth):
        t = t * s
        digits.append(np.minimum(t.astype(int), s - 1))
        t = t - digits[-1]
    for d in digits[::-1]:                                            # the first digit is applied last: it says which big piece
        x = np.einsum("nij,nj->ni", A[d], x) + b[d]
    return x


def random_cascade(rng, n=N, levels=6, keep=5):
    """Halve a cube into eight, keep five at random, and repeat inside each: a random fractal, sampled evenly."""
    cells = np.zeros((1, 3))
    for j in range(levels):
        pick = np.argsort(rng.random((len(cells), 8)), 1)[:, :keep]
        cells = (cells[:, None] + np.stack([pick >> 2, pick >> 1 & 1, pick & 1], -1) / 2 ** (j + 1)).reshape(-1, 3)
    j = ((np.arange(n) + rng.random(n)) / n * len(cells)).astype(int)
    return cells[j] + rng.random((n, 3)) / 2 ** levels


@family("F", "fractal_points", "Proximity on a fractal set", 7, order="position", variant_of="C.rgg", domain="physics", tags=dict(fractal="yes", spatial="yes", clustered="yes", hierarchical="partly"))
def fractal_points(i, rng, S):
    """A thousand points spread evenly over a fractal, joined when they are closer than a fixed distance."""
    name, maps, D = FRACTALS[i]
    x = random_cascade(rng) if maps is None else fractal_sample(maps, rng)
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    e = closest_pairs(d)
    return Net(e, params=dict(set=name, embedding_dimension=x.shape[1], radius=float(math.sqrt(d[e[:, 0], e[:, 1]].max()))), truth=dict(fractal_dimension=D), pos=x)


# -- products ----------------------------------------------------------------------------------------------------------------


def cartesian(*graphs) -> np.ndarray:
    """Cartesian product: move in one factor at a time. graphs: (edges, number of nodes)."""
    n = [g[1] for g in graphs]
    idx = np.arange(math.prod(n)).reshape(n)
    out = []
    for a, (e, _) in enumerate(graphs):
        t = np.moveaxis(idx, a, 0)
        out.append(np.stack([t[e[:, 0]].ravel(), t[e[:, 1]].ravel()], 1))
    return np.concatenate(out)


def tensor(g, h) -> np.ndarray:
    """Tensor (direct) product: move in both factors at once."""
    (e, _), (f, m) = g, h
    f = np.concatenate([f, f[:, ::-1]])
    return np.concatenate([np.stack([a * m + f[:, 0], b * m + f[:, 1]], 1) for a, b in e.tolist()])


def _nx(G):
    return np.array(sorted(tuple(sorted(e)) for e in G.edges())), G.number_of_nodes()


def _cycle(n):
    return np.stack([np.arange(n), (np.arange(n) + 1) % n], 1), n


def _attachment(n, m, core, rng):
    """Preferential attachment with m links per new node from a complete graph on ``core`` nodes."""
    e = list(combinations(range(core), 2))
    for v in range(core, n):
        k = np.bincount(np.ravel(e), minlength=v).astype(float)
        e += [(int(u), v) for u in np.sort(rng.choice(v, m, replace=False, p=k / k.sum()))]
    return np.array(e), n


def _diameter(g):
    G = nx.Graph(g[0].tolist())
    return nx.diameter(G)


@family("F", "cartesian_product", "Products of small graphs", 6, size="factor", order="block", guarantees=("connected",), tags=dict(hierarchical="partly"))
def cartesian_product(i, rng, S):
    """Two or three small graphs are multiplied: a node is a tuple, and a link moves in one factor, or in all of them at once."""
    petersen, k5 = _nx(nx.petersen_graph()), _nx(nx.complete_graph(5))
    if i == 0:
        name, g = "Petersen x Petersen x ring of 10", [petersen, petersen, _cycle(10)]
    elif i == 1:
        name, g = "K5 x ring of 10 x ring of 20", [k5, _cycle(10), _cycle(20)]
    elif i == 2:
        name, g = "ring of 25 x ring of 5 x K4,4", [_cycle(25), _cycle(5), _nx(nx.complete_bipartite_graph(4, 4))]
    elif i == 3:
        name, g = "random cubic graph on 100 x K5,5", [_nx(nx.random_regular_graph(3, 100, seed=int(rng.integers(2 ** 31)))), _nx(nx.complete_bipartite_graph(5, 5))]
    elif i == 4:
        name, g = "scale-free 40 x scale-free 25", [_attachment(40, 2, 5, rng), _attachment(25, 2, 5, rng)]
    else:
        name, g = "scale-free 40 times scale-free 25, tensor product", [_attachment(40, 1, 3, rng), _attachment(25, 2, 5, rng)]
    e = cartesian(*g) if i < 5 else tensor(*g)
    where = np.unravel_index(np.arange(N), [h[1] for h in g])
    return Net(e, params=dict(product=name, kind="Cartesian" if i < 5 else "tensor"), truth=dict(diameter=sum(map(_diameter, g))) if i < 5 else {},
               node={f"factor_{j}": w for j, w in enumerate(where)})


# -- groups --------------------------------------------------------------------------------------------------------------------


def _mod(*m):
    return lambda a, b: (a + b) % np.array(m)


def _dihedral(n):
    def mul(a, b):
        return np.stack([(a[..., 0] + np.where(a[..., 1] == 1, -1, 1) * b[..., 0]) % n, (a[..., 1] + b[..., 1]) % 2], -1)
    return mul


def _heisenberg(p):
    def mul(a, b):
        c = a + b
        c[..., 2] += a[..., 0] * b[..., 1]
        return c % p
    return mul


def _quaternion(a, b):
    """Q8 as pairs (r, s) = i^r j^s, r mod 4, s mod 2, with j i = i^-1 j and j^2 = i^2."""
    r = a[..., 0] + np.where(a[..., 1] == 1, -1, 1) * b[..., 0] + 2 * (a[..., 1] * b[..., 1])
    return np.stack([r % 4, (a[..., 1] + b[..., 1]) % 2], -1)


def _semidirect(p, act, order):
    """Pairs (x, t): x in Z_p^d, t in Z_order, with t acting on x as the t-th power of a matrix."""
    act = np.atleast_2d(act)
    P = [np.eye(len(act), dtype=int)]
    for _ in range(order - 1):
        P.append(P[-1] @ act % p)
    P = np.array(P)

    def mul(a, b):
        x = (a[..., :-1] + np.einsum("...ij,...j->...i", P[a[..., -1]], b[..., :-1])) % p
        return np.concatenate([x, (a[..., -1:] + b[..., -1:]) % order], -1)
    return mul


def _direct(*parts):
    """Direct product of groups given as (multiplication, number of coordinates)."""
    cut = np.cumsum([0] + [w for _, w in parts])

    def mul(a, b):
        return np.concatenate([f(a[..., i:j], b[..., i:j]) for (f, _), i, j in zip(parts, cut, cut[1:])], -1)
    return mul


GROUPS = [  # name, multiplication, coordinate ranges (every group has 1000 elements)
    ("Z10 x Z10 x Z10", _mod(10, 10, 10), (10, 10, 10)),
    ("dihedral group of the 500-gon", _dihedral(500), (500, 2)),
    ("three dihedral groups of the pentagon", _direct(*[(_dihedral(5), 2)] * 3), (5, 2, 5, 2, 5, 2)),
    ("Heisenberg group mod 5, times Z8", _direct((_heisenberg(5), 3), (_mod(8), 1)), (5, 5, 5, 8)),
    ("Heisenberg group mod 5, times the quaternions", _direct((_heisenberg(5), 3), (_quaternion, 2)), (5, 5, 5, 4, 2)),
    ("Z125 turned by Z8", _semidirect(125, 57, 8), (125, 8)),                       # 57 has order 4 modulo 125
    ("Z5 x Z5 turned by Z8, times Z5", _direct((_semidirect(5, [[0, 2], [1, 0]], 8), 3), (_mod(5), 1)), (5, 5, 8, 5)),
]


@family("F", "cayley_graph", "Random Cayley graphs", 7, order="state", guarantees=("connected", "regular", "vertex_transitive"))
def cayley_graph(i, rng, S):
    """Nodes are the 1000 elements of a group; each is linked to its products with a random set of eight generators."""
    name, mul, box = GROUPS[i]
    x = np.stack(np.unravel_index(np.arange(N), box), -1)

    def number(y):
        return np.ravel_multi_index(np.moveaxis(y, -1, 0), box)
    while True:
        gens = []
        while len(gens) < 8:
            g = int(rng.integers(1, N))
            inv = int(np.flatnonzero(number(mul(x, np.broadcast_to(x[g], x.shape))) == 0)[0])
            pair = sorted({g, inv})
            if g not in gens and len(gens) + len(pair) <= 8:
                gens += pair
        e = np.concatenate([np.stack([np.arange(N), number(mul(x, np.broadcast_to(x[g], x.shape)))], 1) for g in gens])
        if nx.is_connected(nx.Graph(e.tolist())):
            break
    return Net.simple(e, params=dict(group=name, generators=[x[g].tolist() for g in gens]))


# -- residues ----------------------------------------------------------------------------------------------------------------

EIGHTH_ROOTS = sorted({pow(11, 126 * j, 1009) for j in range(8)})     # 11 is a primitive root of 1009: the eight solutions of x^8 = 1


@family("F", "paley", "Power-residue graph", 2, size="trim", order="state", guarantees=("connected",), tags=dict(deterministic="yes", null_model="partly"))
def paley(i, rng, S):
    """Integers modulo the prime 1009, linked if their difference (or their sum) is one of the eight 126th powers."""
    p, H = 1009, np.array(EIGHTH_ROOTS)
    u = np.arange(p)
    v = (u[:, None] + H) % p if i == 0 else (H - u[:, None]) % p
    e = np.stack([np.repeat(u, 8), v.ravel()], 1)
    loop = np.unique(e[e[:, 0] == e[:, 1], 0])
    drop = np.arange(1000, p) if i == 0 else np.r_[0, loop]
    e = Net.simple(e).edges
    return Net(induced(e, np.setdiff1d(u, drop), p)[0], params=dict(modulus=p, linked_if=["difference", "sum"][i], residues=EIGHTH_ROOTS), truth=dict(n_natural=p),
               node=dict(residue=np.setdiff1d(u, drop)))


@family("F", "de_bruijn", "Generalised de Bruijn and Kautz graphs", 4, kind="D", order="state", guarantees=("connected",), domain="information",
        arrow="u -> v: v follows from u by shifting its digits and appending a new one", tags=dict(deterministic="yes"))
def de_bruijn(i, rng, S):
    """Node u points to the four consecutive numbers starting at q u + r, modulo 1000: shifting a register and adding a digit."""
    q, r = [(4, 0), (-4, -4), (2, 0), (10, 0)][i]
    u = np.repeat(np.arange(N), 4)
    v = (q * u + r + np.tile(np.arange(4), N)) % N
    ok = u != v
    return Net(np.stack([u[ok], v[ok]], 1), directed=True, params=dict(q=q, r=r, name=["generalised de Bruijn", "Imase–Itoh (generalised Kautz)", "consecutive, q = 2", "decimal shift"][i],
                                                                      loops_dropped=int((~ok).sum())), truth=dict(diameter=5) if i < 2 else {})


def _is_power(z, r):
    b = np.rint(np.maximum(z, 0) ** (1 / r)).astype(np.int64)
    return (z >= 0) & (b ** r == z)


INTEGERS = [  # rule in words, first integer, test on a < b
    ("one divides the other", 5, lambda a, b: b % a == 0),
    ("the ratio in lowest terms p:q has p q at most 20", 1, lambda a, b: a * b // np.gcd(a, b) ** 2 <= 20),
    ("the difference is a fourth power", 1, lambda a, b: _is_power(b - a, 4)),
    ("the sum is a square", 1454, lambda a, b: _is_power(a + b, 2)),
]


@family("F", "number_theoretic", "Networks of the integers", 5, order="position", fragmented=True, tags=dict(deterministic="yes"))
def number_theoretic(i, rng, S):
    """A thousand integers, linked by an arithmetical relation such as one dividing the other."""
    if i == 4:                                                        # the zero-divisor graph of the integers modulo 2032 = 16 x 127
        z = np.array([u for u in range(1, 2032) if math.gcd(u, 2032) > 1])
        x = np.setdiff1d(z, z[z % 4 == 2][N - len(z):])               # there are 1023; the last 23 of those with a single link are left out
        return Net(np.argwhere(np.triu(np.outer(x, x) % 2032 == 0, 1)), params=dict(linked_if="the product is a multiple of 2032", first_integer=2),
                   truth=dict(n_natural=len(z)), node=dict(value=x))
    rule, first, test = INTEGERS[i]
    x = np.arange(first, first + N)
    a, b = np.triu_indices(N, 1)
    ok = test(x[a], x[b])
    return Net(np.stack([a[ok], b[ok]], 1), params=dict(linked_if=rule, first_integer=first), node=dict(value=x))


# -- extreme shapes -----------------------------------------------------------------------------------------------------------


def _clique(nodes):
    return list(combinations(nodes, 2))


def _path(nodes):
    return list(zip(nodes[:-1], nodes[1:]))


def _biclique(a, b):
    return list(product(a, b))


BEADS = range(14, 35, 2)


def _beads():
    """Cliques of growing size threaded on a path, with pieces of string of nearly equal length between them."""
    string = N - 1 - sum(k - 1 for k in BEADS)                        # links of the string that lie outside the beads
    out, at = [], 0
    for j, k in enumerate(BEADS):
        gap = string * (j + 1) // len(BEADS) - string * j // len(BEADS)
        out += _path(range(at, at + gap + 1)) + _clique(range(at + gap, at + gap + k))
        at += gap + k - 1
    return out, string + len(BEADS)


def _shape(name):
    """(links, diameter) of a deterministic extreme graph on 1000 nodes."""
    if name == "complete bipartite, 4 and 996":
        return [(u, v) for u in range(4) for v in range(4, N)], 2
    if name == "four nodes linked to everything":
        return [(u, v) for u in range(4) for v in range(u + 1, N)], 2
    if name == "windmill":                                            # 142 blades K8 and one K6, sharing node 0
        return [e for a in range(1, N, 7) for e in _clique([0, *range(a, min(a + 7, N))])], 2
    if name == "wheel with a thick rim":                              # a hub, and a ring where everyone knows the six nearest
        return [(0, v) for v in range(1, N)] + [(1 + u, 1 + (u + s) % (N - 1)) for u in range(N - 1) for s in (1, 2, 3)], 2
    if name == "pineapple":                                           # a clique of 79 and 921 leaves on one of its nodes
        return _clique(range(79)) + [(0, v) for v in range(79, N)], 2
    if name == "clique with legs":                                    # the 921 others shared out as a path hanging from each clique node
        out, at = _clique(range(79)), 79
        for u in range(79):
            size = 12 if u < 52 else 11
            out += _path([u, *range(at, at + size)])
            at += size
        return out, 25
    if name == "biclique with a tail":                                # K(51, 61) and a path of 888 nodes hanging from it
        return _biclique(range(51), range(51, 112)) + _path([0, *range(112, N)]), 890
    if name == "two bicliques far apart":                             # five hubs with 376 followers, a path of 238 nodes, and the same again
        return _biclique(range(5), range(5, 381)) + _path([0, *range(381, 619), 619]) + _biclique(range(619, 624), range(624, N)), 243
    if name == "ring of windmills":                                   # ten windmills of 13 blades K8 and one K9, joined member to member
        out = []
        for a in range(0, N, 100):
            out += [e for b in range(a + 1, a + 92, 7) for e in _clique([a, *range(b, b + 7)])] + _clique([a, *range(a + 92, a + 100)])
            out.append((a + 99, (a + 101) % N))
        return out, 17
    if name == "two tiers of hubs":                                   # four at the top, ten teams of four below, everyone else reports to one whole team
        teams = [range(4 + 4 * t, 8 + 4 * t) for t in range(10)]
        return _biclique(range(4), range(4, 44)) + [(u, v) for v in range(44, N) for u in teams[(v - 44) * 10 // 956]], 4
    if name == "alternating thin and thick layers":                   # layers of 3, 10, 2, 10, 3, 10, 2 ... nodes, each fully linked to the next
        size = [(3, 10, 2, 10)[j % 4] - (j in (41, 81, 121)) for j in range(161)]
        at = np.r_[0, np.cumsum(size)].tolist()
        return [e for j in range(160) for e in _biclique(range(at[j], at[j + 1]), range(at[j + 1], at[j + 2]))], 160
    if name == "clique with stars":                                   # a clique of 79 whose members share out 921 leaves
        return _clique(range(79)) + [((v - 79) % 79, v) for v in range(79, N)], 3
    if name == "beads on a string":
        return _beads()
    if name == "barbell":                                             # two cliques of 56 joined by a path of 888 nodes
        return _clique(range(56)) + _path(range(55, 945)) + _clique(range(944, N)), 891
    return _clique(range(79)) + _path(range(78, N)), 922              # lollipop: a clique of 79 and a path of 921


SHAPES = ["complete bipartite, 4 and 996", "four nodes linked to everything", "wheel with a thick rim", "windmill", "pineapple", "clique with legs", "barbell", "lollipop",
          "biclique with a tail", "two bicliques far apart", "alternating thin and thick layers", "beads on a string", "ring of windmills", "two tiers of hubs", "clique with stars"]


@family("F", "extremal_shapes", "Extreme shapes with 4000 links", 15, order="block", guarantees=("connected",), tags=dict(deterministic="yes", core_periphery="partly", heavy_tailed="partly"))
def extremal_shapes(i, rng, S):
    """Fifteen graphs that spend 4000 links in extreme ways: on a few hubs, on one clump, on blades, on a rim, on a string."""
    e, diameter = _shape(SHAPES[i])
    return Net(np.array(e), params=dict(shape=SHAPES[i]), truth=dict(diameter=diameter))


# -- trees of blocks ------------------------------------------------------------------------------------------------------------


def uniform_block_tree(sizes, rng):
    """Members of each block in a uniformly random tree of blocks with the given sizes, on 1 + sum(size - 1) labelled nodes.

    Which node lies in which block is a tree with nodes on one side and blocks on the other; it is decoded from a random
    Pruefer code for bipartite trees, in which node labels are free and block j appears size_j - 1 times."""
    B, n = len(sizes), 1 + sum(s - 1 for s in sizes)
    to_node = rng.integers(n, size=B - 1).tolist()                    # neighbours of the blocks, in the order blocks become leaves
    to_block = rng.permutation(np.repeat(np.arange(B), np.array(sizes) - 1)).tolist()
    return _decode(sizes, to_node, to_block)


def _decode(sizes, to_node, to_block):
    B, n = len(sizes), len(to_block) + 1
    deg = np.r_[1 + np.bincount(to_node, minlength=n), sizes].tolist()     # nodes first, then blocks
    leaves = [v for v, d in enumerate(deg) if d == 1]
    heapq.heapify(leaves)
    members, P, Q = [[] for _ in range(B)], iter(to_node), iter(to_block)
    for _ in range(n + B - 2):
        v = heapq.heappop(leaves)
        u = next(P) if v >= n else n + next(Q)
        members[max(u, v) - n].append(min(u, v))
        deg[v], deg[u] = 0, deg[u] - 1
        if deg[u] == 1:
            heapq.heappush(leaves, u)
    a, b = [v for v, d in enumerate(deg) if d == 1]
    members[b - n].append(a)
    return members


def grown_block_tree(sizes, shape, rng, gamma=2.35):
    """Add blocks one at a time; each shares one node with those already there."""
    members, n = [list(range(sizes[0]))], sizes[0]
    belongs = [1] * n                                                 # number of blocks each node lies in
    for j, s in enumerate(sizes[1:], 1):
        if shape == "path":
            v = members[-1][int(rng.integers(1 if j > 1 else 0, sizes[j - 1]))]      # any node of the last block but the one it came by
        elif shape == "star":
            v = (j - 1) % sizes[0]                                    # the members of the first block carry equal shares
        else:                                                         # preferential: attractiveness a gives exponent 2 + a (s - 1)
            w = np.cumsum(np.array(belongs) - 1 + (gamma - 2) / (np.mean(sizes) - 1))
            v = int(np.searchsorted(w, rng.random() * w[-1], side="right"))
        members.append([v, *range(n, n + s - 1)])
        belongs[v] += 1
        belongs += [1] * (s - 1)
        n += s - 1
    return members


@family("F", "block_tree", "Trees of cliques and bicliques", 8, size="factor", order="block", guarantees=("connected",),
        tags=dict(clustered="partly", communities="yes", hierarchical="partly"))
def block_tree(i, rng, S):
    """Small dense blocks, each a clique or a complete bipartite graph, that share single nodes and hang together like a tree."""
    kind, shape = ["clique", "biclique"][i // 4], ["path", "uniform", "preferential", "star"][i % 4]
    parts = [(8,)] * 142 + [(6,)] if kind == "clique" else [(7, 8)] * 66 + [(6, 10)] * 5
    parts = [parts[j] for j in rng.permutation(len(parts))]
    sizes = [sum(p) for p in parts]
    members = uniform_block_tree(sizes, rng) if shape == "uniform" else grown_block_tree(sizes, shape, rng)
    out = []
    for p, m in zip(parts, members):
        if kind == "clique":
            out += _clique(m)
        else:
            m[:] = [m[j] for j in rng.permutation(len(m))]            # which members sit on which side is random
            out += _biclique(m[: p[0]], m[p[0]:])
    new, home = _walk(members)
    return Net(new[np.array(out)], params=dict(block_kind=kind, tree=shape, block_sizes=sorted({"K" + ",".join(map(str, p)) for p in parts})), truth=dict(n_blocks=len(parts)),
               node=dict(block=home, blocks_shared=np.bincount(new[np.concatenate([np.array(m) for m in members])], minlength=N)))


def _walk(members):
    """Number the nodes block by block, walking outwards from the first block, and say in which block each was first met."""
    at = [[] for _ in range(N)]
    for b, m in enumerate(members):
        for v in m:
            at[v].append(b)
    new, home, queue, seen, n, turn = np.full(N, -1), np.zeros(N, int), [0], {0}, 0, 0
    for b in queue:                                                   # the queue grows while it is read
        for v in members[b]:
            if new[v] < 0:
                new[v], home[n] = n, turn
                n += 1
                for c in at[v]:
                    if c not in seen:
                        seen.add(c)
                        queue.append(c)
        turn += 1
    return new, home
