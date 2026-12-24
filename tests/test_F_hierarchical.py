"""Class F: does each network have the recursion, the arithmetic or the shape its name promises?"""
from math import gcd, isqrt, log

import networkx as nx
import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.families import F_hierarchical as H
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("F")


def nets(key):
    return [generate(F[f"F.{key}"], i)[0] for i in range(F[f"F.{key}"].n)]


def dense(net):
    return net.matrix().toarray() > 0


def digit_shares(net, base, levels):
    """Share of links in each cell of the initiator, averaged over the levels of the recursion."""
    a = net.node["address"][net.edges]
    C = np.zeros((base, base))
    for j in range(levels):
        d = a // base ** j % base
        np.add.at(C, (d[:, 0], d[:, 1]), 1)
    return C / C.sum()


def test_kronecker_levels_repeat_the_initiator():
    """A link falls in cell (r, s) of the initiator with probability T[r, s] / sum(T), independently at every level."""
    for net in nets("kronecker"):
        L = net.truth["n_levels"]
        b = 2 if L == 10 else 4
        T = np.array(net.params["initiator"]).reshape(b, b)
        C = digit_shares(net, b, L)
        assert np.abs((C + C.T) / 2 - T / T.sum()).max() < .025, net.params["initiator_name"]
        assert net.truth["n_natural"] == b ** L == 1024 and T.max() <= 1


def test_rmat_levels_repeat_the_quarters():
    for net in nets("rmat"):
        want = np.array([net.params[c] for c in "abcd"]).reshape(2, 2)
        assert np.abs(digit_shares(net, 2, 10) - want).max() < .035    # merged repeats thin the densest quarter a little


def test_apollonian_fills_each_tetrahedron_once():
    for net in nets("apollonian"):
        A, seen = dense(net), set()
        for v in range(5, N):
            t = np.flatnonzero(A[v, :v])
            assert len(t) == 4 and A[np.ix_(t, t)].sum() == 12 and tuple(t) not in seen
            seen.add(tuple(t))
    assert np.bincount(nets("apollonian")[0].node["birth_step"]).tolist() == [5, 5, 20, 80, 320, 570]
    assert nets("apollonian")[0].truth["degree_exponent"] == pytest.approx(1 + log(4) / log(3))


def test_random_apollonian_is_simplicial_growth():
    """Filling empty tetrahedra one at a time is network geometry with flavour -1 and no energies; filling 30% at once is not."""
    from n1000.families import B_growth as B
    def stats(e):
        k = np.bincount(np.ravel(e), minlength=N)
        return (k ** 2).mean(), (k == 4).mean(), np.sort(k)[-10]
    rng = rng_for("t", "apollonian")
    a, b, c = (np.array([f() for _ in range(25)]) for f in (lambda: stats(B.simplicial_growth(0, rng, None).edges), lambda: stats(H.fill_tetrahedra(.0005, rng)[0]),
                                                            lambda: stats(H.fill_tetrahedra(.3, rng)[0])))
    error = np.sqrt((a.var(0) + b.var(0)) / 25)
    assert (np.abs(a.mean(0) - b.mean(0)) < 4 * error).all()
    assert abs(a[:, 0].mean() - c[:, 0].mean()) > 10 * error[0]


def test_ravasz_copies_are_exact_and_p_falls_geometrically():
    for net in nets("ravasz"):
        A, s, p = dense(net), net.params["module_size"], net.params["p"]
        b = s
        assert A[:s, :s].sum() == s * (s - 1)
        for step in range(1, net.params["levels"]):
            top = min(N, s * b)
            if 2 * b <= N:
                assert (A[:b, :b] == A[b:2 * b, b:2 * b]).all()        # each copy is the module copied
            to_centre = A[b:top, :b].sum(1)
            assert to_centre.max() == 1
            assert to_centre.mean() == pytest.approx(p ** step, abs=.03 + (.5 / b))
            b *= s


def test_song_havlin_makse_boxes():
    for net in nets("song_havlin_makse"):
        q, g, A = net.params, net.node["block"], dense(net)
        size = np.bincount(g)
        B = np.array([[A[np.ix_(g == a, g == b)].sum() for b in range(len(size))] for a in range(len(size))])
        whole = (size - 1) % 8 == 0                                    # one box has lost its last node
        assert (~whole).sum() <= 1
        off = B[np.ix_(whole, whole)][~np.eye(whole.sum(), dtype=bool)]
        assert set(off.tolist()) == {0, q["x"]}                       # x links between two boxes for every old link
        assert (np.diag(B)[whole] / 2 == (size[whole] - 1) * (1 + q["y"])).all()
        hub = [int(np.flatnonzero(g == a)[0]) for a in range(len(size))]
        assert (A[np.ix_(hub, hub)].sum() > 0) == (q["e"] == 1)        # hubs touch in Mode I only


def test_fractal_dimension_of_the_points():
    """Boxes of side b^-j needed to cover the set number b^(jD). For the curve and the gasket, the pair count within r grows as r^D."""
    grid = {"Vicsek cross": (3, 2), "Sierpinski carpet": (3, 2), "Sierpinski tetrahedron": (2, 3), "random cascade": (2, 3), "Menger sponge": (3, 2)}
    for net in nets("fractal_points"):
        D, r0 = net.truth["fractal_dimension"], net.params["radius"]
        if net.params["set"] in grid:
            b, j = grid[net.params["set"]]
            boxes = len(np.unique(np.floor(net.pos * b ** j), axis=0))
            assert log(boxes) / log(b ** j) == pytest.approx(D, abs=1e-9)
        else:
            d = np.sqrt(((net.pos[:, None] - net.pos[None]) ** 2).sum(-1))[np.triu_indices(N, 1)]
            r = np.geomspace(r0, d.max() / 3, 12)
            assert np.polyfit(np.log(r), np.log([(d < t).sum() for t in r]), 1)[0] == pytest.approx(D, abs=.15)
    carpet = nets("fractal_points")[3].pos
    for j in range(3):
        c = np.floor(carpet * 3 ** (j + 1)) % 3
        assert not (c == 1).all(1).any()                              # nothing in the middle square, at any scale
    sponge = nets("fractal_points")[6].pos
    assert ((np.floor(sponge * 3) % 3 == 1).sum(1) < 2).all()


def test_products():
    ns = nets("cartesian_product")
    for net in ns[:5]:
        f = np.stack([net.node[k] for k in sorted(net.node)], 1)
        assert ((f[net.edges[:, 0]] != f[net.edges[:, 1]]).sum(1) == 1).all()      # Cartesian: exactly one coordinate changes
        assert nx.diameter(net.to_nx()) == net.truth["diameter"]
    e = ns[1].edges
    f = [ns[1].node[f"factor_{j}"] for j in range(3)]
    ev = lambda n: 2 * np.cos(2 * np.pi * np.arange(n) / n)
    want = np.sort(np.add.outer(np.add.outer(np.r_[4, -np.ones(4)], ev(10)), ev(20)).ravel())
    assert np.allclose(np.linalg.eigvalsh(ns[1].matrix().toarray()), want)
    net = ns[5]                                                       # tensor: both coordinates change, and degrees multiply
    f = np.stack([net.node["factor_0"], net.node["factor_1"]], 1)
    assert (f[net.edges[:, 0]] != f[net.edges[:, 1]]).all()
    K = net.degrees().reshape(40, 25).astype(float)
    assert np.linalg.matrix_rank(K) == 1


def test_cayley_groups_are_groups_and_act():
    rng = rng_for("t", "cayley")
    abelian = []
    for net, (name, mul, box) in zip(nets("cayley_graph"), H.GROUPS):
        x = np.stack(np.unravel_index(np.arange(N), box), -1)
        num = lambda y: np.ravel_multi_index(np.moveaxis(y, -1, 0), box)
        a, b, c = (x[rng.integers(N, size=5000)] for _ in range(3))
        assert (mul(mul(a, b), c) == mul(a, mul(b, c))).all(), name     # associative
        assert (mul(x, np.zeros_like(x)) == x).all() and (mul(np.zeros_like(x), x) == x).all()
        abelian.append(bool((mul(a, b) == mul(b, a)).all()))
        A = dense(net)
        for g in rng.integers(1, N, size=5):
            p = num(mul(np.broadcast_to(x[g], x.shape), x))            # multiplying from the left moves every node and keeps every link
            assert len(set(p.tolist())) == N and (A[np.ix_(p, p)] == A).all()
    assert abelian == [True] + [False] * 6


def test_power_residues():
    p, S = 1009, set(H.EIGHTH_ROOTS)
    assert len({pow(11, j, p) for j in range(1008)}) == 1008 and S == {x for x in range(1, p) if pow(x, 8, p) == 1}
    for net, sign in zip(nets("paley"), (-1, 1)):
        r = net.node["residue"]
        want = np.isin((r[:, None] + sign * r[None]) % p, sorted(S))
        np.fill_diagonal(want, False)
        assert (dense(net) == want).all()


def test_shift_digraphs():
    for net in nets("de_bruijn"):
        q, r, u, v = net.params["q"], net.params["r"], *net.edges.T
        assert (((v - q * u - r) % N) < 4).all() and net.m + net.params["loops_dropped"] == M
        if "diameter" in net.truth:
            assert nx.diameter(net.to_nx()) == net.truth["diameter"]
    u, v = nets("de_bruijn")[3].edges.T
    assert (v // 10 == u % 100).all() and (v % 10 < 4).all()


def test_integer_relations_by_brute_force():
    square = lambda z: isqrt(z) ** 2 == z
    rules = [lambda a, b: b % a == 0, lambda a, b: a * b // gcd(a, b) ** 2 <= 20, lambda a, b: square(b - a) and square(isqrt(b - a)),
             lambda a, b: square(a + b), lambda a, b: a * b % 2032 == 0]
    for net, rule in zip(nets("number_theoretic"), rules):
        x = net.node["value"].tolist()
        want = {(i, j) for i in range(N) for j in range(i + 1, N) if rule(x[i], x[j])}
        assert set(map(tuple, net.edges.tolist())) == want


def test_extreme_shapes():
    for net in nets("extremal_shapes"):
        assert nx.diameter(net.to_nx()) == net.truth["diameter"], net.params
    G = [n.to_nx() for n in nets("extremal_shapes")]
    assert nx.is_isomorphic(G[0], nx.complete_bipartite_graph(4, 996))
    assert nx.is_isomorphic(G[7], nx.lollipop_graph(79, 921)) and nx.is_isomorphic(G[6], nx.barbell_graph(56, 888))
    for j in (2, 3):                                                  # take the hub away: one ring stays, the windmill falls apart
        rest = G[j].subgraph(range(1, N))
        assert nx.number_connected_components(rest) == (1 if j == 2 else 143)


def test_more_extreme_shapes():
    G = {s: n.to_nx() for s, n in zip(H.SHAPES, nets("extremal_shapes"))}
    deg = lambda g: sorted((d for _, d in g.degree()), reverse=True)
    blocks = lambda g: sorted((len(c) for c in nx.biconnected_components(g)), reverse=True)
    for s in ("biclique with a tail", "two bicliques far apart", "alternating thin and thick layers", "two tiers of hubs"):
        assert nx.is_bipartite(G[s])
    assert blocks(G["biclique with a tail"]) == [112] + [2] * 888
    assert blocks(G["two bicliques far apart"]) == [381, 381] + [2] * 239
    assert blocks(G["beads on a string"]) == list(H.BEADS)[::-1] + [2] * 746
    assert blocks(G["clique with stars"]) == [79] + [2] * 921 and set(deg(G["clique with stars"])) == {90, 89, 1}
    g = G["ring of windmills"]
    assert nx.number_connected_components(g.subgraph(set(g) - set(range(0, N, 100)))) == 10 * 13        # 140 blades, two joined at each of ten seams
    g = G["alternating thin and thick layers"]
    assert {(g.degree(u) > 5) ^ (g.degree(v) > 5) for u, v in g.edges()} == {True} and set(deg(g)) <= {5, 9, 10, 19, 20}     # hubs touch only followers
    g = G["two tiers of hubs"]
    assert set(deg(g)) == {4, 40, 99, 100}


def test_block_trees():
    """The blocks of the network are the planned cliques or bicliques, and their tree has the planned shape."""
    from collections import Counter
    top = {}
    for net in nets("block_tree"):
        g, q = net.to_nx(), net.params
        parts = list(nx.biconnected_components(g))
        assert len(parts) == net.truth["n_blocks"] and sum(len(b) - 1 for b in parts) == N - 1       # single shared nodes, no cycle of blocks
        for b in parts:
            h, s = g.subgraph(b), len(b)
            if q["block_kind"] == "clique":
                assert s in (6, 8) and h.number_of_edges() == s * (s - 1) // 2
            else:
                x, y = nx.bipartite.sets(h)
                assert {len(x), len(y)} in ({7, 8}, {6, 10}) and h.number_of_edges() == len(x) * len(y)
        lies = Counter(v for b in parts for v in b)
        assert [lies[v] for v in range(N)] == net.node["blocks_shared"].tolist()
        cuts = {v for v, c in lies.items() if c > 1}
        top[q["block_kind"], q["tree"]] = max(lies.values())
        if q["tree"] == "path":
            assert max(lies.values()) == 2 and max(len(b & cuts) for b in parts) == 2
        if q["tree"] == "star":
            assert any(cuts <= b for b in parts)                      # one block holds every shared node
    for kind in ("clique", "biclique"):
        assert top[kind, "uniform"] < 7 < top[kind, "preferential"]


def test_uniform_block_trees_are_uniform():
    """The code is a one-to-one map: every code gives a different tree, and there are as many codes as trees."""
    from itertools import permutations, product
    sizes, n = (3, 2, 2), 5
    seen = {tuple(tuple(sorted(m)) for m in H._decode(sizes, a, b)) for a in product(range(n), repeat=2) for b in set(permutations((0, 0, 1, 2)))}
    assert len(seen) == n ** 2 * 12
    # count the trees directly: choose the three blocks as node sets and keep the connected ones
    from itertools import combinations
    trees = 0
    for a in combinations(range(n), 3):
        for b in combinations(range(n), 2):
            for c in combinations(range(n), 2):
                g = nx.Graph([(a[0], a[1]), (a[1], a[2]), b, c])
                trees += g.number_of_nodes() == n and nx.is_connected(g)
    assert trees == len(seen)


def test_multifractal_links_follow_the_measure():
    for net in nets("multifractal"):
        l, L = net.params["widths"], net.params["levels"]
        p = np.array(net.params["p"]).reshape(len(l), len(l))
        cut = np.cumsum([0, *l])
        x = net.node["x"]
        assert np.abs(np.sort(x) - (np.arange(N) + .5) / N).max() < 1.95 / np.sqrt(N)      # positions uniform (Kolmogorov-Smirnov, 0.1%)

        def address(t):                                               # which piece at each level, worked out one node at a time
            out = []
            for _ in range(L):
                a = max(j for j in range(len(l)) if t >= cut[j])
                out.append(a)
                t = (t - cut[a]) / l[a]
            return out
        a = np.array([address(t) for t in x])
        P = np.prod([p[a[:, None, j], a[None, :, j]] for j in range(L)], 0)
        np.fill_diagonal(P, 0)
        P = np.minimum(P * 2 * M / P.sum(), 1)
        w, k = P.sum(1), net.degrees()
        assert np.allclose(w, net.node["expected_degree"], rtol=.01)
        some = w > 1
        assert ((k - w) ** 2 / w)[some].mean() == pytest.approx(1, abs=.2)      # Poisson scatter about the measure
        assert not (P[net.edges[:, 0], net.edges[:, 1]] == 0).any()   # nothing where the measure is zero


def test_multifractal_is_not_kronecker():
    """Unequal pieces with random numbers of nodes: at the last level some hold many nodes and some none."""
    for net in nets("multifractal"):
        l, L = np.array(net.params["widths"]), net.params["levels"]
        assert np.ptp(l) > .2
        w = l
        for _ in range(L - 1):
            w = np.outer(w, l).ravel()
        got = np.histogram(net.node["x"], np.r_[0, np.cumsum(w)[:-1], 1])[0]
        assert ((got - N * w) ** 2 / (N * w)).sum() < len(w) + 5 * np.sqrt(2 * len(w)) and got.max() > 4 * max(got.min(), 1)
