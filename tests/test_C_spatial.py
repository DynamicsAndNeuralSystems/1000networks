"""Class C: does each network follow from its places by the stated rule? Mostly brute-force checks, written independently."""
import math
from functools import cache

import networkx as nx
import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq

from n1000 import M, N
from n1000.build import generate
from n1000.families import C_spatial as C
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("C")
IU = np.triu_indices(N, 1)
RARE = 5e-5       # 19 networks have their hidden values tested against a distribution: 0.1% chance that any fails by luck


@cache
def net(key, i):
    return generate(F[f"C.{key}"], i)[0]


def nets(key):
    return [net(key, i) for i in range(F[f"C.{key}"].n)]


def adj(n):
    return n.matrix().toarray() > 0


def dist(x, box=None):
    d = np.abs(x[:, None] - x[None])
    return np.sqrt(((d if box is None else np.minimum(d, box - d)) ** 2).sum(-1))


def coords(n):
    return n.pos if n.pos is not None else np.stack([n.node[f"x{j}"] for j in range(sum(k[0] == "x" for k in n.node))], 1)


def is_threshold_graph(A, D):
    """Every linked pair is closer than every unlinked pair."""
    on, D = A[IU], D[IU]
    return D[on].max() <= D[~on].min()


def follows(on, p, bins=12, z=4.5):
    """Links are independent with probabilities p: observed counts in bins of p agree within z standard deviations."""
    o = np.argsort(p)
    edges = np.searchsorted(np.cumsum(p[o]), np.linspace(0, p.sum(), bins + 1)[1:-1])
    for k in np.split(o, edges):
        assert abs(on[k].sum() - p[k].sum()) < z * math.sqrt((p[k] * (1 - p[k])).sum()) + 2, (on[k].sum(), p[k].sum())


def test_hilbert_order_visits_neighbouring_cells():
    for d in (2, 3):
        g = np.stack(np.meshgrid(*[np.arange(8)] * d, indexing="ij"), -1).reshape(-1, d).astype(float)
        assert (np.abs(np.diff(g[C.curve_order(g, 3)], axis=0)).sum(1) == 1).all()


def test_rgg_is_a_threshold_on_distance():
    for key in ("rgg", "rgg_inhomogeneous"):
        for n in nets(key):
            assert n.m == M and is_threshold_graph(adj(n), dist(n.pos))


def test_surfaces():
    """Drawn in space the seams must close: a wrong flip would link points on opposite sides of the drawing."""
    for i, name in enumerate(C.SURFACES):
        n = net("rgg_surface", i)
        length = np.linalg.norm(n.pos[n.edges[:, 0]] - n.pos[n.edges[:, 1]], axis=1)
        limit = dict(sphere=.25, torus=.9, annulus=.15, mobius=.35, klein=1.4).get(name, .12)
        assert length.max() < limit, (name, length.max())
    # no boundary: every part of the surface has mean degree 8; with a boundary the rim has less
    for name, i in (("sphere", 0), ("torus", 1), ("klein", 4)):
        k = net("rgg_surface", i).degrees()[:N // 10 * 10].reshape(10, -1).mean(1)
        assert abs(k - 8).max() < 2, name
    rooms = net("rgg_surface", 5)
    assert not ((rooms.pos[rooms.edges, 0] < 1).any(1) & (rooms.pos[rooms.edges, 0] > 1.8).any(1)).any()
    holes = net("rgg_surface", 6)
    c = np.stack(np.meshgrid(*[(np.arange(3) + .5) / 3] * 2), -1).reshape(-1, 2)
    assert np.linalg.norm(holes.pos[:, None] - c[None], axis=-1).min() >= .12


def test_flips_on_mobius_and_klein():
    """One trip round reverses the cross-coordinate. The surfaces are compared with a direct count of near pairs at the seam."""
    for name, side in (("mobius", 6), ("klein", 2.5), ("torus", 2.5)):
        rng = rng_for("t", name)
        D, _, s = C._surface(name, rng)
        t = rng_for("t", name).random((N, 2))[:, 1]                  # the same draw, so the same cross-coordinates
        a, b = np.nonzero((D < .1) & (s[:, None] < .1) & (s[None] > side - .1))
        gap = np.abs(t[a] - (t[b] if name == "torus" else 1 - t[b]))
        gap = np.minimum(gap, 1 - gap) if name != "mobius" else gap
        assert len(a) > 5 and gap.max() < .1


def test_clustering_formula_in_d_dimensions():
    for d, want in ((1, 3 / 4), (2, 1 - 3 * math.sqrt(3) / (4 * math.pi)), (3, 15 / 32), (5, 159 / 512)):
        assert C.rgg_clustering(d) == pytest.approx(want, abs=2e-3)
    for n in nets("rgg_dimension"):
        D = dist(coords(n), 1.0 if n.params["periodic"] else None)
        assert is_threshold_graph(adj(n), D) and coords(n).shape[1] == n.params["d"]
        if "expected_clustering" in n.truth:
            assert nx.transitivity(n.to_nx()) == pytest.approx(n.truth["expected_clustering"], abs=.04)


def test_point_patterns_differ_in_evenness():
    """Variance over mean of counts in cells: below 1 for even points, about 1 for random, above for clustered."""
    def index(x):
        lo, hi = x.min(0), x.max(0)
        return (lambda c: c.var() / c.mean())(np.histogram2d(*x.T, bins=8, range=np.stack([lo, hi], 1))[0])
    v = {n.params["pattern"]: index(n.pos) for n in nets("rgg_inhomogeneous")}
    assert v["even"] < .4 and .6 < index(net("rgg", 0).pos) < 1.6
    assert min(v["old town"], v["many clusters"], v["few clusters"], v["gradient"]) > 2


def test_soft_connection_functions():
    from scipy.special import erfc
    H = {"quasi unit disc": lambda r: np.clip((1 - r) / .7, 0, 1), "Rayleigh": lambda r: np.exp(-r ** 2),
         "log-normal": lambda r: .5 * erfc(10 / (8 * math.sqrt(2)) * np.log10(r ** 3)), "stretched": lambda r: np.exp(-r ** .4),
         "soft disc": lambda r: .15 * (r < 1)}
    for n in nets("soft_rgg"):
        r, on, name = dist(n.pos)[IU], adj(n)[IU], n.params["connection"]
        if name == "annulus":
            R = n.params["radius"]
            assert (on == ((r >= .85 * R) & (r < R))).all()
            continue
        s = math.exp(brentq(lambda t: H[name](r / math.exp(t)).sum() - M, -14, 2))    # the scale at which 4000 links are expected
        follows(on, H[name](r / s))


def test_waxman_probability():
    for n in nets("waxman"):
        r = dist(n.pos)[IU]
        follows(adj(n)[IU], n.params["beta"] * np.exp(-r / (n.params["alpha"] * math.sqrt(2))))


def test_hyperbolic_links_and_radii():
    for n in nets("hyperbolic"):
        r, th, R, T, a = n.node["r"], n.node["angle"], n.params["R"], n.params["T"], (n.params["gamma"] - 1) / 2
        d = np.pi - np.abs(np.pi - np.abs(th[:, None] - th[None]))
        x = np.arccosh(np.maximum(np.cosh(r[:, None]) * np.cosh(r[None]) - np.sinh(r[:, None]) * np.sinh(r[None]) * np.cos(d), 1))[IU]
        on = adj(n)[IU]
        if T == 0:
            assert (on != (x < R)).sum() <= 2                         # the textbook formula loses digits for nearly equal angles
        else:
            follows(on, 1 / (1 + np.exp(np.clip((x - R) / (2 * T), None, 700))))
        assert stats.kstest(r, lambda q: (np.cosh(a * q) - 1) / (math.cosh(a * R) - 1)).pvalue > RARE
        assert (np.diff(th) >= 0).all()


def test_hyperbolic_ensemble():
    """Fresh draws, pooled: the radii follow their density, and the degrees a power law with exponent gamma.
    Finite size bends the tail, so the tolerance on the exponent is wide."""
    class Fixed:
        def __init__(self, g): self.g = g
        def draw(self, *a, **k): return self.g
    for g in (2.3, 3.0):
        many, a = [C.hyperbolic(4, rng_for("t", g, j), Fixed(g)) for j in range(12)], (g - 1) / 2
        u = np.concatenate([(np.cosh(a * n.node["r"]) - 1) / (math.cosh(a * n.params["R"]) - 1) for n in many])
        assert stats.kstest(u, "uniform").pvalue > .01
        k = np.concatenate([n.degrees() for n in many]).astype(float)
        top = k[k >= 20]
        assert 1 + 1 / np.log(top / 19.5).mean() == pytest.approx(g, abs=.3)


def test_gravity_trips():
    for n in nets("gravity"):
        r, P, p = dist(n.pos)[IU], n.node["population"], n.params
        q = P[IU[0]] * P[IU[1]] * (r ** -p["exponent"] if p["deterrence"] == "power" else np.exp(-r / p["range"]))
        c = math.exp(brentq(lambda t: (1 - np.exp(-math.exp(t) * q)).sum() - M, -30, 30))
        follows(adj(n)[IU], 1 - np.exp(-c * q))
        W = n.matrix(weighted=True).toarray()[IU]
        assert (n.w == np.rint(n.w)).all() and n.w.min() == 1
        big = q > np.quantile(q[W > 0], .9)
        assert W[big].sum() == pytest.approx(c * q[big].sum(), rel=.1)


def balls(x, box):
    """Number of other points strictly inside the ball having each pair as diameter, by brute force."""
    out = np.empty((N, N), int)
    for u in range(N):
        V = x - x[u]
        V = V - box * np.round(V / box)
        out[u] = ((V * V).sum(1)[:, None] < (V @ V.T) * (1 - 1e-12)).sum(0)
    return out


def test_gabriel_balls_are_empty():
    for n in nets("gabriel"):
        B = balls(n.pos, np.array(n.params["sides"]))
        np.fill_diagonal(B, 99)
        assert (adj(n) == ((B <= n.params["k"]) & (B.T <= n.params["k"]))).all()


def test_gabriel_mean_degree_theory():
    """2^d (k + 1) for random points without boundary, on unconditioned draws."""
    for d, k in ((1, 3), (2, 0), (2, 1), (3, 0)):
        m = [2 * len(C.gabriel_edges(rng_for("t", d, k, j).random((N, d)), k, np.ones(d))) / N for j in range(12)]
        assert np.mean(m) == pytest.approx(2 ** d * (k + 1), abs=4 * np.std(m) / math.sqrt(12) + 1e-9), (d, k)


def test_beta_skeleton_lens():
    """The lens is where two discs of diameter |uv| / beta, both passing through u and v, overlap."""
    for n in nets("beta_skeleton"):
        x, b, A, rng = n.pos, n.params["beta"], adj(n), rng_for("t")
        D = dist(x)
        near = np.argwhere(np.triu((D < np.quantile(D[A], 1)) & ~A, 1))
        for (u, v), linked in [(e, True) for e in n.edges] + [(e, False) for e in near[rng.choice(len(near), 1500, replace=False)]]:
            m, h = (x[u] + x[v]) / 2, x[v] - x[u]
            L = np.hypot(*h)
            off = np.array([-h[1], h[0]]) / L * math.sqrt((L / b / 2) ** 2 - (L / 2) ** 2)
            z = np.delete(x, [u, v], 0)
            inside = ((np.hypot(*(z - m - off).T) < L / b / 2 * (1 - 1e-5)) & (np.hypot(*(z - m + off).T) < L / b / 2 * (1 - 1e-5))).any()
            assert inside != linked or (not linked and abs(L) < 1e-9)


def test_knn_and_yao():
    for n in nets("knn"):
        D = dist(coords(n))
        np.fill_diagonal(D, np.inf)
        assert set(map(tuple, n.edges.tolist())) == {(u, int(v)) for u in range(N) for v in np.argsort(D[u])[:4]}
    kin = [np.bincount(n.edges[:, 1], minlength=N).max() for n in nets("knn")]
    assert kin[-1] > 3 * max(kin[:5])                                 # hubs appear in high dimension
    for n in nets("yao"):
        box = np.array([1.6, 1]) if n.params["points"] == "near-lattice" else 1.0
        d = n.pos[None] - n.pos[:, None]
        d -= box * np.round(d / box)
        D = np.sqrt((d ** 2).sum(-1))
        if n.params["d"] == 2:
            s = (d[..., 0] < 0) * 1 + (d[..., 1] < 0) * 2             # quadrants
        else:                                                        # nearest corner of a tetrahedron
            s = np.argmax(d @ np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]).T, -1)
        np.fill_diagonal(D, np.inf)
        want = {(u, int(np.where(s[u] == q, D[u], np.inf).argmin())) for u in range(N) for q in range(4)}
        assert set(map(tuple, n.edges.tolist())) == want and len(want) == M


def history(n):
    """Nodes by age, and the four targets of each arrival."""
    by_age = np.argsort(n.node["age"])
    e = np.sort(n.node["age"][n.edges], 1)[:, ::-1]                    # (younger, older)
    return n.pos[by_age], [e[e[:, 0] == t, 1] for t in range(N)]


def test_spatial_pa_attachment_rule():
    """Distances and degrees of the chosen targets agree with their expectation under k+1 times exp(-d / range).
    Only for the wider ranges, where choosing four without replacement hardly differs from choosing with."""
    for n in nets("spatial_pa"):
        x, to = history(n)
        assert [len(t) for t in to[9:]] == [4] * (N - 9)
        if n.params["range"] < .12:
            continue
        k, got, want = np.zeros(N), [], []
        for t in range(N):
            if t > 300:
                d = np.linalg.norm(x[:t] - x[t], axis=1)
                p = (k[:t] + 1) * np.exp(-d / n.params["range"])
                p /= p.sum()
                got.append([d[to[t]].mean(), np.log(k[to[t]]).mean()]), want.append([(p * d).sum(), (p * np.log(k[:t])).sum()])
            k[to[t]] += 1
            k[t] = len(to[t]) if t > 8 else k[t] + len(to[t])
        assert np.mean(got, 0) == pytest.approx(np.mean(want, 0), rel=.04)


def test_spatial_pa_links_lengthen_with_range():
    L = [np.linalg.norm(n.pos[n.edges[:, 0]] - n.pos[n.edges[:, 1]], axis=1).mean() for n in nets("spatial_pa")]
    assert (np.diff(L) > 0).all() and L[-1] > 5 * L[0]


def test_fkp_choices_are_optimal():
    """At sampled moments: rebuild the network so far, recount the steps to the root, and redo the choice."""
    for n in nets("fkp"):
        x, to = history(n)
        G = nx.Graph()
        for t in range(N):
            if t >= 9 and t % 83 == 0:
                h = nx.single_source_shortest_path_length(G, 0)
                cost = n.params["alpha"] * np.linalg.norm(x[:t] - x[t], axis=1) + [h[j] for j in range(t)]
                assert set(np.argsort(cost)[:4].tolist()) == set(to[t].tolist())
            G.add_edges_from((t, int(j)) for j in to[t])


def test_optimal_distribution():
    n = net("optimal_distribution", 2)
    e = n.edges
    assert C.mean_legs(e[:, 0], e[:, 1]) == pytest.approx(nx.average_shortest_path_length(n.to_nx()), rel=1e-9)
    G = net("rgg", 0)
    rand = np.argwhere(np.triu(rng_for("t").random((N, N)) < M / len(IU[0]), 1))
    hubs = []
    for n in nets("optimal_distribution"):
        D, p = dist(n.pos), n.params["length_price"]
        cost = lambda e: p * D[e[:, 0], e[:, 1]].sum() + C.mean_legs(e[:, 0], e[:, 1])
        c = cost(n.edges)
        assert c == pytest.approx(n.params["final_cost"], rel=1e-5) and c <= n.params["cost_at_start"] + 1e-9
        near = np.argwhere(np.triu(D <= np.sort(D[IU])[M - 1], 1))
        assert c < min(cost(near), cost(rand), cost(C.hub_design(n.pos, D, 4, False)))
        hubs.append(n.degrees().max())
    assert hubs[0] == N - 1 and hubs == sorted(hubs, reverse=True) and hubs[-1] < 30


def test_directed_ranges():
    for n in nets("range_directed"):
        D, r, p = dist(n.pos, 1.0), n.node["radius"], n.params
        np.fill_diagonal(D, np.inf)
        assert set(map(tuple, n.edges.tolist())) == set(map(tuple, np.argwhere(D <= r[None]).tolist()))
        a, r0 = p["radius_exponent"], p["smallest_radius"]
        assert stats.kstest(r, lambda q: (1 - (q / r0) ** (1 - a)) / (1 - (.5 / r0) ** (1 - a))).pvalue > RARE
        kin = np.bincount(n.edges[:, 1], minlength=N)                  # volume of the circle: k ~ r^d, which turns r^-a into k^-gamma
        v = np.minimum(C.ball_volume(p["d"]) * r ** p["d"], 1) * (N - 1)
        assert ((kin - v) ** 2 / v)[r < .3].mean() == pytest.approx(1, abs=.25)
        assert (a - 1) / p["d"] + 1 == pytest.approx(n.truth["degree_exponent_in"])


def test_scale_free_percolation():
    for n in nets("spatial_scale_free"):
        p, W = n.params, n.node["weight"]
        if p["d"] == 1:
            s = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
            D = np.minimum(s, N - s)[IU].astype(float)
        else:
            D = dist(n.pos)[IU]
            assert len(np.unique(n.pos, axis=0)) == N and n.pos.max(0).tolist() == [39, 24]
        rate = W[IU[0]] * W[IU[1]] / D ** p["alpha"]
        lam = math.exp(brentq(lambda t: (1 - np.exp(-math.exp(t) * rate)).sum() - M, -30, 10))
        follows(adj(n)[IU], 1 - np.exp(-lam * rate))
        assert stats.kstest(W, lambda w: 1 - w ** (1 - p["tau"])).pvalue > RARE
        assert p["alpha"] * (p["tau"] - 1) / p["d"] + 1 == pytest.approx(n.truth["degree_exponent"])


def test_line_of_sight():
    for n in nets("line_of_sight"):
        p = n.params
        c, r = n.pos.T.astype(int)
        dr, dc = np.abs(r[:, None] - r[None]), np.abs(c[:, None] - c[None])
        dr, dc = np.minimum(dr, p["streets"] - dr), np.minimum(dc, p["avenues"] - dc)
        want = ((dr == 0) & (dc <= p["reach"])) | ((dc == 0) & (dr <= p["reach"]))
        np.fill_diagonal(want, False)
        assert (adj(n) == want).all() and n.m == M
        assert nx.transitivity(n.to_nx()) == pytest.approx(n.truth["expected_clustering"], abs=.03)


def ends(n, s):
    h = s * n.node["size"][:, None] * np.stack([np.cos(n.node["angle"]), np.sin(n.node["angle"])], 1)
    return n.pos - h, n.pos + h


def crossing(n, s):
    """Which sticks cross when scaled by s: each must separate the ends of the other."""
    a, b = ends(n, s)
    side = lambda p, q, r: np.sign((q[:, None] - p[:, None])[..., 0] * (r[None] - p[:, None])[..., 1] - (q[:, None] - p[:, None])[..., 1] * (r[None] - p[:, None])[..., 0])
    split = side(a, b, a) * side(a, b, b) < 0
    return split & split.T


def chord_meets(xa, za, ra, xb, zb, rb):
    """Do two thin discs meet? Cut disc a with the plane of disc b, and measure how near the cut comes to the centre of b."""
    e1 = np.cross(za, [1, 0, 0] if abs(za[0]) < .9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    t = np.linspace(0, 2 * np.pi, 20001)
    rim = xa + ra * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * np.cross(za, e1))
    h = (rim - xb) @ zb
    k = np.flatnonzero(h[1:] * h[:-1] < 0)
    if len(k) < 2:
        return False
    p, q = (rim[j] - (rim[j + 1] - rim[j]) * h[j] / (h[j + 1] - h[j]) for j in k[:2])
    s = np.clip((xb - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1)
    return np.linalg.norm(p + s * (q - p) - xb) <= rb


def test_shapes_touch():
    for i, name in enumerate(C.SHAPES):
        n = net("shape_intersection", i)
        A, x, size, D = adj(n), n.pos, n.node["size"], dist(n.pos)
        if "stick" in name:
            lo, hi = 0, 1
            for _ in range(40):
                s = (lo + hi) / 2
                lo, hi = (s, hi) if np.triu(crossing(n, s), 1).sum() < M else (lo, s)
            assert (np.triu(crossing(n, hi), 1) == np.triu(A, 1)).all()
            assert nx.is_bipartite(n.to_nx()) == (name == "crossed sticks")
        elif name == "discs":
            assert is_threshold_graph(A, D / np.add.outer(size, size))
        elif name == "boxes":
            d = np.abs(x[:, None] - x[None])
            s = np.maximum(d[..., 0] / np.add.outer(size, size), d[..., 1] / np.add.outer(1 / size, 1 / size))
            assert is_threshold_graph(A, s)
        elif name == "rings":
            on = n.edges
            c = (D / np.add.outer(size, size))[on[:, 0], on[:, 1]].max()
            want = (D <= c * np.add.outer(size, size)) & (D > c * np.abs(np.subtract.outer(size, size)) * (1 + 1e-9))
            assert (np.triu(want, 1) != np.triu(A, 1)).sum() <= 2
        else:
            z = np.stack([n.node[f"normal_{c}"] for c in "xyz"], 1)
            s = n.params["scale"]
            rng = rng_for("t")
            off = np.argwhere(np.triu(~A & (D < s * np.add.outer(size, size)), 1))
            for pairs, linked in ((n.edges[rng.choice(M, 300, replace=False)], True), (off[rng.choice(len(off), 300, replace=False)], False)):
                got = [chord_meets(x[a], z[a], s * size[a], x[b], z[b], s * size[b]) for a, b in pairs]
                assert np.mean(np.array(got) == linked) > .99         # the rim is sampled, so a glancing touch can be missed


def test_packings_are_jammed():
    """Links are exactly the overlaps, forces balance on every ball, and the frame of contacts is rigid."""
    for i, n in enumerate(nets("sphere_packing")):
        x, r, p, d = coords(n), n.node["radius"], n.params, n.params["d"]
        L = (C.ball_volume(d) * (r ** d).sum() / p["packing_fraction"]) ** (1 / d)
        D, reach = dist(x, L), np.add.outer(r, r)
        touch = np.triu(D < reach, 1)
        assert (touch != np.triu(adj(n), 1)).sum() <= 4                # the largest overlap in doubt is one part in 1e8
        a, b = n.edges.T
        v = x[a] - x[b]
        v -= L * np.round(v / L)
        length = np.linalg.norm(v, axis=1)
        f = ((reach[a, b] - length) / length)[:, None] * v
        net_force = np.zeros_like(x)
        np.add.at(net_force, a, f), np.add.at(net_force, b, -f)
        assert np.linalg.norm(net_force, axis=1).max() < 2e-3 * np.linalg.norm(f, axis=1).mean()
        k = n.degrees()
        core = np.flatnonzero(k > d)                                  # leave out rattlers: balls that nothing holds
        while (new := core[adj(n)[np.ix_(core, core)].sum(1) > d]).size < core.size:
            core = new
        assert len(core) > .9 * N and adj(n)[np.ix_(core, core)].sum() / len(core) >= 2 * d * (1 - 1 / len(core)) - 1e-9
        if i in (0, 4):                                               # rigid: no way to move without changing a length to first order
            where = np.full(N, -1)
            where[core] = np.arange(len(core))
            keep = (where[a] >= 0) & (where[b] >= 0)
            R = np.zeros((keep.sum(), d * len(core)))
            u, row = v[keep] / length[keep, None], np.arange(keep.sum())
            for c in range(d):
                R[row, d * where[a[keep]] + c], R[row, d * where[b[keep]] + c] = u[:, c], -u[:, c]
            ev = np.linalg.eigvalsh(R.T @ R)
            assert (ev < 1e-9).sum() == d, (i, (ev < 1e-9).sum())     # only the d rigid translations


def test_walkers_return_by_the_exact_law():
    """Harmonic functions keep their mean: from distance r the mean cosine at the first visit to radius R is R / r in the
    plane; in space the walker returns with probability R / r and then has mean cosine R / r, so the product is (R / r)^2."""
    for d, power in ((2, 1), (3, 2)):
        rng, y = rng_for("t", d), np.eye(d)[0] * 2.5
        z = np.array([C._return(y, 1.0, rng) for _ in range(20000)])
        assert np.allclose(np.linalg.norm(z, axis=1), 1)
        assert z[:, 0].mean() == pytest.approx(2.5 ** -power, abs=.02) and abs(z[:, 1].mean()) < .02


def test_aggregates_are_branched():
    """Touching particles form a tree and none overlap. The longer links must follow the arms and not fill the gaps:
    few of them join particles that are far apart along the tree."""
    from scipy.sparse.csgraph import shortest_path
    for n in nets("aggregate"):
        D, r = dist(n.pos), n.params["radius"]
        assert is_threshold_graph(adj(n), D) and D[IU].min() > 1 - 1e-3
        touch = nx.from_numpy_array((D < 1 + 1e-6) & ~np.eye(N, dtype=bool))
        assert nx.is_tree(touch)
        steps = shortest_path((D < 1 + 1e-6).astype(float), unweighted=True)
        u, v = n.edges.T
        assert (steps[u, v] > 4 * r).mean() < .05
        assert steps[u, v].max() < steps.max() and nx.average_shortest_path_length(n.to_nx()) > 10
        root = int(np.argmin(n.node["steps_to_root"]))
        assert (steps[root] == n.node["steps_to_root"]).all()


def test_aggregate_fractal_dimension():
    """Size against number of particles, over fresh clusters. A compact cluster would give 2 or 3, a random tree far more."""
    sizes = np.unique(np.geomspace(60, N, 12).astype(int))
    spread = lambda x: np.log(((x - x.mean(0)) ** 2).sum(1).mean()) / 2
    for d, D in ((2, 1.71), (3, 2.5)):
        y = np.mean([[spread(x[:k]) for k in sizes] for x in (C.grow_aggregate(d, rng_for("t", d, j))[0] for j in range(12))], 0)
        assert 1 / np.polyfit(np.log(sizes), y, 1)[0] == pytest.approx(D, abs=.15)
    k = [64, 125, 250, 500]
    y = [np.mean([spread(C.merge_clusters(rng_for("t", n, j), n)[0]) for j in range(6000 // n)]) for n in k]
    assert 1.3 < 1 / np.polyfit(np.log(k), y, 1)[0] < 1.55            # published values lie between 1.42 and 1.5
