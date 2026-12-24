"""Class A: is each network the ensemble its name claims?"""
import networkx as nx
import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.registry import load_all
from n1000.rng import rng_for
from n1000.util import configuration, exact_edges, scaled_degrees, pareto, swap_edges

F = load_all("A")


def nets(key):
    return [generate(F[f"A.{key}"], i)[0] for i in range(F[f"A.{key}"].n)]


def excess(net):
    """Mean excess degree <k(k-1)>/<k>: the usual first check on a random graph."""
    k = net.degrees()
    return (k * (k - 1)).mean() / k.mean()


def assortativity(net):
    k, e = net.degrees(), net.edges
    return np.corrcoef(np.r_[k[e[:, 0]], k[e[:, 1]]], np.r_[k[e[:, 1]], k[e[:, 0]]])[0, 1]


def test_gnp_degrees_are_binomial():
    for net in nets("gnp"):
        assert net.m == M and net.degrees().var() / 8 == pytest.approx(1, abs=5 * np.sqrt(2 / N))


def test_degree_exponents():
    """Hill estimate on the top tenth of the raw sample, pooled: scaling and rounding must not change the tail."""
    for g in (2.3, 2.9, 3.5):
        k = np.concatenate([scaled_degrees(pareto(g, rng_for("t", g, j)), kmax=N) for j in range(30)]).astype(float)
        top = np.sort(k)[-900:]
        hill = 1 + 1 / np.log(top / (top[0] - .5)).mean()        # half-integer correction for rounded degrees
        assert hill == pytest.approx(g, abs=.25)
    assert (scaled_degrees(pareto(2.5, rng_for("t"))).sum()) == 2 * M


def test_configuration_keeps_degrees_and_is_uncorrelated():
    for key in ("config_powerlaw", "config_lognormal", "config_bimodal"):
        for net in nets(key):
            assert len(net.edges) == M
    d = scaled_degrees(rng_for("t", 2).lognormal(0, .5, N))
    d[0] += d.sum() % 2
    e = configuration(d, rng_for("t", 3))
    assert (np.bincount(e.ravel(), minlength=N) == d).all()
    k = d.astype(float)                                  # P(edge) = k_u k_v / 2m for a moderate sequence
    hubs = np.argsort(-k)[:200]
    A = np.zeros((N, N)); A[e[:, 0], e[:, 1]] = 1; A += A.T
    want = (k[hubs].sum() ** 2 - (k[hubs] ** 2).sum()) / k.sum()
    assert A[np.ix_(hubs, hubs)].sum() == pytest.approx(want, rel=.1)


def test_exact_edges_follows_the_probabilities():
    P = np.full((N, N), 1.0); P[:500, :500] = 3          # one block three times as likely
    e = exact_edges(P, rng_for("t", 4))
    inside = (e < 500).all(1).sum()
    assert len(e) == M and inside / M == pytest.approx(3 * 124750 / (3 * 124750 + 124750 + 250000), abs=.03)


def test_chung_lu_matches_expected_degrees():
    for net in nets("chung_lu"):
        w, k = net.node["expected_degree"], net.degrees()
        assert k[:100].sum() == pytest.approx(w[:100].sum(), rel=.12)
        assert ((k - w) ** 2 / w).mean() == pytest.approx(1, abs=.25)       # Poisson scatter about the expected degree


def test_directed_config_alignment():
    for i, net in enumerate(nets("directed_config")):
        kin, kout = np.bincount(net.edges[:, 1], minlength=N), np.bincount(net.edges[:, 0], minlength=N)
        from scipy.stats import spearmanr
        r = spearmanr(kin, kout)[0]
        rho = net.params["in_out_alignment"]
        assert r == pytest.approx(rho, abs=.25) and (rho == 0) == (abs(r) < .15), (i, r)


def test_assortativity_hits_its_target():
    for net in nets("degree_correlated"):
        assert assortativity(net) == pytest.approx(net.truth["expected_assortativity"], abs=.02)


def test_triangle_configuration_clustering():
    for net in nets("clustered_config"):
        T = nx.transitivity(net.to_nx())
        by_chance = 8 / N * 1.3
        assert net.truth["expected_clustering"] - .01 < T < net.truth["expected_clustering"] + 3 * by_chance


def test_ergm_statistics_move_with_parameters():
    T = [nx.transitivity(n.to_nx()) for n in nets("ergm")]
    assert T[0] < T[1] < T[2] and T[3] < T[4] < T[5] and T[2] > 15 * 8 / N
    v = [n.degrees().var() for n in nets("ergm")]
    assert max(v[:3]) < 8 < min(v[3:])                    # hubs penalised: narrower than Poisson; rewarded: broader


def test_ergm_is_at_equilibrium():
    """With both parameters zero the chain must sample G(n, m); with the real ones, a chain twice as long must agree.
    Checked through the change score itself: detailed balance of the edge/non-edge odds on fresh pairs."""
    net = nets("ergm")[1]
    G = net.to_nx()
    nb = {u: set(G[u]) for u in G}
    th, eta, tau = 1.2, -1.0, .7
    r = 1 - np.exp(-tau)

    def score(u, v):
        a, b = nb[u] - {v}, nb[v] - {u}
        c = a & b
        s = np.exp(tau) * (1 - r ** len(c)) + sum(r ** len((nb[u] & nb[x]) - {v}) + r ** len((nb[v] & nb[x]) - {u}) for x in c)
        return th * s + eta * (np.log1p(len(a)) + np.log1p(len(b)))

    rng = rng_for("t", 5)
    on = np.array([score(u, v) for u, v in net.edges.tolist()])
    off = np.array([score(*p) for p in rng.integers(N, size=(60000, 2)).tolist() if p[0] != p[1] and p[1] not in nb[p[0]]])
    # P(edge | rest) = logistic(theta0 + score), so edges and exp(score)-weighted non-edges have the same score distribution
    w = np.exp(off - off.max())
    for t in (-4.0, -3.5):
        assert (on < t).mean() == pytest.approx(w[off < t].sum() / w.sum(), abs=.06)


def test_random_intersection_clustering():
    for net in nets("random_intersection"):
        if "expected_clustering" in net.truth:
            assert nx.transitivity(net.to_nx()) == pytest.approx(net.truth["expected_clustering"], abs=.03)


def test_dot_product_and_graphon_follow_their_kernels():
    for net in nets("dot_product"):
        x = np.stack([net.node[f"x{j}"] for j in range(net.params["dimension"])], 1)
        P = x @ x.T
        on = P[net.edges[:, 0], net.edges[:, 1]]
        iu = np.triu_indices(N, 1)
        assert on.mean() == pytest.approx((P[iu] ** 2).sum() / P[iu].sum(), rel=.05)
    from n1000.families.A_random import GRAPHONS
    for net in nets("graphon"):
        u = net.node["u"]
        W = GRAPHONS[net.params["graphon"]](u[:, None], u[None, :])[np.triu_indices(N, 1)]
        on = GRAPHONS[net.params["graphon"]](u[net.edges[:, 0]], u[net.edges[:, 1]])
        assert on.mean() == pytest.approx((W ** 2).sum() / W.sum(), rel=.05)


def test_sharp_fitness_threshold_graphs_are_nested():
    for net in nets("fitness_threshold")[:2]:
        A = net.matrix().toarray() > 0
        for a, b in zip(range(0, 300), range(1, 301)):    # sorted by fitness: each neighbourhood contains the next
            extra = A[b] & ~A[a]
            extra[[a, b]] = False
            assert not extra.any()


def test_swaps_preserve_directed_degrees():
    e = nets("directed_config")[2].edges
    f = swap_edges(e, rng_for("t", 6), directed=True)
    for c in (0, 1):
        assert (np.bincount(e[:, c], minlength=N) == np.bincount(f[:, c], minlength=N)).all()
    assert len({tuple(x) for x in f.tolist()} & {tuple(x) for x in e.tolist()}) < .1 * M


def test_onion_follows_its_layer_weights():
    """In the ensemble, swapping any two links must be balanced: over random proposals the mean of min(1, ratio) - min(1, 1/ratio)
    weighted by validity is zero. A network that had not relaxed would have many more improving swaps than expected."""
    for net in nets("onion"):
        s, a, e = net.node["layer"], net.params["layer_preference"], net.edges
        k = net.degrees()
        assert (np.diff(k) <= 0).all() and (np.unique(k, return_inverse=True)[1] == s).all()
        w = lambda x: 1 / (1 + a * np.abs(x))
        rng = rng_for("t", "onion", int(a * 10))
        i, j = rng.integers(len(e), size=(2, 60000))
        ratio = w(s[e[i, 0]] - s[e[j, 1]]) * w(s[e[j, 0]] - s[e[i, 1]]) / (w(s[e[i, 0]] - s[e[i, 1]]) * w(s[e[j, 0]] - s[e[j, 1]]))
        A = net.matrix().toarray() > 0
        ok = ~A[e[i, 0], e[j, 1]] & ~A[e[j, 0], e[i, 1]] & (e[i, 0] != e[j, 1]) & (e[j, 0] != e[i, 1]) & (i != j)
        better, worse = (np.minimum(1, ratio) * ok).mean(), ok.mean()
        assert better / worse < .75                                                  # at random wiring about .8 to 1 of swaps would be taken
        null = configuration(k, rng)                                                 # the same degrees without the preference
        assert w(s[e[:, 0]] - s[e[:, 1]]).mean() > 1.15 * w(s[null[:, 0]] - s[null[:, 1]]).mean()


def test_lattice_scale_free_links_are_the_nearest_possible():
    for net in nets("lattice_scale_free"):
        want, k = net.node["wanted_degree"], net.degrees()
        assert (k <= want).all() and k.sum() > .9 * want.sum()
        dim, reach = (2, 3.0) if net.params["lattice"] == "2-D" else (1, net.params["reach"])
        L = np.array([25, 40]) if dim == 2 else np.array([1000])
        x = np.stack(np.unravel_index(np.arange(N), tuple(L)), 1)
        gap = np.abs(x[net.edges[:, 0]] - x[net.edges[:, 1]])
        d = np.sqrt((np.minimum(gap, L - gap) ** 2).sum(1))
        r = reach * np.maximum(want[net.edges[:, 0]], want[net.edges[:, 1]]) ** (1 / dim)
        assert (d <= r + 1e-3).all()                                                 # no link is longer than either end may look
        full = k == want                                                             # two sites with room left must be out of reach of each other
        u, v = np.triu_indices(N, 1)
        both = ~full[u] & ~full[v]
        g = np.abs(x[u[both]] - x[v[both]])
        d2 = np.sqrt((np.minimum(g, L - g) ** 2).sum(1))
        A = net.matrix().toarray() > 0
        free = ~A[u[both], v[both]]
        assert (d2[free] > reach * np.minimum(want[u[both]], want[v[both]])[free] ** (1 / dim) - 1e-3).all()
