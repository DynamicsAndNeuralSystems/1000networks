"""Class H: do the weights sit where each model says?"""
import math
from functools import lru_cache

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs
from scipy.stats import spearmanr

from n1000 import M, N
from n1000.build import generate
from n1000.families.H_weighted import P_LINK, THETA, _ecm_solve, _kumpula, _static, interactions, mean_square_flow, triad_dynamics, triangle_links, weight_detectability
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("H")


@lru_cache(None)
def net(key, i):
    return generate(F[f"H.{key}"], i)[0]


def nets(key):
    return [net(key, i) for i in range(F[f"H.{key}"].n)]


def strength(n):
    return np.bincount(n.edges.ravel(), np.repeat(n.w, 2), N)


def ends(x, n):
    return x[n.edges[:, 0]], x[n.edges[:, 1]]


def test_strength_grows_as_the_stated_power_of_degree():
    for n in nets("strength_degree"):
        k, s = n.degrees(), strength(n)
        bins = [k == j for j in range(3, 13)] + [(k > 12) & (k <= 25), (k > 25) & (k <= 60)]     # below the hubs, whose links are not independent
        x, y = np.array([(np.log(k[b]).mean(), np.log(s[b].mean())) for b in bins if b.sum() >= 5]).T
        assert np.polyfit(x, y, 1)[0] == pytest.approx(n.truth["strength_degree_exponent"], abs=.15)


def test_bbv_growth_laws():
    ages = []
    for n in nets("bbv"):
        d, k, s = n.params["delta"], n.degrees(), strength(n)
        assert n.w.sum() == pytest.approx(36 + 991 * 4 * (1 + d), rel=1e-6)                     # each new link brings 1 + delta
        young = np.arange(N) >= 9
        for a, b in ((30, 150), (150, 400), (400, 1000)):                                        # s = (2 delta + 1) k - 2 m delta, on average over an age group
            assert s[a:b].mean() == pytest.approx((2 * d + 1) * k[a:b].mean() - 8 * d, rel=.15)
        assert np.polyfit(k[young], s[young], 1)[0] == pytest.approx(2 * d + 1, rel=.12)
        t = np.maximum(*n.edges.T) + 1.                                                          # w = (N / birth)^(delta / (delta + 1)) on average
        late = t > 50
        g = [np.log(n.w[late & (t > a) & (t <= b)].mean() / 1) for a, b in ((60, 120), (400, 700))]
        slope = (g[0] - g[1]) / math.log(550 / 90)
        ages.append((slope, d / (d + 1)))
    ages = np.array(ages)
    assert np.abs(ages[:, 0] - ages[:, 1]).mean() < .15
    assert [n.degrees().max() for n in nets("bbv")][-1] > 1.5 * net("bbv", 0).degrees().max()    # gamma falls from 3 towards 2


def test_kumpula_against_a_literal_implementation():
    """The same rules, one node at a time, on the same number of steps: links and total weight must agree."""
    steps, delta, p_link = 700, .5, .05
    rng = rng_for("t", "kumpula")
    W = [{} for _ in range(N)]

    def pick(d, skip=None):
        keys = [x for x in d if x != skip]
        if not keys:
            return None
        c = np.cumsum([d[x] for x in keys])
        return keys[int(np.searchsorted(c, rng.random() * c[-1]))]

    def add(a, b, x):
        W[a][b] = W[b][a] = W[a].get(b, 0) + x

    for _ in range(steps):
        lonely = [not d for d in W]
        for i in range(N):
            j = pick(W[i]) if W[i] else None
            k = pick(W[j], i) if j is not None else None
            if k is not None:
                if k in W[i]:
                    add(i, k, delta)
                elif rng.random() < p_link:
                    add(i, k, 1.)
                add(i, j, delta), add(j, k, delta)
            if lonely[i] or rng.random() < 5e-4:
                r = int(rng.integers(N))
                if r != i and r not in W[i]:
                    add(i, r, 1.)
        for i in np.flatnonzero(rng.random(N) < 1e-3).tolist():
            for j in W[i]:
                del W[j][i]
            W[i] = {}
    m, tot = sum(map(len, W)) / 2, sum(sum(d.values()) for d in W) / 2
    fast = np.array([_kumpula(delta, p_link, rng_for("t", "k", j), steps=steps, stop=False) for j in range(4)])
    assert m == pytest.approx(fast[:, 0].mean(), rel=.12) and tot == pytest.approx(fast[:, 1].mean(), rel=.12)


def giant_after_removing(n, order, share):
    keep = n.edges[order[int(share * M):]]
    lab = connected_components(sp.coo_array((np.ones(len(keep)), tuple(keep.T)), shape=(N, N)), directed=False)[1]
    return np.bincount(lab).max() / N


def test_weak_ties_are_bridges():
    """Strong links share more neighbours, and removing weak links first breaks the network sooner."""
    assert list(P_LINK) == [n.params["delta"] for n in nets("weak_ties")]
    for n in nets("weak_ties")[2:]:
        A = n.matrix().toarray()
        k, c = A.sum(1), A @ A
        u, v = n.edges.T
        overlap = c[u, v] / np.maximum(k[u] + k[v] - 2 - c[u, v], 1)
        assert spearmanr(n.w, overlap)[0] > .2
        o = np.argsort(n.w, kind="stable")
        assert giant_after_removing(n, o, .5) < giant_after_removing(n, o[::-1], .5) - .05


def test_distance_weights_decay_and_links_do_or_do_not():
    for n in nets("distance_weights"):
        a, b = ends(n.pos, n)
        d = np.linalg.norm(a - b, axis=1)
        slope, c = np.polyfit(d, np.log(n.w), 1)
        assert slope == pytest.approx(-1 / n.params["decay_length"], abs=.15) and np.std(np.log(n.w) - slope * d - c) == pytest.approx(.2, abs=.02)
        assert (d.mean() == pytest.approx(.5214, abs=.02)) if n.params["link_range"] is None else d.mean() < .3   # 0.5214: mean distance in a unit square


def test_hidden_groups_leave_no_trace_in_the_links():
    for n in nets("hidden_groups"):
        a, b = ends(n.node["block"], n)
        same = a == b
        if "mixing" in n.truth:
            assert same.mean() == pytest.approx(1 - n.truth["mixing"], abs=4 * math.sqrt(.25 / M))
        else:
            assert ((a == 0) & (b == 0)).mean() == pytest.approx(.04, abs=.015)
        inside = same & ((a == 0) | ("detectability" in n.truth))
        x, p = np.log(n.w) / .5, n.params
        assert np.median(x[inside]) - np.median(x[~inside]) == pytest.approx(p["log_weight_gap_in_sd"], abs=.8 if p["spread_ratio"] > 1 else .25)
        assert x[inside].std() / x[~inside].std() == pytest.approx(p["spread_ratio"], rel=.15)


def test_weight_detectability_is_the_kesten_stigum_ratio():
    """The leading eigenvalue of the non-backtracking operator weighted by lambda(w) is det^2 when that lies outside the
    bulk of radius det, and its eigenvector finds the groups; below 1 it does not."""
    d = [n.truth.get("detectability") for n in nets("hidden_groups")]
    assert sum(x is not None and x < 1 for x in d) >= 1 and max(x for x in d if x) > 1.8
    for i in (0, 2, 4, 6):
        n = net("hidden_groups", i)
        gap, sp_, det = n.params["log_weight_gap_in_sd"], n.params["spread_ratio"], n.truth["detectability"]
        x = np.log(n.w) / .5
        f, g = np.exp(-((x - gap) / sp_) ** 2 / 2) / sp_, np.exp(-x ** 2 / 2)
        lam = np.r_[(f - g) / (f + g), (f - g) / (f + g)]
        s, t = np.r_[n.edges[:, 0], n.edges[:, 1]], np.r_[n.edges[:, 1], n.edges[:, 0]]
        I = sp.csr_array((np.ones(2 * M), (np.arange(2 * M), t)), shape=(2 * M, N))
        O = sp.csr_array((np.ones(2 * M), (s, np.arange(2 * M))), shape=(N, 2 * M))
        B = sp.csr_matrix(I @ O)
        B = B - B.multiply(sp.csr_matrix((np.ones(2 * M), (np.arange(2 * M), np.r_[np.arange(M, 2 * M), np.arange(M)])), shape=B.shape))
        val, vec = eigs((B @ sp.diags(lam)).T.tocsr(), k=1, which="LR", v0=np.ones(2 * M))
        score = np.bincount(t, (vec[:, 0].real) * 1., N)
        overlap = abs(2 * ((score > 0) == n.node["block"]).mean() - 1)
        if det > 1.3:
            assert val[0].real == pytest.approx(det ** 2, rel=.15) and overlap > .5, (i, det, val, overlap)
        elif det < 1:
            assert overlap < .35, (i, overlap)


def test_weight_detectability_formula():
    """Perfectly separated weights equal groups that never mix, seen through both kinds of link."""
    for q in (2, 3, 5):
        assert weight_detectability(q, 40, 1, 8) == pytest.approx(math.sqrt(8 * (1 / q + (1 - 1 / q) / (q - 1) ** 2)), rel=1e-6)
    assert weight_detectability(2, 0, 1, 8) == 0


def test_random_weights_ignore_the_network():
    for n in nets("random_weights"):
        ku, kv = ends(n.degrees(), n)
        assert abs(spearmanr(n.w, ku * kv)[0]) < 4 / math.sqrt(M)
        if "weight_exponent" in n.truth:
            assert 1 + 1 / np.log(n.w).mean() == pytest.approx(n.truth["weight_exponent"], abs=.1)
    cv = [n.w.std() / n.w.mean() for n in nets("random_weights")]
    assert cv[0] < .35 and cv[1] == pytest.approx(1, abs=.1) and cv[3] > 2 and cv[5] > 5


def test_enhanced_configuration_model_solution():
    """The solver returns the ensemble whose expected degrees and strengths are the given ones, and the sample scatters as it should."""
    for n in nets("weighted_config"):
        k, s = n.node["given_degree"].astype(float), n.node["given_strength"].astype(float)
        p, z = _ecm_solve(k, s)
        z = z - np.diag(np.diag(z))
        assert np.allclose(p.sum(1), k, rtol=1e-6) and np.allclose((p / (1 - z)).sum(1), s, rtol=1e-6)
        assert (z < 1).all() and (p < 1).all()
        vk, vs = (p * (1 - p)).sum(1), (p * (1 + z) / (1 - z) ** 2 - (p / (1 - z)) ** 2).sum(1)
        assert ((n.degrees() - k) ** 2 / vk).mean() == pytest.approx(1, abs=.2)
        assert ((strength(n) - s) ** 2 / vs).mean() == pytest.approx(1, abs=.35)
        assert (n.w == np.rint(n.w)).all() and n.w.min() == 1
    a = np.exp(np.random.default_rng(0).normal(size=(2, 5)))        # closed form of the pair distribution against a direct sum
    xx, yy = .3 * a[0, 0] * a[0, 1], .8
    w = np.arange(1, 400)
    Z = 1 + (xx * yy ** w).sum()
    assert xx * yy / (1 - yy + xx * yy) == pytest.approx((xx * yy ** w).sum() / Z)


def test_backbones_are_there_and_local():
    pattern = {"loop": lambda u, v: v == (u + 1) % N, "branching tree": lambda u, v: u == (v - 1) // 3, "grid": lambda u, v: (v == u + 40) | ((v == u + 1) & (v % 40 > 0)),
               "layers": lambda u, v: v // 100 == u // 100 + 1, "dense core": lambda u, v: (u < 80) & (v < 80), "stars": lambda u, v: (u % 50 == 0) & (v // 50 == u // 50)}
    for n in nets("embedded_backbone"):
        u, v = n.edges.T
        p, scale = n.params, n.node["sender_scale"]
        strong = n.w / scale[u] > math.sqrt(p["strong_over_weak"])
        assert strong.sum() == pytest.approx(p["n_backbone"], rel=.03)
        assert pattern[p["backbone"]](u, v)[strong].mean() > .97
        assert n.node["backbone_out"].sum() == p["n_backbone"]
        if p["spread_of_sender_scale"] >= 1.5:                       # one global cut mixes strong and weak links; a cut relative to each sender does not
            top = n.w >= np.sort(n.w)[-p["n_backbone"]]
            assert (top & strong).sum() < .9 * strong.sum()


def test_traffic_is_edge_betweenness():
    n = net("traffic", 0)
    G = n.to_nx()
    eb = nx.edge_betweenness_centrality(G, normalized=False)
    want = np.array([eb.get((u, v), eb.get((v, u))) for u, v in n.edges.tolist()])
    assert np.allclose(n.w, want, rtol=1e-7)
    from scipy.sparse.csgraph import shortest_path
    for n in nets("traffic")[1:]:                                    # total traffic = total distance over pairs
        D = shortest_path(n.matrix(), unweighted=True)
        assert n.w.sum() == pytest.approx(D[np.isfinite(D)].sum() / 2, rel=1e-6)


def test_static_model_degrees():
    k = np.mean([np.bincount(_static(3.0, rng_for("t", "goh", j)).ravel(), minlength=N) for j in range(20)], 0)
    a = np.log(k[5:50].mean() / k[200:500].mean()) / np.log((np.arange(6, 51.) ** -.5).mean() / (np.arange(201, 501.) ** -.5).mean())
    assert a == pytest.approx(1, abs=.1)                             # expected degree proportional to i^(-1/(gamma - 1))


def triangles(n):
    """Products and numbers of negative links over all triangles."""
    S = n.matrix(weighted=True).toarray()
    S, A = np.sign(S), np.abs(np.sign(S))
    G = (A - S) / 2
    t = np.trace(A @ A @ A) / 6
    return t, np.trace(S @ S @ S) / 6, np.trace(G @ (A - G) @ (A - G)) / 2, np.trace(G @ G @ G) / 6    # all, sum of products, exactly one negative, three negative


def test_balance_and_factions():
    for n in nets("signed_balanced"):
        a, b = ends(n.node["block"], n)
        assert ((a == b) == (n.w > 0)).all() and .05 < (n.w < 0).mean() < .95
        t, s, one, three = triangles(n)
        assert t == pytest.approx(s) and one == three == 0
    for n in nets("signed_factions"):
        t, s, one, three = triangles(n)
        assert one == 0 and three > 0                                # weakly balanced, not balanced
        P = n.edges[n.w > 0]
        a, b = ends(connected_components(sp.coo_array((np.ones(len(P)), tuple(P.T)), shape=(N, N)), directed=False)[1], n)
        assert (a[n.w < 0] != b[n.w < 0]).all()                      # no cycle at all with exactly one negative link


def test_frustration_of_lattice_squares():
    """Half the elementary squares are frustrated with random signs; (1 - (1 - 2p)^4) / 2 with a share p broken."""
    dims = {0: (5, 5, 5, 8), 1: (5, 5, 5, 8), 4: (4, 5, 5, 10)}
    for i, d in dims.items():
        n = net("signed_frustrated", i)
        assert (n.degrees() == 8).all()
        S = np.sign(n.matrix(weighted=True).toarray())
        x = np.stack(np.unravel_index(np.arange(N), d))
        step = lambda x, a: np.stack([(y + (j == a)) % d[j] for j, y in enumerate(x)])
        at = lambda x: np.ravel_multi_index(x, d)
        prod = np.concatenate([S[at(x), at(step(x, a))] * S[at(step(x, a)), at(step(step(x, a), b))] * S[at(step(step(x, a), b)), at(step(x, b))] * S[at(step(x, b)), at(x)]
                               for a in range(4) for b in range(a)])
        p = n.params["share_broken"]
        assert set(np.unique(prod)) <= {-1, 1} and (prod < 0).mean() == pytest.approx((1 - (1 - 2 * p) ** 4) / 2, abs=.04)
        if i == 4:                                                   # undo the hidden relabelling: one link in ten is negative
            t = 1 - 2 * n.node["block"]
            assert (n.w * t[n.edges[:, 0]] * t[n.edges[:, 1]] < 0).mean() == pytest.approx(.1, abs=.02) and .4 < (n.w < 0).mean() < .6
    for i in (2, 3):
        assert (net("signed_frustrated", i).w < 0).mean() == pytest.approx(.5, abs=.035)


def test_interactions_follow_the_two_parameter_urn():
    """Mean numbers of nodes seen, and of nodes seen once, after t parties, against their exact formulas."""
    for a, th in ((.45, 33.), (0., 302.)):
        R = [interactions(a, th, rng_for("t", "urn", a, j)) for j in range(60)]
        t = np.array([sum(D) for _, D, _, _ in R])
        i = np.arange(t.max())
        nodes = np.cumsum(np.r_[1., np.cumprod((th + a + i) / (th + 1 + i))[:-1]])      # chance that party i + 1 is new
        once = np.r_[1., np.cumprod((th + a + i) / (th + 1 + i))]                        # chance that a given one of t parties is alone, by exchangeability
        assert np.mean([len(D) / nodes[x - 1] for (_, D, _, _), x in zip(R, t)]) == pytest.approx(1, abs=.02)
        assert np.mean([sum(d == 1 for d in D) / (x * once[x - 1]) for (_, D, _, _), x in zip(R, t)]) == pytest.approx(1, abs=.03)
        assert all(sum(L.values()) + s == n for L, _, n, s in R)


def test_hollywood_networks():
    ns = nets("hollywood")
    for n in ns:
        p, k, s = n.params, n.degrees(), strength(n)
        assert n.w.sum() + p["n_with_oneself"] == p["n_interactions"] and (n.w == np.rint(n.w)).all() and n.m == M
        ku, kv = ends(s, n)
        assert spearmanr(n.w, ku * kv)[0] > .1                       # busy people meet each other again
        assert s[:100].mean() > 5 * s[-500:].mean()                  # early nodes are the busy ones
    rep = [1 - M / n.w.sum() for n in ns]
    assert all(x > y for x, y in zip(rep, rep[1:])) and rep[0] > .5 > .1 > rep[-1]
    assert ns[0].degrees().max() > 2 * ns[-1].degrees().max() and list(THETA) == [n.params["discount"] for n in ns]


def test_triad_dynamics_on_the_complete_graph():
    """The published stationary share of friendly links under the local rule, 1 / (sqrt(3 (1 - 2p)) + 1), and the end states."""
    e = np.stack(np.triu_indices(45, 1), 1)
    T = triangle_links(e)
    assert len(T) == 45 * 44 * 43 // 6
    rng = rng_for("t", "triads")
    for p in (.2, .4):
        s, rho = np.where(rng.random(len(e)) < .5, 1, -1), []
        for r in range(150):
            s, _ = triad_dynamics(s, T, "local", p, 1, rng)
            rho.append((s > 0).mean())
        assert np.mean(rho[40:]) == pytest.approx(1 / (math.sqrt(3 * (1 - 2 * p)) + 1), abs=.02)
    s, _ = triad_dynamics(np.where(rng.random(len(e)) < .5, 1, -1), T, "local", .8, 500, rng)
    assert (s > 0).all()                                             # above one half: everybody is friends
    s, _ = triad_dynamics(np.where(rng.random(len(e)) < .5, 1, -1), T, "constrained", None, 200, rng)
    S = np.eye(45); S[tuple(e.T)] = s; S = np.maximum(np.triu(S), np.triu(S).T) + np.minimum(np.triu(S), np.triu(S).T)
    assert (s[T].prod(1) > 0).mean() > .9


def test_balance_stages():
    ns = nets("balance_dynamics")
    share = []
    for n in ns:
        T, s = triangle_links(n.edges), np.sign(n.w).astype(int)
        assert set(np.abs(n.w)) == {1.} and len(T) > 5000
        prod = s[T].prod(1)
        share.append((prod > 0).mean())
        assert share[-1] == pytest.approx(n.params["share_balanced_triangles"], abs=1e-5)
        gain = np.bincount(T.ravel(), np.repeat(prod, 3), M)          # minus the change in balanced triangles if the link flipped
        if n.params["rule"] == "constrained":
            assert (gain >= 0).all() and .98 < share[-1] < 1          # stuck: no single flip helps, yet some triangles stay unbalanced
        elif share[-1] < 1:
            assert (gain < 0).sum() > 50                              # not stuck
    assert share[0] == pytest.approx(.5, abs=.03) and .6 < share[1] < .85 and share[3] == 1
    assert (ns[3].w > 0).mean() > .8 and abs((ns[2].w > 0).mean() - .5) < .05


def test_steady_supply_gives_a_tree_or_loops():
    """Tree: flow on a link is the number of nodes beyond it, so its conductance follows without solving for pressures."""
    n = net("adaptive_transport", 0)
    k = n.w > 2e-6
    assert k.sum() == N - 1
    G = nx.Graph(); G.add_weighted_edges_from([(*x, w) for x, w in zip(n.edges[k].tolist(), n.w[k].tolist())])
    root = int(np.flatnonzero(n.node["source"])[0])
    assert nx.is_tree(G) and len(G) == N
    beyond = {u: 1 for u in G}
    for u, v in reversed(list(nx.bfs_edges(G, root))):
        beyond[u] += beyond[v]
    q, w = np.array([(beyond[v], G[u][v]["weight"]) for u, v in nx.bfs_edges(G, root)]).T
    assert w / w.max() == pytest.approx((q / q.max()) ** (2 / 1.5), rel=.15)
    for i, steady in ((1, True), (2, False)):                         # the rest: C^(g + 1) proportional to the mean square flow
        n = net("adaptive_transport", i)
        L = np.linalg.norm(n.pos[n.edges[:, 0]] - n.pos[n.edges[:, 1]], axis=1)
        root = int(np.flatnonzero(n.node["source"])[0])
        r = np.log(n.w ** (n.params["cost_exponent"] + 1) / mean_square_flow(n.edges, n.w / L, root, steady))[n.w > 1e-3]
        assert np.quantile(np.abs(r - np.median(r)), .95) < .1
    loops = [n.params["links_above_floor"] - (N - 1) for n in nets("adaptive_transport")[:3]]
    assert loops[0] == 0 and loops[1] > 1500 and 100 < loops[2] < 800


def test_food_sites_are_joined_by_thick_channels():
    n = net("adaptive_transport", 3)
    food, thick = np.flatnonzero(n.node["source"]), n.w > 1e-3
    lab = connected_components(sp.coo_array((np.ones(thick.sum()), tuple(n.edges[thick].T)), shape=(N, N)), directed=False)[1]
    assert len(set(lab[food])) == 1 and 100 < thick.sum() < 400 and n.w.min() == 1e-6 and n.w.max() <= 1
    u, v = n.edges.T                                                 # near the steady state of the average rule: D = mean of |Q|^g / (1 + |Q|^g) over pairs
    c = n.w / np.linalg.norm(n.pos[u] - n.pos[v], axis=1)
    K = np.zeros((N, N)); K[u, v] = K[v, u] = -c; np.fill_diagonal(K, -K.sum(1))
    J = np.linalg.pinv(K, hermitian=True)[:, food]
    drop = c[:, None] * (J[u] - J[v]) * n.params["inflow"]
    f = np.mean([(lambda q: q / (1 + q))(np.abs(drop[:, a] - drop[:, b]) ** n.params["feedback_exponent"]) for a in range(30) for b in range(a)], 0)
    assert np.corrcoef(f[thick], n.w[thick])[0, 1] > .85 and np.polyfit(f[thick], n.w[thick], 1)[0] == pytest.approx(1, abs=.2)
