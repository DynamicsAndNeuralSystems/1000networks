"""Class J: does each social mechanism leave the trace it should?"""
import networkx as nx
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components

from n1000 import M, N
from n1000.build import generate
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("J")
IU = np.triu_indices(N, 1)


def nets(key):
    return [generate(F[f"J.{key}"], i)[0] for i in range(F[f"J.{key}"].n)]


def compare_with_probabilities(net, p, by, bins=8):
    """Observed links against expected links, in bins of a pair variable that hold equal expected numbers: chi-squared per bin."""
    on = np.zeros((N, N), bool)
    on[net.edges[:, 0], net.edges[:, 1]] = True
    on, o = on[IU], np.argsort(by, kind="stable")
    b = np.minimum((np.cumsum(p[o]) / p.sum() * bins).astype(int), bins - 1)
    got, want, var = np.bincount(b, on[o]), np.bincount(b, p[o]), np.bincount(b, (p * (1 - p))[o])
    return ((got - want) ** 2 / var).mean()


def test_social_distance_probabilities():
    for net in nets("social_distance"):
        q, om = net.params, net.params["scale_weights"]
        d = [np.abs(net.node[f"h{j}"][IU[0]] - net.node[f"h{j}"][IU[1]]) for j in range(len(om))]
        p = sum(w / (1 + (x / q["length"]) ** q["homophily"]) for w, x in zip(om, d))
        assert p.sum() == pytest.approx(M, rel=1e-4)
        assert compare_with_probabilities(net, p, d[0]) < 3
        if q["homophily"] >= 1.6 and len(om) == 1:                    # Boguna et al.'s mean degree on an endless line, at unit density
            assert q["length"] == pytest.approx(q["length_infinite_size"], rel=.06)


def test_segregation_reaches_its_equilibrium():
    """A link of length d is moved at a rate proportional to d, to a random pair: detailed balance gives simple graphs
    with weight prod(1/d), that is independent links with odds c/d."""
    N_ = nets("segregation")
    share = []
    for net in N_:
        x = np.stack([net.node[k] for k in ("trait0", "trait1") if k in net.node], 1)
        d = np.sqrt(((x[IU[0]] - x[IU[1]]) ** 2).sum(1))
        if net.params["duration"] == 3000:
            c = brentq(lambda c: (c / (c + d)).sum() - M, 1e-9, 1)
            assert compare_with_probabilities(net, c / (c + d), d) < 3
        if "block" in net.node:
            b = net.node["block"][net.edges]
            share.append((b[:, 0] == b[:, 1]).mean())
    assert .2 < share[0] < share[1] < share[2] == 1
    d0, d1 = [np.abs(n.node["trait0"][n.edges[:, 0]] - n.node["trait0"][n.edges[:, 1]]).mean() for n in N_[:2]]
    assert d1 < d0 < 1 / 3


def test_coevolving_voter_both_phases():
    big = []
    for net in nets("coevolving_voter"):
        g = net.node["opinion"]
        assert (g[net.edges[:, 0]] == g[net.edges[:, 1]]).all()       # consensus inside every component
        size = np.bincount(g)
        big.append(size.max() / N)
        if net.params["phi"] >= .95:                                  # rewiring wins: groups keep about their initial, Poisson sizes
            s, want = size[size > 0], net.params["people_per_opinion"]
            assert s.mean() == pytest.approx(want, rel=.1) and s.std() < 3 * np.sqrt(want)
    assert min(big[:2]) > .9 and max(big[5:]) < .2 and (np.diff(big[:7]) < .05).all()


def test_triadic_closure_against_a_plain_implementation():
    """The rules of Davidsen et al. with sets, averaged over time after the start is forgotten."""
    p = 0.0785
    rng = rng_for("t", "davidsen")
    nb, deg, clu = [set() for _ in range(N)], [], []
    T = int(24 * N / p)
    U = rng.random((T, 3))
    for t in range(T):
        u = int(U[t, 0] * N)
        if len(nb[u]) >= 2:
            v, w = rng.choice(sorted(nb[u]), 2, replace=False).tolist()
        else:
            v, w = u, int(U[t, 1] * N)
        if v != w:
            nb[v].add(w), nb[w].add(v)
        if U[t, 2] < p:
            u, v = rng.integers(N, size=2).tolist()
            for w in nb[u]:
                nb[w].discard(u)
            nb[u] = set()
            if u != v:
                nb[u].add(v), nb[v].add(u)
        if t > T / 2 and t % 5000 == 0:
            deg.append(sum(map(len, nb)) / N)
            if t % 40000 == 0:
                clu.append(nx.average_clustering(nx.Graph([(a, b) for a in range(N) for b in nb[a]])))
    assert np.mean(deg) == pytest.approx(8, abs=.4)                   # the turnover used does give 4000 links on average
    for net in nets("triadic_closure"):
        assert nx.average_clustering(net.to_nx()) == pytest.approx(np.mean(clu), abs=.06)
        age = net.node["steps_since_arrival"]
        assert (np.diff(age) <= 0).all() and np.median(age) == pytest.approx(np.log(2) * N / p, rel=.15)   # exponential lifetimes
        assert net.params["lifetimes"] >= 30                          # exp(-30) of the first people are left


def test_toivonen_friends_of_friends():
    """With one random contact, all links of a newcomer lie around one person; with two or more they usually do not."""
    share = []
    for net in nets("toivonen"):
        G = net.to_nx()
        ok = []
        for u in range(100, N):
            old = [v for v in G[u] if v < u]
            if len(old) > 1:
                ok.append(any(all(w == v or G.has_edge(v, w) for w in old) for v in old))
        share.append(np.mean(ok))
        q = net.params
        assert net.m / N == pytest.approx(q["initial_contacts"] * (1 + q["secondary_contacts"]), rel=.13)
    assert share[0] > .94 and share[1] > .78 and max(share[4:]) < .45


def test_popularity_similarity_links():
    for net in nets("popularity_similarity"):
        b, T, th = net.params["popularity_fading"], net.params["temperature"], net.node["angle"]
        s, cost, best = np.arange(1, N + 1.0), [], []
        old = [[] for _ in range(N)]
        for u, v in net.edges.tolist():
            old[max(u, v)].append(min(u, v))
        for u in range(5, N):
            gap = np.abs(th[:u] - th[u])
            c = s[:u] ** b * np.minimum(gap, 2 * np.pi - gap)         # popularity x similarity
            assert len(old[u]) == 4
            cost.append(np.sort(c[old[u]])), best.append(np.sort(c)[:4])
        exact = np.isclose(cost, best).all(1).mean()
        assert exact == 1 if T == 0 else exact < .5
        attract = s ** -b                                             # averaged over angles, node s gains links at a rate proportional to s^-beta
        want = np.array([4 * attract[j] * (1 / np.cumsum(attract)[max(j, 4):-1]).sum() for j in range(N)])
        k = net.degrees() - 4
        for a in (16, 64, 256):
            assert k[a:4 * a].mean() == pytest.approx(want[a:4 * a].mean(), rel=.25)
    C = [nx.average_clustering(generate(F["J.popularity_similarity"], i)[0].to_nx()) for i in (1, 4, 5)]
    assert C[0] > C[1] > C[2]                                         # clustering falls with temperature


def test_collaboration_strength_counts_papers():
    """Newman's weighting: a person's strength is the number of papers they wrote."""
    for net in nets("collaboration"):
        q = net.params
        s = np.bincount(net.edges.ravel(), np.repeat(net.w, 2), N)
        assert np.allclose(s, np.rint(s), atol=1e-6) and s.min() > .99
        if not q["mixed_sizes"]:
            assert s.sum() == pytest.approx(q["n_papers"] * q["team_size"])
            assert N / s.sum() == pytest.approx(1 - q["incumbent_probability"], abs=.03)   # share of author slots taken by newcomers
    w = [generate(F["J.collaboration"], i)[0] for i in (0, 1)]
    assert w[1].w.mean() > 1.5 * w[0].w.mean()                        # returning to past co-authors repeats ties


def test_activity_driven_degrees_and_memory():
    N_ = nets("activity_driven")
    for net in N_[:3]:
        a, q = net.node["activity"], net.params
        rate = q["steps"] * q["contacts_per_burst"] * a
        want = N * (1 - np.exp(-(rate + rate.mean()) / N))            # contacts made and received, over random partners
        k = net.degrees()
        for part in (slice(0, 50), slice(50, 300), slice(300, N)):
            assert k[part].mean() == pytest.approx(want[part].mean(), rel=.12)
        assert net.w.sum() == pytest.approx(rate.sum(), rel=.06)
    mean = [n.w.mean() for n in N_]
    assert max(mean[:3]) < 1.2 < min(mean[3:5]) and mean[3] < mean[5] < mean[7] and mean[4] < mean[6] < mean[8]


def test_synthetic_population_layers():
    for net in nets("synthetic_population"):
        h, place, (u, v) = net.node["household"], net.node["daytime_place"], net.edges.T
        home = h[u] == h[v]
        day = ~home & (place[u] == place[v]) & (place[u] >= 0)
        size = np.bincount(h)
        assert home.sum() == (size * (size - 1) // 2).sum() == net.params["links_home"]        # households are complete
        assert day.sum() == net.params["links_daytime"] and (~home & ~day).sum() == net.params["links_community"]
        assert np.median(net.w[home]) == pytest.approx(4, rel=.1) and np.median(net.w[~home & ~day]) == pytest.approx(.4, rel=.35)
        kids = net.node["age"] < 18
        assert not (kids & (size[h] < 3)).any()
        assert len(set(place[kids & (place >= 0)]) & set(place[~kids & (place >= 0)])) == 0    # classes and workplaces are separate
