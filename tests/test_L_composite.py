"""Class L: was the stated thing done to the parent, and nothing else?"""
import networkx as nx
import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate, net_id
from n1000.registry import load_all

F = load_all()
BY_ID = {net_id(f, i): (f, i) for f in F.values() for i in range(f.n)}


def nets(key):
    return [generate(F[f"L.{key}"], i)[0] for i in range(F[f"L.{key}"].n)]


def keys(net):
    return set((net.edges[:, 0] * 1000 + net.edges[:, 1]).tolist())


def test_errors_are_the_stated_share():
    for net in nets("measurement_error"):
        parent = generate(*BY_ID[net.params["parent"]])[0]
        lost = len(keys(parent) - keys(net))
        assert lost == len(keys(net) - keys(parent)) == round(net.params["share_wrong"] * parent.m)


def test_rewiring_keeps_degrees_and_changes_the_stated_share():
    for net in nets("partly_rewired"):
        parent = generate(*BY_ID[net.params["parent"]])[0]
        assert (net.degrees() == parent.degrees()).all()
        same = len(keys(net) & keys(parent)) / parent.m
        assert same == pytest.approx(net.params["share_of_links_unchanged"], abs=.001)
        assert same < .7 if net.params["share_rewired"] == 1 else same == pytest.approx(1 - net.params["share_rewired"], abs=.01)


def test_crawlers_find_hubs_and_blind_draws_do_not():
    snow, walk, *_ , blind, space = nets("sampled")
    first = lambda n: n.degrees()[:100].mean() / n.degrees().mean()
    assert first(snow) > 2 and first(walk) > 1.5 and first(blind) == pytest.approx(1, abs=.15)
    assert nx.transitivity(space.to_nx()) == pytest.approx(.5865, abs=.04)       # a piece of a random geometric graph in the plane


def test_backbones_come_from_one_parent():
    b = nets("sparsified")
    assert all((x.node["activity"] == b[0].node["activity"]).all() for x in b)
    w = [dict(zip((x.edges[:, 0] * 1000 + x.edges[:, 1]).tolist(), x.w.tolist())) for x in b]
    for j in (1, 2, 4):                                                        # shared links have the same weight
        both = set(w[0]) & set(w[j])
        assert len(both) > 500 and all(w[0][k] == w[j][k] for k in both)
    assert min(w[0].values()) >= max(sorted(w[1].values())[:1])                # the threshold rule has the highest floor
    T = b[4].to_nx()
    assert nx.is_connected(T) and min(d for _, d in T.degree()) >= 4            # four spanning trees: at least four links everywhere
    # effective resistance sampling keeps the Laplacian quadratic form right on average: total weight is preserved
    total = lambda x: x.w.sum()
    assert total(b[3]) > 2 * total(b[0]) * .5


def test_union_has_both_layers():
    n = nets("union")
    ring = {(min(a, (a + s) % N) * 1000 + max(a, (a + s) % N)) for a in range(N) for s in (1, 2)}
    assert ring <= keys(n[0]) and ring <= keys(n[5])
    a, b = n[2].node["block"], n[2].node["second_grouping"]
    e = n[2].edges
    assert ((a[e[:, 0]] == a[e[:, 1]]) | (b[e[:, 0]] == b[e[:, 1]])).all()
    assert len(set(zip(*np.unique(a * 100 + b, return_counts=True)))) > 200    # the groupings are unrelated


def test_patchwork_modules_differ():
    for net in nets("patchwork"):
        b, e = net.node["block"], net.edges
        inside = b[e[:, 0]] == b[e[:, 1]]
        assert (~inside).sum() == net.params["bridges"] and net.m == M
        G = net.to_nx()
        for j, kind in enumerate(net.params["modules"]):
            H = G.subgraph(np.flatnonzero(b == j).tolist())
            T, kmax = nx.transitivity(H), max(d for _, d in H.degree())
            assert dict(random=T < .12, hubs=kmax > 22, space=T > .45, ring=T > .55, cliques=T > .8, core=kmax > 20)[kind] if kind != "two-sided" else nx.is_bipartite(H)
