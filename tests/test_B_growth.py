"""Class B: does each network grow by the rule its name says?

Degree distributions are compared with the stationary solution of the model's own rate equation, pooled over fresh networks of N nodes;
rules about who may be linked to whom (a fire spreads along links, simplices share faces) are checked on every new node.
"""
import networkx as nx
import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.families import B_growth as B
from n1000.registry import load_all
from n1000.rng import Strat, rng_for

F = load_all("B")


def nets(key):
    return [generate(F[f"B.{key}"], i)[0] for i in range(F[f"B.{key}"].n)]


def fresh(key, i, reps):
    """More networks with the parameters of instance i, from other seeds (fixed-parameter families only)."""
    f = F[f"B.{key}"]
    return [f.gen(i, r, Strat(f.name, i, f.n, r)) for r in (rng_for("t", key, i, j) for j in range(reps))]


def tail(k, at):
    return np.array([(np.concatenate(k) >= x).mean() for x in at])


def kin(net):
    return np.bincount(net.edges[:, 1], minlength=N)


def rate_equation(A, m, k0, seed):
    """P(K >= k) by the mean-field rate equation n_k' = m (A_{k-1} n_{k-1} - A_k n_k) / sum(A n), run from the seed's degrees to N nodes.

    ``m``: links per new node, or a list with one number per step. Solving it in time keeps the effect of the seed and of finite size."""
    n = np.bincount(np.asarray(seed) - k0, minlength=N + k0).astype(float)
    a = A(np.arange(len(n)) + float(k0))
    for t in range(len(seed), N):
        x = m if np.isscalar(m) else m[t]
        move = n * (1 - (1 - np.minimum(1, a / (a @ n))) ** x)       # x different nodes gain a link
        move[-1] = 0
        n -= move
        n[1:] += move[:-1]
        n[0] += 1
    return lambda at: np.array([n[max(0, j - k0):].sum() / N for j in at])


CLIQUE, CITED, WHEEL = [8] * 9, list(range(9)), [4] * 9              # seed degrees; in-degrees of the two directed seeds


def older_targets(net):
    """For each node, the older nodes it linked to on arrival."""
    out = [[] for _ in range(N)]
    for u, v in net.edges.tolist():
        out[max(u, v)].append(min(u, v))
    return out


def neighbours(net):
    nb = [set() for _ in range(N)]
    for u, v in net.edges.tolist():
        nb[u].add(v), nb[v].add(u)
    return nb


def linked_pairs(net, since=B.SEED):
    """Per new node, the number of links among the nodes it joined."""
    nb, out = neighbours(net), older_targets(net)
    return np.array([sum(y in nb[x] for j, x in enumerate(o) for y in o[:j]) for o in out[since:]])


# -- preferential attachment -------------------------------------------------------------------------------------------


def test_linear_and_uniform_attachment_match_the_rate_equation():
    at = [5, 7, 10, 15, 25, 40]
    ba = tail([n.degrees() for n in fresh("barabasi_albert", 0, 60)], at)
    assert ba[:5] == pytest.approx([20 / (x * (x + 1)) for x in at[:5]], rel=.12)        # m(m+1)/k(k+1) for a large network: exponent 3
    assert ba == pytest.approx(rate_equation(lambda k: k, 4, 4, CLIQUE)(at), rel=.1)
    un = tail([n.degrees() for n in fresh("uniform_attachment", 0, 80)], at[:5])
    assert un[:4] == pytest.approx([.8 ** (x - 4) for x in at[:4]], rel=.12)             # geometric
    assert un == pytest.approx(rate_equation(np.ones_like, 4, 4, CLIQUE)(at[:5]), rel=.1)


def test_first_mover_advantage():
    """Barabási–Albert: a node's degree goes as the square root of N over its arrival time."""
    k = np.mean([n.degrees() for n in fresh("barabasi_albert", 1, 30)], 0)
    for a, b in ((20, 40), (100, 200), (400, 800)):
        s = np.arange(a, b)
        assert k[a:b].mean() == pytest.approx((4 * np.sqrt(N / s)).mean(), rel=.08)


@pytest.mark.parametrize("a", [.5, 1, 4, 12])
def test_price(a):
    q = [np.bincount(B.grow(lambda t, k: k + a, rng_for("t", "price", a, j), directed=True)[:, 1], minlength=N) for j in range(20)]
    at = [1, 2, 4, 8, 16, 30]
    theory = rate_equation(lambda k: k + a, 4, 0, CITED)(at)
    keep = theory > 2e-3
    assert tail(q, at)[keep] == pytest.approx(theory[keep], rel=.15)


def test_price_truth_and_order():
    n = nets("price")
    a = [x.params["a"] for x in n]
    assert a == sorted(a) and all(x.truth["degree_exponent_in"] == 2 + x.params["a"] / 4 for x in n)
    assert all((np.bincount(x.edges[:, 0], minlength=N)[9:] == 4).all() and (x.edges[:, 0] > x.edges[:, 1]).all() for x in n)


@pytest.mark.parametrize("al", [.3, .6, .8])
def test_sublinear_attachment(al):
    k = [np.bincount(B.grow(lambda t, k: k ** al, rng_for("t", "nl", al, j)).ravel(), minlength=N) for j in range(20)]
    at = [5, 7, 10, 15, 25]
    assert tail(k, at) == pytest.approx(rate_equation(lambda k: k ** al, 4, 4, CLIQUE)(at), rel=.15)


def test_superlinear_attachment_condenses():
    n = nets("nonlinear_pa")
    share = [np.sort(x.degrees())[-4:].sum() / M for x in n]                             # links that touch one of the top four, roughly
    al = [x.params["alpha"] for x in n]
    assert all(s < .1 for s, a in zip(share, al) if a < .7) and all(s > .6 for s, a in zip(share, al) if a > 1.7)


def test_fitness_sets_the_growth_rate():
    """Theory: a node of fitness x that arrived at time s has degree 4 (N/s)^(x/C)."""
    assert B.fitness_constant(0) == pytest.approx(1.255, abs=.001) and B.fitness_constant(2) is None
    assert B.fitness_constant(-.99) == pytest.approx(2, abs=.03)                         # all fitnesses equal: Barabási–Albert
    x, s, k = [np.concatenate(v) for v in zip(*[(n.node["fitness"], np.arange(1., N + 1), n.degrees()) for n in fresh("fitness", 0, 20)])]
    old = (s > 30) & (s < 120)
    means = [k[old & (x > lo) & (x < lo + .2)].mean() for lo in (0, .2, .4, .6, .8)]
    want = [(4 * (N / s) ** (x / 1.255))[old & (x > lo) & (x < lo + .2)].mean() for lo in (0, .2, .4, .6, .8)]
    assert means == pytest.approx(want, rel=.2)


def test_fitness_hub_is_fit_not_old():
    for n in nets("fitness")[1:]:
        hub = n.degrees().argmax()
        assert n.node["fitness"][hub] > np.quantile(n.node["fitness"], .8)


def test_ageing_theory_against_published_limits():
    for a in (-.05, .05):
        assert B.ageing_beta(a) == pytest.approx(.5 - (1 - np.log(2)) * a, abs=.002)     # Dorogovtsev & Mendes, near alpha = 0
    assert B.ageing_beta(.98) / .02 == pytest.approx(np.log(2), abs=.01)                 # our own limit near alpha = 1, see docs/notes/B.md


@pytest.mark.parametrize("i", [1, 2, 3])
def test_ageing_growth_exponent(i):
    R = fresh("ageing", i, 40)
    beta = 1 / (R[0].truth["degree_exponent"] - 1)
    k = np.mean([n.degrees() for n in R], 0)
    s = np.arange(N)
    early = (s >= 15) & (s < 150)
    assert -np.polyfit(np.log(s[early]), np.log(k[early]), 1)[0] == pytest.approx(beta, abs=.06)


def test_strong_ageing_links_only_to_the_recent():
    span = [np.median(np.abs(np.diff(n.edges, axis=1))) for n in nets("ageing")]
    assert span == sorted(span, reverse=True) and span[0] > 250 and span[-1] < 5


def test_local_world_lies_between_uniform_and_preferential():
    t = [tail([n.degrees() for n in fresh("local_world", i, 12)], [25])[0] for i in range(2)]
    assert .8 ** 21 < 1.5 * t[0] < t[1] < 20 / (25 * 26) * 1.1


def test_homophily_shares():
    """Karimi et al.: the minority's share of the summed degree, and the share of links between groups, at every h."""
    for i, n in enumerate(nets("homophilic_pa")):
        h, f = n.params["homophily"], n.params["minority_share"]
        ba, _ = B.homophily_betas(h, f)
        C = f / (1 - ba)                                                                 # from C = f + C beta_a
        R = [n] + fresh("homophilic_pa", i, 8)
        a = np.mean([x.degrees()[x.node["block"] == 0].sum() / M for x in R])
        assert a == pytest.approx(C, rel=.08)
        cross = np.mean([(x.node["block"][x.edges[:, 0]] != x.node["block"][x.edges[:, 1]]).mean() for x in R])
        want = f * (1 - h) * (2 - C) / (h * C + (1 - h) * (2 - C)) + (1 - f) * (1 - h) * C / ((1 - h) * C + h * (2 - C))
        assert cross == pytest.approx(want, abs=.045)                                    # the theory is for infinite size: hubs fill up


# -- local rules -------------------------------------------------------------------------------------------------------


def test_holme_kim_triads():
    """Each of the three later links closes a triangle with probability p, plus a few by chance; the degree distribution stays that of p = 0."""
    for n in nets("holme_kim"):
        extra = linked_pairs(n, 100).mean() - 3 * n.params["p_triad"]
        assert -.1 < extra < 1.2
    k = [n.degrees() for n in fresh("holme_kim", 4, 15)]
    assert tail(k, [7, 10, 20, 40]) == pytest.approx([20 / (x * (x + 1)) for x in (7, 10, 20, 40)], rel=.2)


def test_copying():
    for n in nets("copying"):
        al, out = n.params["alpha"], [set(o) for o in older_targets(n)]
        shared = np.mean([max(len(out[t] & out[u]) for u in range(9, t)) for t in range(300, N, 7)])
        assert 4 * (1 - al) - .15 < shared < 4 * (1 - al) + 1.2                          # as many links as were copied, a few more by chance
    for i in (1, 4):
        R = [nets("copying")[i]]
        al = R[0].params["alpha"]
        at = [1, 2, 4, 8]
        assert tail([kin(n) for n in R], at) == pytest.approx(rate_equation(lambda q: (1 - al) * q / 4 + al, 4, 0, WHEEL)(at), rel=.2)


def test_enhanced_redirection():
    """Replay the growth: links received by the 20 largest hubs against the rule's own expectation given the network so far."""
    R = nets("enhanced_redirection")
    for n in R[:2]:
        lam, out, hubs = n.params["redirection_power"], older_targets(n), np.argsort(-n.degrees())[:20]
        k, kids = np.r_[np.full(9, 8.), np.full(N - 9, 4.)], np.full(N, 0.)
        kids[:9] = 4
        seed = {u: B.WHEEL[4 * u:4 * u + 4, 1] for u in range(9)}
        got = want = 0
        for t in range(9, N):
            h = hubs[hubs < t]
            p = np.array([(k[seed.get(v, out[v])] ** -lam).mean() for v in h]) + kids[h] / 4 * (1 - k[h] ** -lam)
            hit = np.isin(h, out[t])
            if t > 100:
                got, want = got + hit.sum(), want + (1 - (1 - p / t) ** 4).sum()
            k[out[t]] += 1
            kids[out[t]] += 1
        assert got == pytest.approx(want, rel=.12)
    only4 = [(n.degrees() == 4).mean() for n in R]
    assert only4 == sorted(only4) and only4[0] < .5 and only4[-1] > .9                  # almost everybody ends up a leaf


def test_random_walk_attachment():
    T = []
    for n in nets("random_walk_attachment"):
        T.append(nx.transitivity(n.to_nx()))
        if n.params["walk_length"] == 1:                                                 # consecutive marks are neighbours
            G = n.to_nx()
            assert all(nx.is_connected(G.subgraph(o)) for o in older_targets(n)[9:])
    assert T[0] > 2 * T[2] > 2 * T[1]                                    # odd lengths close triangles, the more the shorter
    k = [n.degrees() for n in fresh("random_walk_attachment", 1, 12)]
    assert tail(k, [7, 10, 20, 40]) == pytest.approx([20 / (x * (x + 1)) for x in (7, 10, 20, 40)], rel=.2)


def test_forest_fire_spreads_along_links():
    for n in nets("forest_fire"):
        G = n.to_nx().to_undirected()
        assert all(nx.is_connected(G.subgraph(o)) for o in older_targets(n)[1:])
    e = np.concatenate([B.burn(.4, .5, rng_for("t", "ff", j)) for j in range(10)])
    first = e[np.r_[True, np.diff(e[:, 0]) != 0]]                                        # the ambassador is written first
    late = first[:, 0] > 100
    assert ((first[late, 1] + .5) / first[late, 0]).mean() == pytest.approx(.5, abs=.012)
    x = np.array([len(B.burn(p, 0, rng_for("t", "ff0", j))) for p in (.2,) for j in range(20)])
    assert 1.15 < x.mean() / N < 1.3                                                     # one ambassador plus a burn of mean p/(1-p) = 0.25, cut short by few links


def test_forest_fire_density_table():
    for r, p in zip(B.FIRE_R, B.FIRE_P):
        m = np.median([len(B.burn(p, r, rng_for("t", "fire", r, j), stop=20000)) for j in range(25)])
        assert m == pytest.approx(M, rel=.15)


def test_jackson_rogers():
    n = nets("jackson_rogers")
    for t, o in enumerate(older_targets(n[1])):                                          # one stranger and three of the four that stranger named
        if t >= 60:
            out = older_targets(n[1]) if t == 60 else out
            assert any(set(o) - {q} <= set(out[q]) for q in o if q >= 9) or min(o) < 9
    at = [1, 2, 4, 8, 15]
    for i in (0, 2, 3, 4):
        r = n[i].params["ratio"]
        q = [kin(x) for x in fresh("jackson_rogers", i, 12)]
        theory = rate_equation(lambda k: k + 4 * r, 4, 0, WHEEL)(at)
        assert tail(q, at) == pytest.approx(theory, rel=.25)                             # the paper's mean field ignores overlaps
        assert n[i].truth["degree_exponent_in"] == pytest.approx(2 + r)


# -- duplication, deletion, merging, deactivation ----------------------------------------------------------------------


def test_duplication_mean_growth():
    """Expected links obey L(n+1) = L(n) (1 + 2(1-q)/n) + p exactly."""
    for p, q in ((.3, .5), (1, .6)):
        L = 1.
        for n in range(2, 200):
            L = L * (1 + 2 * (1 - q) / n) + p
        x = np.array([len(B.duplicate(p, q, rng_for("t", "dd", p, j), stop=10 ** 9, n=200)) for j in range(1000)])
        assert x.mean() == pytest.approx(L, abs=4 * x.std() / np.sqrt(len(x)))


def test_duplication_variants():
    n = nets("duplication_divergence")
    for x in n[:3]:
        G = x.to_nx()
        assert nx.is_bipartite(G) and nx.is_connected(G)                                 # copies never join their ancestor
    T = [nx.transitivity(x.to_nx()) for x in n[3:]]
    assert min(T) > 10 * 8 / N
    for p, q in zip(B.DUP_P, B.DUP_Q):
        m = np.median([len(B.duplicate(p, q, rng_for("t", "dup", p, j), stop=20000)) for j in range(40)])
        assert m == pytest.approx(M, rel=.2)


def test_node_deletion_rate_equation():
    """Stationary degree distribution of Moore, Ghoshal & Newman's balance equation, solved numerically."""
    R = nets("node_deletion")
    for i in (0, 1):
        r, c, K = R[i].params["deletion_rate"], int(R[i].params["links_per_new_node"]), 3000
        k = np.arange(K, dtype=float)
        grow = k * (1 + r) / 2                                                           # c k / <k>
        A = np.diag(1 + grow + r * k) - np.diag(grow[:-1], -1) - np.diag(r * k[1:], 1)   # (1-r)p_k + r p_k = p_k on the left
        p = np.linalg.solve(A, (k == c).astype(float))
        assert p.sum() == pytest.approx(1, abs=.01) and (k * p).sum() == pytest.approx(8, rel=.03)
        at = [3, 5, 8, 12, 20]
        got = tail([x.degrees() for x in [R[i]] + fresh("node_deletion", i, 3)], at)
        assert got == pytest.approx([p[x:].sum() for x in at], rel=.15)


def test_merging():
    n = nets("merging")
    assert len(n[0].edges) == M
    kmax = [np.mean([x.degrees().max() for x in [n[i]] + fresh("merging", i, 3)]) for i in range(4)]
    assert kmax == sorted(kmax, reverse=True) and kmax[0] > 1.5 * kmax[3]                # faster growth, thinner tail
    k = np.concatenate([x.degrees() for x in [n[0]] + fresh("merging", 0, 7)])
    slope = np.log((k >= 10).mean() / (k >= 60).mean()) / np.log(6)
    assert 2 < 1 + slope < 2.9                                                           # Kim et al. report 2.2 to 2.4 for large networks


def test_deactivation():
    n = nets("deactivation")
    for x in n[:3]:                                                                      # the active nodes always form a clique
        assert (linked_pairs(x, 4) == 6).all()
    C = np.mean([nx.average_clustering(x.to_nx()) for x in fresh("deactivation", 1, 4)])
    assert C == pytest.approx(5 / 6, abs=.04)
    L = [np.mean([nx.average_shortest_path_length(x.to_nx()) for x in fresh("deactivation", i, 8)]) for i in (1, 3, 4)]
    assert L[0] > 1.3 * L[1] > 1.3 * 1.15 * L[2]                                         # random links make the chain a small world


def test_deactivation_degrees():
    for i, a in ((1, 4), (2, 12)):
        q = [x.degrees()[:900] - 4 for x in fresh("deactivation", i, 20)]                # links received; the youngest are still active
        c, at = (a + 4) / 5, [1, 2, 5, 10, 20]                                           # retirement rate that makes the mean equal 4
        assert tail(q, at) == pytest.approx([np.prod([(a - c + j) / (a + j) for j in range(x)]) for x in at], rel=.15)


def test_accelerated():
    """Links per step grow as t^alpha; replaying the growth, sites with five or more links get the share of links that the rule gives them."""
    rng = rng_for("t", "acc")
    for n in nets("accelerated"):
        out = older_targets(n)
        assert sum(map(len, out[500:])) / M == pytest.approx(1 - .5 ** (1 + n.params["alpha"]), abs=.01)
        w, got, want = np.full(N, .1), 0, []
        for t in range(1, N):
            if 0 < len(out[t]) < t:
                got += (w[out[t]] > 5).sum()
                want.append(np.mean([(w[rng.choice(t, len(out[t]), replace=False, p=w[:t] / w[:t].sum())] > 5).sum() for _ in range(3)]))
            w[out[t]] += 1
        assert got == pytest.approx(sum(want), abs=4 * np.sqrt(M * .25)) and .3 * M < got < .97 * M


# -- simplices ---------------------------------------------------------------------------------------------------------


def test_simplicial_growth():
    """Every new node closes a 4-simplex on an existing face; degree distributions follow from counting faces."""
    n = nets("simplicial_growth")
    reuse = []
    for x in n:
        assert (linked_pairs(x, 5) == 6).all()
        faces = [tuple(sorted(o)) for o in older_targets(x)[5:]]
        reuse.append(1 - len(set(faces)) / len(faces))
    assert reuse[0] == reuse[3] == 0 and 0 < reuse[1] < reuse[2]                          # flavour -1: no face is used twice
    for i, (s, share) in enumerate([(-1, 3), (0, 4), (1, 5)]):
        # a node in j simplices lies on 4 + (3 + s)(j - 1) units of attachment weight out of share * t
        q = rate_equation(lambda j: 4 + (3 + s) * (j - 1), 4, 1, [1] * 5)         # each step hits one face, so four nodes
        at = [2, 4, 8, 16]
        assert tail([x.degrees() - 3 for x in fresh("simplicial_growth", i, 15)], at) == pytest.approx(q(at), rel=.15)
        assert n[i].truth["degree_exponent"] == pytest.approx(1 + share / (3 + s))
