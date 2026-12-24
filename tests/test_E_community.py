"""Class E: are the planted groups, hierarchies and overlaps the ones each card describes?"""
import math
from functools import lru_cache

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import eigs

from n1000 import M, N
from n1000.build import generate
from n1000.families.E_community import _bounded_power, _independent, _kmin_for
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("E")
IU = np.triu_indices(N, 1)


@lru_cache(None)
def net(key, i):
    return generate(F[f"E.{key}"], i)[0]


def nets(key):
    return [net(key, i) for i in range(F[f"E.{key}"].n)]


def dense(n):
    A = np.zeros((N, N), bool)
    A[n.edges[:, 0], n.edges[:, 1]] = 1
    return A if n.directed else A | A.T


def inside(n, b=None):
    """Share of links inside blocks."""
    b = n.node["block"] if b is None else b
    return (b[n.edges[:, 0]] == b[n.edges[:, 1]]).mean()


def se(p):
    return math.sqrt(max(p * (1 - p), 1e-4) / M)


def test_independent_links_are_exact_even_when_dense():
    """A block with link probability 0.9 must come out at 0.9 although the total is conditioned."""
    R = np.zeros((N, N))
    R[:60, :60], R[60:, 60:] = .9, (M - .9 * 1770) / (940 * 939 / 2)
    d = [(_independent(R, rng_for("t", j)) < 60).all(1).sum() / 1770 for j in range(8)]
    assert np.mean(d) == pytest.approx(.9, abs=4 * math.sqrt(.09 / 1770 / 8))


def test_planted_partitions_have_their_mixing_and_modularity():
    for n in [n for n in nets("sbm_assortative") + nets("sbm_disassortative") if "detectability" in n.truth]:
        mu, q = n.truth["mixing"], n.truth["n_blocks"]
        assert inside(n) == pytest.approx(1 - mu, abs=4 * se(mu))
        k = np.bincount(n.node["block"], n.degrees()) / (2 * M)
        assert inside(n) - (k ** 2).sum() == pytest.approx(n.truth["expected_modularity"], abs=.04)
        cin, cout = (1 - mu) * 8 * q, mu * 8 * q / (q - 1)           # the definition of detectability in the design
        assert n.truth["detectability"] == pytest.approx(abs(cin - cout) / (q * math.sqrt(8)), rel=1e-6)


def nonbacktracking_overlap(n):
    """Agreement of the second non-backtracking eigenvector with a planted split in two, rescaled so that chance is 0."""
    A, k = n.matrix(), n.degrees()
    B = sp.bmat([[None, sp.diags(k - 1.)], [-sp.eye(N), sp.csr_matrix(A)]]).tocsr()
    val, vec = eigs(B.astype(float), k=6, which="LM", v0=np.ones(2 * N))
    real = [j for j in np.argsort(-abs(val)) if abs(val[j].imag) < 1e-6][1:4]      # the first one only reflects the mean degree
    b = n.node["block"]
    return max(abs(2 * ((vec[N:, j].real > 0) == b).mean() - 1) for j in real) if real else 0.


def test_detectability_separates_what_can_be_found():
    """Two groups at 0.6 cannot be recovered; at 2.4 nearly every node can. Same for groups that avoid themselves."""
    by_det = {(k, round(n.truth["detectability"], 1)): n for k in ("sbm_assortative", "sbm_disassortative") for n in nets(k) if n.truth["n_blocks"] == 2 and "detectability" in n.truth}
    x = {k: nonbacktracking_overlap(n) for k, n in by_det.items()}
    assert x["sbm_assortative", 2.4] > .85 and x["sbm_disassortative", 1.6] > .4 and x["sbm_assortative", .6] < .3, x


def test_disassortative_patterns():
    n = net("sbm_disassortative", 3)                                 # a ring of six groups: links only between neighbours on the ring
    d = np.abs(np.diff(n.node["block"][n.edges], axis=1)).ravel()
    assert set(d.tolist()) == {1, 5}
    for i in (4, 5):
        n = net("sbm_disassortative", i)
        assert inside(n) < .02
    b = net("sbm_disassortative", 4).node["block"]
    C = np.zeros((10, 10)); np.add.at(C, tuple(b[net("sbm_disassortative", 4).edges].T), 1); C += C.T
    assert ((C > 100).sum(1) == 3).all()                             # every group has three partners


def test_block_chains_are_long_without_triangles():
    from scipy.sparse.csgraph import shortest_path
    for n in nets("block_chain"):
        b, p, q = n.node["block"], n.params, n.truth["n_blocks"]
        gap = np.abs(b[:, None] - b)
        sep = np.minimum(gap, q - gap) if p["closed_ring"] else gap
        hop, u, v = sep[tuple(n.edges.T)], *n.edges.T
        assert hop.max() == 1 and (hop.min() == 0) == p["links_within_blocks"]
        assert (gap[u, v] == q - 1).any() == p["closed_ring"]
        s = np.bincount(b).astype(float)                             # one rate for every allowed pair
        size = [s * (s - 1) / 2 * p["links_within_blocks"], s * np.roll(s, -1) * np.r_[np.ones(q - 1), p["closed_ring"]]]
        got = np.bincount(np.minimum(b[u], b[v])[(hop == 1) & (gap[u, v] == 1)], minlength=q)[:q - 1]
        want = M * size[1][:q - 1] / (size[0].sum() + size[1].sum())
        assert ((got - want) ** 2 / want).mean() < 1.8
        D = shortest_path(n.matrix(), unweighted=True)
        ok = np.isfinite(D) & (D > 0)
        assert (D[ok] >= sep[ok]).all()                              # no shortcut along the chain
        extra = D[ok].mean() - p["mean_block_separation"]            # beyond the block separation, only a short search within the target block
        assert 0 < extra < 4.5
        assert nx.transitivity(n.to_nx()) < (.1 if p["links_within_blocks"] else 1e-9)
        assert D[ok].mean() > 1.3 * 3.6                              # a random graph with these nodes and links has 3.6


def test_core_periphery_densities():
    for n in nets("core_periphery")[:6]:
        A, p, nc = dense(n), n.params, n.params["core_size"]
        got = [A[:nc, :nc].sum() / (nc * (nc - 1)), A[:nc, nc:].mean(), A[nc:, nc:].sum() / ((N - nc) * (N - nc - 1))]
        want = [p["p_core"], p["p_core_periphery"], p["p_periphery"]]
        size = [nc * (nc - 1) / 2, nc * (N - nc), (N - nc) * (N - nc - 1) / 2]
        for g, w, s in zip(got, want, size):
            assert g == pytest.approx(w, abs=4.5 * math.sqrt(w / s))
        assert want[0] > want[1] > want[2]
    n = net("core_periphery", 6)                                     # shells: density depends on the outer of the two shells
    A, b = dense(n), n.node["block"]
    for s in (3, 4):
        assert A[np.ix_(b == s, b < s)].mean() == pytest.approx(A[np.ix_(b == s, b == s)].mean(), rel=.2)
    n = net("core_periphery", 7)
    x = n.node["depth"]
    R = (np.maximum(x[:, None], x) + .05) ** -1.6
    assert np.log(R[tuple(n.edges.T)]).mean() == pytest.approx((R[IU] * np.log(R[IU])).sum() / R[IU].sum(), abs=.05)


def test_pairs_of_cores_have_no_periphery_links_of_their_own():
    for n in nets("multi_core_periphery"):
        A, b, c, q = dense(n), n.node["block"], n.node["core"] > 0, n.truth["n_blocks"]
        same = (b[:, None] == b) & (b < q)[:, None]
        touch, peri = same & (c[:, None] | c), same & ~(c[:, None] | c)
        between = ~same
        for X in (touch, peri, between):
            np.fill_diagonal(X, False)
        assert A[touch].mean() > 20 * A[between].mean()
        se_ = math.sqrt(2 * A[between].mean() / peri.sum())
        assert A[peri].mean() == pytest.approx(A[between].mean(), abs=4 * se_)
        assert A[touch].sum() / A.sum() == pytest.approx(1 - n.params["noise_share"], abs=4 * se(.1))


def test_degree_corrected_blocks_keep_degrees_and_mixing():
    for n in nets("degree_corrected_sbm"):
        k, w = n.degrees(), n.node["expected_degree"]
        assert np.corrcoef(k, w)[0, 1] > .8
        assert ((k - w) ** 2 / w)[w < 40].mean() == pytest.approx(1, abs=.25)   # Poisson scatter; hubs lose a little to merged links
        assert inside(n) == pytest.approx(1 - n.truth["mixing"], abs=.05)
        assert w[n.node["block"] == 0].std() > .4 * w[n.node["block"] == 0].mean()


def test_lfr_mixing_is_the_same_for_every_degree():
    for n in nets("lfr"):
        b, k, mu, p = n.node["block"], n.degrees(), n.params["mu"], n.params
        out = np.bincount(n.edges.ravel(), np.repeat(b[n.edges[:, 0]] != b[n.edges[:, 1]], 2), N)
        assert inside(n) == pytest.approx(1 - mu, abs=.02)
        for part in (k <= np.median(k), k > np.quantile(k, .9)):
            assert out[part].sum() / k[part].sum() == pytest.approx(mu, abs=.05)
        s = np.bincount(b)
        assert s.sum() == N and s.min() >= p["s_min"] and s.max() <= p["s_max"] and ((k - out) < s[b]).all() and k.max() <= p["k_max"]


def test_lfr_laws():
    """The bounded power laws have the right mean and distribution."""
    for g, kmax in ((2.2, 50), (3.0, 80)):
        lo = _kmin_for(g, kmax)
        x = _bounded_power(g, lo, kmax, rng_for("t", g), 200000)
        assert x.mean() == pytest.approx(8, rel=.02) and x.min() >= lo
        mid = math.sqrt(lo * kmax)
        a = 1 - g
        assert (x > mid).mean() == pytest.approx((mid ** a - kmax ** a) / (lo ** a - kmax ** a), abs=.01)


def test_hierarchical_random_graph_levels():
    """Balanced trees: links between the two halves at each level against size^-a times the number of pairs."""
    for i in range(4):
        n = net("hierarchical_random_graph", i)
        a = n.params["decay_with_size"]
        lo, hi, lev = np.zeros(M, int), np.full(M, N), np.full(M, -1)
        u, v = np.sort(n.edges, 1).T
        exp, blocks = [], [(0, N)]
        for d in range(6):                                           # follow each link down to the ancestor that separates its ends
            exp.append(sum((mid := s + min(max(round((t - s) * .5), 1), t - s - 1)) and (mid - s) * (t - mid) * (t - s) ** -a for s, t in blocks))
            blocks = [x for s, t in blocks for x in ((s, s + round((t - s) * .5)), (s + round((t - s) * .5), t))]
            mid = lo + np.rint((hi - lo) * .5).astype(int)
            cut = (lev < 0) & (u < mid) & (v >= mid)
            lev[cut] = d
            right = u >= mid
            lo, hi = np.where((lev < 0) & right, mid, lo), np.where((lev < 0) & ~right, mid, hi)
        got = np.bincount(lev[lev >= 0], minlength=6)
        want = np.array(exp) / exp[0] * got[0]
        assert (np.abs(got[1:] - want[1:]) < 5 * np.sqrt(want[1:] + (want[1:] / want[0]) ** 2 * want[0]) + 1).all(), (i, got, want)
    alt = net("hierarchical_random_graph", 7)
    x = [1 - inside(alt, np.arange(N) // (N // 2 ** d)) for d in (1, 2, 3)]          # share of links that cross at each scale
    per_pair = np.diff([0] + x) / np.array([1, .5, .25])
    assert per_pair[1] > 10 * per_pair[0] and per_pair[1] > 5 * per_pair[2]          # sparse, dense, sparse


def test_nested_modules_have_the_two_inner_degrees():
    for n in nets("nested_modules"):
        p = n.params
        small, big = inside(n, n.node["block_small"]), inside(n)
        assert small * 8 == pytest.approx(p["z_in1"], abs=.3) and (big - small) * 8 == pytest.approx(p["z_in2"], abs=.3)
        assert (n.node["block_small"] // p["small_per_large"] == n.node["block"]).all()


def test_mixed_membership_kernel():
    """Average link probability over the links that occurred, against its expectation under pi B pi'."""
    for n in nets("mixed_membership"):
        q, eps = n.params["n_blocks"], n.params["between_over_within"]
        pi = np.stack([n.node[f"membership_{j}"] for j in range(q)], 1)
        assert np.allclose(pi.sum(1), 1)
        B = np.full((q, q), eps) + (1 - eps) * np.eye(q) if eps else np.array([[.05, 1, .05], [1, .05, .05], [.05, .05, 1]])
        P = (pi @ B @ pi.T)
        assert P[tuple(n.edges.T)].mean() == pytest.approx((P[IU] ** 2).sum() / P[IU].sum(), rel=.05)
    purity = [np.max([n.node[f"membership_{j}"] for j in range(3)], 0).mean() for n in nets("mixed_membership")[:2]]
    assert purity[0] > .9 > purity[1]


def test_shared_groups_add_chances():
    """Overlaps are denser: with equal groups, sharing two gives 1 - (1 - p)^2."""
    for i in range(2):
        n = net("affiliation_overlap", i)
        q = n.params["n_groups"]
        Fm = np.stack([n.node[f"in_group_{j}"] for j in range(q)], 1)
        A, shared = dense(n)[IU], (Fm @ Fm.T)[IU]
        d = [A[shared == s].mean() for s in range(3)]
        p, eps = n.params["p_smallest_group"], n.params["background"]
        for s in range(3):
            w = 1 - (1 - eps) * (1 - p) ** s
            assert d[s] == pytest.approx(w, abs=4 * math.sqrt(w / (shared == s).sum()))
    for n in nets("affiliation_overlap")[2:]:
        Fm = np.stack([n.node[f"in_group_{j}"] for j in range(n.params["n_groups"])], 1)
        A, shared = dense(n)[IU], (Fm @ Fm.T)[IU]
        d = [A[shared == s].mean() for s in range(3)]
        assert d[0] < .1 * d[1] and d[1] < .8 * d[2] and Fm.sum(1).min() >= 1


def test_bter_degrees_and_block_density():
    for n in nets("bter"):
        k, want, b, p = n.degrees(), n.node["desired_degree"], n.node["block"], n.params
        assert np.corrcoef(k, want)[0, 1] > .85 and np.abs(k[want <= 10].mean() / want[want <= 10].mean() - 1) < .15
        A, got, exp, var = dense(n), 0, 0, 0
        for c in range(b.max()):                                     # all but the last, incomplete group
            J = np.flatnonzero(b == c)
            if len(J) < 3:
                continue
            assert len(J) == want[J].min() + 1
            r = np.clip(p["rho"] * (1 - p["eta"] * (math.log(want[J].min() + 1) / math.log(want.max() + 1)) ** 2), 0, 1)
            pairs = len(J) * (len(J) - 1) / 2
            got, exp, var = got + A[np.ix_(J, J)].sum() / 2, exp + r * pairs, var + r * (1 - r) * pairs
        assert exp - 4 * math.sqrt(var) < got < exp + 4 * math.sqrt(var) + .04 * M      # the second phase adds a few links inside groups
        assert nx.transitivity(n.to_nx()) > .05


def test_caveman():
    n = net("caveman", 0)
    b, s = n.node["block"], np.bincount(n.node["block"])
    e = b[n.edges]
    within = np.bincount(e[e[:, 0] == e[:, 1], 0])
    assert (within == s * (s - 1) // 2 - 1).all()                    # a clique short of one link
    out = e[e[:, 0] != e[:, 1]]
    assert len(out) == len(s) and set(np.abs(np.diff(out, axis=1)).ravel().tolist()) == {1, len(s) - 1}
    for n in nets("caveman")[1:]:
        q, p = n.truth["n_blocks"], n.params["rewired"]
        want = (1 - q / M) * p + q / M
        assert 1 - inside(n) == pytest.approx(want, abs=4 * se(want) + .01)


def test_bipartite_configuration():
    for n in nets("bipartite_config"):
        t, p = n.params["n_first"], n.params
        assert (n.edges[:, 0] < t).all() and (n.edges[:, 1] >= t).all() and n.degrees().min() >= 1
        ka, kb = n.degrees()[:t], n.degrees()[t:]
        for k, law in ((ka, p["degrees_first"]), (kb, p["degrees_second"])):
            if law == "equal":
                assert np.ptp(k) <= 0
            if str(law).startswith("power"):
                assert k.max() > 8 * np.median(k)
        A = dense(n)[:t, t:]                                         # P(link) = k_u k_v / m away from saturation: compare on the busier half
        a, c = np.argsort(-ka)[t // 10: t // 2], np.argsort(-kb)[(N - t) // 10: (N - t) // 2]
        want = ka[a].sum() * kb[c].sum() / M
        assert A[np.ix_(a, c)].sum() == pytest.approx(want, rel=.15)


def nestedness(A):
    """Mean overlap of neighbourhoods: for each pair on the first side, shared partners over the smaller degree."""
    A = A[A.sum(1) > 0].astype(float)
    k = A.sum(1)
    O = (A @ A.T) / np.minimum(k[:, None], k)
    return O[np.triu_indices(len(k), 1)].mean()


def test_nestedness_from_perfect_to_random():
    ns = nets("nested_bipartite")
    t = ns[0].params["n_first"]
    A = dense(ns[0])[:t, t:]
    assert (A[1:] <= A[:-1]).all() and (A[:, 1:] <= A[:, :-1]).all()  # every neighbourhood is contained in the one before
    x = [nestedness(dense(n)[:t, t:]) for n in ns[:5]]
    assert x[0] == 1 and all(a > 1.5 * b for a, b in zip(x, x[1:]))
    for n in ns[5:]:
        m = n.node["module"]
        assert 1 - inside(n, m) == pytest.approx(n.params["random_share"] * (1 - 1 / n.params["modules"]), abs=.02)
        J = np.flatnonzero(m == 0)
        assert nestedness(dense(n)[np.ix_(J[J < t], J[J >= t])]) > .6


def test_geometric_blocks_follow_the_two_radii():
    for n in nets("geometric_blocks"):
        x = n.pos / np.linalg.norm(n.pos, axis=1, keepdims=True)
        D = np.arccos(np.clip(x @ x.T, -1, 1)) / (2 * np.pi if n.params["space"] == "circle" else 1)
        b, r = n.node["block"], n.params["r_within"]
        rule = D <= np.where(b[:, None] == b, r, r * n.params["r_between_over_r_within"]) * (1 + 1e-9)
        assert (rule[IU] != dense(n)[IU]).sum() <= 2
        corr = [np.abs(x[b == c].mean(0)).max() for c in range(b.max() + 1)]
        assert max(corr) < 5 / math.sqrt((b == 0).sum())             # groups are not regions: each is spread over the whole space


def test_directed_blocks_match_their_rates():
    for n in nets("directed_blocks"):
        b, R, A = n.node["block"], np.array(n.params["block_rates"]), dense(n)
        s = np.bincount(b).astype(float)
        E = R * np.outer(s, s)
        E *= M / E.sum()
        O = np.zeros_like(R); np.add.at(O, tuple(b[n.edges].T), 1)
        assert (np.abs(O - E) < 5 * np.sqrt(E * (1 + n.params["reciprocity_within"])) + 3).all(), n.params["pattern"]
        rec = (A & A.T).sum() / M
        if "expected_reciprocity" in n.truth:
            assert rec == pytest.approx(n.truth["expected_reciprocity"], abs=.04) and rec > .4
        else:
            assert rec < .06
    O = np.zeros((6, 6)); n = net("directed_blocks", 1); np.add.at(O, tuple(n.node["block"][n.edges].T), 1)
    assert np.diag(O, 1).sum() > .75 * M and np.diag(O, -1).sum() < .05 * M      # the chain runs one way
