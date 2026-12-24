"""Class K: does each network follow the rules of the model it is named after?"""
import functools

import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.families import K_natural as K
from n1000.registry import load_all
from n1000.rng import Strat, rng_for

F = load_all("K")


@functools.lru_cache(None)
def net(key, i):
    return generate(F[f"K.{key}"], i)[0]


def nets(key):
    return [net(key, i) for i in range(F[f"K.{key}"].n)]


def raw(key, i):
    """The network straight from the generator, with its links in the order in which they were made."""
    rng = rng_for("test", key, i)
    return F[f"K.{key}"].gen(i, rng, Strat(f"K.{key}", i, F[f"K.{key}"].n, rng))


def k_in(n):
    return np.bincount(n.edges[:, 1], minlength=N)


def k_out(n):
    return np.bincount(n.edges[:, 0], minlength=N)


def dense(n):
    A = np.zeros((N, N), bool)
    A[n.edges[:, 0], n.edges[:, 1]] = True
    return A


# -- food webs


def test_cascade_basal_species_and_appetites():
    """A species at height n has no prey with probability (1 + 8n/a)^-a, or exp(-8n) if all appetites are equal."""
    h = (np.arange(N) + .5) / N
    for n in nets("food_web_cascade"):
        assert (n.edges[:, 0] < n.edges[:, 1]).all()
        a = n.params["appetite_shape"]
        want = np.exp(-8 * h).mean() if a == "all equal" else ((1 + 8 * h / a) ** -a).mean()
        assert (k_in(n) == 0).mean() == pytest.approx(want, abs=.045)
        lam = n.node["appetite"] * np.arange(N)
        lam *= M / lam.sum()                                         # the number of arcs is fixed, so only relative appetites count
        assert ((k_in(n) - lam) ** 2).sum() / M == pytest.approx(1, abs=.25)


def runs(n):
    """Number of separate stretches of prey per predator with at least four prey, the predator itself being skipped."""
    out = []
    for v in np.flatnonzero(k_in(n) >= 4):
        prey = np.sort(n.edges[n.edges[:, 1] == v, 0])
        prey = prey - (prey > v)
        out.append(1 + (np.diff(prey) > 1).sum())
    return np.array(out)


def test_niche_diets_are_intervals_and_get_looser():
    N_ = nets("food_web_niche")
    assert (runs(N_[0]) == 1).all() and (runs(N_[1]) == 1).all()
    assert 1 < runs(N_[2]).mean() < runs(N_[3]).mean() < runs(net("food_web_cascade", 2)).mean() + .5
    assert 1 < runs(N_[6]).mean() < runs(N_[3]).mean()                # soft edges, but still a window
    for n in N_:
        assert not ((k_in(n) == 0) & (k_out(n) == 0)).any()          # no isolated species
        up = n.edges[:, 0] > n.edges[:, 1]
        assert up.mean() < .05                                       # food comes from below, with rare exceptions
        low, high = k_in(n)[:500].sum(), k_in(n)[500:].sum()
        assert high / low == pytest.approx(3, rel=.25)               # feeding range proportional to the niche value


def test_nested_hierarchy_consumers_share_prey():
    """Relatives share prey: among predators with a prey in common, diets overlap more than in the generalised cascade."""
    def overlap(n):
        A = dense(n).astype(int)
        C = np.triu(A.T @ A, 1)
        return (C >= 2).sum() / (C >= 1).sum()
    base = overlap(net("food_web_cascade", 2))
    assert all(overlap(net("food_web_niche", i)) > 1.25 * base for i in (4, 5))


# -- brains


def brain_distance(x, side):
    """Written out again: straight inside a hemisphere, by way of the nearest of nine points on the midline between them."""
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    via = np.full((N, N), np.inf)
    for y in np.linspace(-14.4, 14.4, 9):
        d = np.sqrt(((x - [0, y, 0]) ** 2).sum(1))
        via = np.minimum(via, d[:, None] + d[None])
    D = np.where(side[:, None] == side[None], D, via)
    np.fill_diagonal(D, np.inf)
    return D


def test_axon_lengths_are_exponential():
    for i, n in enumerate(nets("cortex_distance_rule")):
        D = brain_distance(n.pos, n.node["hemisphere"])
        lam = n.params["decay_per_mm"]
        d = D[n.edges[:, 0], n.edges[:, 1]]
        bins = np.arange(6, 41 if lam < .1 else 31 if lam < .2 else 21)
        made = np.histogram(d, bins)[0]
        ok = made > 0                                                # the connections are the first axons, so their lengths follow p(d)
        assert np.polyfit(bins[:-1][ok], np.log(made[ok]), 1, w=np.sqrt(made[ok]))[0] == pytest.approx(-lam, abs=.02 + .12 * lam), i
        b, pairs = np.floor(d).astype(int), np.bincount(np.floor(D[np.isfinite(D)]).astype(int))
        p = np.exp(-lam * b) * (1 - np.exp(-lam)) if lam else np.full(M, 1 / len(pairs))
        later = K.AXONS * p / pairs[b]                               # axons expected on a pair at this distance; one is there by selection
        for near in (b < 8, b >= 8):
            want = later[near].sum()
            assert (n.w[near] - 1).sum() == pytest.approx(want, abs=3 * np.sqrt(want) + .07 * want), i     # counting noise, and the axons already used
    x = net("cortex_distance_rule", 0).pos
    assert np.allclose(x[:500] * [-1, 1, 1], x[500:]) and x[500:, 0].min() > 0


def wiring_score(A, D, rule, eta, gamma):
    """The probability of every pair, from the adjacency matrix alone."""
    A = A.astype(float)
    k = A.sum(1)
    C = A @ A
    if rule == "common neighbours":
        T = C
    elif rule == "matching":                                         # shared neighbours over all neighbours, each other left out
        den = k[:, None] + k[None] - 2 * A
        T = np.divide(2 * C, den, out=np.zeros_like(C), where=den > 0)
    elif rule.startswith("degree"):
        T = (k[:, None] + k[None]) / 2 if rule.endswith("average") else np.outer(k, k)
    else:
        c = np.divide((C * A).sum(1), k * (k - 1), out=np.zeros(N), where=k > 1)
        T = (c[:, None] + c[None]) / 2 if rule.endswith("average") else np.outer(c, c)
    P = D ** eta * (T + 1e-5) ** gamma * (1 - A)
    return np.triu(P, 1)


@pytest.mark.parametrize("i", range(8))
def test_connectome_wiring_rule(i):
    """Replay: the links that were added are the likely ones under the stated rule, and less likely under altered exponents."""
    n = raw("connectome_generative", i)
    rule, eta, gamma = K.WIRING[i]
    x = n.pos
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)) + np.eye(N)
    A = np.zeros((N, N), bool)
    u, ll, pit = 0, np.zeros(4), []
    rng = rng_for("test", "pit", i)
    for t in np.linspace(300, M - 1, 45).astype(int):
        while u < t:
            a, b = n.edges[u]
            A[a, b] = A[b, a] = True
            u += 1
        a, b = sorted(n.edges[t])
        for j, (e, g) in enumerate([(eta, gamma), (eta, 0), (eta + 1, gamma), (eta - 1, gamma)]):
            P = wiring_score(A, D, rule, e, g)
            ll[j] += np.log(P[a, b] / P.sum())
            if j == 0:
                pit.append((P[P < P[a, b]].sum() + rng.random() * P[P == P[a, b]].sum()) / P.sum())
    assert np.mean(pit) == pytest.approx(.5, abs=.16)                # uniform if the rule is right: standard error 0.043
    assert ll[0] > ll[2:].max() and (ll[0] > ll[1] or gamma < .12)


def test_hierarchical_cortex_levels():
    for n in nets("hierarchical_cortex"):
        h, m, E = n.params["levels"], n.params["submodules"], n.params["arcs_per_level"]
        assert sum(E) == M
        for l in range(1, h + 1):
            b = np.arange(N) * m ** l // N
            size = np.bincount(b)
            inside = (b[n.edges[:, 0]] == b[n.edges[:, 1]]).mean()
            want = 0                                                 # arcs of a coarser level fall inside by chance
            for j, e in enumerate(E):
                bj = np.bincount(np.arange(N) * m ** j // N)
                want += e * (1 if j >= l else (size * (size - 1.)).sum() / (bj * (bj - 1.)).sum())
            assert inside == pytest.approx(want / M, abs=.035)


def ei(i):
    n = net("excitatory_inhibitory", i)
    return n, n.node["sign"][n.edges[:, 0]], n.node["sign"][n.edges[:, 1]]


def test_dales_law_and_balance():
    """Every neuron has one sign for all its targets, and excitation and inhibition onto each kind of target cancel on average."""
    for i in range(5):
        n, pre, post = ei(i)
        assert (np.sign(n.w) == pre).all() and (n.node["sign"] == 1).sum() == 800
        assert np.abs(n.w[pre < 0]).mean() > 1.4 * n.w[pre > 0].mean()
        for target in (1, -1):
            w = n.w[post == target]
            assert abs(w.sum()) < 4 * np.sqrt((w ** 2).sum())        # w.sum() has mean 0 and about this standard error


def test_synapses_by_cell_type():
    pairs = {(1, 1): 800 * 799, (1, -1): 160000, (-1, 1): 160000, (-1, -1): 200 * 199}
    for i in range(5):
        n, pre, post = ei(i)
        rel = {k: 1 if i == 0 or k == (1, 1) else 2.5 for k in pairs}
        total = sum(rel[k] * pairs[k] for k in pairs)
        for k in pairs:
            want = M * rel[k] * pairs[k] / total
            assert ((pre == k[0]) & (post == k[1])).sum() == pytest.approx(want, abs=4 * np.sqrt(want) + .05 * want), (i, k)


def test_synaptic_strengths():
    """Spread of log strength, taken within one kind of synapse, and the stronger synapses inside assemblies."""
    for i in range(5):
        n, pre, post = ei(i)
        w = np.log(np.abs(n.w[(pre < 0) & (post > 0)]))
        assert w.std() == pytest.approx(n.params["log_strength_sd"], rel=.12)
    n, pre, post = ei(4)
    a = n.node["assembly"]
    a, b = a[n.edges[:, 0]], a[n.edges[:, 1]]
    ee = (pre > 0) & (post > 0)
    inside = ee & (a == b)
    assert inside.sum() / (ee & (a != b)).sum() == pytest.approx(30 / 9 * 79 / 80, rel=.2)      # 30 times as likely, 9 times fewer pairs
    lw = np.log(np.abs(n.w))
    assert np.exp(lw[inside].mean() - lw[ee & (a != b)].mean()) == pytest.approx(1.9, rel=.25)


def test_reach_of_excitation_and_inhibition():
    for i in (2, 3):
        n, pre, post = ei(i)
        d = n.pos[n.edges[:, 1]] - n.pos[n.edges[:, 0]]
        d = d - np.round(d)
        for sign, s in ((1, n.params["width_excitation"]), (-1, n.params["width_inhibition"])):
            assert np.sqrt((d[pre == sign] ** 2).mean()) == pytest.approx(s, rel=.1)


def test_eigenvalues_fill_the_predicted_disc():
    """Rajan and Abbott: when excitation and inhibition cancel, the eigenvalues fill a disc whose radius depends on the variances alone.

    With unequal variances they crowd towards the centre. The share beyond radius r is S, where the sum over types of f v / (r^2 + v S) is 1
    (for dense matrices; f: share of neurons, v: N times the variance of their weights, zeros included)."""
    W = ei(0)[0].matrix(weighted=True).toarray()
    f, v = np.array([.8, .2]), M / N * np.exp(.3 ** 2) * np.array([1, 16])
    r = np.abs(np.linalg.eigvals(W))
    R2 = (f * v).sum()
    assert (r ** 2 < 1.2 * R2).mean() > .985
    for x in (.3, .5, .7):
        S = np.linspace(0, 1, 10001)
        S = S[np.argmin(np.abs((f * v / (x * R2 + v * S[:, None])).sum(1) - 1))]
        assert (r ** 2 > x * R2).mean() == pytest.approx(S, abs=.08)


# -- cells


def test_gene_regulation_few_regulators_and_inherited_signs():
    for i, n in enumerate(nets("gene_regulation")):
        assert .01 < n.node["regulator"].mean() < .3
        assert k_out(n).max() > 4 * k_in(n).max()
        assert .05 < (n.w < 0).mean() < .95
    n = net("gene_regulation", 2)                                    # copies keep signs: targets with several regulators in common agree
    W = np.zeros((N, N))
    W[n.edges[:, 0], n.edges[:, 1]] = np.sign(n.w)
    W = W[n.node["regulator"] == 1]
    all_ = np.triu(np.abs(W).T @ np.abs(W), 1)
    ok = all_ >= 3
    agree = lambda W: (np.triu(W.T @ W, 1)[ok] == all_[ok]).mean()   # share of such pairs that agree on every regulator
    rng, V = rng_for("test", "signs"), W.copy()
    for row in V:                                                    # null: each regulator keeps its numbers of + and -, dealt out at random
        on = np.flatnonzero(row)
        row[on] = rng.permutation(row[on])
    assert agree(W) > 1.3 * agree(V)


def test_gene_regulation_duplicates_share_regulators():
    """More inputs kept, more regulators shared by pairs of targets, compared with what the out-degrees alone give."""
    def shared(n):
        A = dense(n).astype(float)
        C = np.triu(A.T @ A, 1)
        k = k_out(n) / N
        lam = (k ** 2).sum()
        return (C >= 4).mean() * 2 / (lam ** 4 / 24 * np.exp(-lam))
    assert shared(net("gene_regulation", 2)) > 3


def test_protein_folds():
    P = nets("protein_contact")
    sep = [n.edges.max(1) - n.edges.min(1) for n in P]
    rg = [np.sqrt(((n.pos - n.pos.mean(0)) ** 2).sum(1).mean()) for n in P]
    for n, s in zip(P, sep):
        D = np.sqrt(((n.pos[:, None] - n.pos[None]) ** 2).sum(-1))
        iu = np.triu_indices(N, 1)
        assert (s == 1).sum() == N - 1                               # the whole backbone is there
        assert D[n.edges[:, 0], n.edges[:, 1]].max() <= np.partition(D[iu], M)[M]
        far = iu[1] - iu[0] > 5
        assert (D[iu][far] < 3).sum() < 10 and (D[iu][far] < 3.8).sum() < 100    # out of half a million pairs: beads do not overlap
        assert np.abs(np.diag(D, 1) - 3.8).mean() < .25
    assert all(24 < r < 40 for r in rg[:5]) and rg[6] > 2.5 * rg[0]  # compact: about 2.2 x 1000^0.38 = 30
    helix, sheet = P[2], P[3]
    at = lambda n, s, g: (s == g).sum() / 1000
    assert at(helix, sep[2], 3) > .5 and at(helix, sep[2], 4) > .4 and at(sheet, sep[3], 3) < .2 and at(sheet, sep[3], 4) < .2
    assert np.exp(np.log(sep[0][sep[0] > 10]).mean()) > 1.2 * np.exp(np.log(sep[1][sep[1] > 10]).mean())   # tangled reaches further than crumpled
    dom = P[5].node["domain"]
    assert (dom[P[5].edges[:, 0]] != dom[P[5].edges[:, 1]]).mean() < .05


def test_helices_are_right_handed():
    n = net("protein_contact", 2)
    x, h = n.pos, n.node["structure"] == 1
    s = np.flatnonzero(h[:-3] & h[1:-2] & h[2:-1] & h[3:])
    a, b, c = x[s + 1] - x[s], x[s + 2] - x[s + 1], x[s + 3] - x[s + 2]
    assert ((np.cross(a, b) * c).sum(1) > 0).mean() > .85


def test_reactions_conserve_matter():
    for i in range(3):
        n = net("metabolic", i)
        q, size = n.node["is_reaction"], n.node["chain_length"]
        assert (q[n.edges[:, 0]] + q[n.edges[:, 1]] == 1).all()
        A = dense(n)
        first = n.params["n_molecules"] - n.params["carriers"]
        coupled = 0
        for r in np.flatnonzero(q):
            used, made = np.flatnonzero(A[:, r]), np.flatnonzero(A[r])
            if i == 0:
                a, b, c = np.sort(size[used])
                assert (used == made).all() and a + b == c
                continue
            assert size[used].sum() == size[made].sum() and (used < first).sum() == (made < first).sum() == 2
            cu, cm = used[used >= first], made[made >= first]
            assert len(cu) == len(cm) and (cm == cu + 1).all()
            coupled += len(cu)
        assert i == 0 or coupled / q.sum() == pytest.approx([1, .5][i - 1], abs=.01)
    n = net("metabolic", 4)
    assert (n.node["chain_length"][n.edges[:, 0]] < n.node["chain_length"][n.edges[:, 1]]).all()     # joining only makes longer chains


# -- words


def test_new_words_stay_in_the_neighbourhood_of_the_varied_word():
    for i in range(5):
        n = raw("semantic", i)
        nb = [{u} for u in range(N)]
        for u, v in n.edges[:6]:
            nb[u].add(v), nb[v].add(u)
        excess = []
        for t in range(4, N):
            got = n.edges[6 + 4 * (t - 4): 10 + 4 * (t - 4)]
            assert (got[:, 0] == t).all()
            i0 = int(n.node["varied_word"][t])
            assert set(got[:, 1].tolist()) <= nb[i0]
            k = np.array([len(nb[u]) - 1 for u in range(t)])
            excess.append(k[i0] / ((k ** 2).sum() / k.sum()))        # chosen in proportion to degree: mean degree <k^2>/<k>
            for u, v in got:
                nb[u].add(v), nb[v].add(u)
        assert np.mean(excess) == pytest.approx(1, abs=.15)
    r = [np.corrcoef(np.log(n.node["use"] + 1e-300), np.log(n.degrees()))[0, 1] for n in nets("semantic")[1:]]
    assert min(r) > .3                                               # words used often gather links


# -- machines


def test_internet_preference():
    """Replay of the first host of every newcomer: the stated bend of the preference beats a straight line, and the reverse."""
    for i in (3, 5):
        n = raw("internet_as", i)
        k, ll, seen = np.zeros(N), np.zeros(2), 10
        for u, v in n.edges.tolist():
            if v < 10 <= u or (u >= 10 and u == seen):
                if u == seen:
                    q = k[:seen]
                    for j, d in enumerate((0, .1)):
                        W = q ** (1 + d * np.log10(q))
                        ll[j] += np.log(W[v] / W.sum())
                    seen += 1
            k[u] += 1
            k[v] += 1
        assert seen == N and (ll[0] > ll[1]) == (i == 3), (i, ll)
    for i, n in enumerate(nets("internet_as")[:3]):
        m = n.params["links_per_step"]
        assert (n.degrees()[10:] >= m).all() and (n.degrees() == m).sum() > 100
    kmax = [n.degrees().max() for n in nets("internet_as")]
    assert kmax[3] < kmax[4] < kmax[5]


def test_internet_glp_exponent():
    """Pooled over seeds, the tail follows the exponent of Bu and Towsley."""
    n = [raw_seed("internet_as", 0, s) for s in range(12)]
    k = np.sort(np.concatenate([x.degrees() for x in n]).astype(float))[-600:]
    assert 1 + 1 / np.log(k / (k[0] - .5)).mean() == pytest.approx(n[0].truth["degree_exponent"], abs=.35)


def raw_seed(key, i, s):
    rng = rng_for("test", key, i, s)
    return F[f"K.{key}"].gen(i, rng, Strat(f"K.{key}", i, F[f"K.{key}"].n, rng))


def test_airports():
    for n in nets("airline"):
        e, c, g = n.edges, n.node["country"], n.node["gateway"]
        abroad = c[e[:, 0]] != c[e[:, 1]]
        assert (g[e[abroad]] == 1).all() and (n.params["countries"] == 1 or abroad.any())
        assert (np.bincount(c, g) <= n.params["gateways_per_country"]).all()
        D = 6371 * np.arccos(np.clip(n.pos @ n.pos.T, -1, 1))
        T = np.outer(n.node["population"], n.node["population"]) / (D + 500)
        np.fill_diagonal(T, 0)
        strength = np.bincount(e.ravel(), np.repeat(n.w, 2), N)
        end = n.degrees() == 1                                       # nobody changes planes at an airport with one route
        assert end.sum() > 5 and np.allclose(strength[end], T.sum(1)[end], rtol=1e-4)
        assert (strength > .999 * T.sum(1)).all()


def test_files_include_what_their_model_file_includes():
    n = net("software", 0)
    A = dense(n).astype(int)
    assert ((A @ A > 0) <= (A > 0)).all()                            # copying everything makes the relation transitive
    for i in range(3):
        n = net("software", i)
        assert (n.edges[:, 0] > n.edges[:, 1]).all() and k_in(n).max() > 10 * k_out(n).max()
    k = np.sort(np.concatenate([k_in(raw_seed("software", 2, s)) for s in range(10)]).astype(float))[-500:]
    assert 1 + 1 / np.log(k / (k[0] - .5)).mean() == pytest.approx(2, abs=.35)


def test_refactored_functions_are_made_of_their_pieces():
    for i in (3, 4):
        n = net("software", i)
        size = n.node["code_length"]
        parts = np.bincount(n.edges[:, 0], size[n.edges[:, 1]], N)
        calls = k_out(n) > 0
        assert (parts[calls] <= size[calls]).all() and (parts[calls] == size[calls]).mean() > .3
        assert (size[k_in(n) > 50] < 15).all()                       # what everybody calls is short


def test_rent_exponent():
    for n in nets("logic_circuit"):
        assert k_in(n).max() <= 6 and (k_in(n) == 0).sum() == 100
        at = (np.arange(N) * 1024 + 512) // N
        level = np.zeros(M, int)
        for l in range(10, -1, -1):
            level[(at >> l)[n.edges[:, 0]] == (at >> l)[n.edges[:, 1]]] = l
        c = np.bincount(level, minlength=11)[5:]                     # wires joining the two halves of blocks of 32, 64, ..., 1024 places
        per_block = c / 2.0 ** np.arange(5, -1, -1)
        slope = np.polyfit(np.arange(5, 11) * np.log(2), np.log(per_block), 1, w=np.sqrt(c))[0]
        assert slope == pytest.approx(n.params["rent_exponent"], abs=.08)


# -- trade


def test_trade_follows_gravity():
    T = nets("trade")
    for n in T[1:3]:
        assert (k_out(n) == 4).all()
    for n in T[3:]:
        assert (n.w == np.round(n.w)).all()
        sold = np.bincount(n.edges[:, 0], n.w, N)
        assert np.corrcoef(sold, n.node["output"])[0, 1] > .6
    far = [np.median(np.linalg.norm(n.pos[n.edges[:, 0]] - n.pos[n.edges[:, 1]], axis=1)) for n in T]
    assert far[0] < far[4] < far[3] and far[2] < far[1]
    home = [(n.node["bloc"][n.edges[:, 0]] == n.node["bloc"][n.edges[:, 1]]).mean() for n in T]
    assert home[5] > .65 > .45 > home[3] and home[2] > .9


def test_trade_balances():
    """The shipments a region sends abroad in the sampled networks scale with its output across the size range, not only for giants."""
    n = net("trade", 3)
    q = np.argsort(n.node["output"])
    sold, got = np.bincount(n.edges[:, 0], n.w, N)[q], np.bincount(n.edges[:, 1], n.w, N)[q]
    for x in (sold, got):
        share = x[:500].sum() / x.sum()
        want = np.sort(n.node["output"])[:500].sum() / n.node["output"].sum()
        assert share == pytest.approx(want, rel=.2)
