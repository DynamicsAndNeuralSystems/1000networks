"""Class G: does direction carry the structure each family's name claims?"""
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components, shortest_path

from n1000 import M, N
from n1000.build import generate
from n1000.families.G_directed import LAYERS, _match_backwards
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("G")


def nets(key):
    return [generate(F[f"G.{key}"], i)[0] for i in range(F[f"G.{key}"].n)]


def dense(net):
    return net.matrix().toarray() > 0


def degrees(net):
    return np.bincount(net.edges[:, 1], minlength=N), np.bincount(net.edges[:, 0], minlength=N)


def test_scale_free_matches_a_plain_implementation():
    """The generator draws ends from a list; here every choice is made from the probabilities (d + delta) written out."""
    def plain(p, rng):
        kin, kout, n, have = np.zeros(N), np.zeros(N), 1, set()
        pick = lambda k, d: rng.choice(n, p=(k[:n] + d) / (k[:n] + d).sum())
        while n < N:
            r = rng.random()
            if r < p["alpha"]:
                u, v, n = n, pick(kin, p["delta_in"]), n + 1
            elif r < p["alpha"] + p["gamma"]:
                u, v, n = pick(kout, p["delta_out"]), n, n + 1
            else:
                u, v = pick(kout, p["delta_out"]), pick(kin, p["delta_in"])
            kout[u] += 1
            kin[v] += 1
            if u != v:
                have.add((int(u), int(v)))
        e = np.array(sorted(have))
        return np.bincount(e[:, 1], minlength=N), np.bincount(e[:, 0], minlength=N)

    A, B = [], []
    for i in (1, 4, 7):
        net = generate(F["G.directed_scale_free"], i)[0]
        ref = [plain(net.params, rng_for("t", i, j)) for j in range(3)]
        for c, k in enumerate(degrees(net)):
            A.append([(k == 0).mean(), np.sort(k)[-100:].sum() / M])
            B.append(np.mean([[(r[c] == 0).mean(), np.sort(r[c])[-100:].sum() / M] for r in ref], 0))
    assert np.abs(np.array(A) - np.array(B)).max() < .06


def test_random_dag_flux_and_matching():
    for net in nets("random_dag"):
        kin, kout = degrees(net)
        assert (kin == net.node["k_in"]).all() and (kout == net.node["k_out"]).all()
        crossing = np.cumsum(kin - kout)                              # arcs that pass each point in time
        assert crossing.max() == round(net.params["flux"]) and (crossing[100 + int(net.params["ramp"]):-100 - int(net.params["ramp"])] == crossing.max()).all()
    kin, kout = net.node["k_in"], net.node["k_out"]
    opened = np.cumsum(np.r_[0, kin[:-1]]) - np.cumsum(np.r_[0, kout[:-1]])
    stay = np.cumsum(np.log1p(-kout[1:-1] / opened[1:-1]))            # chance that an open slot is still open after nodes 1..j
    target = 500                                                      # Karrer-Newman: where do the arcs of node 500 go?
    want = np.array([kin[i] / opened[target] * np.exp(stay[target - 2] - (stay[i - 1] if i else 0)) for i in range(target)])
    assert want.sum() == pytest.approx(1, abs=1e-6)
    got = np.zeros(N)
    for j in range(150):
        e = _match_backwards(kin, kout, rng_for("t", "dag", j))
        if e is not None:
            got += np.bincount(e[(e[:, 0] > 480) & (e[:, 0] < 520), 1], minlength=N)
    edges = [0, 100, 200, 300, 400, 480]
    a, b = np.add.reduceat(got[:480], edges[:-1]), np.add.reduceat(want[:480], edges[:-1])
    assert np.abs(a / a.sum() - b / b.sum()).max() < .04


def test_directed_er_is_poisson_both_ways():
    for net in nets("directed_er"):
        for k in degrees(net):
            assert k.var() / 4 == pytest.approx(1, abs=5 * np.sqrt(2 / N))


def test_citation_ages_and_triangles():
    net = nets("citation_ageing")
    for j in (2, 5):                                                  # no copying: k draws without repeats from age^alpha
        a = net[j].params["ageing_exponent"]
        kout, rng, one, near = degrees(net[j])[1], rng_for("t", j), 0, 0
        for u in range(1, N):
            t = np.arange(1, u + 1.0)
            age = t[np.argsort(rng.exponential(size=u) / t ** a)[: kout[u]]]
            one, near = one + (age == 1).sum(), near + (age <= 10).sum()
        d = net[j].edges[:, 0] - net[j].edges[:, 1]
        assert (d == 1).sum() == pytest.approx(one, abs=4.5 * np.sqrt(2 * N * .25)) and (d <= 10).sum() == pytest.approx(near, rel=.08)
    def linked(n):                                                    # share of citations that are linked to another citation of the same paper
        A = dense(n); S = A | A.T
        return np.mean([S[np.ix_(r, r)].any(1).mean() for r in map(np.flatnonzero, A) if len(r) > 3])
    s = [linked(n) for n in net]
    assert s[0] < s[1] and s[2] < s[3] < s[4] and s[1] > .9 and s[4] > .95 and s[2] < .35


def test_trophic_levels_and_incoherence():
    q = []
    for net in nets("trophic_coherence"):
        A = dense(net).astype(float)
        k = A.sum(0)
        s = np.linalg.solve(np.eye(N) - (A / np.maximum(k, 1)).T, np.ones(N))      # level = 1 + mean level of prey
        assert np.allclose(s, net.node["trophic_level"]) and (k == 0).sum() == net.params["n_basal"]
        x = s[net.edges[:, 1]] - s[net.edges[:, 0]]
        assert x.mean() == pytest.approx(1)
        q.append(np.sqrt((x ** 2).mean() - 1))
    assert q[0] < .05 and q[-1] > .7 and (np.diff(q) > -.05).all()


def test_layers():
    for (name, size), net in zip(LAYERS, nets("feedforward_layers")):
        lay = net.node["layer"]
        jump = lay[net.edges[:, 1]] - lay[net.edges[:, 0]]
        kin = degrees(net)[0]
        assert np.ptp(kin[lay > 0]) <= 1 and (kin[lay == 0] == 0).all()
        if name == "skip connections":
            can = lay[net.edges[:, 1]] > 1
            assert (jump[can] > 1).mean() == pytest.approx(.4, abs=.04)
        else:
            assert (jump == 1).all()
        if name == "local windows":
            off = (net.edges[:, 1] - net.edges[:, 0]) % 100
            assert (np.minimum(off, 100 - off) <= 5).all()


def test_cyclic_flow_orientation():
    for net in nets("cyclic_flow"):
        k, b = net.params["n_blocks"], net.node["block"]
        s = (b[net.edges[:, 1]] - b[net.edges[:, 0]]) % k
        nxt, prev = (s == 1).sum(), (s == k - 1).sum()
        assert nxt / (nxt + prev) == pytest.approx(1 - net.params["noise"], abs=.03)
        if net.params["neighbours_only"]:
            assert nxt + prev == M
        else:
            assert (s == 0).mean() == pytest.approx(1 / k, abs=.04)


def test_bow_tie_parts_are_recovered_from_reachability():
    for net in nets("bow_tie"):
        A, part = net.matrix(), net.node["part"]
        lab = connected_components(A, connection="strong")[1]
        size = np.bincount(lab)
        core = lab == size.argmax()
        assert (core == (part == 2)).all() and np.sort(size)[-2] == 1
        c = np.flatnonzero(core)[0]
        down = np.isfinite(shortest_path(A, unweighted=True, indices=c))
        up = np.isfinite(shortest_path(A.T.tocsr(), unweighted=True, indices=c))
        assert ((up & ~core) == (part == 0)).all() and ((down & ~core) == (part == 4)).all()


def test_reciprocity_is_exact():
    for net in nets("reciprocity"):
        A = dense(net)
        assert (A & A.T).sum() / M == net.params["reciprocity"] == net.truth["expected_reciprocity"]
        kin, kout = degrees(net)
        assert kin.var() / 4 == pytest.approx(1, abs=.25) and kout.var() / 4 == pytest.approx(1, abs=.25)


def test_motif_counts():
    for net in nets("motif_rewired"):
        A = dense(net).astype(float)
        n = dict([("feed-forward", ((A @ A) * A).sum()), ("feedback", np.trace(A @ A @ A) / 3)])
        t = net.params["target_count"]
        assert t <= n[net.params["motif"]] <= t + 6
        for k in degrees(net):                                        # rewiring must not have touched the Poisson degrees
            assert k.var() / 4 == pytest.approx(1, abs=.25)
    # by chance: 4^3 = 64 feed-forward triangles and 64 / 3 cycles, so every target is far above it


def test_org_hierarchy_follows_depth_and_distance():
    def chain(v, b):
        out = [v]
        while v:
            v = (v - 1) // b
            out.append(v)
        return out[::-1]
    for net in nets("org_hierarchy"):
        b, lam, z = (net.params[k] for k in ("span", "lambda_depth", "zeta_distance"))
        have = {tuple(e) for e in net.edges.tolist()}
        assert all(((v - 1) // b, v) in have for v in range(1, N))
        C = [chain(v, b) for v in range(N)]

        def D_x(u, v):
            k = 0
            while k < min(len(C[u]), len(C[v])) and C[u][k] == C[v][k]:
                k += 1
            du, dv = len(C[u]) - k, len(C[v]) - k
            return k - 1, np.sqrt(max(du * du + dv * dv - 2, 0))
        extra = np.array([D_x(u, v) for u, v in net.edges.tolist() if (v - 1) // b != u])
        assert len(extra) == M - N + 1
        U, V = np.triu_indices(N, 1)
        free = (V - 1) // b != U
        pick = rng_for("t", b).choice(np.flatnonzero(free), 40000, replace=False)
        ref = np.array([D_x(u, v) for u, v in zip(U[pick].tolist(), V[pick].tolist())])
        g = np.exp(-(ref[:, 0] / lam + ref[:, 1] / z))
        c = np.geomspace(1, 1e30, 6000)                               # clocks: chance of a link is 1 - exp(-c g), with c set by the count
        c = c[np.argmin([abs((1 - np.exp(-x * g)).mean() * free.sum() - len(extra)) for x in c])]
        w = 1 - np.exp(-c * g)
        for j in (0, 1):
            assert extra[:, j].mean() == pytest.approx((w * ref[:, j]).sum() / w.sum(), abs=.35)


def test_causal_set_is_the_transitive_reduction_of_the_light_cones():
    for i in (0, 1, 4, 5):                                            # dimensions 2 and 3, where all coordinates are stored
        net = generate(F["G.causal_set"], i)[0]
        d = net.params["spacetime_dimension"]
        x, t = net.pos[:, : d - 1], net.node["time"]
        g = np.abs(x[:, None] - x[None])
        cone = (t[None] - t[:, None]) - np.sqrt((np.minimum(g, 1 - g) ** 2).sum(-1))
        L = dense(net)
        R = np.isfinite(shortest_path(net.matrix(), unweighted=True)) & ~np.eye(N, dtype=bool)
        far = np.abs(cone) > 1e-9
        assert (R == (cone > 0))[far & ~np.eye(N, dtype=bool)].all()                    # closing the links gives back the full causal relation
        assert not (L & ((L.astype(np.float32) @ R.astype(np.float32)) > 0)).any()      # and no link is implied by the others


def test_dominance_upsets():
    for net in nets("dominance"):
        s = net.params["steepness"]
        gap = (net.edges[:, 1] - net.edges[:, 0]) / N                 # positive: the higher-ranked won
        upsets = (gap < 0).mean()
        want = 0 if s == "infinite" else (1 / (1 + np.exp(s * np.abs(gap)))).mean()
        assert upsets == pytest.approx(want, abs=4 * np.sqrt(max(want, 0) / M) + 1e-12)
        near = np.abs(gap).mean()
        assert near == pytest.approx(1 / 3, abs=.02) if net.params["meeting_range"] == "anyone" else near < .06


def test_hillslope_flow_shares():
    slope, rough = [], []
    for net in nets("hillslope_flow"):
        z, (u, v) = net.node["height"], net.edges.T
        assert (z[u] > z[v]).all() and (net.degrees() == 8).all()
        out = np.bincount(u, net.w, N)
        assert np.allclose(out[out > 0], 1)
        r, c = np.divmod(np.arange(N), 40)
        dr, dc = np.abs(r[u] - r[v]), np.abs(c[u] - c[v])
        dr, dc = np.minimum(dr, 25 - dr), np.minimum(dc, 40 - dc)
        assert (np.maximum(dr, dc) == 1).all()
        want = (z[u] - z[v]) * np.where(dr * dc, .354 / np.sqrt(2), .5)                 # tan(slope) x contour length, Quinn et al.
        want /= np.bincount(u, want, N)[u]
        assert np.allclose(net.w, want, atol=2e-3)
        P = np.abs(np.fft.fft2(z.reshape(25, 40))) ** 2
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(25), np.fft.fftfreq(40), indexing="ij"))
        b = -np.polyfit(np.log(k[k > 0]), np.log(P[k > 0]), 1)[0]     # power spectrum k^-(2H + 2)
        slope.append(b - 2 * net.truth["hurst"] - 2)
    assert np.abs(slope).max() < .35
