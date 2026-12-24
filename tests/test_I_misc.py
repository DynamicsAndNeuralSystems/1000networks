"""Class I: does each network record what the dynamics did?"""
import math

import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.families import I_misc as D
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("I")


def nets(key, which=None):
    f = F[f"I.{key}"]
    return [generate(f, i)[0] for i in (range(f.n) if which is None else which)]


def pairs(net):
    return set(map(tuple, net.edges.tolist()))


def strengths(net):
    return np.bincount(net.edges[:, 0], net.w, N), np.bincount(net.edges[:, 1], net.w, N)


# -- series ------------------------------------------------------------------------------------------------------------


def test_natural_visibility_from_the_definition():
    for net in nets("visibility"):
        x, have = net.node["value"], pairs(net)
        for a in rng_for("t", "vis").integers(0, N - 1, 40).tolist():
            for b in range(a + 1, min(a + 60, N)):
                c = np.arange(a + 1, b)
                clear = bool((x[c] < x[b] + (x[a] - x[b]) * (b - c) / (b - a)).all())
                assert clear == ((a, b) in have)


def test_horizontal_visibility_from_the_definition():
    for net in nets("horizontal_visibility"):
        x, have = net.node["value"], pairs(net)
        for a in rng_for("t", "hor").integers(0, N - 1, 60).tolist():
            for b in range(a + 1, min(a + 60, N)):
                assert ((x[a + 1:b] >= min(x[a], x[b])).sum() <= 1) == ((a, b) in have)


def test_horizontal_visibility_degrees_of_noise():
    """Wang et al.: for independent noise and rho = 1, P(k) falls by a factor 4/5 per step from k = 4, with mean 8, whatever the distribution."""
    rng = rng_for("t", "lph")
    for x in (rng.random(20000), rng.standard_cauchy(20000)):
        k = np.bincount(D.horizontal_pairs(x).ravel(), minlength=len(x))
        assert k.mean() == pytest.approx(8, abs=.03)
        p = np.bincount(k)[4:12] / len(x)
        assert np.abs(p - .2 * .8 ** np.arange(8)).max() < .012


def test_ordered_and_random_series_have_different_degrees():
    onset, noise = [np.bincount(n.degrees(), minlength=200)[4:10] / N for n in nets("horizontal_visibility")]
    assert (onset < .01).sum() >= 2 and noise.min() > .04                                         # order skips degrees, noise uses all


# -- recurrence --------------------------------------------------------------------------------------------------------


def test_recurrence_links_are_exactly_the_close_pairs():
    for net in nets("recurrence", range(3)):
        near = np.triu(np.sqrt(((net.pos[:, None] - net.pos[None]) ** 2).sum(-1)) <= net.params["epsilon"], 1)
        assert near.sum() == M and near[net.edges.min(1), net.edges.max(1)].all()


def test_states_obey_their_equations():
    from scipy.integrate import solve_ivp
    henon, torus, lorenz = (n.pos for n in nets("recurrence", range(3)))
    x, y = henon.T
    assert np.allclose(x[1:], 1 - 1.4 * x[:-1] ** 2 + y[:-1]) and np.allclose(y[1:], .3 * x[:-1])
    assert np.allclose((np.hypot(torus[:, 0], torus[:, 1]) - 2) ** 2 + torus[:, 2] ** 2, 1)
    for t in (0, 300, 700):                                                                       # an independent integrator, one sampling step
        assert np.allclose(solve_ivp(lambda _, v: D._lorenz(v), (0, .5), lorenz[t], rtol=1e-10, atol=1e-10).y[:, -1], lorenz[t + 1], atol=2e-3)


def test_transitivity_falls_with_dimension():
    henon, torus, _, l96 = [generate(F["I.recurrence"], i)[1]["facts"]["transitivity"] for i in range(4)]
    assert henon > .66 and .45 < torus < .62 and l96 < .45                                         # 0.75 on a line, 0.59 in a plane, less above


# -- ordinal patterns --------------------------------------------------------------------------------------------------


def test_ordinal_patterns_by_hand():
    x, order, lag = rng_for("t", "ord").normal(size=300), 4, 3
    p = D.ordinal_patterns(x, order, lag)
    code = [tuple(sorted(range(order), key=lambda k: x[t + k * lag])) for t in range(300 - 9)]
    assert len(p) == len(code) and len(set(code)) == len(set(p.tolist())) == len(set(zip(code, p.tolist())))


@pytest.mark.parametrize("key", ["ordinal_transition", "earthquake"])
def test_successions_are_one_walk(key):
    """One path visits every node: flow in equals flow out except at its two ends, and node j is reached before node j + 1."""
    for net in nets(key):
        out, into = strengths(net)
        gap = out - into
        assert np.abs(gap).sum() in (0, 2) and (gap[0] == 1 or not gap.any())
        assert (net.w == net.w.astype(int)).all()
        first = np.full(N, N)
        np.minimum.at(first, net.edges[:, 1], net.edges[:, 0])
        assert (first[1:] < np.arange(1, N)).all()                                                # first entered from an older node
    if key == "ordinal_transition":
        assert net.m == M and net.node["visits"].sum() == net.params["n_samples"] - (net.params["order"] - 1) * net.params["lag"]


# -- similarity networks -----------------------------------------------------------------------------------------------


def test_linear_system_has_its_theoretical_covariance():
    """x' = A x + noise has covariance S = A S A^T + 1."""
    A = D._grid() * .2
    S = np.eye(N)
    B = A.toarray() + .15 * np.eye(N)
    for _ in range(60):
        S = B @ S @ B.T + np.eye(N)
    X = D._linear_system(A, .15, 20000, rng_for("t", "var"))
    C = np.corrcoef(X[:, :80].T)
    R = S[:80, :80] / S[0, 0]
    assert np.abs(C - R).max() < .05 and R[0, 1] > .15 and R[0, 41] > .1       # diagonal neighbours are not coupled, and still correlate


def test_correlations_find_coupling_or_invent_it():
    lattice, modules, drivers, short, slow = nets("correlation")
    d = np.abs(lattice.pos[lattice.edges[:, 0]] - lattice.pos[lattice.edges[:, 1]])
    assert np.mean(np.minimum(d, [40, 25] - d).sum(1) <= 2) > .95                                 # neighbours and neighbours of neighbours
    assert np.mean(modules.node["block"][modules.edges[:, 0]] == modules.node["block"][modules.edges[:, 1]]) > .5        # by chance 0.1
    a, b = drivers.node["block"], drivers.node["second_driver"]
    u, v = drivers.edges.T
    assert np.mean((a[u] == a[v]) | (a[u] == b[v]) | (b[u] == a[v]) | (b[u] == b[v])) > .9         # a shared unseen driver
    t = [generate(F["I.correlation"], i)[1]["facts"]["transitivity"] for i in (3, 4)]
    assert min(t) > 8 * 2 * M / N ** 2                                                            # independent signals, clustered network
    assert np.corrcoef(slow.node["memory"], slow.degrees())[0, 1] > .5


def test_synchrony_follows_coupling():
    nested, ring = nets("kuramoto")
    inner, outer = (np.mean(nested.node[k][nested.edges[:, 0]] == nested.node[k][nested.edges[:, 1]]) for k in ("block", "outer_block"))
    assert inner > .6 and outer > .9
    gap = np.abs(np.diff(ring.edges, axis=1))[:, 0]
    assert np.mean(np.minimum(gap, N - gap) <= 8) > .16                                           # ten times chance
    w = ring.node["frequency"]
    assert np.abs(w[ring.edges[:, 0]] - w[ring.edges[:, 1]]).mean() < 2 / math.sqrt(math.pi)      # closer in frequency than random pairs
    assert max(nested.w.max(), ring.w.max()) <= 1 + 1e-9


def test_ising_energy_is_onsagers():
    from scipy.special import ellipk
    rng, Tc = rng_for("t", "ising"), 2 / math.log(1 + math.sqrt(2))
    for ratio in (.8, 1.3):
        b = 1 / (ratio * Tc)
        k = 2 * math.sinh(2 * b) / math.cosh(2 * b) ** 2
        want = -1 / math.tanh(2 * b) * (1 + 2 / math.pi * (2 * math.tanh(2 * b) ** 2 - 1) * ellipk(k * k))
        energy = lambda s: -(s * np.roll(s, 1, 0) + s * np.roll(s, 1, 1)).mean()
        s = np.where(rng.random((D.ROWS, D.COLS)) < .5, 1, -1)
        E = []
        for _ in range(400):
            D._wolff(s, b, rng, 10 if ratio > 1 else 2)
            E.append(energy(s))
        assert np.mean(E[100:]) == pytest.approx(want, abs=.03)
        X = D._heat_bath(np.ones((D.ROWS, D.COLS), dtype=int), b, rng, 2000)[200:]
        assert np.mean([energy(x.reshape(D.ROWS, D.COLS)) for x in X]) == pytest.approx(want, abs=.03)


def test_ising_links_lengthen_with_heat():
    near = []
    for net in nets("ising"):
        d = np.abs(net.pos[net.edges[:, 0]] - net.pos[net.edges[:, 1]])
        near.append(np.mean(np.minimum(d, [50, 20] - d).max(1) <= 2))
    assert near[0] > .8 and .5 < near[1] < near[0]                                                # chance correlations add long links far above the critical point


# -- earthquakes -------------------------------------------------------------------------------------------------------


def test_catalogue_laws():
    rng = rng_for("t", "etas")
    t, q, m = D.catalogue(rng, .5, 30000)
    n0 = D.catalogue(rng_for("t", "etas"), 1e-9, 30000)[0].size
    assert 1.6 < len(t) / n0 < 2.05                                                               # 1 / (1 - 0.5), less what leaves the region or the time window
    assert (np.diff(t) >= 0).all() and m.mean() == pytest.approx(1 / math.log(10), rel=.02)       # Gutenberg-Richter with b = 1
    gaps = np.diff(t)
    assert gaps.std() / gaps.mean() > 1.3                                                         # aftershocks bunch; a Poisson process gives 1


def test_earthquake_cells():
    for net in nets("earthquake"):
        s = net.params["cell_side"]
        assert np.unique(np.round(net.pos / s - .5).astype(int), axis=0).shape[0] == N
        assert net.node["shocks"].sum() == net.params["n_earthquakes"]
