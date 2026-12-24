"""Class G, state spaces: do the arrows go where the system can go?"""
import math

import numpy as np
import pytest

from n1000 import M, N
from n1000.build import generate
from n1000.families import G_states as D
from n1000.registry import load_all
from n1000.rng import rng_for

F = load_all("G")


def nets(key, which=None):
    f = F[f"G.{key}"]
    return [generate(f, i)[0] for i in (range(f.n) if which is None else which)]


def pairs(net):
    return set(map(tuple, net.edges.tolist()))


def strengths(net):
    return np.bincount(net.edges[:, 0], net.w, N), np.bincount(net.edges[:, 1], net.w, N)


# -- cells -------------------------------------------------------------------------------------------------------------


def test_ulam_arcs_are_exact_interval_images():
    """For maps of the interval the image of a cell is an interval: its overlap with each cell gives the arc weights."""
    net = nets("ulam", (0,))[0]
    W = net.matrix(weighted=True).toarray()
    for u in range(0, N, 7):
        a, b = 3.002 * u + 100, 3.002 * (u + 1) + 100
        want = np.zeros(N)
        for v in range(int(a), int(math.ceil(b))):
            want[v % N] += (min(b, v + 1) - max(a, v)) / 3.002
        want[u] = 0
        assert np.abs(W[u] - want).max() < .002


def test_ulam_out_shares_and_map():
    for i, net in enumerate(nets("ulam")):
        out, _ = strengths(net)
        assert out.max() < 1 + 1e-9 and (out > 1 - 1e-9).mean() > .95                             # what is missing stayed in its cell
        if i >= 6:
            q = rng_for("t", "ulam", i).random((3000, 2))
            K, g = net.params["kick"], net.params["damping"]
            p = g * (q[:, 1] - .5) * 2 * math.pi + K * np.sin(2 * math.pi * q[:, 0])
            x = (q[:, 0] + p / (2 * math.pi)) % 1
            u, v = ((a * 40).astype(int) * 25 + (b * 25).astype(int) for a, b in ((q[:, 0], q[:, 1]), (x, p / (2 * math.pi) + .5)))
            have = pairs(net)
            assert np.mean([a == b or (a, b) in have for a, b in zip(u.tolist(), v.tolist())]) > .995


def test_baker_keeps_area():
    out, into = strengths(nets("ulam", (5,))[0])
    assert np.abs(out - into).max() < 1e-9 and into.max() <= 1 + 1e-9


@pytest.mark.parametrize("name", ["cat's eyes", "double gyre, swinging", "convection cells, swinging", "Bickley jet", "random eddies"])
def test_flows_are_incompressible(name):
    v, W, H, wrap_x, wrap_y = D._flow(name, rng_for("t", "flow"))
    x, y = rng_for("t", "pt").random((2, 500))
    x, y, h, t = x * W, y * H, 1e-5, 1.3
    div = (v(x + h, y, t)[0] - v(x - h, y, t)[0] + v(x, y + h, t)[1] - v(x, y - h, t)[1]) / (2 * h)
    assert np.abs(div).max() < 1e-4 * max(1, np.abs(v(x, y, t)[0]).max())
    if wrap_x:
        assert np.allclose(v(x, y, t)[0], v(x + W, y, t)[0]) and np.allclose(v(x, y, t)[1], v(x + W, y, t)[1])


def test_flow_arcs_follow_the_water():
    """Cell centres followed with an independent integrator arrive where an arc says; incompressible flow fills every cell evenly."""
    from scipy.integrate import solve_ivp
    for net in nets("flow_transport", (1, 3)):
        v, W, H, wrap_x, _ = D._flow(net.params["flow"], None)
        have, hit = pairs(net), []
        for u in range(0, N, 9):
            q = net.pos[u] + [1e-4, 1e-4]
            x, y = solve_ivp(lambda t, z: [float(c) for c in v(np.float64(z[0]), np.float64(z[1]), t)], (0, net.params["transport_time"]), q, rtol=1e-8, atol=1e-10).y[:, -1]
            w = int((x % W if wrap_x else x) / W * 40) * 25 + min(int(y / H * 25), 24)
            hit.append(w == u or (u, w) in have)
        assert np.mean(hit) > .98
        out, into = strengths(net)
        inside = (net.pos[:, 1] > .15 * H) & (net.pos[:, 1] < .85 * H)
        assert np.abs(into - out)[inside].max() < .3 and np.abs(into - out)[inside].mean() < .06


def test_mixing_makes_transport_local():
    smooth, stirred = nets("flow_transport", (2, 6))
    step = [np.abs((n.pos[n.edges[:, 1]] - n.pos[n.edges[:, 0]])[:, 1]).max() for n in (smooth, stirred)]
    back = [np.mean([(b, a) in pairs(n) for a, b in list(pairs(n))[:300]]) for n in (smooth, stirred)]
    assert step[1] < step[0] / 2 and back[1] > .4 > back[0]


# -- energy landscape --------------------------------------------------------------------------------------------------


def _chain(net):
    P = net.matrix(weighted=True).toarray()                                                       # weights are stored to 9 digits: relative error up to 5e-9
    assert P.sum(1).max() <= 1 + 1e-8
    return P + np.diag(1 - P.sum(1))


def test_reversible_walks_obey_detailed_balance():
    for net in nets("energy_landscape", range(7)):
        P, p = _chain(net), np.exp(-(net.node["energy"] - net.node["energy"].min()) / net.truth["temperature"])
        u, v = net.edges.T
        assert np.allclose(p[u] * P[u, v], p[v] * P[v, u], rtol=1.1e-8, atol=0)
        assert np.allclose(net.node["stationary"], p / p.sum()) and np.allclose(net.node["stationary"] @ P, net.node["stationary"], rtol=1e-7, atol=0)


def test_swirl_breaks_detailed_balance_and_drives_a_current():
    """Kolmogorov: round a triangle the two directions are equally likely if and only if the walk is reversible."""
    def loops(net):
        P, A = _chain(net), net.matrix().toarray() > 0
        t = [(a, b, c) for a, b in net.edges.tolist() if a < b for c in np.flatnonzero(A[a] & A[b]).tolist() if c > b]
        a, b, c = np.array(t).T
        return np.abs(np.log(P[a, b] * P[b, c] * P[c, a]) - np.log(P[a, c] * P[c, b] * P[b, a]))
    assert max(loops(net).max() for net in nets("energy_landscape", range(7))) < 4e-8
    for net in nets("energy_landscape", (7, 8)):
        assert np.median(loops(net)) > .01 and "stationary" not in net.node
        P = _chain(net)
        B = P.T - np.eye(N)
        B[0] = 1
        p = np.linalg.solve(B, np.eye(N)[0])
        assert p.min() > -1e-9 and np.allclose(p @ P, p, atol=1e-10)
        u, v = net.edges.T
        x, y = net.pos.T - .5
        turn = (p[u] * P[u, v] * (x[u] * y[v] - y[u] * x[v])).sum()
        size = (p[u] * P[u, v] * np.abs(x[u] * y[v] - y[u] * x[v])).sum()
        assert turn > .05 * size                                                                  # the walker goes round the way it is pushed


def test_neighbouring_states_from_the_definition():
    for net in nets("energy_landscape", (1, 5)):
        x, limit = net.pos, net.params["widest_angle"]
        und = {(a, b) for a, b in net.edges.tolist() if a < b}
        assert len(und) == M // 2 and all((b, a) in pairs(net) for a, b in und)
        for a in rng_for("t", "gab").integers(0, N, 12).tolist():
            for b in np.argsort(((x - x[a]) ** 2).sum(1))[1:25].tolist():
                p, q = x[a] - x, x[b] - x
                with np.errstate(invalid="ignore"):
                    c = (p * q).sum(1) / np.sqrt((p * p).sum(1) * (q * q).sum(1))
                widest = np.degrees(np.arccos(np.clip(np.delete(c, [a, b]), -1, 1))).max()
                linked = (min(a, b), max(a, b)) in und
                assert not linked or widest <= limit + 1e-6
                assert linked or widest > min(limit, 90) - 1e-6                                   # below 90 degrees an unblocked pair always touches


def test_cold_wells_trap_the_walker():
    slow = []
    for net in nets("energy_landscape", (1, 2, 3)):
        ev = np.sort(np.linalg.eigvals(_chain(net)).real)[::-1]
        slow.append(1 / (1 - ev[1]))
        b = net.node["block"]
        assert np.mean(b[net.edges[:, 0]] == b[net.edges[:, 1]]) > .85
    assert slow[0] > 10 * max(slow[1:])


# -- Boolean network ---------------------------------------------------------------------------------------------------


def test_boolean_steps():
    for net in nets("boolean_async"):
        wiring, rules, have = net.params["wiring"], net.params["rules"], pairs(net)
        for s in rng_for("t", "bool").integers(0, N, 60).tolist():
            want = set()
            for g in range(10):
                now = [(s >> j) & 1 for j in wiring[g]]
                if int(rules[g][sum(b << k for k, b in enumerate(now))]) != (s >> g) & 1:
                    want.add((s, s ^ (1 << g)))
            assert {e for e in want if e[1] < N} == {(s, v) for v in range(N) if (s, v) in have}
        a = net.node["in_attractor"]
        assert a.any() and not (a[net.edges[:, 0]] > a[net.edges[:, 1]]).any()                    # attractors are never left
