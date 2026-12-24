"""Class G, state spaces: a node is a cell, a configuration or a state, and an arrow says where the system can go next."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import until_matched

TWO_PI = 2 * math.pi


def _closest(count, grid, target=M):
    """The value on the grid whose count is nearest to the target (the first, if several)."""
    return grid[int(np.argmin([abs(count(x) - target) for x in grid]))]


# -- maps and flows between cells --------------------------------------------------------------------------------------


def _shares(to):
    """Arcs from a table to[u, k] = cell reached by point k of cell u (-1: left the domain): edges and shares, self-loops dropped."""
    n = to.shape[1]
    u, v = np.repeat(np.arange(N), n), to.ravel()
    ok = (v >= 0) & (v != u)
    key, c = np.unique(u[ok] * N + v[ok], return_counts=True)
    return np.stack([key // N, key % N], 1), c / n


def _cell_points(nx, ny, g):
    """A g x g lattice of points in every cell of the unit square; cells are numbered along y first."""
    q, (a, b) = (np.arange(g) + .5) / g, np.divmod(np.arange(N), ny)
    x = (a[:, None, None] + np.broadcast_to(q[:, None], (g, g))) / nx
    y = (b[:, None, None] + np.broadcast_to(q[None, :], (g, g))) / ny
    return x.reshape(N, -1), y.reshape(N, -1)


@family("G", "ulam", "Ulam network of a map", 9, kind="DW", order="state", domain="physics", arrow="points of cell u land in cell v", tags=dict(from_dynamics="yes", deterministic="yes"))
def ulam(i, rng, S):
    """Phase space is cut into cells; an arrow from u to v carries the share of cell u that the map sends into cell v."""
    line = ((np.arange(N)[:, None] + (np.arange(2000) + .5) / 2000) / N)

    def on_line(f):
        return _shares(np.minimum((f(line) % 1 * N).astype(int), N - 1))

    def standard(kick, damping):
        x, y = _cell_points(40, 25, 40)
        p = damping * (y - .5) + kick / TWO_PI * np.sin(TWO_PI * x)
        return _shares(((x + p) % 1 * 40).astype(int) * 25 + np.minimum(((p + .5) * 25).astype(int), 24))
    truth, pos = {}, None
    if i == 0:
        beta, name = 3.002, "three-fold expansion x -> 3.002 x + 0.1 mod 1"
        out, truth = on_line(lambda x: beta * x + .1), dict(lyapunov=math.log(beta))
        params = dict(beta=beta)
    elif i == 1:
        name, params = "Chebyshev map of degree 3", dict(degree=3)
        out, truth = on_line(lambda x: ((4 * (2 * x - 1) ** 3 - 3 * (2 * x - 1)) + 1) / 2 * (1 - 1e-12)), dict(lyapunov=math.log(3))
    elif i == 2:
        name, params = "intermittent map x -> x + 2 x^1.7 mod 1", dict(z=1.7)
        out = on_line(lambda x: x + 2 * x ** 1.7)
    elif i == 3:
        def twice(r):
            return on_line(lambda x: r * (r * x * (1 - x)) * (1 - r * x * (1 - x)))
        r = _closest(lambda r: len(twice(r)[0]), np.linspace(3.55, 3.75, 41))
        name, out, params = "logistic map, two steps", twice(r), dict(r=r)
    elif i == 4:
        def circle(K):
            return on_line(lambda x: x + .3 + K / TWO_PI * np.sin(TWO_PI * x))
        K = _closest(lambda K: len(circle(K)[0]), np.linspace(4., 5., 41))
        name, out, params = "circle map", circle(K), dict(kick=K, shift=.3)
    elif i == 5:
        x, y = _cell_points(40, 25, 40)
        cut, width = np.array([0, .5, .75, .875]), np.array([.5, .25, .125, .125])
        k = np.searchsorted(cut, x, side="right") - 1               # strips of unequal width, each stretched to full width and squashed by the same factor
        name, params = "baker's map with unequal strips", dict(strips=width.tolist())
        out = _shares(((x - cut[k]) / width[k] * 40).astype(int) * 25 + ((cut[k] + width[k] * y) * 25).astype(int))
        truth = dict(lyapunov=1.75 * math.log(2))
    else:
        K, lo, hi = [(.6, .4, .65), (1.2, .35, .6), (2., .1, .4)][i - 6]
        damping = _closest(lambda d: len(standard(K, d)[0]), np.linspace(lo, hi, 26))
        name, out, params = "damped standard map", standard(K, damping), dict(kick=K, damping=damping)
    if i >= 5:
        a, b = np.divmod(np.arange(N), 25)
        pos = np.stack([(a + .5) / 40, (b + .5) / 25], 1)
    return Net(*out, True, params=dict(map=name, **params), truth=truth, pos=pos)


def _flow(name, rng):
    """(velocity(x, y, t), width, height, periodic in x, periodic in y)"""
    pi = math.pi
    if name == "cat's eyes":                                        # a row of vortices in a shear layer, steady
        def v(x, y, t):
            d = np.cosh(y - 3) + .5 * np.cos(x)
            return np.sinh(y - 3) / d, .5 * np.sin(x) / d
        return v, 4 * pi, 6., True, False
    if name.startswith("double gyre"):
        eps = .25

        def v(x, y, t):                                             # the clock starts when the dividing line is furthest to one side
            a = eps * math.cos(TWO_PI / 10 * t)
            f, df = a * x * x + (1 - 2 * a) * x, 2 * a * x + 1 - 2 * a
            return -pi * .1 * np.sin(pi * f) * np.cos(pi * y), pi * .1 * np.cos(pi * f) * np.sin(pi * y) * df
        return v, 2., 1., False, False
    if name.startswith("convection cells"):
        def v(x, y, t):
            X = x - .3 * math.sin(TWO_PI * t)
            return -np.sin(pi * X) * np.cos(pi * y), np.cos(pi * X) * np.sin(pi * y)
        return v, 4., 1., True, False
    if name.startswith("Bickley jet"):                              # lengths in 1000 km, time in days
        U, L, r0, eps = 62.66e-6 * 86400, 1.77, 6.371, (.0075, .15, .3)
        k, c = [2 * n / r0 for n in (1, 2, 3)], [.1446 * U, .205 * U, .461 * U]

        def v(x, y, t):
            y = y - 3
            s, th = 1 / np.cosh(y / L) ** 2, np.tanh(y / L)
            w = sum(e * np.cos(q * (x - g * t)) for e, q, g in zip(eps, k, c))
            wx = sum(-e * q * np.sin(q * (x - g * t)) for e, q, g in zip(eps, k, c))
            return U * s + 2 * U * s * th * w, U * L * s * wx
        return v, pi * r0, 6., True, False
    modes = [(a, b) for a in range(-4, 5) for b in range(0, 5) if (b > 0 or a > 0) and a * a + b * b <= 16]
    amp, ph = rng.normal(size=len(modes)), rng.uniform(0, TWO_PI, len(modes))

    def v(x, y, t):                                                 # random eddies: a sum of waves in the stream function
        u, w = np.zeros_like(x), np.zeros_like(x)
        for (a, b), g, f in zip(modes, amp, ph):
            q = g / (a * a + b * b) * np.sin(pi * a * x + TWO_PI * b * y + f)
            u, w = u + q * TWO_PI * b, w - q * pi * a
        return u, w
    return v, 2., 1., True, True


@family("G", "flow_transport", "Transport network of a fluid flow", 8, kind="DW", size="factor", order="position", domain="geoscience",
        arrow="water in cell u is found in cell v some time later", tags=dict(from_dynamics="yes", spatial="yes"))
def flow_transport(i, rng, S):
    """The fluid is cut into 25 x 40 cells; an arrow from u to v carries the share of cell u that ends up in cell v."""
    name, mixing = [("cat's eyes", 0.), ("double gyre, swinging", 0.), ("convection cells, swinging", 0.), ("Bickley jet", 0.), ("random eddies", 0.),
                    ("double gyre, swinging", 3e-5), ("convection cells, swinging", 1e-3), ("random eddies", .01)][i]
    v, W, H, wrap_x, wrap_y = _flow(name, rng)
    x, y = _cell_points(40, 25, 14)
    x, y = x * W, y * H
    speed = float(np.sqrt(np.mean(np.square(v(x, y, 0.)[0]) + np.square(v(x, y, 0.)[1]))))
    dt, t, last = (.05 if name == "random eddies" else .02) * (W / 40) / speed, 0., None
    if mixing:
        dt = min(dt, (.02 * min(W / 40, H / 25)) ** 2 / (2 * mixing))
    while True:
        a = v(x, y, t)
        b = v(x + dt / 2 * a[0], y + dt / 2 * a[1], t + dt / 2)
        c = v(x + dt / 2 * b[0], y + dt / 2 * b[1], t + dt / 2)
        d = v(x + dt * c[0], y + dt * c[1], t + dt)
        x, y, t = x + dt / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]), y + dt / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1]), t + dt
        if mixing:
            x, y = x + math.sqrt(2 * mixing * dt) * rng.normal(size=x.shape), y + math.sqrt(2 * mixing * dt) * rng.normal(size=x.shape)
        x = x % W if wrap_x else W - abs(W - abs(x))                # walls reflect
        y = y % H if wrap_y else H - abs(H - abs(y))
        now = _shares(np.minimum((x / W * 40).astype(int), 39) * 25 + np.minimum((y / H * 25).astype(int), 24))
        if len(now[0]) >= M:
            break
        last = (now, t)
    if last and M - len(last[0][0]) < len(now[0]) - M:
        now, t = last
    a, b = np.divmod(np.arange(N), 25)
    return Net(*now, True, params=dict(flow=name, transport_time=t, speed=speed, diffusivity=mixing, peclet=speed * H / mixing if mixing else None),
               pos=np.stack([(a + .5) / 40 * W, (b + .5) / 25 * H], 1))


# -- a random walk on an energy landscape ------------------------------------------------------------------------------


def _widest_angle(x, pairs):
    """For each pair, the cosine of the widest angle under which any other state sees it (-1: some state sits right between them)."""
    out = np.empty(len(pairs))
    for k, (u, v) in enumerate(pairs):
        a, b = x[u] - x, x[v] - x
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
        c[[u, v]] = 1
        out[k] = c.min()
    return out


def neighbouring_states(x, m=M // 2):
    """The m pairs of states whose regions touch (Voronoi cells) and that are least blocked by a third state. A limit of 90 degrees is a Gabriel graph."""
    t = Delaunay(x).simplices
    d = t.shape[1]
    e = np.unique(np.sort(np.concatenate([t[:, [a, b]] for a in range(d) for b in range(a)]), axis=1), axis=0)
    c = _widest_angle(x, e)
    k = np.argsort(-c, kind="stable")[:m]
    return e[np.sort(k)], math.degrees(math.acos(c[k[-1]]))


@family("G", "energy_landscape", "Random walk on an energy landscape", 9, kind="DW", order="state", domain="physics",
        arrow="the walker can step from state u to state v", tags=dict(from_dynamics="yes", spatial="yes", communities="partly"))
def energy_landscape(i, rng, S):
    """Each state has an energy; a walker steps to neighbouring states, freely downhill and rarely uphill."""
    shape, dim, wells, T, rough, barrier, drift = [
        ("wells", 2, 2, .05, 0, 0, 0), ("wells", 2, 6, .05, 0, 0, 0), ("wells", 3, 6, .2, 0, 0, 0), ("wells", 2, 12, 1., 0, 0, 0),
        ("funnel", 2, 0, .06, 0, 0, 0), ("funnel", 3, 0, .1, .15, 0, 0), ("random energies", 2, 0, .3, .5, .5, 0),
        ("ring valley", 2, 0, .1, 0, 0, 8.), ("wells", 2, 4, .2, 0, 0, 12.)][i]
    middle = np.full(dim, .5)
    if wells:
        centre = []
        while len(centre) < wells:                                  # wells keep apart from each other and from the edge
            c, gap = rng.uniform(.15, .85, dim), .75 * wells ** (-1 / dim)
            if all(np.linalg.norm(c - q) > gap * .97 ** (len(centre)) for q in centre):
                centre.append(c)
        centre, depth, width = np.array(centre), rng.uniform(.7, 1, wells), .27 * wells ** (-1 / dim)

    def energy(x):
        if shape == "wells":
            d2 = ((x[:, None] - centre[None]) ** 2).sum(-1)
            return -(depth * np.exp(-d2 / (2 * width ** 2))).sum(1)
        far = np.sqrt(((x - middle) ** 2).sum(1))
        return {"funnel": 1.5 * far, "ring valley": np.minimum(((far - .33) / .12) ** 2, 1.2), "random energies": 0 * far}[shape]
    x = np.empty((0, dim))
    floor = energy(rng.random((20000, dim))).min()
    while len(x) < N:                                               # states are dense where a hot walker (temperature 0.4) spends its time
        y = rng.random((N, dim))
        x = np.concatenate([x, y[rng.random(N) < np.exp(-(energy(y) - floor) / .4)]])
    x = x[:N]
    E = energy(x) + rough * rng.normal(size=N)
    well = np.argmin(((x[:, None] - centre[None]) ** 2).sum(-1), 1) if wells else np.zeros(N, dtype=int)
    o = np.lexsort((E, well))
    x, E, well = x[o], E[o], well[o]
    pairs, angle = neighbouring_states(x)
    u, v = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    mid, step = (x[u] + x[v]) / 2 - middle, x[v] - x[u]
    push = drift * (mid[:, 0] * step[:, 1] - mid[:, 1] * step[:, 0]) / np.maximum(np.hypot(mid[:, 0], mid[:, 1]), 1e-9)  # work done by a swirling force
    wall = np.tile(barrier * rng.exponential(size=len(pairs)), 2)   # the same height seen from both sides
    z = int(np.bincount(u).max())
    w = np.exp(-(np.maximum(E[v] - E[u] - push, 0) + wall) / T) / z
    low = np.arange(N)                                              # steepest descent over the links: where the walker ends without heat
    for a in range(N):
        j = v[u == a]
        b = j[np.argmin(E[j])] if len(j) else a
        low[a] = b if E[b] < E[a] else a
    while (low[low] != low).any():
        low = low[low]
    node = dict(energy=E, basin=np.unique(low, return_inverse=True)[1])
    if wells:
        node["block"] = well
    if not drift:
        p = np.exp(-(E - E.min()) / T)
        node["stationary"] = p / p.sum()
    return Net(np.stack([u, v], 1), w, True, params=dict(landscape=shape, dimension=dim, roughness=rough, mean_barrier=barrier, drift=drift, max_neighbours=z, widest_angle=angle),
               truth=dict(temperature=T, expected_reciprocity=1., **(dict(n_blocks=wells) if wells else {})), node=node, pos=x)


# -- a genetic state space ----------------------------------------------------------------------------------------------


GENES = 10


def boolean_arcs(inputs, tables):
    """Arcs state -> state with one gene changed, for every state and every gene whose rule disagrees with its present value."""
    s = np.arange(2 ** GENES)
    out = []
    for g in range(GENES):
        idx = sum(((s >> int(j)) & 1) << k for k, j in enumerate(inputs[g]))
        move = s[tables[g][idx] != (s >> g) & 1]
        out.append(np.stack([move, move ^ (1 << g)], 1))
    return np.concatenate(out)


@family("G", "boolean_async", "State space of an asynchronous Boolean network", 6, kind="D", size="trim", order="state", domain="biology",
        arrow="updating one gene turns state u into state v", tags=dict(from_dynamics="yes"))
def boolean_async(i, rng, S):
    """Ten genes, each reading itself and a few others, switch one at a time; nodes are the on/off states of all ten."""
    K = [2, 2, 3, 3, 4, 5][i]
    own = np.arange(2 ** K) & 1                                     # the first input of every gene is the gene itself

    def make():
        tables = rng.integers(2, size=(GENES, 2 ** K))
        change = tables != own                                      # a gene that never changes would cut the state space in two
        if not change.any(1).all() or not 4040 <= change.sum() * 2 ** (GENES - K) <= 4500:
            return np.empty((0, 2)), None, None, None   # too far off before trimming to end near 4000
        inputs = np.array([np.r_[g, rng.permutation(np.delete(np.arange(GENES), g))[:K - 1]] for g in range(GENES)])
        e = boolean_arcs(inputs, tables)
        return e[(e < N).all(1)], inputs, tables, e
    e, inputs, tables, full = until_matched(make, tries=100000)
    A = sp.csr_array((np.ones(len(full)), (full[:, 0], full[:, 1])), shape=(2 ** GENES,) * 2)
    lab = connected_components(A, directed=True, connection="strong")[1]
    left = np.unique(lab[full[:, 0]][lab[full[:, 0]] != lab[full[:, 1]]])  # groups of states that some arc leaves
    return Net(e, directed=True, params=dict(n_genes=GENES, inputs_per_gene=K, wiring=inputs.tolist(), rules=["".join(map(str, t)) for t in tables.tolist()], states_removed=2 ** GENES - N), truth=dict(n_natural=2 ** GENES),
               node=dict(genes_on=np.array([bin(k).count("1") for k in range(N)]), in_attractor=(~np.isin(lab, left))[:N].astype(int)))
