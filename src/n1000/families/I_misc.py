"""Class I: networks made from data. A time series, a set of recordings or a catalogue is turned into a network by a stated rule.

The records are simulated here, except for ``visibility``, which reads stored series. Trajectories are computed one step at a time with Python floats and arithmetic
operations only, which gives the same digits on every run."""
from __future__ import annotations

import math
from importlib.resources import files

import numpy as np
import scipy.sparse as sp

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, equal_blocks, exact_edges, radius_for_degree, radius_graph, until_matched

TWO_PI = 2 * math.pi


def _rk4(f, x, dt, every, n, skip):
    """n states, one every ``every`` fourth-order Runge-Kutta steps, after ``skip`` steps of settling."""
    out, h = [], dt / 2
    for s in range(-skip, n * every):
        if s >= 0 and s % every == 0:
            out.append(tuple(x))
        a = f(x)
        b = f([u + h * v for u, v in zip(x, a)])
        c = f([u + h * v for u, v in zip(x, b)])
        d = f([u + dt * v for u, v in zip(x, c)])
        x = [u + dt / 6 * (p + 2 * q + 2 * r + w) for u, p, q, r, w in zip(x, a, b, c, d)]
    return np.array(out)


def _iterate(f, x, n, skip=1000):
    out = []
    for t in range(-skip, n):
        x = f(x)
        if t >= 0:
            out.append(x)
    return np.array(out)


def _lorenz(v):
    return 10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]


def _rossler(v):
    return -v[1] - v[2], v[0] + .2 * v[1], .2 + v[2] * (v[0] - 5.7)


def _lorenz96(v):
    n = len(v)
    return [(v[(i + 1) % n] - v[i - 2]) * v[i - 1] - v[i] + 8 for i in range(n)]


def _closest(count, grid, target=M):
    """The value on the grid whose count is nearest to the target (the first, if several)."""
    return grid[int(np.argmin([abs(count(x) - target) for x in grid]))]


# -- a series as a network of moments ----------------------------------------------------------------------------------


def visible_pairs(x) -> np.ndarray:
    """Natural visibility: i sees j if every sample between them lies below the straight line that joins them."""
    x, n, out = np.asarray(x, dtype=float), len(x), []
    for i in range(n - 1):
        slope = (x[i + 1:] - x[i]) / np.arange(1, n - i)
        top = np.maximum.accumulate(slope)
        j = np.flatnonzero(np.r_[True, slope[1:] > top[:-1]]) + i + 1
        out.append(np.stack([np.full(len(j), i), j], 1))
    return np.concatenate(out)


SERIES = ("Hastings-Powell food chain", "tremor model", "Ornstein-Uhlenbeck process", "random-coefficient autoregression with outliers")


@family("I", "visibility", "Visibility graph of a time series", 4, order="time", domain="physics", guarantees=("connected",), tags=dict(from_dynamics="yes"))
def visibility(i, rng, S):
    """Samples of a series are nodes; two are linked if a straight line between their tops passes above everything in between."""
    with files("n1000").joinpath("data/series_for_visibility.npz").open("rb") as fh:
        z = np.load(fh)
        x, name = z["X"][i], str(z["ids"][i])
    return Net(visible_pairs(x), params=dict(process=SERIES[i], series=name), node=dict(value=x))


def horizontal_pairs(x, rho: int = 1) -> np.ndarray:
    """Limited penetrable horizontal visibility: i and j are linked if at most rho samples between them reach the lower of the two.

    Equivalently, every sample is linked to the nearest rho + 1 larger ones on each side."""
    x, out = np.asarray(x).tolist(), set()
    for i, xi in enumerate(x):
        for step in (-1, 1):
            j, seen = i + step, 0
            while 0 <= j < len(x) and seen <= rho:
                if x[j] > xi:
                    out.add((min(i, j), max(i, j)))
                    seen += 1
                j += step
    return np.array(sorted(out))


@family("I", "horizontal_visibility", "Limited-penetrable horizontal visibility graph", 2, order="time", domain="physics", variant_of="I.visibility",
        guarantees=("connected",), tags=dict(from_dynamics="yes"))
def horizontal_visibility(i, rng, S):
    """Samples are linked if a horizontal line between them is blocked by at most one sample in between."""
    process, make, truth = [
        ("logistic map at the onset of chaos", lambda: _iterate(lambda x: 3.5699456718709449 * x * (1 - x), rng.uniform(.1, .9), N), dict(lyapunov=0.)),
        ("independent noise", lambda: rng.normal(size=N), {}),
    ][i]

    def draw():
        x = make()
        return horizontal_pairs(x), x
    e, x = until_matched(draw)
    return Net(e, params=dict(process=process, rho=1), truth=dict(expected_mean_degree=8., **truth), node=dict(value=x))


# -- recurrence networks -----------------------------------------------------------------------------------------------


def _states(system, rng):
    """1000 states of a system, far enough apart in time to be unrelated neighbours."""
    j = rng.uniform(0, .01, 8).tolist()
    if system == "Hénon map":
        return _iterate(lambda v: (1 - 1.4 * v[0] * v[0] + v[1], .3 * v[0]), (.1 + j[0], 0.), N)
    if system == "torus":
        a, b = (TWO_PI * ((j[k] * 100 + (math.sqrt(q) - 1) * np.arange(N)) % 1) for k, q in enumerate((2, 3)))
        return np.stack([(2 + np.cos(b)) * np.cos(a), (2 + np.cos(b)) * np.sin(a), np.sin(b)], 1)
    if system == "Lorenz":
        return _rk4(_lorenz, [1 + j[0], 1, 20], .01, 50, N, 3000)
    return _rk4(_lorenz96, [8 + u for u in j], .02, 40, N, 3000)


@family("I", "recurrence", "Recurrence network of an attractor", 4, order="time", domain="physics", fragmented=True, tags=dict(from_dynamics="yes", clustered="yes"))
def recurrence(i, rng, S):
    """Two moments are linked if the system was in nearly the same state."""
    system, truth = [
        ("Hénon map", dict(fractal_dimension=1.258, lyapunov=.419)),
        ("torus", dict(dimension=2., lyapunov=0.)),
        ("Lorenz", dict(fractal_dimension=2.062, lyapunov=.906)),
        ("Lorenz 96, eight variables", {}),
    ][i]
    x = _states(system, rng)
    r = radius_for_degree(x, 2 * M / N)
    return Net(radius_graph(x, r), params=dict(system=system, epsilon=r), truth=truth, pos=x if x.shape[1] < 4 else None)


# -- ordinal patterns --------------------------------------------------------------------------------------------------


def ordinal_patterns(x, order: int, lag: int) -> np.ndarray:
    """An integer per window: the time order of its samples when sorted by size."""
    n = len(x) - (order - 1) * lag
    return np.argsort(np.stack([x[k * lag:k * lag + n] for k in range(order)], 1), axis=1, kind="stable") @ (order ** np.arange(order, dtype=np.int64))


def _transitions(p):
    """Visit-ordered labels of the patterns, the first time each is seen, and the first time each transition between two patterns is seen."""
    _, first, lab = np.unique(p, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    lab = rank[lab]
    a, b = lab[:-1], lab[1:]
    step = np.flatnonzero(a != b)
    _, t = np.unique(a[step].astype(np.int64) * len(p) + b[step], return_index=True)
    return lab, np.sort(first), np.sort(step[t]) + 1


@family("I", "ordinal_transition", "Ordinal-pattern transition network", 3, kind="DW", size="stop", order="time", domain="physics", guarantees=("connected",),
        arrow="pattern u is followed by pattern v", tags=dict(from_dynamics="yes"))
def ordinal_transition(i, rng, S):
    """The rank order of a few samples is a pattern; an arrow says which pattern came next and how often."""
    system, order, lag, make = [
        ("sine wave", 10, 5, lambda: np.sin(TWO_PI * (rng.random() + np.arange(n) / 25.37))),
        ("two incommensurate sine waves", 8, 5, lambda: np.sin(TWO_PI * (rng.random() + np.arange(n) / 25.37)) + np.sin(TWO_PI * (rng.random() + np.arange(n) / 25.37 * (math.sqrt(5) - 1) / 2))),
        ("Rössler", 9, 6, lambda: _rk4(_rossler, [1 + rng.uniform(0, .1), 1, 0], .05, 5, n, 4000)[:, 0]),
    ][i]
    n = 40000
    x, e = make(), rng.normal(size=n)
    x = (x - x.mean()) / x.std()

    def seen(noise):
        """Number of patterns met by the time of the 4000th distinct transition."""
        lab, first, t = _transitions(ordinal_patterns(x + noise * e, order, lag))
        return (int(np.searchsorted(first, t[M - 1], side="right")), lab, int(t[M - 1])) if len(t) >= M else (0, lab, 0)
    lo, hi = 1e-3, 3.
    for _ in range(14):
        c = math.sqrt(lo * hi)
        lo, hi = (c, hi) if seen(c)[0] < N else (lo, c)
    for k in range(400):                                            # more noise, more patterns, but not smoothly: look around the crossing
        noise = c * (1 + .001 * ((k + 1) // 2) * (-1) ** k)
        count, lab, end = seen(noise)
        if count == N:
            break
    else:
        raise ValueError(f"{system}: never exactly {N} patterns at {M} transitions")
    lab = lab[:end + 1]
    a, b = lab[:-1], lab[1:]
    return Net.simple(np.stack([a, b], 1), np.ones(end), directed=True, params=dict(system=system, order=order, lag=lag, noise=noise, n_samples=end + 1 + (order - 1) * lag),
                      node=dict(visits=np.bincount(lab, minlength=N)))


# -- similarity networks: a statistic of the dynamics, not the coupling ------------------------------------------------


def _symmetric(e):
    return sp.csr_array((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(N, N))


def _ring(reach):
    return _symmetric(np.stack([np.tile(np.arange(N), reach), (np.tile(np.arange(N), reach) + np.repeat(np.arange(1, reach + 1), N)) % N], 1))


def _grid():
    g = np.arange(N).reshape(25, 40)
    return _symmetric(np.concatenate([np.stack([g, np.roll(g, -1, axis)], -1).reshape(-1, 2) for axis in (0, 1)]))


def _planted(inner, outer, m, rng):
    """m links; a share of them inside the labels given."""
    same = inner[:, None] == inner[None]
    k = np.bincount(inner)[0]
    return _symmetric(exact_edges(np.where(same, (1 - outer) / k, outer / (N - k)), rng, m=m))


def _nested(rng, m):
    """Five groups of 200, each made of five groups of 40."""
    fine, coarse = equal_blocks(25), equal_blocks(5)
    P = np.where(fine[:, None] == fine, .7 / 40, np.where(coarse[:, None] == coarse, .2 / 160, .1 / 800))
    return _symmetric(exact_edges(P, rng, m=m)), fine, coarse


def _strongest(C, m=M):
    e = closest_pairs(-C, m)
    return e, C[e[:, 0], e[:, 1]]


def _linear_system(W, memory, T, rng, shocks=None, burn=300):
    """x(t+1) = memory x(t) + W x(t) + noise: T samples of 1000 variables."""
    x, out = np.zeros(N), np.empty((T, N))
    e = shocks(T + burn) if shocks else rng.normal(size=(T + burn, N))
    for t in range(T + burn):
        x = memory * x + (W @ x if W is not None else 0) + e[t]
        if t >= burn:
            out[t - burn] = x
    return out


@family("I", "correlation", "Correlation network of simulated recordings", 5, kind="W", order="position", domain="neuroscience", tags=dict(from_dynamics="yes", clustered="partly"))
def correlation(i, rng, S):
    """Units that fluctuate together are linked: the 4000 largest correlations between 1000 simulated signals."""
    case, strength, T = [("lattice", .8, 4000), ("modules", .8, 800), ("hidden common drivers", 0, 500), ("no coupling, short record", 0, 12),
                         ("no coupling, unequal memory", 0, 100)][i]
    node, truth, pos, memory, shocks, A = {}, {}, None, .15, None, None
    a = np.arange(N)
    if case == "lattice":
        A, pos = _grid(), np.stack([a % 40, a // 40], 1).astype(float)
    elif case == "modules":
        node["block"] = equal_blocks(10)
        A, truth = _planted(node["block"], .05, 4000, rng), dict(n_blocks=10)
    elif case == "hidden common drivers":                           # each unit hears two of 40 unseen drivers
        two = np.array([rng.choice(40, 2, replace=False) for _ in a])
        two = two[np.argsort(two[:, 0], kind="stable")]
        node["block"], node["second_driver"] = two[:, 0], two[:, 1]
        load, truth = rng.uniform(.3, .8, (N, 2)), dict(n_blocks=40)

        def shocks(n):
            d = rng.normal(size=(n, 40))
            return rng.normal(size=(n, N)) + d[:, two[:, 0]] * load[:, 0] + d[:, two[:, 1]] * load[:, 1]
    elif case == "no coupling, short record":
        memory = 0.
    else:
        memory = node["memory"] = np.linspace(0, .75, N)
    W = None if A is None else sp.csr_array(sp.diags_array(strength / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A)
    X = _linear_system(W, memory, T, rng, shocks)
    e, w = _strongest(np.corrcoef(X.T))
    return Net(e, w, params=dict(source=case, coupling_strength=strength, n_samples=T, smallest_correlation=float(w.min())), truth=truth, node=node, pos=pos)


@family("I", "kuramoto", "Functional network of coupled oscillators", 2, kind="W", order="position", domain="neuroscience", fragmented=True, tags=dict(from_dynamics="yes", clustered="yes"))
def kuramoto(i, rng, S):
    """Oscillators that keep the same phase are linked: the 4000 most similar pairs in a partly synchronised population."""
    a, dt, C, n = np.arange(N), .05, np.zeros((N, N)), 0
    if i == 0:                                                      # identical oscillators on their way to synchrony
        case, settle, window, runs, omega, pos = "nested modules", 0, 10, 100, np.zeros(N), None
        A, block, outer = _nested(rng, 4000)
        node, truth = dict(block=block, outer_block=outer), dict(n_blocks=25, n_levels=2)
    else:                                                           # unequal oscillators, too weakly coupled to synchronise as a whole
        case, settle, window, runs, omega, truth = "ring", 50, 100, 1, rng.normal(size=N), {}
        A, pos, node = _ring(4), np.stack([np.cos(TWO_PI * a / N), np.sin(TWO_PI * a / N)], 1), dict(frequency=omega)
    A = A / 8
    for _ in range(runs):
        th = rng.uniform(0, TWO_PI, N)
        for s in range(int(round((settle + window) / dt))):
            z = np.exp(1j * th)
            if s * dt >= settle and s % 10 == 0:
                C += np.outer(z.real, z.real) + np.outer(z.imag, z.imag)
                n += 1
            th = th + dt * (omega + (np.conj(z) * (A @ z)).imag)
    e, w = _strongest(C / n)
    return Net(e, w, params=dict(coupling=case, window=window, frequency_spread=float(i), runs=runs, smallest_similarity=float(w.min())), truth=truth, node=node, pos=pos)


ROWS, COLS = 20, 50


def _wolff(s, beta, rng, flips):
    """Cluster flips in place: they decorrelate the lattice even at the critical temperature."""
    p = 1 - math.exp(-2 * beta)
    for _ in range(flips):
        i, j = int(rng.integers(ROWS)), int(rng.integers(COLS))
        c, stack = s[i, j], [(i, j)]
        s[i, j] = -c
        while stack:
            i, j = stack.pop()
            for r, (a, b) in zip(rng.random(4).tolist(), (((i + 1) % ROWS, j), (i - 1, j), (i, (j + 1) % COLS), (i, j - 1))):
                if s[a, b] == c and r < p:
                    s[a, b] = -c
                    stack.append((a % ROWS, b % COLS))


def _heat_bath(s, beta, rng, sweeps):
    """Local dynamics, one record per sweep; the two colours of the chequerboard are updated in turn."""
    white = np.add.outer(np.arange(ROWS), np.arange(COLS)) % 2 == 0
    up, out = 1 / (1 + np.exp(-2 * beta * np.arange(-4, 5))), np.empty((sweeps, N))
    for t in range(sweeps):
        for mask in (white, ~white):
            h = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            s = np.where(mask, np.where(rng.random(s.shape) < up[h + 4], 1, -1), s)
        out[t] = s.ravel()
    return out


@family("I", "ising", "Correlation network of an Ising model", 2, kind="W", size="factor", order="position", domain="physics", fragmented=True, tags=dict(from_dynamics="yes", spatial="yes"))
def ising(i, rng, S):
    """Magnets on a 20 x 50 lattice that follow their neighbours; the 4000 pairs whose flips agree best are linked."""
    Tc = 2 / math.log(1 + math.sqrt(2))
    ratio = [1., 2.5][i]
    s = np.ones((ROWS, COLS), dtype=int)
    _wolff(s, 1 / (ratio * Tc), rng, 400)
    e, w = _strongest(np.corrcoef(_heat_bath(s, 1 / (ratio * Tc), rng, 2000).T))
    a = np.arange(N)
    return Net(e, w, params=dict(sweeps=2000, temperature_ratio=ratio, smallest_correlation=float(w.min())),
               truth=dict(temperature=ratio * Tc, critical_value=Tc, distance_to_criticality=ratio - 1), pos=np.stack([a % COLS, a // COLS], 1).astype(float))


# -- earthquakes -------------------------------------------------------------------------------------------------------


def catalogue(rng, branching, n_background, alpha=.8, b=1., c=.01, p=1.2, m_max=5.):
    """Epidemic-type aftershock sequence in the unit square: times, places and magnitudes (above the threshold) in time order.

    Main shocks fall near 12 straight faults, one per unit of time on average. A shock of magnitude m has a Poisson number of direct
    aftershocks with mean proportional to 10^(alpha m) and average ``branching``; delays follow the Omori-Utsu law."""
    B, a = b * math.log(10), alpha * math.log(10)
    Z = 1 - math.exp(-B * m_max)
    K = branching / (B / (B - a) * (1 - math.exp(-(B - a) * m_max)) / Z)

    def size(k):
        return -np.log(1 - rng.random(k) * Z) / B

    def inside(q):
        return ((q >= 0) & (q < 1)).all(1)
    centre, angle, length = rng.random((12, 2)), rng.uniform(0, math.pi, 12), .1 + .1 * rng.pareto(1.5, 12)
    rate = .2 + rng.pareto(1., 12)
    f = rng.choice(12, p=rate / rate.sum(), size=n_background)
    along = (rng.random(n_background) - .5) * length[f]
    q = centre[f] + np.stack([along * np.cos(angle[f]), along * np.sin(angle[f])], 1) + .01 * rng.normal(size=(n_background, 2))
    t, m = rng.random(n_background) * n_background, size(n_background)
    t, q, m = t[inside(q)], q[inside(q)], m[inside(q)]
    out = [(t, q, m)]
    while len(t):
        parent = np.repeat(np.arange(len(t)), rng.poisson(K * np.exp(a * m)))
        k = len(parent)
        t = t[parent] + c * ((1 - rng.random(k)) ** (-1 / (p - 1)) - 1)
        r = .002 * 10 ** (.5 * m[parent]) * np.sqrt((1 - rng.random(k)) ** -2. - 1)
        th = rng.uniform(0, TWO_PI, k)
        q, m = q[parent] + r[:, None] * np.stack([np.cos(th), np.sin(th)], 1), size(k)
        ok = (t < n_background) & inside(q)
        t, q, m = t[ok], q[ok], m[ok]
        out.append((t, q, m))
    t, q, m = (np.concatenate(z) for z in zip(*out))
    o = np.argsort(t, kind="stable")
    return t[o], q[o], m[o]


@family("I", "earthquake", "Earthquake succession network", 2, kind="DW", size="stop", order="time", domain="geoscience", guarantees=("connected",),
        arrow="the first shock after one in cell u is in cell v", tags=dict(from_dynamics="yes", heavy_tailed="partly", spatial="partly"))
def earthquake(i, rng, S):
    """The region is cut into cells; each earthquake is joined to the next one, wherever it strikes."""
    n = [.1, .8][i]
    _, q, m = catalogue(rng, n, 12000)

    def walk(side):
        """The catalogue up to the shock that opens the 1000th cell, as a sequence of cells numbered in order of appearance."""
        _, first, lab = np.unique((q[:, 0] / side).astype(int) * 100000 + (q[:, 1] / side).astype(int), return_index=True, return_inverse=True)
        if len(first) < N:
            return None
        o = np.argsort(first)
        return np.argsort(o)[lab][:first[o[N - 1]] + 1], first[o[:N]]

    def arcs(side):
        w = walk(side)
        if w is None:
            return 10 ** 6
        s = w[0]
        return np.unique((s[:-1] * N + s[1:])[s[:-1] != s[1:]]).size
    side = _closest(arcs, np.geomspace(1 / 200, 1 / 30, 300))
    lab, first = walk(side)
    big = np.zeros(N)
    np.maximum.at(big, lab, m[:len(lab)])
    return Net.simple(np.stack([lab[:-1], lab[1:]], 1), np.ones(len(lab) - 1), directed=True, params=dict(branching=n, cell_side=float(side), n_earthquakes=len(lab)),
                      truth=dict(branching_number=n), node=dict(shocks=np.bincount(lab, minlength=N), largest_magnitude=big), pos=(np.floor(q[first] / side) + .5) * side)
