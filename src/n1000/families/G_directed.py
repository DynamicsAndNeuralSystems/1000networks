"""Class G: directed networks, where direction is the point: flows, hierarchies, cycles, causal order."""
from __future__ import annotations

import math

import numpy as np

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import equal_blocks, exact_edges, scaled_degrees, until_matched

EARLIER = np.tri(N, k=-1, dtype=bool)                               # EARLIER[u, v]: v comes before u


def _tune(count, lo, hi, target=M, steps=9, reps=4):
    """Bisection on a noisy count that grows with x: finds the parameter that only sets the number of arcs."""
    for _ in range(steps):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if np.mean([count(x) for _ in range(reps)]) < target else (lo, x)
    return (lo + hi) / 2


# -- growth and citation -----------------------------------------------------------------------------------------------


@family("G", "directed_scale_free", "Bollobás directed scale-free graph", 8, kind="D", size="stop", order="age", domain="information",
        arrow="a page u links to a page v", tags=dict(growing="yes", heavy_tailed="yes"))
def directed_scale_free(i, rng, S):
    """New pages link or are linked to, and old pages link to each other, always favouring pages with many links of that kind."""
    d_in, d_out = S.draw("delta_in", 1.5, 10, log=True, order="i"), S.draw("delta_out", 1.5, 10, log=True)
    share = [0.9, 0.5][i % 2]                                       # of the newcomers, those that arrive with an outgoing arc

    def grow(new):
        """New nodes with probability ``new`` per arc; a node is picked by copying an arc end or, with weight delta, uniformly."""
        U = rng.random((int(3 * N / new), 6)).tolist()
        src, dst, n = [], [], 1
        for r in U:
            t = len(src)

            def pick(ends, delta, a, b):
                return ends[int(b * t)] if a * (t + delta * n) < t else int(b * n)
            if r[0] < new:
                old = pick(dst, d_in, r[1], r[2]) if r[5] < share else pick(src, d_out, r[1], r[2])
                src.append(n if r[5] < share else old), dst.append(old if r[5] < share else n)
                n += 1
            else:
                v, w = pick(src, d_out, r[1], r[2]), pick(dst, d_in, r[3], r[4])
                src.append(v), dst.append(w)
            if n == N:
                break
        return Net.simple(np.stack([src, dst], 1), directed=True).edges, len(src)

    new = _tune(lambda x: -len(grow(x)[0]), 0.05, 0.3, target=-M)
    a, g, b = new * share, new * (1 - share), 1 - new
    e, drawn = until_matched(lambda: grow(new))
    return Net(e, directed=True, params=dict(alpha=a, beta=b, gamma=g, delta_in=d_in, delta_out=d_out, arcs_before_merging=drawn),
               truth=dict(degree_exponent_in=1 + (1 + d_in * new) / (a + b), degree_exponent_out=1 + (1 + d_out * new) / (b + g)))


@family("G", "random_dag", "Random acyclic graph with given degrees", 7, kind="D", order="age", guarantees=("acyclic",),
        arrow="a later node u points to an earlier node v", tags=dict(null_model="yes"))
def random_dag(i, rng, S):
    """Fixed in- and out-degrees in a fixed order; each arc runs to a random open slot of an earlier node. Few open slots make a long thin network."""
    flux, s = S.draw("flux", 40, 1500, log=True, order="i"), [0.0, 0.8][i % 2]
    r = flux / 6                                                    # nodes over which the open slots build up, and run down
    F = np.rint(flux * np.clip(np.minimum(np.arange(N + 1) / r, (N - np.arange(N + 1)) / r), 0, 1)).astype(int)
    d = np.diff(F)
    cap = np.minimum(np.minimum(np.arange(N), N - 1 - np.arange(N)) // 2, F[:-1] // 3)   # passing arcs a node may have

    def degrees():
        x = rng.lognormal(0, s, N) * np.where(d == 0, 4, 1)
        e = np.minimum(cap, 1)                                      # at least one passing arc where there is room
        short = M - int(np.maximum(d, 0).sum() + e.sum())
        while short:
            room = e < cap
            e = np.minimum(e + rng.multinomial(short, x * room / (x * room).sum()), cap)
            short = M - int(np.maximum(d, 0).sum() + e.sum())
        return e + np.maximum(d, 0), e + np.maximum(-d, 0)

    for _ in range(300):
        kin, kout = degrees()
        e = _match_backwards(kin, kout, rng)
        if e is not None:
            return Net(e, directed=True, params=dict(flux=flux, sigma=s, ramp=r), node=dict(age=np.arange(N), k_in=kin, k_out=kout))
    raise ValueError("no simple matching found")


def _match_backwards(kin, kout, rng):
    """Karrer-Newman matching: in order, each out-stub takes a random open in-stub of an earlier node; repeats are redrawn."""
    open_, E = [], []
    for u in range(N):
        got = set()
        for _ in range(kout[u]):
            for _ in range(60):
                j = int(rng.random() * len(open_))
                if open_[j] not in got:
                    break
            else:
                return None
            v = open_[j]
            got.add(v), E.append((u, v))
            open_[j] = open_[-1]
            open_.pop()
        open_ += [u] * int(kin[u])
    return np.array(E)


@family("G", "directed_er", "Directed Erdős–Rényi graph", 3, kind="D", variant_of="A.gnp", arrow="no meaning beyond direction",
        tags=dict(null_model="yes"))
def directed_er(i, rng, S):
    """Every ordered pair of nodes is equally likely to be joined by an arc."""
    p = M / (N * (N - 1))
    return Net(exact_edges(np.ones((N, N)), rng, directed=True), directed=True, params=dict(p=p), truth=dict(expected_reciprocity=p))


@family("G", "citation_ageing", "Citation growth with triangles", 7, kind="D", size="stop", order="age", domain="information",
        guarantees=("acyclic",), arrow="a later paper u cites an earlier paper v", tags=dict(growing="yes", clustered="partly"))
def citation_ageing(i, rng, S):
    """Each paper cites papers with a preference for recent ones, and copies some citations from the neighbourhood of a paper it cites."""
    alpha, beta = [(0, .5), (0, .95), (-1, 0), (-1, .5), (-1, .99), (-2, 0), (-2, .95)][i]
    kout = scaled_degrees(rng.lognormal(0, .5, N), M)
    kout[0] = 0
    while (kout > np.arange(N)).any() or kout.sum() < M:            # nobody cites more papers than exist; the rest go to later papers
        kout = np.minimum(kout, np.arange(N))
        kout += np.bincount(rng.integers(20, N, M - kout.sum()), minlength=N)
    cum = np.cumsum(np.arange(1, N + 1, dtype=float) ** alpha)      # weight of ages 1..t
    nb, E = [[] for _ in range(N)], []
    for u in range(1, N):
        got, last = [], None
        while len(got) < kout[u]:
            near = [v for v in nb[last] if v not in got] if last is not None and rng.random() < beta else []
            if near:
                v = near[int(rng.random() * len(near))]
            else:
                v = u - 1 - int(np.searchsorted(cum[:u], rng.random() * cum[u - 1], side="right"))
                if v in got:
                    continue
                last = v
            got.append(v)
        for v in got:
            nb[v].append(u), E.append((u, v))
        nb[u] = got
    return Net(np.array(E), directed=True, params=dict(ageing_exponent=alpha, triad_probability=beta), node=dict(age=np.arange(N)))


# -- hierarchies and layers --------------------------------------------------------------------------------------------


@family("G", "trophic_coherence", "Trophically coherent flow", 8, kind="D", order="level", domain="ecology", guarantees=("acyclic",),
        arrow="food passes from prey u to predator v", tags=dict(hierarchical="yes", growing="yes"))
def trophic_coherence(i, rng, S):
    """Preferential preying: a new species eats a random species and then others at a similar trophic level, strictly or loosely."""
    T, B = [0.01, 0.2, 0.35, 0.5, 0.7, 1.0, 2.0, 10.0][i], S.integer("basal", 60, 200)
    x = rng.beta(1, N * N / (2 * M) - 1, N) * np.arange(N)          # prey numbers as in the niche model: a Beta share of the species present
    k = np.zeros(N, int)
    k[B:] = scaled_degrees(x[B:], M, kmax=B // 2)
    s, E = np.ones(N), []
    for u in range(B, N):
        first = int(rng.random() * u)
        t = rng.exponential(size=u) * np.exp(np.minimum(np.abs(s[:u] - s[first]) / T, 700))   # clocks of rate exp(-|s - s_first| / T)
        t[first] = -1
        prey = np.argpartition(t, k[u] - 1)[:k[u]] if k[u] < u else np.arange(u)
        s[u] = 1 + s[prey].mean()
        E += [(v, u) for v in prey.tolist()]
    new = np.empty(N, int)
    order = np.lexsort((np.arange(N), np.round(s, 9)))
    new[order] = np.arange(N)
    return Net(new[np.array(E)], directed=True, params=dict(T=T, n_basal=B), node=dict(trophic_level=s[order], arrival=order))


LAYERS = [("4 equal layers", [250] * 4), ("10 equal layers", [100] * 10), ("40 equal layers", [25] * 40), ("hourglass", [230, 150, 90, 60, 90, 150, 230]),
          ("funnel", [512, 256, 128, 64, 32, 8]), ("local windows", [100] * 10), ("skip connections", [100] * 10)]


@family("G", "feedforward_layers", "Layered feed-forward network", 7, kind="D", size="factor", order="level", domain="technology", guarantees=("acyclic",),
        arrow="unit u feeds unit v in a later layer", tags=dict(hierarchical="yes"))
def feedforward_layers(i, rng, S):
    """Units in layers, each fed by a few units of the layer before; seven designs, from shallow to deep, with bottlenecks, local windows or skips."""
    name, size = LAYERS[i]
    lay = np.repeat(np.arange(len(size)), size)
    start = np.r_[0, np.cumsum(size)]
    units = np.arange(size[0], N)
    k = np.full(len(units), M // len(units))
    k[rng.permutation(len(units))[: M - k.sum()]] += 1              # fan-in as equal as possible
    E = []
    for v, kv in zip(units.tolist(), k.tolist()):
        l = lay[v]
        a, n = start[l - 1], size[l - 1]
        if name == "local windows":                                 # the 10 units opposite, on a ring
            pool = a + (v - start[l] + np.arange(-5, 5)) % n
        elif name == "skip connections" and l > 1:                  # 40% of inputs come from any earlier layer but the last one
            far = rng.binomial(kv, .4)
            E += [(u, v) for u in rng.choice(a, far, replace=False).tolist()]
            pool, kv = np.arange(a, a + n), kv - far
        else:
            pool = np.arange(a, a + n)
        E += [(u, v) for u in rng.choice(pool, kv, replace=False).tolist()]
    return Net(np.array(E), directed=True, params=dict(design=name, layer_sizes=size if len(size) < 12 else f"{len(size)} x {size[0]}"),
               truth=dict(n_levels=len(size)), node=dict(layer=lay))


@family("G", "cyclic_flow", "Cyclic block flow", 6, kind="D", order="block", arrow="u sends to v; the groups send to each other round a cycle",
        tags=dict(communities="partly"))
def cyclic_flow(i, rng, S):
    """Groups arranged in a ring, with arcs mostly pointing from each group to the next: no group is upstream of the others."""
    k, eta, ring = [(3, 0, False), (3, .12, False), (3, .3, False), (4, 0, True), (8, .1, True), (20, 0, True)][i]
    b = equal_blocks(k)
    step = (b[None, :] - b[:, None]) % k                            # 1: v is in the next group; k-1: the one before
    e = exact_edges(((step == 1) | (step == k - 1)).astype(float) if ring else np.ones((N, N)), rng)
    F = np.where(step[e[:, 0], e[:, 1]] == 1, 1 - eta, np.where(step[e[:, 0], e[:, 1]] == k - 1, eta, .5))
    flip = rng.random(M) >= F
    e[flip] = e[flip, ::-1]
    return Net(e, directed=True, params=dict(n_blocks=k, noise=eta, neighbours_only=ring), truth=dict(n_blocks=k, expected_reciprocity=0.0), node=dict(block=b))


PARTS = ("in", "in_tendril", "core", "out_tendril", "out")
BOW_TIES = [("web crawl of 1999", (.24, .12, .29, .11, .24)), ("large core", (.1, .05, .7, .05, .1)), ("small core", (.35, .05, .15, .05, .4)),
            ("mostly upstream", (.7, .0, .2, .05, .05)), ("mostly downstream", (.05, .05, .2, .0, .7)), ("mostly tendrils", (.15, .3, .15, .25, .15))]


@family("G", "bow_tie", "Bow-tie web", 6, kind="D", order="block", domain="information", arrow="a page u links to a page v", tags=dict(core_periphery="yes"))
def bow_tie(i, rng, S):
    """A core in which every page can reach every other, pages that lead into it, pages it leads out to, and tendrils that miss it."""
    name, share = BOW_TIES[i]
    size = np.rint(np.array(share) * N).astype(int)
    a = np.r_[0, np.cumsum(size)]
    part = np.repeat(np.arange(5), size)
    I, TI, C, TO, O = [np.arange(a[j], a[j + 1]) for j in range(5)]
    pick = lambda pool: int(pool[int(rng.random() * len(pool))])
    c = rng.permutation(C)
    base = list(zip(c.tolist(), np.roll(c, -1).tolist()))           # a random cycle makes the core strongly connected
    base += [(u, pick(np.r_[np.arange(u + 1, I[-1] + 1), C])) for u in I.tolist()]    # every IN page leads to the core, if need be through later IN pages
    base += [(pick(np.r_[C, np.arange(O[0], v)]), v) for v in O.tolist()]             # every OUT page is reached from it
    base += [(pick(np.r_[I, np.arange(TI[0], v)]), v) for v in TI.tolist()]           # tendrils hanging from IN
    base += [(u, pick(np.r_[np.arange(u + 1, TO[-1] + 1), O])) for u in TO.tolist()]  # tendrils leading to OUT
    P = np.zeros((N, N))
    ok = {(0, 0), (0, 1), (0, 2), (0, 4), (1, 1), (2, 2), (2, 4), (3, 3), (3, 4), (4, 4)}
    for s, t in sorted(ok):
        P[np.ix_(part == s, part == t)] = 1
    P[(part[:, None] != 2) & (part[None, :] == part[:, None]) & EARLIER] = 0          # only the core has cycles
    base = np.array(base)
    P[base[:, 0], base[:, 1]] = 0
    e = np.r_[base, exact_edges(P, rng, M - len(base), directed=True)]
    return Net(e, directed=True, params=dict(shape=name, n_core=int(size[2]), n_in=int(size[0]), n_out=int(size[4]), n_tendrils=int(size[1] + size[3])),
               node=dict(part=part))


# -- reciprocity and motifs --------------------------------------------------------------------------------------------


@family("G", "reciprocity", "Reciprocity-controlled graph", 6, kind="D", domain="social", arrow="u names v (as a friend, say)", tags=dict(null_model="yes"))
def reciprocity(i, rng, S):
    """The same number of arcs, from none returned to all returned, with everything else random."""
    r = [0, .2, .4, .6, .8, 1.0][i]
    both = int(round(r * M / 2))
    e = exact_edges(np.ones((N, N)), rng, M - both)
    e = e[rng.permutation(len(e))]
    flip = rng.random(len(e)) < .5
    e[flip] = e[flip, ::-1]
    abar = M / (N * (N - 1))
    return Net(np.r_[e, e[:both, ::-1]], directed=True, params=dict(reciprocity=r, reciprocity_correlation=(r - abar) / (1 - abar)),
               truth=dict(expected_reciprocity=2 * both / M))


@family("G", "motif_rewired", "Feed-forward and feedback motif enrichment", 6, kind="D", domain="biology", arrow="gene u regulates gene v",
        tags=dict(clustered="partly"))
def motif_rewired(i, rng, S):
    """Random directed graph, rewired at fixed degrees until it holds many feed-forward triangles, or many three-node cycles."""
    kind, target = [("feed-forward", 500), ("feed-forward", 1500), ("feed-forward", 4000), ("feedback", 250), ("feedback", 750), ("feedback", 2000)][i]
    E = [tuple(e) for e in exact_edges(np.ones((N, N)), rng, directed=True).tolist()]
    out, inn = [set() for _ in range(N)], [set() for _ in range(N)]
    for u, v in E:
        out[u].add(v), inn[v].add(u)
    if kind == "feedback":
        def on(u, v):
            return len(out[v] & inn[u])
    else:
        def on(u, v):
            return len(out[u] & out[v]) + len(inn[u] & inn[v]) + len(out[u] & inn[v])
    n, steps = sum(on(u, v) for u, v in E) // 3, 0
    while n < target:
        steps += 1
        if steps > 4_000_000:
            raise ValueError("motif target not reached")
        if steps % 10000 == 1:
            R = iter(rng.integers(M, size=(10000, 2)).tolist())
        x, y = next(R)
        (a, b), (c, d) = E[x], E[y]
        if a == d or c == b or a == c or b == d or d in out[a] or b in out[c]:
            continue
        gain = 0
        for s, t in ((a, b), (c, d)):
            gain -= on(s, t)
            out[s].remove(t), inn[t].remove(s)
        for s, t in ((a, d), (c, b)):
            gain += on(s, t)
            out[s].add(t), inn[t].add(s)
        if gain >= 0:
            n += gain
            E[x], E[y] = (a, d), (c, b)
            continue
        for s, t in ((a, d), (c, b)):
            out[s].remove(t), inn[t].remove(s)
        for s, t in ((a, b), (c, d)):
            out[s].add(t), inn[t].add(s)
    return Net(np.array(E), directed=True, params=dict(motif=kind, target_count=target, swap_attempts=steps))


@family("G", "org_hierarchy", "Organisational hierarchy with shortcuts", 6, kind="U", size="trim", order="level", domain="social", guarantees=("connected",),
        tags=dict(hierarchical="yes", core_periphery="partly"))
def org_hierarchy(i, rng, S):
    """A chain-of-command tree plus informal links, whose reach down and across the organisation is set by two lengths."""
    name, b, lam, zeta = [("multiscale", 5, .5, .5), ("local teams", 10, 1e6, .15), ("between divisions", 5, .1, 1e6), ("core and periphery", 5, .15, .4),
                          ("multiscale, narrow spans", 2, 1.0, .5), ("random", 5, 1e6, 1e6)][i]
    parent = (np.arange(N) - 1) // b
    depth, line = np.zeros(N, int), [[0]]
    for v in range(1, N):
        line.append(line[parent[v]] + [v])
        depth[v] = depth[parent[v]] + 1
    L = depth.max() + 1
    path = np.array([p + [-1 - v] * (L - len(p)) for v, p in enumerate(line)])
    D = (path[:, None] == path[None]).sum(-1) - 1                   # depth of the lowest common ancestor
    d = depth[:, None] - D                                          # steps from u up to it
    x = np.sqrt(np.maximum(d ** 2 + d.T ** 2 - 2, 0))
    cost = D / lam + x / zeta
    tree = np.stack([parent[1:], np.arange(1, N)], 1)
    P = np.exp(-(cost - cost.min()))
    P[tree[:, 0], tree[:, 1]] = P[tree[:, 1], tree[:, 0]] = 0
    return Net(np.r_[tree, exact_edges(P, rng, M - len(tree))], params=dict(pattern=name, span=b, lambda_depth=lam, zeta_distance=zeta),
               truth=dict(n_natural=(b ** int(L) - 1) // (b - 1), n_levels=int(L)), node=dict(level=depth))


# -- causal order, contests, water -------------------------------------------------------------------------------------


@family("G", "causal_set", "Causal sets", 6, kind="D", order="time", domain="physics", guarantees=("acyclic", "triangle_free"),
        arrow="event u is a direct cause of event v: v lies in u's future light cone with no third event between them", tags=dict(spatial="yes"))
def causal_set(i, rng, S):
    """Random events in flat space-time, linked when light or anything slower could go from one to the other with no event in between."""
    dim, tall = [(2, False), (3, False), (4, False), (5, False), (2, True), (3, True)][i]
    t = np.sort(rng.random(N))
    x = rng.random((N, dim - 1))
    gap = np.abs(x[:, None] - x[None])
    gap = np.sqrt((np.minimum(gap, 1 - gap) ** 2).sum(-1))          # space is periodic, with unit side
    dt = t[None, :] - t[:, None]

    def links(h):                                                   # h: duration in units of the width of space
        C = ((dt > 0) & (h * dt >= gap)).astype(np.float32)
        return (C > 0) & (C @ C < .5)

    H = np.geomspace(.002, 300, 25)
    m = np.array([links(h).sum() for h in H])
    up = np.flatnonzero(m >= M)
    if not len(up):
        raise ValueError("never 4000 links")
    lo, hi = (H[up[-1]], H[up[-1] + 1]) if tall else (H[up[0]], H[up[0] - 1])   # lo side: too many links, hi side: too few
    best = None
    for _ in range(30):
        h = math.sqrt(lo * hi)
        A = links(h)
        k = int(A.sum())
        if best is None or abs(k - M) < abs(best[1] - M):
            best = (h, k, A)
        if k == M:
            break
        lo, hi = (h, hi) if k > M else (lo, h)
    h, _, A = best
    return Net(np.argwhere(A), directed=True, params=dict(spacetime_dimension=dim, duration_over_width=h, region="long and narrow" if tall else "short and wide"),
               truth=dict(dimension=dim), node=dict(time=t * h), pos=np.c_[x[:, :min(dim - 1, 2)], t if tall else t * h])


@family("G", "dominance", "Dominance contests", 7, kind="D", order="level", domain="biology", arrow="u beat v", tags=dict(hierarchical="yes"))
def dominance(i, rng, S):
    """Animals with fixed ranks meet in pairs; the higher-ranked usually wins, more surely the larger the gap and the steeper the hierarchy."""
    s, reach = [(2, None), (5, None), (10, None), (20, None), (50, None), (math.inf, None), (60, 40)][i]
    rank = np.arange(N)
    e = exact_edges(np.ones((N, N)) if reach is None else np.exp(-np.abs(rank[:, None] - rank[None]) / reach), rng)
    gap = (e[:, 1] - e[:, 0]) / N                                   # e[:, 0] is the higher-ranked
    lose = rng.random(M) >= (1 / (1 + np.exp(-s * gap)) if s < math.inf else 1)
    e[lose] = e[lose, ::-1]
    return Net(e, directed=True, params=dict(steepness=s if s < math.inf else "infinite", meeting_range=reach or "anyone"),
               truth=dict(expected_reciprocity=0.0), node=dict(rank=rank))


@family("G", "hillslope_flow", "Water flow over a fractal landscape", 5, kind="DW", size="factor", order="position", domain="geoscience",
        guarantees=("acyclic", "connected"), arrow="water runs from cell u down to neighbouring cell v; the weight is the share of u's water that does",
        tags=dict(spatial="yes", fractal="partly"))
def hillslope_flow(i, rng, S):
    """Rain on a rough surface: every cell shares its water among its lower neighbours in proportion to slope."""
    H = S.draw("hurst", 0.02, 0.98, order="i")
    a, b = 25, 40
    ky, kx = np.meshgrid(np.fft.fftfreq(a), np.fft.fftfreq(b), indexing="ij")
    k = np.hypot(kx, ky)
    k[0, 0] = np.inf
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(a, b))) * k ** -(H + 1)).real   # periodic surface with power spectrum k^-(2H+2)
    z = np.round((z - z.mean()) / z.std(), 9)
    r, c = np.divmod(np.arange(N), b)
    u, v, slope = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = (r + dr) % a * b + (c + dc) % b
        drop = z.ravel() - z.ravel()[q]
        diag = dr and dc
        u.append(np.where(drop > 0, np.arange(N), q)), v.append(np.where(drop > 0, q, np.arange(N)))
        slope.append(np.abs(drop) / (math.sqrt(2) if diag else 1) * (math.sqrt(2) / 4 if diag else .5))   # tan(slope) x contour length
    u, v, slope = map(np.concatenate, (u, v, slope))
    w = slope / np.bincount(u, slope, N)[u]
    return Net(np.stack([u, v], 1), w, directed=True, params=dict(hurst=H, rows=a, columns=b), truth=dict(hurst=H, fractal_dimension=3 - H),
               node=dict(height=z.ravel()), pos=np.stack([c, a - 1 - r], 1).astype(float))
