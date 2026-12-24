"""Class E: communities and blocks. Groups are planted, and the link probability depends on them."""
from __future__ import annotations

import math

import numpy as np

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, configuration, equal_blocks, pareto, random_blocks, scaled_degrees, swap_edges

C = 2 * M / N                                                       # mean degree
CP, MOD = dict(core_periphery="yes"), dict(communities="yes")


# -- independent links with a fixed count ------------------------------------------------------------------------------


def _solve(expected, hi=1.0):
    """The c at which the increasing function expected(c) equals M."""
    lo = 0.0
    while expected(hi) < M:
        hi *= 2
        if hi > 1e15:
            raise ValueError("cannot reach the link count")
    for _ in range(70):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if expected(c) < M else (lo, c)
    return hi


def _draw_exact(p, rng, count=lambda hit: int(hit.sum()), tries=6000):
    """Independent yes/no draws with probabilities p, repeated until exactly M come up: conditioning on the count, for any p."""
    for _ in range(tries):
        hit = rng.random(p.size) < p
        if count(hit) == M:
            return hit
    raise ValueError("no draw with exactly M links")


def _independent(R, rng, directed=False, merge=False):
    """Exactly M independent links with probability min(1, c R), or 1 - exp(-c R) if repeated Poisson links are merged."""
    u, v = np.nonzero(~np.eye(N, dtype=bool)) if directed else np.triu_indices(N, 1)
    r = np.asarray(R, dtype=float)[u, v]
    prob = (lambda c: -np.expm1(-c * r)) if merge else (lambda c: np.minimum(1, c * r))
    hit = _draw_exact(prob(_solve(lambda c: prob(c).sum(), M / r.sum())), rng)
    return np.stack([u[hit], v[hit]], 1)


def _planted(q, det, rng, sizes=None):
    """Equal groups (or the given labels) at a signed detectability: links, labels, truth."""
    b = equal_blocks(q) if sizes is None else sizes
    lam = det / math.sqrt(C)                                        # (c_in - c_out) / (q c), the second eigenvalue of the block chain
    cin, cout = 1 + (q - 1) * lam, 1 - lam
    assert cin > -1e-9 and cout > -1e-9
    same = b[:, None] == b
    e = _independent(np.where(same, max(cin, 0), max(cout, 0)), rng)
    truth = dict(n_blocks=q)
    if sizes is None:
        mix = (q - 1) / q * (1 - lam)
        truth |= dict(mixing=mix, detectability=abs(det), expected_modularity=1 - mix - 1 / q)
    return e, b, truth


# -- block models ------------------------------------------------------------------------------------------------------


@family("E", "sbm_assortative", "Stochastic block model, assortative", 8, order="block", tags=MOD)
def sbm_assortative(i, rng, S):
    """Nodes in groups; links are likelier inside a group than between groups, from invisible to nearly separate."""
    q, det = [(2, .6), (4, 1.4), (10, 1.5), (4, 2.2), (20, 2.4), (40, 2.55), (6, 2.3), (2, 2.4)][i]
    e, b, truth = _planted(q, det, rng, random_blocks(q, rng, alpha=1.0, smallest=30) if i == 6 else None)
    return Net(e, params=dict(n_blocks=q, contrast=det / math.sqrt(C), equal_groups=i != 6), node=dict(block=b), truth=truth)


@family("E", "sbm_disassortative", "Stochastic block model, disassortative", 6, order="block", variant_of="E.sbm_assortative")
def sbm_disassortative(i, rng, S):
    """Groups whose members link to other groups rather than to each other."""
    if i < 3:
        q, det = [(2, -1.6), (3, -math.sqrt(2)), (2, -math.sqrt(8))][i]
        e, b, truth = _planted(q, det, rng)
        return Net(e, params=dict(pattern="every other group", n_blocks=q, contrast=det / math.sqrt(C)), node=dict(block=b), truth=truth)
    q = [6, 10, 2][i - 3]
    if i == 3:
        name, B = "ring of groups", np.roll(np.eye(q), 1, 0) + np.roll(np.eye(q), -1, 0)
        b = equal_blocks(q)
    elif i == 4:                                                    # a random 3-regular pattern: a ring plus a random matching of opposite ends
        name, b = "random partners", equal_blocks(q)
        o = rng.permutation(q)
        B = np.zeros((q, q))
        B[o, np.roll(o, 1)] = B[o[:q // 2], o[q // 2:]] = 1
        B = np.maximum(B, B.T) + .03
    else:
        name, B = "small group serving a large one", 1 - np.eye(2)
        b = np.repeat([0, 1], [100, 900])
    return Net(_independent(B[b][:, b], rng), params=dict(pattern=name, n_blocks=q), node=dict(block=b),
               truth=dict(n_blocks=q) | (dict(mixing=1.0) if i != 4 else {}))


@family("E", "block_chain", "Chain of blocks", 6, order="block", variant_of="E.sbm_assortative", tags=dict(spatial="partly", communities="partly"))
def block_chain(i, rng, S):
    """Blocks in a row or a ring, each linked at random only to the next one, so that distances are long without triangles."""
    q, ring, within, widths = [(15, False, True, "equal"), (20, True, True, "equal"), (30, False, True, "random"), (45, True, False, "equal"),
                               (80, False, False, "alternating"), (100, False, False, "equal")][i]
    b = equal_blocks(q) if widths == "equal" else random_blocks(q, rng, alpha=3, smallest=12) if widths == "random" else np.repeat(np.arange(q), [4, 21] * (q // 2))
    gap = np.abs(np.arange(q)[:, None] - np.arange(q))
    B = ((gap == 1) | (ring & (gap == q - 1)) | (within & (gap == 0))).astype(float)
    s = np.bincount(b).astype(float)
    sep = np.minimum(gap, q - gap) if ring else gap                 # a link moves at most one block, so this is a lower bound on every distance
    return Net(_independent(B[b][:, b], rng), node=dict(block=b, position=(np.cumsum(s) - s / 2)[b] / N), truth=dict(n_blocks=q, dimension=1),
               params=dict(n_blocks=q, closed_ring=ring, links_within_blocks=within, widths=widths, smallest_block=int(s.min()), largest_block=int(s.max()),
                           mean_block_separation=float((np.outer(s, s) * sep).sum() / (N * (N - 1)))))


@family("E", "core_periphery", "Core–periphery", 8, order="block", variant_of="E.sbm_assortative", tags=CP)
def core_periphery(i, rng, S):
    """A dense core that the rest of the network hangs on: two blocks, or many shells."""
    if i < 6:
        nc, cc, cp = [(40, .17, .68), (60, .30, .58), (100, .45, .35), (200, .45, .45), (200, .25, .35), (400, .50, .45)][i]
        pp, b = 1 - cc - cp, np.repeat([0, 1], [nc, N - nc])        # shares of the links: core-core, core-periphery, periphery-periphery
        B = np.array([[cc / (nc * (nc - 1) / 2), cp / (nc * (N - nc)) ], [cp / (nc * (N - nc)), pp / ((N - nc) * (N - nc - 1) / 2)]])
        dens = M * B[[0, 0, 1], [0, 1, 1]]
        return Net(_independent(B[b][:, b], rng), node=dict(block=b), truth=dict(n_blocks=2),
                   params=dict(form="two blocks", core_size=nc, p_core=dens[0], p_core_periphery=dens[1], p_periphery=dens[2]))
    if i == 6:
        b = np.repeat(np.arange(5), [30, 70, 150, 300, 450])
        R = np.array([1, .3, .1, .03, .01])[np.maximum(b[:, None], b)]
        return Net(_independent(R, rng), node=dict(block=b), params=dict(form="five shells", fall_per_shell=.32), truth=dict(n_blocks=5))
    x = (np.arange(N) + .5) / N                                     # depth: 0 in the centre, 1 at the rim
    a = 1.6
    return Net(_independent((np.maximum(x[:, None], x) + .05) ** -a, rng), node=dict(depth=x), params=dict(form="continuous", decay=a))


@family("E", "multi_core_periphery", "Several core–periphery pairs", 4, order="block", variant_of="E.sbm_assortative", tags=CP | MOD)
def multi_core_periphery(i, rng, S):
    """Several separate groups, each with its own core and its own periphery."""
    pairs, frac, noise, rest = [(2, .12, .08, 0), (4, .15, .1, 0), (5, .2, .15, 200), (10, .2, .1, 0)][i]
    b = equal_blocks(pairs, N - rest) if rest == 0 else random_blocks(pairs, rng, alpha=4, smallest=60, n=N - rest)
    core = np.concatenate([np.arange(s) < round(frac * s) for s in np.bincount(b)] + [np.zeros(rest, bool)])
    b = np.r_[b, np.full(rest, pairs)]                              # nodes that belong to no pair carry the last label
    strong = (b[:, None] == b) & (core[:, None] | core) & (b < pairs)[:, None]
    iu = np.triu_indices(N, 1)
    n1 = strong[iu].sum()
    R = np.where(strong, (1 - noise) / n1, noise / (len(iu[0]) - n1))
    return Net(_independent(R, rng), node=dict(block=b, core=core.astype(int)), truth=dict(n_blocks=pairs),
               params=dict(n_pairs=pairs, core_fraction=frac, noise_share=noise, n_residual=rest))


@family("E", "degree_corrected_sbm", "Degree-corrected block model", 9, order="block", tags=MOD | dict(heavy_tailed="yes"))
def degree_corrected_sbm(i, rng, S):
    """Planted groups in which every node also has its own expected degree, so each group has its hubs."""
    plan, q, lam = [("groups", 2, .3), ("groups", 2, .6), ("groups", 2, .9), ("groups", 5, .5), ("groups", 5, .85), ("groups", 12, .85),
                    ("two levels", 3, .85), ("core and periphery", 2, .9), ("groups", 4, .8)][i]
    g = S.draw("gamma", 2.5, 3.5)
    b = random_blocks(q, rng, alpha=8, smallest=40) if plan == "groups" and q > 2 else np.repeat([0, 1, 2], [250, 250, 500]) if q == 3 else np.repeat([0, 1], [300, 700]) if plan[0] == "c" else equal_blocks(2)
    x = np.where(rng.random(N) < .5, 1., 3.) if i == 8 else np.minimum(pareto(g, rng), N ** .5)
    for r in range(q):                                              # largest first inside each group
        x[b == r] = np.sort(x[b == r])[::-1]
    if plan[0] == "c":
        x = x * np.where(b == 0, 700 * x[b == 1].mean() * 1.8 / (300 * x[b == 0].mean()), 1)   # the core holds more link ends than the periphery
    k = x * 2 * M / x.sum()
    kap = np.bincount(b, k)
    W = np.diag(kap)
    if plan == "two levels":
        A = .25 * kap[:2].min()
        W = np.array([[kap[0] - A, A, 0], [A, kap[1] - A, 0], [0, 0, kap[2]]])
    elif plan[0] == "c":
        W = np.array([[kap[0] - kap[1], kap[1]], [kap[1], 0]])
    om = lam * W + (1 - lam) * np.outer(kap, kap) / (2 * M)
    th = k / kap[b]
    mix = 1 - np.trace(om) / (2 * M)
    same_mass = plan == "groups" and q == 2
    pars = dict(plan=plan, n_blocks=q, planted_share=lam, gamma=g if i != 8 else None, degrees="power law" if i != 8 else "two values, 1:3")
    if same_mass:
        pars["detectability_degree_corrected"] = float(lam * math.sqrt(C * (k ** 2).mean() / k.mean() ** 2))
    return Net(_independent(np.outer(th, th) * om[b][:, b], rng, merge=True), params=pars, node=dict(block=b, expected_degree=k),
               truth=dict(n_blocks=q, mixing=float(mix)) | (dict(degree_exponent=g) if i != 8 else {}))


# -- LFR ---------------------------------------------------------------------------------------------------------------


def _bounded_power(g, lo, hi, rng, n):
    u, a = rng.random(n), 1 - g
    return lo * (hi / lo) ** u if abs(a) < 1e-9 else (lo ** a + u * (hi ** a - lo ** a)) ** (1 / a)


def _kmin_for(g, kmax, mean=C):
    """Lower cut-off of a power law on [kmin, kmax] with the given mean."""
    lo, hi = .5, mean
    for _ in range(60):
        k = (lo + hi) / 2
        x = np.exp(np.linspace(math.log(k), math.log(kmax), 4000))
        m = np.trapezoid(x ** (1 - g), x) / np.trapezoid(x ** -g, x)
        lo, hi = (k, hi) if m < mean else (lo, k)
    return hi


@family("E", "lfr", "LFR benchmark", 9, order="block", tags=MOD | dict(heavy_tailed="yes"))
def lfr(i, rng, S):
    """Power-law degrees and power-law group sizes; every node sends the same share of its links outside its group."""
    mu = S.draw("mu", .08, .8, order="i")
    g, beta = [2.2, 3.0, 2.5, 3.0, 2.2, 2.5, 3.0, 2.2, 2.5][i], [1.0, 2.0, 1.5][i % 3]
    smin, smax, kmax = [(20, 80, 50), (50, 250, 80), (25, 120, 60)][(i + i // 3) % 3]
    x = _bounded_power(g, _kmin_for(g, kmax), kmax, rng, N)
    k = scaled_degrees(x, kmin=2, kmax=kmax)
    kin = np.floor((1 - mu) * k + rng.random(N)).astype(int)        # stochastic rounding: right on average for every degree
    while True:                                                     # sizes conditioned on adding up to N
        s = np.rint(_bounded_power(beta, smin, smax, rng, N // smin + 1)).astype(int)
        j = np.searchsorted(np.cumsum(s), N)
        if j < len(s) and s[:j + 1].sum() == N and s[:j + 1].max() > kin.max():
            break
    s = np.sort(s[:j + 1])[::-1]
    home = _place(s, kin, rng)
    o = np.lexsort((-k, home))
    k, kin, b = k[o], kin[o], home[o]
    inner = []
    for c in range(len(s)):
        J = np.flatnonzero(b == c)
        d = kin[J]
        if d.sum() % 2:                                             # an internal link needs two ends in the group
            t = rng.permutation(np.flatnonzero((d < k[J]) & (d < len(J) - 1)))
            if len(t):
                d[t[0]] += 1
            else:
                d[np.argmax(d)] -= 1
        kin[J] = d
        if d.sum():
            inner.append(J[configuration(d, rng)])
    inner = np.concatenate(inner)
    outer = _match_between(np.repeat(np.arange(N), k - kin), b, rng)
    return Net(np.concatenate([inner, outer]), params=dict(mu=mu, gamma=g, beta=beta, k_max=kmax, s_min=smin, s_max=smax), node=dict(block=b),
               truth=dict(mixing=mu, degree_exponent=g, n_blocks=len(s)))


def _graphical(d):
    d = np.sort(d)[::-1]
    r = np.arange(1, len(d) + 1)
    return bool((np.cumsum(d) <= r * (r - 1) + np.array([np.minimum(d[j:], j).sum() for j in r])).all())


def _place(s, kin, rng):
    """Give every node a group larger than its internal degree; a full group evicts a random member, who looks again.
    Repeated until each group's internal degrees can be realised by a simple graph (with room for the parity fix)."""
    for _ in range(200):
        member, home, homeless = [[] for _ in s], np.full(N, -1), rng.permutation(N).tolist()
        for _ in range(400_000):
            if not homeless:
                break
            u, c = homeless.pop(), int(rng.integers(len(s)))
            if s[c] <= kin[u]:
                homeless.insert(0, u)
                continue
            if len(member[c]) == s[c]:
                homeless.insert(0, member[c].pop(int(rng.integers(s[c]))))
            member[c].append(u)
        else:
            continue
        for c, J in enumerate(member):
            home[J] = c
        if all(_graphical(kin[J] + (np.arange(len(J)) == np.argmax(kin[J]))) for J in member):
            return home
    raise ValueError("nodes could not be placed")


def _match_between(stubs, b, rng):
    """Pair link ends at random so that no link is repeated and none stays inside a group."""
    e = rng.permutation(stubs).reshape(-1, 2)
    for _ in range(3000):
        a = np.sort(e, 1)
        _, first = np.unique(a[:, 0] * N + a[:, 1], return_index=True)
        bad = np.ones(len(e), bool)
        bad[first] = False
        bad |= b[e[:, 0]] == b[e[:, 1]]
        if not bad.any():
            return e
        for j in np.flatnonzero(bad):
            t = rng.integers(len(e))
            e[[j, t], 1] = e[[t, j], 1]
    raise ValueError("could not wire the links between groups")


# -- hierarchies -------------------------------------------------------------------------------------------------------


@family("E", "hierarchical_random_graph", "Hierarchical random graph", 8, order="block", tags=MOD | dict(hierarchical="yes"))
def hierarchical_random_graph(i, rng, S):
    """Nodes are the leaves of a binary tree; two nodes link with the probability written at their lowest common ancestor."""
    tree, a, noise = [("balanced", -1.2, 0), ("balanced", .5, 0), ("balanced", .85, 0), ("balanced", 1.1, 0), ("random", .9, 0),
                      ("random", .6, 1.5), ("lopsided", .7, 0), ("alternating", .9, 0)][i]
    R, group = np.zeros((N, N)), np.zeros(N, int)

    def split(lo, hi, depth):
        n = hi - lo
        if depth == 3 or (n == 1 and depth < 3):
            group[lo:hi] = group[lo - 1] + 1 if lo else 0
        if n == 1:
            return
        f = {"balanced": .5, "alternating": .5, "lopsided": .12, "random": rng.uniform(.1, .9)}[tree]
        mid = lo + min(max(int(round(n * f)), 1), n - 1)
        p = n ** -a * math.exp(noise * rng.normal()) * ([.15, 3][depth % 2] if tree == "alternating" else 1)
        R[lo:mid, mid:hi] = p
        split(lo, mid, depth + 1), split(mid, hi, depth + 1)

    split(0, N, 0)
    return Net(_independent(R, rng), params=dict(tree=tree, decay_with_size=a, noise=noise), node=dict(block=group),
               truth=dict(n_levels=10) if tree in ("balanced", "alternating") else {})


@family("E", "nested_modules", "Two-level nested modules", 4, order="block", variant_of="E.hierarchical_random_graph", tags=MOD | dict(hierarchical="yes"))
def nested_modules(i, rng, S):
    """Small tight groups inside larger loose groups."""
    big, sub, z1, z2 = [(2, 10, 4, 3.2), (4, 5, 5.5, 2), (5, 10, 5, 2.4), (4, 10, 6.5, 1)][i]
    fine = equal_blocks(big * sub)
    b = fine // sub
    n1, n2 = N / (big * sub), N / big
    B = np.where(fine[:, None] == fine, z1 / n1, np.where(b[:, None] == b, z2 / (n2 - n1), (C - z1 - z2) / (N - n2)))
    return Net(_independent(B, rng), params=dict(n_large=big, small_per_large=sub, z_in1=z1, z_in2=z2, z_out=C - z1 - z2),
               node=dict(block=b, block_small=fine), truth=dict(n_blocks=big, n_levels=2, mixing=(C - z1 - z2) / C))


# -- overlap -----------------------------------------------------------------------------------------------------------


@family("E", "mixed_membership", "Mixed-membership block model", 5, order="block", tags=dict(communities="partly"))
def mixed_membership(i, rng, S):
    """Every node divides itself among several groups and picks one of them afresh for each possible link."""
    q, alpha, eps = [(3, .05, .03), (3, .3, .03), (6, .05, .02), (10, .08, .01), (3, .1, None)][i]
    pi = rng.dirichlet(np.full(q, alpha), N)
    pi = pi[np.lexsort((-pi.max(1), pi.argmax(1)))]
    B = np.full((q, q), eps) + (1 - eps) * np.eye(q) if eps is not None else np.array([[.05, 1, .05], [1, .05, .05], [.05, .05, 1]])
    return Net(_independent(pi @ B @ pi.T, rng), params=dict(n_blocks=q, alpha=alpha, between_over_within=eps, pattern="groups" if eps is not None else "two groups that link to each other and one that links to itself"),
               node=dict(block=pi.argmax(1)) | {f"membership_{j}": pi[:, j] for j in range(q)}, truth=dict(n_blocks=q))


@family("E", "affiliation_overlap", "Community-affiliation graph", 6, order="block", tags=MOD | dict(clustered="partly"))
def affiliation_overlap(i, rng, S):
    """Nodes belong to one or more groups, and every shared group is another chance of a link."""
    name = ["ring of overlapping groups", "two large overlapping groups", "random", "random", "random", "groups inside groups"][i]
    if i == 0:
        q, size = 12, 125
        F = np.stack([(np.arange(N) - j * N / q) % N < size for j in range(q)], 1)
    elif i == 1:
        q = 2
        F = np.stack([np.arange(N) < 600, np.arange(N) >= 400], 1)
    elif i == 5:
        q = 14                                                      # 2 groups of 500, each holding 2 of 200, each holding 2 of 60
        F, x = np.zeros((N, q), bool), 0
        for a in (0, 500):
            F[a:a + 500, x] = 1
            for c in (a + 40, a + 260):
                F[c:c + 200, x + 1 + (c > a + 100) * 3] = 1
                for t, d in enumerate((c + 20, c + 110)):
                    F[d:d + 60, x + 2 + t + (c > a + 100) * 3] = 1
            x += 7
    else:
        q, mean = [(30, 1.3), (30, 2.0), (30, 3.0)][i - 2]          # number of groups per node: 1 + geometric
        n_in = np.minimum(rng.geometric(1 / mean, N), 8)
        pop = _bounded_power(2.0, 1, 8, rng, q)                     # group sizes: a power law over a factor of eight
        key = rng.exponential(size=(N, q)) / pop
        F = np.argsort(np.argsort(key, 1), 1) < n_in[:, None]
        F = F[:, np.argsort(-F.sum(0), kind="stable")]
        F = F[np.lexsort((F.sum(1), F.argmax(1)))]
    s = F.sum(0)
    shape = np.where(s > 1, np.maximum(s - 1, 1.) ** -.8, 0)        # larger groups are looser, as reported for real groups
    iu = np.triu_indices(N, 1)
    share, eps = F.astype(float), .06 * M / len(iu[0])

    def prob(c):
        return -np.expm1((share * np.log1p(-np.minimum(c * shape, .97))) @ share.T + math.log1p(-eps))[iu]

    hit = _draw_exact(prob(c := _solve(lambda c: prob(c).sum())), rng)
    p = np.minimum(c * shape, .97)
    return Net(np.stack([iu[0][hit], iu[1][hit]], 1), node=dict(block=F.argmax(1), n_groups=F.sum(1)) | {f"in_group_{j}": F[:, j].astype(int) for j in range(q)},
               truth=dict(n_blocks=q), params=dict(layout=name, n_groups=q, groups_per_node=float(F.sum(1).mean()), smallest=int(s.min()), largest=int(s.max()),
                                                   p_smallest_group=float(p[s.argmin()]), p_largest_group=float(p[s.argmax()]), background=eps))


@family("E", "bter", "Block two-level Erdős–Rényi (BTER)", 6, order="block", tags=MOD | dict(clustered="yes", heavy_tailed="yes"))
def bter(i, rng, S):
    """Nodes of similar degree form small dense groups; leftover links are spread by degree."""
    rho, eta = [(.95, .95), (.95, .05), (.7, 1.0), (.4, .5), (.95, .5), (.9, .9)][i]
    g = [2.7, 3.3, 2.4, 2.5, None, None][i]                         # the last two have lognormal degrees
    sig = [.4, .9][i - 4] if g is None else None
    k = np.sort(scaled_degrees(np.minimum(pareto(g, rng), 25) if g else rng.lognormal(0, sig, N), kmin=1, kmax=120))
    b, dmin, at, q = np.zeros(N, int), np.ones(N), int((k == 1).sum()), 0
    b[:at] = np.arange(at)                                          # degree-one nodes are left out of the groups
    q = at
    while at < N:                                                   # a group takes one node more than its smallest degree
        size = min(int(k[at]) + 1, N - at)
        b[at:at + size], dmin[at:at + size] = q, k[at]
        at, q = at + size, q + 1
    r = rho * (1 - eta * (np.log(dmin + 1) / math.log(k.max() + 1)) ** 2)
    size = np.bincount(b)[b]
    r = np.where((k == 1) | (size < dmin + 1), 0, np.clip(r, 0, 1)) # the last, incomplete group gets no internal links
    ex = np.where(k == 1, 1., np.maximum(k - r * (size - 1), 0))
    iu = np.triu_indices(N, 1)
    p1, ee = np.where(b[:, None] == b, np.minimum(r[:, None], r), 0)[iu], np.outer(ex, ex)[iu] / ex.sum()
    prob = lambda c: 1 - (1 - p1) * np.exp(-c * ee)
    hit = _draw_exact(prob(c := _solve(lambda c: prob(c).sum())), rng)
    return Net(np.stack([iu[0][hit], iu[1][hit]], 1), node=dict(block=b, desired_degree=k), truth=dict(degree_exponent=g) if g else {},
               params=dict(rho=rho, eta=eta, gamma=g, sigma=sig, n_groups=int(q - (k == 1).sum()), second_phase_factor=c))


@family("E", "caveman", "Ring of cliques and relaxed cavemen", 6, size="factor", order="block", tags=MOD | dict(clustered="yes", small_world="partly"))
def caveman(i, rng, S):
    """Fully linked caves arranged in a ring, each lending one link to the next; then some links are rewired at random."""
    mix, p = [({8: 40, 9: 40, 10: 32}, 0), ({8: 40, 9: 40, 10: 32}, .05), ({5: 40, 10: 80}, .02), ({5: 160, 25: 8}, .1),
              ({8: 40, 9: 40, 10: 32}, .2), ({8: 40, 9: 40, 10: 32}, .5)][i]   # each mixture has 1000 nodes and 4000 links
    s = rng.permutation(np.repeat(list(mix), list(mix.values())))
    b, start = np.repeat(np.arange(len(s)), s), np.r_[0, np.cumsum(s)[:-1]]
    E = [(a + x, a + y) for a, n in zip(start.tolist(), s.tolist()) for x in range(n) for y in range(x + 1, n) if (x, y) != (0, 1)]
    E += [(a, (a - 1) % N) for a in start.tolist()]                 # the link removed above now leads to the last node of the previous cave
    E = [tuple(sorted(e)) for e in E]
    have = set(E)
    for j, (u, v) in enumerate(E):
        if rng.random() < p:
            if rng.random() < .5:
                u, v = v, u
            x = int(rng.integers(N))
            new = (min(u, x), max(u, x))
            if x != u and new not in have:
                have.remove(E[j]), have.add(new)
                E[j] = new
    return Net(np.array(E), params=dict(cave_sizes=[int(x) for x in mix], n_caves=len(s), rewired=p), node=dict(block=b), truth=dict(n_blocks=len(s)))


# -- two kinds of node -------------------------------------------------------------------------------------------------


@family("E", "bipartite_config", "Bipartite configuration model", 7, order="block", guarantees=("bipartite",), tags=dict(null_model="yes", heavy_tailed="partly"))
def bipartite_config(i, rng, S):
    """Two kinds of node with given degrees; links join only different kinds and are otherwise random."""
    top, a, b = [(500, 0, 0), (500, "poisson", "poisson"), (200, 0, 2.5), (100, "poisson", "poisson"), (300, 2.3, "poisson"),
                 (300, 2.5, 2.5), (60, .8, 3.0)][i]

    def degrees(law, n, cap):
        x = {0: lambda: np.ones(n), "poisson": lambda: None}.get(law, lambda: rng.lognormal(0, law, n) if law < 1 else pareto(law, rng, n))()
        if x is None:                                               # Poisson degrees, at least 1, conditioned on the total
            k = 1 + rng.multinomial(M - n, np.full(n, 1 / n))
        else:
            k = scaled_degrees(x, M, 1, cap)
        return np.sort(k)[::-1]

    ku, kv = degrees(a, top, min(N - top, 400)), degrees(b, N - top, top)
    e = np.stack([np.repeat(np.arange(top), ku), top + rng.permutation(np.repeat(np.arange(N - top), kv))], 1)
    for _ in range(3000):                                           # repeated pairs swap ends with random links
        _, first = np.unique(e[:, 0] * N + e[:, 1], return_index=True)
        if len(first) == len(e):
            break
        for j in np.setdiff1d(np.arange(len(e)), first):
            t = rng.integers(len(e))
            e[[j, t], 1] = e[[t, j], 1]
    else:
        raise ValueError("could not avoid repeated links")
    law = lambda z: "equal" if z == 0 else z if z == "poisson" else f"power law {z}" if z > 1 else f"lognormal {z}"
    return Net(swap_edges(e, rng, 5, directed=True), params=dict(n_first=top, degrees_first=law(a), degrees_second=law(b)),
               node=dict(block=(np.arange(N) >= top).astype(int)), truth=dict(n_blocks=2, mixing=1.0))


@family("E", "nested_bipartite", "Nested bipartite network", 7, order="block", guarantees=("bipartite",), domain="ecology", tags=dict(core_periphery="partly", hierarchical="partly"))
def nested_bipartite(i, rng, S):
    """Specialists link to a subset of the partners of generalists, from perfectly nested to random."""
    n1, mods, nu = [(300, 1, 0), (300, 1, .1), (300, 1, .3), (300, 1, .6), (300, 1, 1.), (300, 3, .1), (300, 8, .15)][i]
    side = np.repeat([0, 1], [n1, N - n1])
    mod = np.r_[equal_blocks(mods, n1), equal_blocks(mods, N - n1)]
    rank = np.zeros(N)                                              # 0 for the most general species of its side and module, 1 for the most special
    for s in (0, 1):
        for c in range(mods):
            J = np.flatnonzero((side == s) & (mod == c))
            rank[J] = np.log(np.arange(1, len(J) + 1)) / math.log(len(J))
    a, z = np.arange(n1), np.arange(n1, N)
    D = lambda g: rank[a, None] ** g + rank[z] ** g
    same = mod[a, None] == mod[z]
    lo, hi = .02, 30.                                               # shape of the boundary at which every species keeps a partner: rank^g + rank^g <= 1
    for _ in range(60):
        g = math.sqrt(lo * hi)
        lo, hi = (g, hi) if ((D(g) <= 1 + 1e-9) & same).sum() < M else (lo, g)
    x = np.where(same, D(g), 9.)
    k = np.argsort(x.ravel(), kind="stable")[:M]                    # the perfectly nested network
    n_random = int(rng.binomial(M, nu))
    k = rng.permutation(k)[n_random:]
    other = rng.permutation(np.setdiff1d(np.arange(x.size), k))[:n_random]
    k = np.concatenate([k, other])
    return Net(np.stack([k // len(z), n1 + k % len(z)], 1), params=dict(n_first=n1, modules=mods, random_share=nu, boundary_exponent=g),
               node=dict(block=side, module=mod, specialisation=rank), truth=dict(n_blocks=2, mixing=1.0))


# -- groups in space, groups with direction ----------------------------------------------------------------------------


@family("E", "geometric_blocks", "Geometric block model", 6, order="block", tags=MOD | dict(spatial="yes", clustered="yes"))
def geometric_blocks(i, rng, S):
    """Points on a circle or sphere, with a longer linking range for pairs in the same group."""
    space, q, ratio = [("circle", 5, .1), ("circle", 10, .1), ("sphere", 2, .25), ("sphere", 3, .55), ("sphere", 5, .3), ("sphere", 12, .15)][i]
    b = equal_blocks(q)
    if space == "circle":
        t = rng.random(N)
        t = t[np.lexsort((t, b))]
        D = np.abs(t[:, None] - t)
        D, pos = np.minimum(D, 1 - D), np.stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)], 1) * (1 + 1.5 * b[:, None] / q)   # drawn with one ring per group
    else:
        pos = rng.normal(size=(N, 3))
        pos /= np.linalg.norm(pos, axis=1, keepdims=True)
        pos = pos[np.lexsort((pos[:, 2], b))]
        D = np.arccos(np.clip(pos @ pos.T, -1, 1))
    X = D / np.where(b[:, None] == b, 1, ratio)
    e = closest_pairs(X)
    return Net(e, params=dict(space=space, n_blocks=q, r_between_over_r_within=ratio, r_within=float(X[e[:, 0], e[:, 1]].max())), pos=pos,
               node=dict(block=b), truth=dict(n_blocks=q, dimension=1 if space == "circle" else 2))


@family("E", "directed_blocks", "Directed block model", 9, kind="D", order="block", variant_of="E.sbm_assortative", tags=dict(communities="partly"),
        arrow="the first node chooses, cites or sends to the second")
def directed_blocks(i, rng, S):
    """Groups with a pattern of who sends to whom: chain, cycle, broadcasters, listeners, ranks, one-way bridges."""
    name = ["groups", "chain", "cycle", "broadcasters", "listeners", "ranks", "one-way bridge", "mutual inside, one-way outside", "random pattern"][i]
    bg, rec = .04, 0.
    if name == "groups":
        b, B = equal_blocks(4), np.eye(4) + .08
    elif name == "chain":
        b, B = equal_blocks(6), np.eye(6, k=1) + bg
    elif name == "cycle":
        b, B = equal_blocks(5), np.roll(np.eye(5), 1, 1) + bg
    elif name in ("broadcasters", "listeners"):
        b, B = np.repeat([0, 1, 2], [40, 480, 480]), np.array([[.3, 1, 1], [.03, .06, .01], [.03, .01, .06]])
        B = B if name == "broadcasters" else B.T
    elif name == "ranks":
        b, B = equal_blocks(5), np.triu(np.ones((5, 5)), 1) + .3 * np.eye(5) + .02
    elif name == "one-way bridge":
        b, B = equal_blocks(2), np.array([[1, .4], [.01, 1]])
    elif name[0] == "m":
        b, B, rec = equal_blocks(5), np.eye(5) + .12 * np.triu(np.ones((5, 5)), 1), .7
    else:
        b, B = random_blocks(6, rng, alpha=6, smallest=60), rng.lognormal(0, 1.5, (6, 6))
    q = len(B)
    if rec == 0:
        e = _independent(B[b][:, b], rng, directed=True)
    else:
        e = _with_reciprocity(B[b][:, b], b[:, None] == b, rec, rng)
    truth = dict(n_blocks=q)
    if name == "groups":
        truth["mixing"] = float(1 - 1.08 * 249 / (1.08 * 249 + .08 * 750))
    if rec:
        n_in, n_out = 200 * 199 * 5, .12 * 200 * 200 * 10
        truth |= dict(expected_reciprocity=rec * n_in / (n_in + n_out), mixing=n_out / (n_in + n_out))
    return Net(e, directed=True, params=dict(pattern=name, block_rates=[[round(float(x), 3) for x in r] for r in B], reciprocity_within=rec),
               node=dict(block=b), truth=truth)


def _with_reciprocity(R, same, rec, rng):
    """Dyads: inside a group an arc is returned with probability ``rec``; between groups the two directions are independent."""
    u, v = np.triu_indices(N, 1)
    p = R * M / (R.sum() - np.trace(R))
    f, g, s = p[u, v], p[v, u], same[u, v]
    both = np.where(s, f * rec, f * g)
    for _ in range(6000):
        x = rng.random(len(u))                                      # both ways | u to v only | v to u only | nothing
        t1, t2, t3 = both, f, f + g - both
        fw, bw = x < t2, (x < t1) | ((x >= t2) & (x < t3))
        if fw.sum() + bw.sum() == M:
            return np.concatenate([np.stack([u[fw], v[fw]], 1), np.stack([v[bw], u[bw]], 1)])
    raise ValueError("no draw with exactly M arcs")
