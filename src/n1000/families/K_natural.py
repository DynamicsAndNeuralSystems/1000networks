"""Class K: biological, ecological and engineered networks. Each model was devised for one kind of real network."""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .. import M, N
from ..net import Net
from ..registry import family
from ..util import closest_pairs, exact_edges, until_matched

# -- food webs ---------------------------------------------------------------------------------------------------------


@family("K", "food_web_cascade", "Cascade food web", 5, kind="D", order="level", domain="ecology", guarantees=("acyclic",),
        arrow="food passes from prey u to predator v", tags=dict(hierarchical="yes"))
def food_web_cascade(i, rng, S):
    """Species stand in a fixed order and eat only species below them, each at random; appetites may be equal or very unequal."""
    a = [math.inf, 4.0, 1.0, .4, .15][i]                            # shape of the Beta distribution of appetites
    n = np.sort(rng.random(N))
    mean = 2 * M / (N * (N - 1))                                    # share of the species below that an average species eats
    x = np.full(N, mean) if a == math.inf else rng.beta(a, a * (1 / mean - 1), N).clip(1e-12)
    P = np.triu(np.broadcast_to(-np.log1p(-x), (N, N)), 1)          # column v: predator v, prey u < v
    return Net(exact_edges(P, rng, directed=True), directed=True, params=dict(appetite_shape=a if a < math.inf else "all equal", mean_appetite=mean),
               node=dict(niche=n, appetite=x))


NICHE = [("niche", 1.0), ("niche", 1.0), ("generalised niche", .8), ("generalised niche", .4), ("nested hierarchy", None), ("nested hierarchy", None),
         ("probabilistic niche", None)]


@family("K", "food_web_niche", "Niche food web", 7, kind="D", order="level", domain="ecology", arrow="food passes from prey u to predator v",
        tags=dict(hierarchical="yes", clustered="partly"))
def food_web_niche(i, rng, S):
    """Species sit on a line and eat whatever falls in a feeding range that is mostly below them; variants loosen the range or share prey among relatives."""
    model, c = NICHE[i]
    draw = rng.random((N, 3))                                       # niche value, breadth and centre, as quantiles
    seeds = rng.integers(2 ** 31, size=2)

    def web(b, count=False):
        """Boolean matrix prey x predator when breadths follow Beta(1, b)."""
        n = draw[:, 0]
        r = n * (1 - (1 - draw[:, 1]) ** (1 / b))
        r[np.argmin(n)] = 0
        order, g = np.argsort(n), np.random.default_rng(seeds[0])
        if model == "nested hierarchy":
            k = np.minimum(np.rint(r * N).astype(int), np.argsort(order))      # no more prey than there are species below
            return k.sum() if count else _nested_hierarchy(order, k, g)
        full, r = r, r * (c or 1)
        mid = r / 2 + draw[:, 2] * (np.minimum(n, 1 - r / 2) - r / 2)
        if model == "probabilistic niche":
            z = (n[:, None] - mid[None]) / np.maximum(r / 2, 1e-12)
            return g.random((N, N)) < np.exp(-z ** 2)
        A = (n[:, None] >= mid - r / 2) & (n[:, None] < mid + r / 2)
        if c < 1:
            extra = np.rint((full - r) * N).astype(int)
            for v in np.flatnonzero(extra):
                pool = np.flatnonzero((n < n[v]) & ~A[:, v])
                A[g.permutation(pool)[: extra[v]], v] = True
        return A

    for _ in range(200):
        lo, hi = 10.0, 1000.0                                       # Beta(1, b): larger b, narrower diets, fewer arcs
        for _ in range(16):
            b = math.sqrt(lo * hi)
            A = web(b, count=True)
            m = int(A.sum() - (np.trace(A) if A.ndim else 0))
            if abs(m - M) <= 4:
                break
            lo, hi = (b, hi) if m > M else (lo, b)
        A = web(b)
        cannibals = int(np.trace(A))
        np.fill_diagonal(A, False)
        alone = np.flatnonzero(~(A.any(0) | A.any(1)))
        if not len(alone):
            break
        draw[alone] = rng.random((len(alone), 3))                   # species with neither prey nor predators are replaced
    else:
        raise ValueError("isolated species remain")
    o = np.argsort(draw[:, 0])
    return Net(np.argwhere(A[np.ix_(o, o)]), directed=True, params=dict(model=model, contiguity=c if c is not None else "not used", beta=b, cannibals_dropped=cannibals),
               node=dict(niche=draw[o, 0]))


def _nested_hierarchy(order, k, rng):
    """Cattin's rules: from the bottom up, take a random lower species, then prey of its other consumers, then random species."""
    A = np.zeros((N, N), bool)
    for rank in range(1, N):
        v = int(order[rank])
        lower, got = order[:rank], []
        while len(got) < k[v]:
            j = int(lower[int(rng.random() * rank)])
            if j in got:
                continue
            got.append(j)
            rivals = np.flatnonzero(A[j])
            if len(rivals):
                pool = [u for u in np.flatnonzero(A[:, rivals].any(1)).tolist() if u not in got and u != v]
                got += [pool[t] for t in rng.permutation(len(pool))[: k[v] - len(got)]]
                rest = np.setdiff1d(lower, got)
                got += rng.permutation(rest)[: max(k[v] - len(got), 0)].tolist()
                break
        A[got, v] = True
    return A


# -- brains ------------------------------------------------------------------------------------------------------------

AXES = np.array([20.0, 32.0, 22.0])                                 # half-widths of a hemisphere in mm, roughly a macaque's


def _brain(rng):
    """1000 patches spread evenly over two mirror-image folded hemispheres: positions, hemisphere, and distance through the white matter."""
    s = rng.normal(size=(6000, 3))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    k = rng.normal(size=(14, 3))
    k *= rng.uniform(7, 12, (14, 1)) / np.linalg.norm(k, axis=1, keepdims=True)
    fold = np.cos(s @ k.T + rng.uniform(0, 2 * np.pi, 14)).sum(1) / math.sqrt(7)
    x = s * AXES * (1 + .11 * np.tanh(1.5 * fold))[:, None]         # gyri and sulci
    x[:, 0] = np.where(x[:, 0] < 0, .25 * x[:, 0], x[:, 0]) + .25 * AXES[0] * 1.2 + .5   # flat inner wall, just off the midline
    pick, d = [0], np.linalg.norm(x - x[0], axis=1)
    while len(pick) < N // 2:                                       # farthest-point sampling spreads the patches evenly
        pick.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(x - x[pick[-1]], axis=1))
    x = x[pick]
    x = x[np.argsort(x[:, 1])]
    x = np.concatenate([x * [-1, 1, 1], x])
    side = np.repeat([0, 1], N // 2)
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    gate = np.stack([np.zeros(9), np.linspace(-.45, .45, 9) * AXES[1], np.zeros(9)], 1)     # fibres cross through the corpus callosum
    to = np.linalg.norm(x[:, None] - gate[None], axis=-1)
    cross = (to[:, None] + to[None]).min(-1)
    return x, side, np.where(side[:, None] == side[None], D, cross)


AXONS = 200_000


@family("K", "cortex_distance_rule", "Cortical exponential distance rule", 7, kind="DW", order="position", domain="neuroscience",
        arrow="axons run from patch u to patch v; the weight is the number of axons that do", tags=dict(spatial="yes", clustered="partly"))
def cortex_distance_rule(i, rng, S):
    """Axon lengths are drawn from an exponential distribution, and each axon joins a random pair of cortical patches that far apart."""
    lam = [0, .04, .08, .13, .19, .28, .4][i]
    x, side, D = _brain(rng)
    np.fill_diagonal(D, np.inf)
    bin_ = np.where(np.isfinite(D), np.floor(np.where(np.isfinite(D), D, 0)), -1).astype(int).ravel()    # 1 mm bins
    by = np.argsort(bin_, kind="stable")
    start = np.searchsorted(bin_[by], np.arange(bin_.max() + 2))
    d = rng.exponential(1 / lam, AXONS) if lam else rng.uniform(0, bin_.max() + 1, AXONS)
    b = np.floor(d).astype(int)
    b = b[b <= bin_.max()]
    size = start[b + 1] - start[b]
    b, size = b[size > 0], size[size > 0]                           # a length that no pair has does not count
    key = by[start[b] + (rng.random(len(b)) * size).astype(int)]
    first = np.sort(np.unique(key, return_index=True)[1])
    pair = np.unique(key[: first[M - 1] + 1])                       # the first 4000 pairs to be joined are the connections; later axons only thicken them
    w = np.bincount(key, minlength=N * N)[pair]
    return Net(np.stack([pair // N, pair % N], 1), w.astype(float), directed=True, pos=x, node=dict(hemisphere=side),
               params=dict(decay_per_mm=lam, mean_axon_mm=1 / lam if lam else "no preference", axons_until_4000=int(first[M - 1]) + 1, axons_drawn=len(key)))


WIRING = [  # rule, eta (distance), gamma (topology)
    ("common neighbours", -1.0, .25), ("matching", -.8, .4), ("matching", -2.5, .4), ("matching", -4.0, .3),
    ("clustering average", -2.0, .3), ("clustering product", -3.5, .15), ("degree average", -3.0, .8), ("degree product", -1.0, .1)]
EPS = 1e-5


@family("K", "connectome_generative", "Connectome from wiring cost and homophily", 8, order="position", domain="neuroscience",
        tags=dict(growing="partly", spatial="yes", clustered="yes", communities="partly", heavy_tailed="partly"))
def connectome_generative(i, rng, S):
    """Links are added one at a time between brain regions, favouring pairs that are close and that already share neighbours, clustering or degree."""
    rule, eta, gamma = WIRING[i]
    x, side, _ = _brain(rng)
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    np.fill_diagonal(D, 1)
    F = D ** eta
    np.fill_diagonal(F, 0)
    A, k, tri = np.zeros((N, N), bool), np.zeros(N), np.zeros(N)
    C = np.zeros((N, N))                                            # numbers of common neighbours

    def topology(u):
        if rule == "common neighbours":
            return C[u]
        if rule == "matching":
            return 2 * C[u] / np.maximum(k[u] + k - 2 * A[u], 1)
        if rule.startswith("degree"):
            return (k[u] + k) / 2 if rule.endswith("average") else k[u] * k
        c = tri / np.maximum(k * (k - 1) / 2, 1)
        return (c[u] + c) / 2 if rule.endswith("average") else c[u] * c

    P = F * EPS ** gamma
    R = P.sum(1)
    E = np.empty((M, 2), int)
    U = rng.random((M, 2))
    for t in range(M):
        cum = np.cumsum(R)
        u = int(np.searchsorted(cum, U[t, 0] * cum[-1], side="right"))
        cum = np.cumsum(P[u])
        v = int(np.searchsorted(cum, U[t, 1] * cum[-1], side="right"))
        E[t] = u, v
        nu, nv = np.flatnonzero(A[u]), np.flatnonzero(A[v])
        both = np.flatnonzero(A[u] & A[v])
        C[u, nv] += 1
        C[nv, u] += 1
        C[v, nu] += 1
        C[nu, v] += 1
        tri[both] += 1
        tri[[u, v]] += len(both)
        k[[u, v]] += 1
        A[u, v] = A[v, u] = True
        for z in [u, v] + (both.tolist() if rule.startswith("clustering") else []):      # only pairs with these nodes change
            new = np.where(A[z], 0, F[z] * (topology(z) + EPS) ** gamma)
            R += new - P[z]
            P[z], P[:, z] = new, new
            R[z] = new.sum()
    return Net(E, params=dict(rule=rule, eta_distance=eta, gamma_topology=gamma), node=dict(hemisphere=side), pos=x)


CORTEX = [(1, 20, 1), (2, 10, 1), (3, 5, 1), (6, 2, 1), (4, 3, 1.5), (4, 3, 2 / 3)]


@family("K", "hierarchical_cortex", "Hierarchical modular cortex", 6, kind="D", order="block", domain="neuroscience",
        arrow="cortical column u projects to column v", tags=dict(communities="yes", hierarchical="yes"))
def hierarchical_cortex(i, rng, S):
    """Modules within modules within modules, with the same number of arcs scattered at random at every level of the nesting."""
    h, m, f = CORTEX[i]
    share = f ** np.arange(h + 1.0)
    cut = np.rint(np.cumsum(share) / share.sum() * M).astype(int)
    free = ~np.eye(N, dtype=bool)
    E, level = [], []
    for l in range(h + 1):
        b = np.arange(N) * m ** l // N
        u, v = np.nonzero(free & (b[:, None] == b[None]))
        j = rng.permutation(len(u))[: np.diff(np.r_[0, cut])[l]]
        free[u[j], v[j]] = False
        E.append(np.stack([u[j], v[j]], 1))
    return Net(np.concatenate(E), directed=True, params=dict(levels=h, submodules=m, arcs_ratio_per_level=f, arcs_per_level=np.diff(np.r_[0, cut]).tolist()),
               truth=dict(n_levels=h), node=dict(block=b, top_module=np.arange(N) * m // N))


DALE = [("random", .3, None, None), ("random by cell type", .94, None, None), ("broad excitation, local inhibition", .94, .12, .06),
        ("local excitation, broad inhibition", .94, .06, .15), ("excitatory assemblies", .94, None, None)]


@family("K", "excitatory_inhibitory", "Excitatory and inhibitory neurons", 5, kind="DW", order="block", domain="neuroscience",
        arrow="neuron u makes a synapse onto neuron v; the weight is positive if u is excitatory and negative if u is inhibitory",
        tags=dict(spatial="partly", communities="partly"))
def excitatory_inhibitory(i, rng, S):
    """Four neurons in five excite all their targets and the fifth inhibits all of its own, more strongly, so that on average the two cancel."""
    wiring, spread, s_e, s_i = DALE[i]
    n_e, groups, ratio, boost = 800, 10, 30.0, 1.9
    exc = np.arange(N) < n_e
    P = np.ones((N, N))
    if wiring != "random":
        P[~(exc[:, None] & exc[None])] = 2.5                        # pairs with an inhibitory member are more often connected
    x = team = None
    if s_e:
        x = rng.random((N, 2))
        x = np.concatenate([y[np.lexsort((y[:, 1], np.floor(y[:, 0] * 20)))] for y in (x[:n_e], x[n_e:])])     # scanned in 20 columns
        d = x[None] - x[:, None]
        d2 = ((d - np.round(d)) ** 2).sum(-1)                       # a sheet of unit side without edges
        s = np.where(exc, s_e, s_i)[:, None]
        P = P * np.exp(-d2 / (2 * s ** 2)) / s ** 2                 # width set by the sending neuron; the number of synapses is not affected
    size = np.ones((N, N))                                          # mean strength of a synapse, if there is one
    if wiring == "excitatory assemblies":
        team = np.where(exc, np.arange(N) * groups // n_e, -1)
        same = exc[:, None] & (team[:, None] == team[None])
        P[same] *= ratio
        size[same] = boost
        inside = ratio / (ratio + groups - 1)                       # share of excitatory synapses onto excitatory cells that stay in the assembly
        size[:n_e, :n_e] /= inside * boost + 1 - inside
        P[:n_e, :n_e] *= groups / (ratio + groups - 1)
    p_ee, p_ei = (1, 1) if wiring == "random" else (1, 2.5)         # relative chance of a synapse onto an excitatory cell, from E and from I
    size[n_e:, :n_e] = n_e * p_ee / ((N - n_e) * p_ei)              # inhibitory strengths that balance excitation, for each kind of target
    size[n_e:, n_e:] = n_e / (N - n_e)
    e = exact_edges(P, rng, directed=True)
    w = size[e[:, 0], e[:, 1]] * np.exp(rng.normal(-spread ** 2 / 2, spread, M)) * np.where(exc[e[:, 0]], 1, -1)
    node = dict(sign=np.where(exc, 1, -1)) | ({} if team is None else dict(assembly=team, block=np.where(exc, team, groups)))
    return Net(e, w, directed=True, pos=x, node=node, truth={} if team is None else dict(n_blocks=groups + 1),
               params=dict(wiring=wiring, n_excitatory=n_e, log_strength_sd=spread) | (dict(width_excitation=s_e, width_inhibition=s_i) if s_e else {})
               | (dict(assemblies=groups, connection_ratio=ratio, strength_ratio=boost) if team is not None else {}))


# -- cells -------------------------------------------------------------------------------------------------------------

GENES = [(.9, .3, 2), (.9, .1, 4), (.8, .5, 2), (.7, .1, 6), (.6, .5, 4), (.5, .3, 6)]   # inputs kept, outputs kept, regulators in the seed


@family("K", "gene_regulation", "Gene regulation by duplication", 6, kind="DW", size="stop", order="age", domain="biology",
        arrow="gene u regulates gene v; a positive weight is activation, a negative one repression", tags=dict(growing="yes", heavy_tailed="yes"))
def gene_regulation(i, rng, S):
    """Genes are duplicated at random; a copy keeps part of what regulates it and part of what it regulates, and gains a few new regulatory links."""
    ci, co, n_reg = GENES[i]

    def grow(p):
        """``p``: chance of a new link between the copy and each regulator, and each possible target if the copy is a regulator."""
        out, inn = [{} for _ in range(50)], [{} for _ in range(50)]
        for v in range(n_reg, 50):                                  # seed: every other gene has one regulator
            u = v % n_reg
            out[u][v] = inn[v][u] = _strength(rng)
        for r in range(1, n_reg):                                   # a chain among the regulators holds the seed together
            out[r - 1][r] = inn[r][r - 1] = _strength(rng)
        regs = list(range(n_reg))
        while len(out) < N:
            g, v = int(rng.random() * len(out)), len(out)
            new_in = {u: w for u, w in inn[g].items() if rng.random() < ci}
            new_out = {t: w for t, w in out[g].items() if rng.random() < co}
            if not new_in and not new_out:
                continue                                            # a gene without links has no function and is lost
            for u in np.flatnonzero(rng.random(len(regs)) < p).tolist():
                new_in.setdefault(regs[u], _strength(rng))
            if new_out:
                for t in np.flatnonzero(rng.random(v) < p).tolist():
                    new_out.setdefault(t, _strength(rng))
                regs.append(v)
            out.append({t: w * math.exp(rng.normal(0, .3)) for t, w in new_out.items()})     # strengths drift, signs are kept
            inn.append({u: w * math.exp(rng.normal(0, .3)) for u, w in new_in.items()})
            for t, w in out[v].items():
                inn[t][v] = w
            for u, w in inn[v].items():
                out[u][v] = w
        return [(u, v) for u in range(N) for v in out[u]], [w for d in out for w in d.values()]

    lo, hi = 0.0, .2
    for _ in range(9):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if np.mean([len(grow(p)[0]) for _ in range(3)]) < M else (lo, p)
    e, w = until_matched(lambda: grow(p))
    e = np.array(e)
    return Net(e, np.array(w), directed=True, params=dict(inputs_kept=ci, outputs_kept=co, regulators_in_seed=n_reg, new_link_probability=p),
               node=dict(age=np.arange(N), regulator=(np.bincount(e[:, 0], minlength=N) > 0).astype(int)))


def _strength(rng):
    return (1 if rng.random() < .6 else -1) * math.exp(rng.normal(0, .5))


FOLDS = [("tangled globule", 1, ""), ("crumpled globule", 1, ""), ("helices", 1, "H"), ("sheets", 1, "E"), ("helices and sheets", 1, "HE"),
         ("five domains", 5, "HE"), ("unfolded", 1, "")]


@family("K", "protein_contact", "Protein contact network", 7, order="position", domain="biology", guarantees=("connected",),
        tags=dict(spatial="yes", clustered="yes", communities="partly"))
def protein_contact(i, rng, S):
    """A chain of 1000 beads is folded in three dimensions, and beads that end up close together are linked."""
    name, n_dom, ss = FOLDS[i]
    x, kind, dom = _fold(rng, name, n_dom, ss)
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    e = closest_pairs(D)
    return Net(e, params=dict(fold=name, cutoff_angstrom=float(D[e[:, 0], e[:, 1]].max())), pos=x, node=dict(domain=dom, structure=kind))


def _turn(rng):
    """A random rotation."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.sign(np.linalg.det(q))


def _fold(rng, name, n_dom, ss):
    """Relax a bead chain (one bead per residue, lengths in angstrom) under bonds, secondary structure, excluded volume and confinement."""
    r = np.arange(N)
    dom = r * n_dom // N
    pairs = [np.stack([r[:-1], r[1:], np.full(N - 1, 3.8)], 1)]
    kind, strand, x, a = np.zeros(N, int), None, np.zeros((N, 3)), 1     # 0 coil, 1 helix, 2 strand
    step = np.zeros(3)
    while a < N:                                                    # lay the chain out piece by piece: loop, helix or strand, loop, ...
        for _ in range(int(rng.integers(3, 7)) if ss else N):
            if a < N:
                step = (.75 if name == "unfolded" else .3) * step + rng.normal(size=3)       # the unfolded chain is stiffer
                x[a] = x[a - 1] + 3.8 * step / np.linalg.norm(step)
                a += 1
        if not ss or a > N - 25:
            continue
        c = ss[int(rng.random() * len(ss))]
        L = int(rng.integers(10, 22) if c == "H" else rng.integers(6, 12))
        s, t = np.arange(a, a + L), np.arange(L + 1)
        kind[s] = 1 if c == "H" else 2
        if c == "H":                                                # 3.6 beads per turn and 1.5 along the axis per bead: 3.8 from bead to bead
            shape = np.stack([2.3 * np.cos(np.deg2rad(100) * t), 2.3 * np.sin(np.deg2rad(100) * t), 1.5 * t], 1)
        else:
            shape = np.stack([.94 * (-1.0) ** t, 0 * t, 3.3 * t], 1)
        shape = (shape - shape[0]) @ _turn(rng).T
        x[s] = x[a - 1] + shape[1:]
        for gap in (2, 3, 4, 5):
            pairs.append(np.stack([s[:-gap], s[gap:], np.linalg.norm(shape[1:-gap] - shape[1 + gap:], axis=1)], 1))
        if c == "E" and strand is not None and dom[strand[0]] == dom[a]:     # each strand lies antiparallel to the one before it
            m = min(L, len(strand))
            pairs.append(np.stack([strand[::-1][:m], s[:m], np.full(m, 4.9)], 1))
        strand = s if c == "E" else None
        a += L
    pairs = np.concatenate(pairs)
    I, J, L0 = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2]
    R = 2.84 * (N / n_dom) ** .38                                   # radius of a ball whose radius of gyration is 2.2 n^0.38, as in compact proteins
    x = x - x.mean(0)
    if name == "tangled globule":
        x *= R / np.abs(x).max()                                    # starts crammed in, so distant stretches mix
    centre = np.stack([dom * 1.95 * R, R * .8 * (dom % 2), np.zeros(N)], 1) if n_dom > 1 else np.zeros((N, 3))
    if n_dom > 1:                                                   # each domain starts around its own centre
        x = x - np.stack([np.bincount(dom, x[:, c]) for c in range(3)], 1)[dom] / (N / n_dom) + centre
    T = 2400
    bonds = 1.0 + np.bincount(I, minlength=N) + np.bincount(J, minlength=N)
    for t in range(T):
        if t % 5 == 0:
            q = cKDTree(x).query_pairs(6.5, output_type="ndarray")
            q = q[np.lexsort((q[:, 1], q[:, 0]))]
            q = q[q[:, 1] - q[:, 0] > 1]
        d = x[J] - x[I]
        l = np.linalg.norm(d, axis=1) + 1e-9
        f = d * (.5 * (l - L0) / l)[:, None]
        e = x[q[:, 1]] - x[q[:, 0]]
        l = np.linalg.norm(e, axis=1) + 1e-9
        push = np.maximum(4.8 - l, 0) * .5 * min(1, .1 + 1.5 * t / T)      # beads may slip through each other early on
        g = e * (push / l)[:, None]
        move = np.stack([np.bincount(I, f[:, c], N) - np.bincount(J, f[:, c], N) + np.bincount(q[:, 1], g[:, c], N) - np.bincount(q[:, 0], g[:, c], N)
                         for c in range(3)], 1)
        n = bonds + np.bincount(q[:, 0], push > 0, N) + np.bincount(q[:, 1], push > 0, N)
        x = x + 1.5 * move / n[:, None] + rng.normal(0, (.1 if ss else .4) * max(0, 1 - 1.4 * t / T), (N, 3))    # gentle enough for helices to keep their hand
        if name == "unfolded" or t > .8 * T:                        # let go at the end, so that bonds settle
            continue
        if n_dom > 1:
            mid, lim = centre, R
        else:                                                       # crumpling: short stretches collapse first, then longer ones
            block = N if name != "crumpled globule" else min(N, 31 * 2 ** int(8 * t / T) + 1)
            part = np.minimum(r // block, max(N // block - 1, 0))
            size = np.bincount(part)
            mid = np.stack([np.bincount(part, x[:, c]) / size for c in range(3)], 1)[part]
            lim = 2.84 * size[part] ** .38
        d = x - mid
        l = np.linalg.norm(d, axis=1)
        x = x - d * (.1 * np.maximum(l - lim, 0) / np.maximum(l, 1e-9))[:, None]
    return x, kind, dom


CHEM = ["joining, both ways", "transfer, all coupled", "transfer, half coupled", "transfer, substrates only", "joining, substrates only"]


@family("K", "metabolic", "Reaction network of an artificial chemistry", 5, kind="D", order="block", domain="biology",
        arrow="molecule to a reaction that uses it and reaction to a molecule it makes, or, with substrates only, molecule used to molecule made",
        tags=dict(heavy_tailed="partly"))
def metabolic(i, rng, S):
    """Molecules are chains; reactions join two chains or pass a piece from one to another, and every reaction conserves matter."""
    name = CHEM[i]
    n_mol = [334, 333, 200, N, N][i]
    n_react, coupled = N - n_mol, [0, 1, .5, 0, 0][i]
    carriers = 6 if coupled else 0                                  # three carrier pairs, charged and spent, such as ATP and ADP
    if name.startswith("joining"):
        mol = ["a" * (l + 1) for l in range(n_mol)]
    else:
        mol = [s for L in range(1, 11) for s in (format(x, f"0{L}b") for x in range(2 ** L))][: n_mol - carriers]
    idx = {s: j for j, s in enumerate(mol)}
    pick = lambda n: int(rng.random() * n)
    seen, E, R = set(), {}, 0
    while (R < n_react) if n_react else (len(E) < M):
        if name.startswith("joining"):
            k = pick(len(mol))
            if k == 0:
                continue
            a = pick(k)
            a, b = min(a, k - 1 - a), max(a, k - 1 - a)
            left, right = [a, b], [k]
        else:                                                       # donor x+g and acceptor y become x and y+g
            d, y = mol[pick(len(mol))], mol[pick(len(mol))]
            if len(d) < 2:
                continue
            cut = 1 + pick(len(d) - 1)
            x, g = d[:cut], d[cut:]
            if y + g not in idx:
                continue
            left, right = sorted([idx[d], idx[y]]), sorted([idx[x], idx[y + g]])
        if (tuple(left), tuple(right)) in seen or set(left) & set(right) or len(set(left)) < len(left) or len(set(right)) < len(right):
            continue
        seen.add((tuple(left), tuple(right)))
        if not n_react:
            E.update({(u, v): 1 for u in left for v in right})
            continue
        if R < coupled * n_react:
            c = len(mol) + 2 * [0, 0, 0, 1, 1, 2][pick(6)]          # the first carrier is used three times as often as the last
            left, right = left + [c], right + [c + 1]
        r = n_mol + R
        E.update({(u, r): 1 for u in left} | {(r, v): 1 for v in right})
        if "both ways" in name:
            E.update({(r, u): 1 for u in left} | {(v, r): 1 for v in right})
        R += 1
    size = np.r_[[len(s) for s in mol], np.zeros(N - len(mol))].astype(int)
    return Net(np.array(list(E)), directed=True, params=dict(chemistry=name, n_molecules=n_mol, n_reactions=len(seen), carriers=carriers),
               node=dict(is_reaction=(np.arange(N) >= n_mol).astype(int), chain_length=size))


# -- words -------------------------------------------------------------------------------------------------------------


@family("K", "semantic", "Semantic network growth", 5, size="stop", order="age", domain="information", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", clustered="yes", small_world="yes"))
def semantic(i, rng, S):
    """Each new word is a variation on a known word: it links to four words in that word's neighbourhood, common words being favoured."""
    m, s = 4, [0, .5, 1.0, 1.5, 2.5][i]
    use = (1 + rng.permutation(N)) ** -float(s)                     # Zipf's law: frequency of use against rank
    near = [[j for j in range(m)] for _ in range(m)]                # the neighbourhood of a word includes the word itself
    E = [(a, b) for a in range(m) for b in range(a)]
    ends, parent = [x for e in E for x in e], [-1] * m
    for v in range(m, N):
        i0 = ends[int(rng.random() * len(ends))]                    # the word to vary, chosen in proportion to its links
        H = near[i0]
        got = [H[j] for j in np.argsort(rng.exponential(size=len(H)) / use[H], kind="stable")[:m]]
        near.append([v] + got)
        for j in got:
            near[j].append(v)
            E.append((v, j))
            ends += [v, j]
        parent.append(i0)
    return Net(np.array(E), params=dict(links_per_word=m, zipf_exponent=s), truth=dict(degree_exponent=3.0) if s == 0 else {},
               node=dict(age=np.arange(N), use=use, varied_word=np.array(parent)))


# -- machines ----------------------------------------------------------------------------------------------------------

ROUTERS = [("GLP", 3, .3), ("GLP", 2, .6447), ("GLP", 1, .9), ("PFP", .4, 0.0), ("PFP", .4, .048), ("PFP", .4, .1)]


@family("K", "internet_as", "Internet autonomous systems", 6, size="stop", order="age", domain="technology", guarantees=("connected",),
        tags=dict(growing="yes", heavy_tailed="yes", core_periphery="yes"))
def internet_as(i, rng, S):
    """New networks join, and existing ones keep adding links among themselves, both favouring the well connected, in some cases more than proportionally."""
    model, a, b = ROUTERS[i]

    def grow():
        k, nb, E = np.zeros(N), [set() for _ in range(N)], []
        n0 = 10
        W = np.zeros(N)

        def weigh(u):
            W[u] = k[u] - b if model == "GLP" else k[u] ** (1 + b * math.log10(k[u]))

        def link(u, v):
            nb[u].add(v), nb[v].add(u), E.append((u, v))
            for z in (u, v):
                k[z] += 1
                weigh(z)

        def pick(n, not_):
            cum = np.cumsum(W[:n])
            while (v := int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))) in not_:
                pass
            return v

        for v in range(1, n0):
            link(v - 1, v)                                          # GLP starts from a line of ten, PFP from ten nodes with 40 random links
        if model == "PFP":
            free = np.argwhere(np.triu(np.ones((n0, n0)), 2))
            for u, v in free[rng.permutation(len(free))[:40 - n0 + 1]].tolist():
                link(u, v)
        n = n0
        while n < N:
            if model == "GLP":
                if rng.random() < 1 - a / 4:                        # a links per step and a/4 new nodes per step: four links per node
                    for _ in range(a):
                        while len(nb[u := pick(n, ())]) >= n - 1:
                            pass
                        link(u, pick(n, nb[u] | {u}))
                    continue
                hosts = []
                for _ in range(a):
                    hosts.append(pick(n, hosts))
                peers = 0
            else:
                hosts = [pick(n, ())]
                if rng.random() >= a:
                    hosts.append(pick(n, hosts))
                peers = 4 - len(hosts)
            old = n
            n += 1
            for h in hosts:
                link(old, h)
            h = hosts[0]
            for _ in range(min(peers, old - 1 - len(nb[h] - {old}))):
                link(h, pick(old, nb[h] | {h}))
        return np.array(E)

    e = until_matched(grow)
    p = 1 - a / 4
    return Net(e, params=dict(model=model, links_per_step=a, new_link_step_probability=p, beta=b) if model == "GLP" else dict(model=model, one_host_probability=a, delta=b),
               truth=dict(degree_exponent=1 + (2 * a - b * (1 - p)) / (a * (1 + p))) if model == "GLP" else {}, node=dict(age=np.arange(N)))


AIR = [(1, 1, 0), (10, 2, 0), (30, 2, 0), (30, 2, 1.5), (30, 6, 1.5), (80, 1, 1.0), (10, 1, 3.0)]


@family("K", "airline", "Airport network", 7, kind="W", size="stop", order="block", domain="transport", guarantees=("connected",),
        tags=dict(growing="yes", spatial="yes", heavy_tailed="yes", communities="partly"))
def airline(i, rng, S):
    """Airports and routes are added in favour of busy airports nearby, only gateway airports may fly abroad, and passengers take the quickest route."""
    n_c, gates, a = AIR[i]
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    capital = unit(rng.normal(size=(n_c, 3)))
    size = 2 + rng.multinomial(N - 2 * n_c, rng.dirichlet(np.full(n_c, 1.5)))
    land = np.repeat(np.arange(n_c), size)
    x = unit(capital[land] + rng.normal(size=(N, 3)) * (.9 * np.sqrt(size / N))[land][:, None]) if n_c > 1 else unit(rng.normal(size=(N, 3)))
    D = 6371 * np.arccos(np.clip(np.round(x @ x.T, 12), -1, 1))     # great-circle distance in km
    pop = rng.random(N) ** -1.0                                     # Zipf's law for cities, in units of the smallest
    pop = np.minimum(pop, 300)
    first = np.array([rng.choice(np.flatnonzero(land == c)) for c in range(n_c)])
    gate = np.zeros(N, int)
    gate[first] = 1
    for c in range(n_c):
        others = np.setdiff1d(np.flatnonzero(land == c), first)
        gate[rng.permutation(others)[: gates - 1]] = 1
    f = (1 + D / 500) ** -a if a else np.ones((N, N))
    may = (land[:, None] == land[None]) | ((gate[:, None] & gate[None]) > 0)     # only gateways may have routes abroad
    np.fill_diagonal(may, False)
    order = np.r_[rng.permutation(first), rng.permutation(np.setdiff1d(np.arange(N), first))]

    def grow():
        A, k, here = np.zeros((N, N), bool), np.zeros(N), np.zeros(N, bool)
        E, n = [], 2

        def link(u, v):
            A[u, v] = A[v, u] = True
            k[u] += 1
            k[v] += 1
            E.append((u, v))

        def pick(w):
            cum = np.cumsum(w)
            return int(np.searchsorted(cum, rng.random() * cum[-1], side="right")) if cum[-1] > 0 else None
        s = order[:2] if n_c > 1 else order[:2]
        here[s] = True
        link(int(s[0]), int(s[1]))
        full = False
        while n < N:
            if full or n < 9 or rng.random() < .25:                 # one step in four opens an airport: four routes per airport
                full = False
                u = int(order[n])
                link(u, pick(k * f[u] * may[u] * here))
                here[u] = True
                n += 1
            else:
                for _ in range(100):                                # an airport that already flies everywhere it may is passed over
                    u = pick(k)
                    v = pick(k * f[u] * may[u] * ~A[u] * here)
                    if v is not None:
                        link(u, v)
                        break
                else:
                    full = True                                     # every possible route exists: only a new airport can help
        return np.array(E)

    if n_c > 1 and not may[order[0], order[1]]:
        raise ValueError("the first two airports cannot be joined")
    e = until_matched(grow)
    w = _passengers(e, D, pop)
    return Net(e, w, params=dict(countries=n_c, gateways_per_country=gates, distance_exponent=a), pos=x,
               node=dict(country=land, gateway=gate, population=pop))


def _passengers(e, D, pop):
    """Travellers between every two cities, as population times population over distance, take the route that is shortest when each flight costs 1000 km extra."""
    L = np.zeros((N, N))
    L[e[:, 0], e[:, 1]] = L[e[:, 1], e[:, 0]] = D[e[:, 0], e[:, 1]] + 1000
    d, pre = dijkstra(L, directed=False, return_predecessors=True)
    T = np.outer(pop, pop) / (D + 500)
    np.fill_diagonal(T, 0)
    load = np.zeros(N * N)
    order = np.argsort(-d, axis=1, kind="stable")
    flow, rows = T.copy(), np.arange(N)
    for c in range(N - 1):                                          # farthest first: hand each city's travellers to the stop before it
        v = order[:, c]
        u = pre[rows, v]
        flow[rows, u] += flow[rows, v]
        load += np.bincount(u * N + v, flow[rows, v], N * N)
    load = load.reshape(N, N)
    load = load + load.T
    return load[e[:, 0], e[:, 1]] / 2


SOFT = [("copying", 1), ("copying", 2), ("copying", 6), ("refactoring", 20, .7), ("refactoring", 150, .5)]


@family("K", "software", "Software dependency network", 5, kind="D", size="stop", order="age", domain="technology", guarantees=("acyclic",),
        arrow="file u includes file v, or function u calls function v", tags=dict(growing="yes", heavy_tailed="yes", hierarchical="partly"))
def software(i, rng, S):
    """Programs that grow by copying a file with all it depends on, or that are tidied up by splitting functions into shared pieces."""
    model, *a = SOFT[i]
    return (_copied if model == "copying" else _refactored)(*a, rng)


def _copied(m, rng):
    """Every new file picks m old ones, includes each with probability p, and each thing they include with probability 1/m."""
    def expect(p):
        L = 0.0
        for n in range(1, N):
            L += min(m, n) * (p + L / n / m)
        return L

    def grow():
        out = [[]]
        for v in range(1, N):
            got = []
            for t in rng.permutation(v)[:m].tolist() if v < 50 else {int(z): 1 for z in rng.integers(v, size=m)}:
                got += [t] * (rng.random() < p) + [z for z in out[t] if m == 1 or rng.random() < 1 / m]
            out.append(sorted(set(got)))
        return np.array([(u, v) for u in range(N) for v in out[u]])
    lo, hi = 0.0, 1.0
    for _ in range(40):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if expect(p) < M else (lo, p)
    return Net(until_matched(grow, tries=3000), directed=True, params=dict(model="copying", targets=m, include_probability=p, copy_probability=1 / m),
               truth=dict(degree_exponent_in=2.0), node=dict(age=np.arange(N)))


def _refactored(start, p, rng, short=4):
    """Functions are bit strings; a long one is split in two, reusing any piece that exists, and helpers with one caller and two callees are folded back in."""
    def run(length):
        text, name, calls, callers, ids, at = [], {}, [], [], [], {}

        def add(s):
            v = name[s] = len(text)
            text.append(s), calls.append([]), callers.append([])
            at[v] = len(ids)
            ids.append(v)
            return v

        def join(u, v):
            if v in calls[u]:
                return 0
            calls[u].append(v), callers[v].append(u)
            return 1
        for _ in range(start):
            add(rng.integers(0, 2, length, dtype=np.uint8).tobytes())
        E = 0
        for _ in range(60000):
            if rng.random() < p:
                u = ids[int(rng.random() * len(ids))]
                l = len(text[u])
                if calls[u] or l < 2 or rng.random() > 1 / (1 + math.exp(min(short - l, 50))):
                    continue
                c = 1 + int(rng.random() * (l - 1))
                for s in (text[u][:c], text[u][c:]):
                    E += join(u, name[s] if s in name else add(s))
            else:
                for _ in range(300):
                    u = ids[int(rng.random() * len(ids))]
                    if len(callers[u]) == 1 and len(calls[u]) == 2:
                        break
                else:
                    continue
                q = callers[u][0]
                calls[q].remove(u)
                for v in calls[u]:
                    callers[v].remove(u)
                    E += join(q, v) - 1
                E -= 1
                j, last = at.pop(u), ids.pop()
                if last != u:
                    ids[j], at[last] = last, j
                del name[text[u]]
            if (len(ids) == N and E >= (1 - .005) * M) or E > 1.2 * M or (len(ids) < .85 * N and E > .8 * M):
                break
        ids.sort(key=lambda u: (-len(text[u]), u))
        new = {u: j for j, u in enumerate(ids)}
        return E, len(ids), [(new[u], new[v]) for u in ids for v in calls[u]], [len(text[u]) for u in ids]

    lo, hi = 4000 // start, 60000 // start                                              # length of the original programs: sets how many calls there are at 1000 functions
    for _ in range(40):
        L = int(math.sqrt(lo * hi))
        E, n, e, size = run(L)
        if n == N and abs(E - M) <= .01 * M:
            return Net(np.array(e), directed=True, params=dict(model="refactoring", short_enough=short, original_programs=start, original_length=L, split_probability=p),
                       node=dict(code_length=np.array(size)))
        lo, hi = (int(.9 * L), hi) if n < N or E < M else (lo, int(1.1 * L) + 1)
        if hi - lo < 20:
            lo, hi = int(.8 * lo), int(1.25 * hi)
    raise ValueError("never 1000 functions with 4000 calls")


@family("K", "logic_circuit", "Logic circuit with Rent's rule", 5, kind="D", order="position", domain="technology", guarantees=("acyclic",),
        arrow="the output of gate u is an input of gate v", tags=dict(hierarchical="yes", communities="partly"))
def logic_circuit(i, rng, S):
    """Gates with two to six inputs, wired so that a block of the layout needs a number of outside wires that grows as a power of its size."""
    p, n_in = S.draw("rent_exponent", .25, .95, order="i"), 100
    turn = rng.permutation(N)                                       # signals flow from low to high turn, so there are no loops
    fan = np.where(turn < n_in, 0, 2)                               # the first 100 are input pins, the rest are gates
    while (short := M - fan.sum()) > 0:
        room = np.flatnonzero((fan > 0) & (fan < 6))
        fan[rng.permutation(room)[:short]] += 1
        if short > len(room):
            continue
    at = (np.arange(N) * 1024 + 512) // N
    size = np.zeros((N, N))                                         # size of the smallest block that holds both gates
    for l in range(11):
        b = at >> l
        size = np.where((size == 0) & (b[:, None] == b[None]), 2.0 ** l, size)
    W = size ** (p - 2)
    t = rng.exponential(size=(N, N)) / W                            # each gate takes its inputs from earlier gates, nearby blocks first
    t[turn[:, None] >= turn[None]] = np.inf
    E = [(u, v) for v in np.flatnonzero(fan).tolist() for u in np.argpartition(t[:, v], fan[v] - 1)[: fan[v]].tolist()]
    return Net(np.array(E), directed=True, params=dict(rent_exponent=p, input_pins=n_in, max_inputs=6), node=dict(turn=turn, input_pin=(turn < n_in).astype(int)))


# -- trade -------------------------------------------------------------------------------------------------------------

TRADE = [("strongest flows", 2.0, 0), ("four main customers", 1.0, 0), ("four main customers", 1.0, 2.0), ("shipments", .5, 0), ("shipments", 2.0, 0), ("shipments", 1.0, 2.0)]


@family("K", "trade", "Trade flows", 6, kind="DW", order="position", domain="economics", arrow="region u exports to region v; the weight is the value or the number of shipments",
        tags=dict(spatial="partly", heavy_tailed="yes", core_periphery="partly"))
def trade(i, rng, S):
    """Every region sells to every other in proportion to size and closeness, with all accounts adding up; only the main flows, or a sample of shipments, are seen."""
    rule, a, bloc = TRADE[i]
    x = rng.random((N, 2))
    x = x[np.argsort(x[:, 0])]
    block = np.searchsorted([.25, .5, .75], x[:, 0])
    D = np.linalg.norm(x[:, None] - x[None], axis=-1)
    D = D + np.diag(.5 * np.sort(D, 1)[:, 1])                       # distance to itself: half the way to the nearest neighbour
    spread = .3 if rule == "strongest flows" else 1.0               # with very unequal regions the 4000 largest flows leave most regions out
    Y = rng.lognormal(0, spread, N)
    spend = Y * rng.lognormal(0, .2, N)
    Y, spend = Y / Y.sum(), spend / spend.sum()
    X = D ** -a * np.exp(-bloc * (block[:, None] != block[None])) * rng.lognormal(0, .5, (N, N))
    for _ in range(500):                                            # adjust openness until every region sells its output and spends its budget
        X *= (Y / X.sum(1))[:, None]
        X *= spend / X.sum(0)
    np.fill_diagonal(X, 0)                                          # home sales are not trade
    if rule != "shipments":
        k = np.argpartition(-X.ravel(), M)[:M] if rule == "strongest flows" else (np.arange(N)[:, None] * N + np.argpartition(-X, 4, axis=1)[:, :4]).ravel()
        w = X.ravel()[k] / X.ravel()[k].mean()
    else:
        cum, key = np.cumsum(X.ravel()), np.zeros(0, int)
        while True:
            key = np.r_[key, np.searchsorted(cum, rng.random(2 * M) * cum[-1], side="right")]
            first = np.sort(np.unique(key, return_index=True)[1])
            if len(first) >= M:
                break
        k, w = np.unique(key[: first[M - 1] + 1], return_counts=True)
    return Net(np.stack([k // N, k % N], 1), np.asarray(w, float), directed=True, pos=x, node=dict(output=Y * N, bloc=block),
               params=dict(seen=rule, size_spread=spread, distance_exponent=a, bloc_barrier=bloc))
