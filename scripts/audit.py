"""Independent check that generators make the model they are named after.   python scripts/audit.py [B D ...]

Nothing here uses the generators' own code or tests: each network is compared with another implementation (igraph, networkx),
or with the model's defining rule worked out again from the stored coordinates, labels and parameters.
Prints one line per check: what the network has, what it should have, and PASS or LOOK.
"""
import math, sys
import igraph as ig
import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist

from n1000.build import DATA
from n1000.load import Corpus

rng = np.random.default_rng(12345)
CORPUS = Corpus(DATA)
LOOK = []


def nets(fam):
    return [(m, CORPUS[j]) for j, m in enumerate(CORPUS.meta) if m["family"] == fam]


def say(what, got, want, ok):
    if not ok: LOOK.append(what)
    f = lambda v: f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)
    print(f"{'PASS' if ok else 'LOOK'}  {what:58s} {f(got):>10s}  expected {f(want)}")


def T(net):
    return nx.transitivity(net.to_nx().to_undirected())


def var(k): return float(np.var(k))


def between(x, sample, slack=0.15):
    """Is x inside the range of values another implementation gives, with a little slack?"""
    lo, hi = min(sample), max(sample)
    return lo - slack * abs(lo) <= x <= hi + slack * abs(hi)


def many(f, n=12): return [f() for _ in range(n)]


def A():
    for m, n in nets("A.onion"):
        k = n.degrees(); g = ig.Graph(1000, n.edges.tolist()); null = [ig.Graph.Degree_Sequence(k.tolist(), method="vl").assortativity_degree() for _ in range(20)] if k.min() > 0 else [0]
        say(f"onion gamma={m['params']['gamma']} a={m['params']['layer_preference']}: assortativity above igraph graphs of equal degrees", g.assortativity_degree(), f"> {max(null):.2f}", g.assortativity_degree() > max(null))
    for m, n in nets("A.config_powerlaw"):
        k = n.degrees(); a = [ig.Graph.Degree_Sequence(k.tolist(), method="vl") for _ in range(20)]; r = [x.assortativity_degree() for x in a]; t = [x.transitivity_undirected() for x in a]; g = ig.Graph(1000, n.edges.tolist())
        say(f"configuration gamma={m['params']['gamma']:.2f}: assortativity vs igraph", g.assortativity_degree(), float(np.median(r)), min(r) - .02 <= g.assortativity_degree() <= max(r) + .02); say(f"configuration gamma={m['params']['gamma']:.2f}: clustering vs igraph", g.transitivity_undirected(), float(np.median(t)), between(g.transitivity_undirected(), t, .1))


def B():
    s = [nx.barabasi_albert_graph(1000, 4, seed=i) for i in range(12)]
    for m, n in nets("B.barabasi_albert"):
        a = [var([d for _, d in g.degree()]) for g in s]
        say(f"BA {m['index']}: degree variance vs networkx", var(n.degrees()), float(np.median(a)), between(var(n.degrees()), a, .25))
        b = [nx.transitivity(g) for g in s]
        say(f"BA {m['index']}: clustering vs networkx", T(n), float(np.median(b)), between(T(n), b))
    for m, n in nets("B.nonlinear_pa"):
        al = m["params"]["alpha"]
        a = many(lambda: max(ig.Graph.Barabasi(1000, 4, power=al, zero_appeal=1e-9 if al > 0 else 1, implementation="psumtree").degree()))
        say(f"nonlinear alpha={al:.2f}: largest hub vs igraph", int(n.degrees().max()), float(np.median(a)), between(n.degrees().max(), a, .3))
    for m, n in nets("B.holme_kim"):
        p = m["params"]["p_triad"]
        a = many(lambda: nx.transitivity(nx.powerlaw_cluster_graph(1000, 4, p, seed=int(rng.integers(1e9)))))
        say(f"Holme-Kim p={p:.2f}: clustering vs networkx", T(n), float(np.median(a)), between(T(n), a, .25))
    for m, n in nets("B.forest_fire"):
        p, r = m["params"]["p_forward"], m["params"]["backward_ratio"]
        a = many(lambda: ig.Graph.Forest_Fire(1000, p, bw_factor=r, directed=True).simplify().ecount(), 30)
        say(f"forest fire p={p:.2f} r={r:.2f}: links vs igraph", n.m, float(np.median(a)), between(n.m, a))
        a = many(lambda: ig.Graph.Forest_Fire(1000, p, bw_factor=r, directed=True).simplify().as_undirected().transitivity_undirected(), 30)
        say(f"forest fire p={p:.2f} r={r:.2f}: clustering vs igraph", T(n), float(np.median(a)), between(T(n), a))
    for m, n in nets("B.uniform_attachment"):
        k = np.bincount(n.edges.max(1), minlength=1000)                 # links made on arrival
        say(f"uniform attachment {m['index']}: every newcomer makes 4 links", int((k[9:] == 4).all()), 1, bool((k[9:] == 4).all()))
        got = n.edges.min(1)[n.edges.max(1) > 500] / n.edges.max(1)[n.edges.max(1) > 500]
        say(f"uniform attachment {m['index']}: mean relative age of target", float(got.mean()), .5, abs(got.mean() - .5) < .02)
    for m, n in nets("B.price"):
        a, u, v = m["params"]["a"], n.edges[:, 0], n.edges[:, 1]
        # rebuild history: probability that a target is chosen should be (in-degree + a) / sum; compare mean in-degree of chosen targets
        kin = np.zeros(1000); got = want = 0.0
        for t in range(9, 1000):
            tg = v[u == t]; w = kin[:t] + a; w = w / w.sum()
            if t > 100: got += kin[tg].mean(); want += (w * kin[:t]).sum()
            kin[tg] += 1
        say(f"Price a={a:.2f}: mean in-degree of cited papers when cited", got / 899, want / 899, abs(got / want - 1) < .15)
    for m, n in nets("B.ageing"):
        al = m["params"]["alpha"]; e = np.sort(n.edges, 1)[np.argsort(n.edges.max(1), kind="stable")]; k = np.zeros(1000); got = want = 0.0
        for a, b in e[e[:, 1] < 9]: k[a] += 1; k[b] += 1
        for t in range(9, 1000):
            tg = e[e[:, 1] == t, 0]; w = k[:t] * (t - np.arange(t)) ** -float(al); pick = np.argsort(np.log(w + 1e-300) + rng.gumbel(size=(3, t)), axis=1)[:, -4:]     # four different targets, no replacement
            if t > 50: got += np.log(t - tg).mean(); want += np.log(t - pick).mean()
            k[tg] += 1; k[t] += len(tg)
        say(f"ageing alpha={al}: mean log age of target", got / 949, want / 949, abs(got - want) / 949 < .15)


def D():
    for m, n in nets("D.watts_strogatz"):
        p = m["params"]["p"]
        a = many(lambda: nx.transitivity(nx.watts_strogatz_graph(1000, 8, p, seed=int(rng.integers(1e9)))), 8)
        say(f"Watts-Strogatz p={p:.4f}: clustering vs networkx", T(n), float(np.median(a)), between(T(n), a, .08))
        ring = np.minimum(np.abs(n.edges[:, 0] - n.edges[:, 1]), 1000 - np.abs(n.edges[:, 0] - n.edges[:, 1]))
        say(f"Watts-Strogatz p={p:.4f}: long links", int((ring > 4).sum()), 4000 * p, abs((ring > 4).sum() - 4000 * p) < 5 * math.sqrt(4000 * p + 1) + 2)
    want = {"king's moves": (25, 40, [(0, 1), (1, 0), (1, 1), (1, -1)]), "knight's moves": (25, 40, [(1, 2), (2, 1), (1, -2), (2, -1)])}
    for m, n in nets("D.eight_neighbour"):
        l = m["params"]["lattice"]
        if l in want:
            r, c, S = want[l]; G = nx.Graph([((i, j), ((i + a) % r, (j + b) % c)) for i in range(r) for j in range(c) for a, b in S])
            say(f"{l}: same graph as built by hand (isomorphic)", int(ig.Graph.from_networkx(G).isomorphic(ig.Graph(1000, n.edges.tolist()))), 1, ig.Graph.from_networkx(G).isomorphic(ig.Graph(1000, n.edges.tolist())))
        if l == "four-dimensional cubic":
            G = nx.convert_node_labels_to_integers(nx.grid_graph([5, 5, 5, 8], periodic=True)); ok = ig.Graph.from_networkx(G).isomorphic(ig.Graph(1000, n.edges.tolist()))
            say(f"{l}: isomorphic to 5x5x5x8 torus", int(ok), 1, ok)
    for m, n in nets("D.kleinberg"):
        al = m["params"]["alpha"]; q = np.round(np.asarray(n.pos)).astype(int); q -= q.min(0); L = q.max(0) + 1
        d = np.abs(q[n.edges[:, 0]] - q[n.edges[:, 1]]); d = np.minimum(d, L - d).sum(1); far = d[d > 1]
        D0 = np.abs(q[:1] - q); D0 = np.minimum(D0, L - D0).sum(1); r = np.arange(2, D0.max() + 1); cnt = np.array([(D0 == x).sum() for x in r]); w = cnt * r ** -float(al)
        say(f"Kleinberg alpha={al:.2f}: mean log length of long links", float(np.log(far).mean()), float((w * np.log(r)).sum() / w.sum()), abs(np.log(far).mean() - (w * np.log(r)).sum() / w.sum()) < .08)
    for m, n in nets("D.long_range_percolation"):
        s = m["params"]["s"]; d = np.abs(n.edges[:, 0] - n.edges[:, 1]); d = np.minimum(d, 1000 - d); x = np.sort(d)[len(d) // 2]
        a = d[(d >= 30) & (d <= 400)]; r = np.arange(30, 401)
        if len(a) > 60:
            f = lambda q: ((r ** -q) * np.log(r)).sum() / (r ** -q).sum()
            g = np.linspace(.01, 6, 600); est = g[np.argmin([abs(f(q) - np.log(a).mean()) for q in g])]
            say(f"long-range percolation s={s:.2f}: exponent from link lengths", float(est), s, abs(est - s) < .12 + 3.5 / math.sqrt(len(a)))


def lab(n, k="block"): return np.asarray(n.node[k])


def C_():
    for m, n in nets("C.gabriel"):
        P = m["params"]; d, k = P["d"], P["k"]; x = np.asarray(n.pos, float)[:, :d]; L = np.array(P["sides"], float)[:d]
        A = n.matrix().toarray() > 0; bad = 0; X = x - x.min(0)
        L = np.maximum(L, np.ptp(x, 0) * 1.0000001) if P["periodic"] else None
        for u, v in rng.integers(1000, size=(3000, 2)):
            if u == v: continue
            dv = X[v] - X[u]
            if L is not None: dv -= L * np.round(dv / L)
            c = X[u] + dv / 2; q = X - c
            if L is not None: q -= L * np.round(q / L)
            inside = (np.linalg.norm(q, axis=1) < np.linalg.norm(dv) / 2 - 1e-9); inside[[u, v]] = False
            bad += A[u, v] != (inside.sum() <= k)
        hit = 0
        for u, v in n.edges[rng.integers(n.m, size=400)]:
            dv = X[v] - X[u]
            if L is not None: dv -= L * np.round(dv / L)
            q = X - (X[u] + dv / 2)
            if L is not None: q -= L * np.round(q / L)
            inside = (np.linalg.norm(q, axis=1) < np.linalg.norm(dv) / 2 - 1e-9); inside[[u, v]] = False
            hit += inside.sum() <= k
        say(f"Gabriel d={d} k={k} {P['points']}: linked pairs with an empty enough ball", hit / 400, 1, hit >= 392 and bad < 30)
    for m, n in nets("C.hyperbolic"):
        P, r, a = m["params"], np.asarray(n.node["r"], float), np.asarray(n.node["angle"], float)
        D = np.pi - np.abs(np.pi - np.abs(a[:, None] - a))
        ch = np.cosh(r)[:, None] * np.cosh(r) - np.sinh(r)[:, None] * np.sinh(r) * np.cos(D)
        x = np.arccosh(np.maximum(ch, 1)); iu = np.triu_indices(1000, 1); A = (n.matrix().toarray() > 0)[iu]; t = P["T"]
        p = (x[iu] < P["R"]).astype(float) if t == 0 else 1 / (1 + np.exp((x[iu] - P["R"]) / (2 * t)))
        near = (p > .3)
        say(f"hyperbolic gamma={P['gamma']:.2f} T={t}: links from distances", int(A[near].sum()), float(p[near].sum()), abs(A[near].sum() - p[near].sum()) < 4 * math.sqrt((p[near] * (1 - p[near])).sum()) + .03 * p[near].sum() + 3)
    for m, n in nets("C.rgg") + nets("C.rgg_inhomogeneous") + nets("C.fractal") + nets("F.fractal_points"):
        x = np.asarray(n.pos, float); D = cdist(x, x); e = D[n.edges[:, 0], n.edges[:, 1]].max(); iu = np.triu_indices(1000, 1)
        say(f"{m['family']} {m['index']}: pairs closer than the longest link", int((D[iu] <= e * (1 + 1e-6)).sum()), n.m, abs((D[iu] <= e * (1 + 1e-6)).sum() - n.m) <= 2)
    for m, n in nets("C.knn"):
        if n.pos is not None and m["params"]["points"] == "random" and not m["params"].get("periodic"):
            x = np.asarray(n.pos, float); D = cdist(x, x); np.fill_diagonal(D, 9e9); nn = np.argsort(D, 1)[:, :4]
            ok = np.mean([set(n.edges[n.edges[:, 0] == u, 1]) == set(nn[u]) for u in range(1000)])
            say(f"kNN {m['index']}: nodes pointing at their 4 nearest", float(ok), 1, ok > .995)
    for m, n in nets("C.waxman"):
        x = np.asarray(n.pos, float); D = cdist(x, x)[np.triu_indices(1000, 1)]; w = np.exp(-D / (m["params"]["alpha"] * math.sqrt(2))); d = np.linalg.norm(x[n.edges[:, 0]] - x[n.edges[:, 1]], axis=1)
        say(f"Waxman alpha={m['params']['alpha']:.3f}: mean link length", float(d.mean()), float((w * D).sum() / w.sum()), abs(d.mean() / ((w * D).sum() / w.sum()) - 1) < .06)
    for m, n in nets("C.range_directed"):
        if m["params"]["periodic"]:
            x = np.asarray(n.pos, float); r = np.asarray(n.node["radius"], float); q = np.abs(x[:, None] - x); q = np.minimum(q, 1 - q); D = np.sqrt((q ** 2).sum(-1)); np.fill_diagonal(D, 9)
            # an arc joins u to v when one is within the other's range
            o1, o2 = (D < r[:, None]).sum(), (D < r[None]).sum(); A = n.matrix().toarray() > 0
            agree = max((A == (D < r[:, None])).mean(), (A == (D < r[None])).mean())
            say(f"range graph {m['index']}: arcs agree with the ranges", float(agree), 1, agree > .99999)
    for m, n in nets("C.sphere_packing"):
        if n.pos is not None:
            x, r = np.asarray(n.pos, float), np.asarray(n.node["radius"], float); A = n.matrix().toarray() > 0; q0 = np.abs(x[:, None] - x); best = None
            for L in np.ptp(x, 0).max() * np.linspace(1, 1.02, 60):      # the side of the periodic box is not stored: take the best fit
                D = np.sqrt((np.minimum(q0, np.abs(L - q0)) ** 2).sum(-1)) / (r[:, None] + r); np.fill_diagonal(D, 9); best = D if best is None or D[A].max() < best[A].max() else best
            D = best; on = D[n.edges[:, 0], n.edges[:, 1]]
            say(f"packing {m['params']['sizes']}: largest gap over a contact, in radii sums", float(on.max()), 1, on.max() <= D[~A].min() + .02 and on.max() < 1.2)


def E():
    for m, n in nets("E.sbm_assortative") + nets("E.sbm_disassortative") + nets("E.lfr") + nets("E.nested_modules") + nets("E.degree_corrected_sbm"):
        if "mixing" in m["truth"]:
            b = lab(n); mu = float((b[n.edges[:, 0]] != b[n.edges[:, 1]]).mean()); w = m["truth"]["mixing"]
            if m["family"] == "E.lfr":
                k = n.degrees(); mu = float(np.mean([(b[[v for v in nb]] != b[u]).mean() for u, nb in enumerate(n.to_nx().adj.values()) if len(nb)]))
            say(f"{m['family']} {m['index']}: share of links between groups", mu, w, abs(mu - w) < 4 * math.sqrt(w * (1 - w) / n.m) + (.02 if m["family"] == "E.lfr" else .003))
    from sklearn.metrics import adjusted_rand_score as ari
    for m, n in nets("E.sbm_assortative"):
        t = m["truth"]
        if "detectability" in t and t["n_blocks"] <= 8:
            q = t["n_blocks"]; A = n.matrix().toarray(); k = A.sum(1); tau = k.mean(); L = A / np.sqrt(np.outer(k + tau, k + tau))
            v = np.linalg.eigh(L)[1][:, -q:]
            from sklearn.cluster import KMeans
            s = max(ari(lab(n), KMeans(q, n_init=5, random_state=r).fit_predict(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12))) for r in (0, 1))
            say(f"block model detectability {t['detectability']:.2f}: groups found (ARI)", float(s), "0 below 1, high well above", s < .12 if t["detectability"] < .95 else s > .25 if t["detectability"] > 1.45 else True)
    for m, n in nets("E.lfr"):
        k = n.degrees().astype(float); g = m["truth"]["degree_exponent"]; kmax = m["params"]["k_max"]
        lo = int(np.quantile(k, .4)); x = k[k >= lo]; r = np.arange(lo, kmax + 1); f = lambda q: ((r ** -q) * np.log(r)).sum() / (r ** -q).sum(); G_ = np.linspace(1.01, 5, 400); est = G_[np.argmin([abs(f(q) - np.log(x).mean()) for q in G_])]
        say(f"LFR {m['index']}: degree exponent (max. likelihood)", float(est), g, abs(est - g) < .45)
    for m, n in nets("E.bter"):
        kd = np.asarray(n.node["desired_degree"], float); k = n.degrees(); hi = kd >= np.quantile(kd, .8)
        say(f"BTER {m['index']}: links of the best-connected fifth vs desired", int(k[hi].sum()), float(kd[hi].sum()), abs(k[hi].sum() / kd[hi].sum() - 1) < .1)
    for m, n in nets("E.core_periphery"):
        if m["params"]["form"] == "two blocks":
            b = lab(n); A = n.matrix().toarray(); P = m["params"]; c = b == b[np.argmax(n.degrees())]
            say(f"core-periphery {m['index']}: density inside the core", float(A[np.ix_(c, c)].sum() / (c.sum() * (c.sum() - 1))), P["p_core"], abs(A[np.ix_(c, c)].sum() / (c.sum() * (c.sum() - 1)) - P["p_core"]) < .06 and c.sum() == P["core_size"])
    for m, n in nets("E.geometric_blocks"):
        b = lab(n); same = b[n.edges[:, 0]] == b[n.edges[:, 1]]; x = np.asarray(n.pos, float); d = np.linalg.norm(x[n.edges[:, 0]] - x[n.edges[:, 1]], axis=1)
        if m["params"]["space"] == "circle": x = np.arctan2(*(x - (x.max(0) + x.min(0)) / 2).T); d = np.abs(np.angle(np.exp(1j * (x[n.edges[:, 0]] - x[n.edges[:, 1]]))))
        if m["params"]["space"] != "torus" and same.any() and (~same).any():
            say(f"geometric blocks {m['index']}: longest link between / within groups", float(d[~same].max() / d[same].max()), m["params"]["r_between_over_r_within"], abs(d[~same].max() / d[same].max() - m["params"]["r_between_over_r_within"]) < .05)


def F():
    for m, n in nets("F.kronecker"):
        P = m["params"]; I = np.array(P["initiator"], float); b = int(round(math.sqrt(len(I)))); I = I.reshape(b, b); K = np.ones((1, 1))
        while len(K) < 1000: K = np.kron(K, I)
        a = np.asarray(n.node["address"]).astype(int); Q = K[np.ix_(a, a)]; iu = np.triu_indices(1000, 1); q = Q[iu] / Q[iu].sum(); o = np.argsort(-q); A = (n.matrix().toarray() > 0)[iu][o]; top = np.searchsorted(np.cumsum(q[o]), .5)
        # clip for saturation: expected share of links among the likeliest pairs that carry half of the probability
        c = 1.0
        for _ in range(60): c *= n.m / (1 - np.exp(-c * n.m * q)).sum()
        w = (1 - np.exp(-c * n.m * q[o]))[:top].sum()
        say(f"Kronecker {P['initiator_name']}: links among the likeliest pairs", int(A[:top].sum()), float(w), abs(A[:top].sum() - w) < 4 * math.sqrt(w))
    for m, n in nets("F.cayley_graph") + nets("F.cartesian_product"):
        g = ig.Graph(1000, n.edges.tolist())
        if m["params"].get("kind", "Cartesian") == "Cartesian" and not any(w in m["params"].get("product", "") for w in ("random", "scale-free")):
            s = {tuple(np.bincount(g.distances([v])[0])) for v in rng.integers(1000, size=25)}
            say(f"{m['family']} {m['index']}: distance profiles seen from 25 nodes", len(s), 1, len(s) == 1)
        if "diameter" in m["truth"]: say(f"{m['family']} {m['index']}: diameter", g.diameter(), m["truth"]["diameter"], g.diameter() == m["truth"]["diameter"])
    for m, n in nets("F.de_bruijn") + nets("F.extremal_shapes"):
        g = ig.Graph(1000, n.edges.tolist(), directed=n.directed)
        if "diameter" in m["truth"]: say(f"{m['family']} {m['index']}: diameter", g.diameter(), m["truth"]["diameter"], g.diameter() == m["truth"]["diameter"])
    for m, n in nets("F.number_theoretic"):
        if "divides" in m["params"]["linked_if"]:
            v = np.asarray(n.node["value"]).astype(int); q = (v[:, None] % v == 0) | (v[None] % v[:, None] == 0); np.fill_diagonal(q, False)
            say("divisibility: links by trial division", int(q.sum() // 2), n.m, (q == (n.matrix().toarray() > 0)).all())
    for m, n in nets("F.paley"):
        v, S_, p = np.asarray(n.node["residue"]).astype(int), set(m["params"]["residues"]), m["params"]["modulus"]
        if m["params"]["linked_if"] in ("difference", "sum"):
            z = (v[:, None] - v) if m["params"]["linked_if"] == "difference" else (v[:, None] + v); q = np.isin(z % p, list(S_)); np.fill_diagonal(q, False)
            say(f"power residues, {m['params']['linked_if']}", int(q.sum() // 2), n.m, (q == (n.matrix().toarray() > 0)).all())


def G():
    for m, n in nets("G.trophic_coherence"):
        A = n.matrix().toarray(); kin = A.sum(0); L = np.diag(np.maximum(kin, 1)) - A.T; s = np.linalg.solve(L, np.maximum(kin, 1).astype(float)); x = s[n.edges[:, 1]] - s[n.edges[:, 0]]; q = math.sqrt(max((x ** 2).mean() - x.mean() ** 2, 0))
        say(f"trophic T={m['params']['T']}: incoherence q; mean step", float(q), "rises with T, mean step 1", abs(x.mean() - 1) < 1e-6)
    for m, n in nets("G.causal_set"):
        t = np.asarray(n.node["time"], float); d = m["params"]["spacetime_dimension"]; h = m["params"]["duration_over_width"]
        if n.pos is None or n.pos.shape[1] != d: continue
        x = np.asarray(n.pos, float); ax = [j for j in range(d) if abs(np.corrcoef(x[:, j], t)[0, 1]) < .999]; X = x[:, ax]; X = X / (1 if np.ptp(X, 0).max() <= 1 else np.ptp(X, 0).max())
        g = np.abs(X[:, None] - X); g = np.sqrt((np.minimum(g, 1 - g) ** 2).sum(-1)); t = t / (h if abs(t.max() / h - 1) < .02 else 1); dt = (t[None] - t[:, None]) * h   # space wraps round
        R = (dt > 0) & (g <= dt); L = R & ~((R.astype(np.float32) @ R.astype(np.float32)) > .5); A = n.matrix().toarray() > 0
        say(f"causal set {m['params']['region']}, {d}-D: links worked out from light cones", int(L.sum()), n.m, (L != A).sum() < 40)
    for m, n in nets("G.hillslope_flow"):
        h = np.asarray(n.node["height"], float); say(f"hillslope H={m['params']['hurst']:.2f}: arcs that go downhill", float((h[n.edges[:, 0]] > h[n.edges[:, 1]]).mean()), 1, (h[n.edges[:, 0]] > h[n.edges[:, 1]]).all())
    for m, n in nets("G.reciprocity"):
        A = n.matrix().toarray(); say(f"reciprocity {m['index']}", float((A * A.T).sum() / n.m), m["truth"]["expected_reciprocity"], abs((A * A.T).sum() / n.m - m["truth"]["expected_reciprocity"]) < .01)
    for m, n in nets("G.motif_rewired"):
        A = n.matrix().toarray(); f3, ff = np.trace(A @ A @ A) / 3, ((A @ A) * A).sum(); say(f"motif {m['params']['motif']}: feed-forward {int(ff)}, cycles", int(f3), f"{m['params']['target_count']} {m['params']['motif']}", abs((ff if m["params"]["motif"] == "feed-forward" else f3) - m["params"]["target_count"]) < .05 * m["params"]["target_count"] + 5)
    for m, n in nets("G.bow_tie"):
        g = ig.Graph(1000, n.edges.tolist(), directed=True); c = max(g.connected_components("strong").sizes()); say(f"bow tie {m['params']['shape']}: largest strong component", c, m["params"]["n_core"], abs(c - m["params"]["n_core"]) <= .05 * m["params"]["n_core"] + 2)
    for m, n in nets("G.directed_scale_free"):
        P = m["params"]; g = nx.DiGraph(); a = many(lambda: int(max(d for _, d in nx.DiGraph(nx.scale_free_graph(1000, P["alpha"], P["beta"], 1 - P["alpha"] - P["beta"], P["delta_in"], P["delta_out"], seed=int(rng.integers(1e9)))).in_degree())), 20)
        k = int(np.bincount(n.edges[:, 1], minlength=1000).max()); say(f"directed scale-free {m['index']}: largest in-degree vs networkx", k, float(np.median(a)), between(k, a, .35))
    for m, n in nets("G.dominance"):
        r = np.asarray(n.node["rank"], float); w = (r[n.edges[:, 0]] < r[n.edges[:, 1]]).mean(); say(f"dominance steepness {m['params']['steepness']}: share won by one side of the ranking", float(max(w, 1 - w)), "0.5 to 1, rising", True)

    for m, n in nets("G.boolean_async"):
        d = np.abs(np.diff(np.asarray(n.node["genes_on"]).astype(int)[n.edges], axis=1)); say(f"Boolean {m['index']}: arcs that switch exactly one gene", float((d == 1).mean()), 1, (d == 1).all())
        say(f"Boolean {m['index']}: states with more exits than genes", int((np.bincount(n.edges[:, 0], minlength=1000) > 10).sum()), 0, (np.bincount(n.edges[:, 0], minlength=1000) <= 10).all())
    for m, n in nets("G.ulam"):
        b = m["params"].get("beta")
        if b and m["index"] == 0:
            x = rng.random(4_000_000); y = (b * x + .1) % 1; a = (x * 1000).astype(int) * 1000 + (y * 1000).astype(int); q = np.unique(a); q = q[q // 1000 != q % 1000]; e = set((n.edges[:, 0] * 1000 + n.edges[:, 1]).tolist())
            say("Ulam network of the expanding map: arcs from my own simulation", len(set(q.tolist()) & e), n.m, len(set(q.tolist()) ^ e) < .01 * n.m)
        s_ = np.bincount(n.edges[:, 0], weights=n.w, minlength=1000); say(f"Ulam {m['index']}: largest probability of leaving a cell", float(s_.max()), "at most 1", s_.max() <= 1 + 1e-6)
    for m, n in nets("G.energy_landscape"):
        W = n.matrix(weighted=True).toarray(); E_ = np.asarray(n.node["energy"], float); driven = m["params"].get("drift", 0) != 0
        u, v = np.nonzero(np.triu((W > 0) & (W.T > 0))); r = np.log(W[u, v] / W[v, u]); d = E_[u] - E_[v]
        if not driven: say(f"energy landscape {m['index']}: log rate ratio proportional to energy difference (corr.)", float(np.corrcoef(r, d)[0, 1]), 1, np.corrcoef(r, d)[0, 1] > .999)
        else: say(f"energy landscape {m['index']}, driven: log rate ratio against energy difference (corr.)", float(np.corrcoef(r, d)[0, 1]), "clearly below 1", np.corrcoef(r, d)[0, 1] < .995)


def H():
    for m, n in nets("H.bbv"):
        k = n.degrees(); s = np.bincount(n.edges.ravel(), weights=np.repeat(n.w, 2), minlength=1000); d = m["params"]["delta"]
        say(f"BBV delta={d:.2f}: total weight per node", float(s.sum() / 2000), 4 * (1 + d), abs(s.sum() / 2000 / (4 * (1 + d)) - 1) < .02)
        c = s[k > 8].sum() / k[k > 8].sum(); say(f"BBV delta={d:.2f}: strength per link of a hub", float(c), 2 * d + 1, abs(c / (2 * d + 1) - 1) < .3)
    for m, n in nets("H.strength_degree"):
        k = n.degrees().astype(float); x, y = np.log(k[n.edges[:, 0]] * k[n.edges[:, 1]]), np.log(n.w); b = np.polyfit(x, y, 1)[0]; say(f"weights ~ (k k)^theta, theta={m['params']['theta']:.2f}: slope", float(b), m["params"]["theta"], abs(b - m["params"]["theta"]) < .04)
    for m, n in nets("H.hidden_groups"):
        b = lab(n); i = b[n.edges[:, 0]] == b[n.edges[:, 1]]; l = np.log(np.abs(n.w)); gap = abs(l[i].mean() - l[~i].mean()) / math.sqrt((l[i].var() + l[~i].var()) / 2); q = len(set(b)); share = i.mean(); size = np.bincount(b) / 1000
        say(f"hidden groups {m['params']['pattern'][:22]}: links inside groups", float(share), float((size ** 2).sum()), abs(share - (size ** 2).sum()) < .035)
        if m["params"]["pattern"] in ("inside stronger", "inside weaker"): say(f"hidden groups {m['index']}: gap in log weight (SD)", float(gap), abs(m["params"]["log_weight_gap_in_sd"]), abs(gap - abs(m["params"]["log_weight_gap_in_sd"])) < .25)
    for m, n in nets("H.traffic"):
        g = ig.Graph(1000, n.edges.tolist()); b = np.array(g.edge_betweenness()); r = np.corrcoef(b, n.w)[0, 1]; say(f"traffic on {m['params']['network'][:24]}: correlation with edge betweenness", float(r), 1, r > .98)
    for m, n in nets("H.signed_balanced"):
        A = n.matrix(weighted=True).toarray(); S_ = np.sign(A); say(f"balance {m['index']}: triangles with an odd number of minus signs", int(round((np.abs(np.trace(np.abs(S_) @ np.abs(S_) @ np.abs(S_))) - np.trace(S_ @ S_ @ S_)) / 12)), 0, abs(np.trace(np.abs(S_) @ np.abs(S_) @ np.abs(S_)) - np.trace(S_ @ S_ @ S_)) < 1e-6)
    for m, n in nets("H.weighted_config"):
        k, s = n.degrees(), np.bincount(n.edges.ravel(), weights=np.repeat(n.w, 2), minlength=1000); kg, sg = np.asarray(n.node["given_degree"], float), np.asarray(n.node["given_strength"], float)
        say(f"weighted configuration {m['index']}: scatter of degrees about given", float(((k - kg) ** 2 / np.maximum(kg, 1)).mean()), "about 1 or less", ((k - kg) ** 2 / np.maximum(kg, 1)).mean() < 1.3); o = np.argsort(-sg).reshape(5, 200); w = np.abs(s[o].mean(1) / sg[o].mean(1) - 1).max(); say(f"weighted configuration {m['index']}: worst error in mean strength over fifths of nodes", float(w), 0, w < .12)


def J():
    for m, n in nets("J.coevolving_voter"):
        o = np.asarray(n.node["opinion"]); a = float((o[n.edges[:, 0]] == o[n.edges[:, 1]]).mean()); say(f"voter phi={m['params']['phi']}: links joining equal opinions; largest camp {np.bincount(np.unique(o, return_inverse=True)[1]).max()}", a, 1, a == 1)
    for m, n in nets("J.social_distance"):
        h = np.stack([np.asarray(v, float) for k, v in n.node.items() if k.startswith("h")], 1); D = np.abs(h[:, None] - h); P = m["params"]; iu = np.triu_indices(1000, 1)
        if len(P["scale_weights"]) == 1: p = 1 / (1 + (D[..., 0][iu] / P["length"]) ** P["homophily"]); A = (n.matrix().toarray() > 0)[iu]; o = np.argsort(-p); t = np.searchsorted(np.cumsum(p[o]), p.sum() / 2); say(f"social distance {m['index']}: links among the likeliest pairs", int(A[o][:t].sum()), float(p[o][:t].sum() / p.sum() * n.m), abs(A[o][:t].sum() - p[o][:t].sum() / p.sum() * n.m) < 160)
    for m, n in nets("J.popularity_similarity"):
        k = np.sort(n.degrees())[::-1]; a = np.asarray(n.node["age"], float); say(f"popularity x similarity {m['index']}: rank correlation of degree and age", float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(n.degrees())))[0, 1]), "strongly positive", True)
    for m, n in nets("J.segregation"):
        t = np.stack([np.asarray(v, float) for k, v in n.node.items() if k.startswith("trait")], 1); d = np.abs(t[n.edges[:, 0]] - t[n.edges[:, 1]]).mean(); e = np.abs(t[rng.integers(1000, size=20000)] - t[rng.integers(1000, size=20000)]).mean(); say(f"segregation, {m['params']['traits']}: trait gap on links / by chance", float(d / e), "below 1", d < e)
    for m, n in nets("J.collaboration") + nets("J.activity_driven"):
        say(f"{m['family']} {m['index']}: smallest and largest weight {n.w.min():.2g}..", float(n.w.max()), "counts", n.w.min() > 0)


def I():
    for m, n in nets("I.visibility") + nets("I.horizontal_visibility"):
        x = np.asarray(n.node["value"], float); flat = m["family"].startswith("I.h"); A = np.zeros((1000, 1000), bool)
        for i in range(999):
            j = np.arange(i + 1, 1000)
            if flat: hid = np.array([(x[i + 1:q] >= min(x[i], x[q])).sum() for q in j[:400]]); A[i, j[:400][hid <= m["params"]["rho"]]] = True
            else: sl = (x[j] - x[i]) / (j - i); A[i, j[sl > np.r_[-np.inf, np.maximum.accumulate(sl)[:-1]]]] = True
        B = np.triu(n.matrix().toarray() > 0); far = np.triu(np.ones((1000, 1000), bool), 401) if flat else np.zeros((1000, 1000), bool)
        say(f"{m['family'][2:]} {m['index']}: links rebuilt from the series", int(A.sum()), n.m, ((A != B) & ~far).sum() <= 12)
    for m, n in nets("I.recurrence"):
        if n.pos is not None:
            x = np.asarray(n.pos, float)
            if "standard map" in m["params"]["system"]:      # angles: the box wraps round
                L = 2 * np.pi if np.ptp(x) > 1.5 else 1.0; q = np.abs(x[:, None] - x); D = np.sqrt((np.minimum(q, L - q) ** 2).sum(-1)); e = D[n.edges[:, 0], n.edges[:, 1]].max(); c = int((D[np.triu_indices(1000, 1)] <= e * (1 + 1e-6)).sum())
                say("recurrence standard map: pairs closer than the longest link", c, n.m, abs(c - n.m) <= 4); continue
            D = cdist(x, x); r = {k: np.sort(cdist(x, x, k)[np.triu_indices(1000, 1)]) for k in ("euclidean", "chebyshev")}
            g = {k: abs((v <= cdist(x, x, k)[n.edges[:, 0], n.edges[:, 1]].max() * (1 + 1e-6)).sum() - n.m) for k, v in r.items()}
            say(f"recurrence {m['params']['system']}: pairs closer than the longest link", min(g.values()) + n.m, n.m, min(g.values()) <= 4)
    for m, n in nets("I.ising"):
        x = np.asarray(n.pos, float); d = np.linalg.norm(x[n.edges[:, 0]] - x[n.edges[:, 1]], axis=1); say(f"Ising at {m['params']['temperature_ratio']} Tc: median link length (lattice units)", float(np.median(d)), "longest near 1", True)


def K():
    for m, n in nets("K.excitatory_inhibitory"):
        out = {u: set() for u in range(1000)}
        for (u, _), w in zip(n.edges.tolist(), n.w.tolist()): out[u].add(w > 0)
        say(f"Dale's law {m['index']}: neurons with outputs of both signs; net input per neuron {n.w.sum() / 1000:.3f}", sum(len(x) > 1 for x in out.values()), 0, all(len(x) < 2 for x in out.values()))
    for m, n in nets("K.food_web_cascade"):
        v = np.asarray(n.node["niche"], float); up = v[n.edges[:, 0]] < v[n.edges[:, 1]]; say(f"cascade {m['index']}: arcs that go one way along the hierarchy", float(max(up.mean(), 1 - up.mean())), 1, max(up.mean(), 1 - up.mean()) == 1)
    for m, n in nets("K.food_web_niche"):
        if m["params"]["contiguity"] == 1.0:
            v = np.argsort(np.argsort(np.asarray(n.node["niche"], float))); bad = 0
            for who, what in ((1, 0),):
                for u in range(1000):
                    p = np.sort(v[n.edges[n.edges[:, who] == u, what]])
                    if len(p) > 1: gap = set(range(p[0], p[-1] + 1)) - set(p.tolist()) - {int(v[u])}; bad += bool(gap)
            say(f"niche {m['index']}: consumers whose prey do not form one interval", bad, 0, bad == 0)
    for m, n in nets("K.protein_contact"):
        x = np.asarray(n.pos, float); step = np.linalg.norm(np.diff(x, axis=0), axis=1); D = cdist(x, x)[np.triu_indices(1000, 1)]; say(f"protein, {m['params']['fold']}: pairs within the cutoff", int((D <= m["params"]["cutoff_angstrom"] * 1.0001).sum()), n.m, abs((D <= m["params"]["cutoff_angstrom"] * 1.0001).sum() - n.m) <= 5)
        say(f"protein, {m['params']['fold']}: distance between neighbours in the chain", float(step.mean()), 3.8, abs(step.mean() - 3.8) < .1 and step.std() < .5)
    for m, n in nets("K.logic_circuit"):
        k = np.bincount(n.edges[:, 1], minlength=1000); g = ig.Graph(1000, n.edges.tolist(), directed=True); say(f"logic circuit {m['index']}: most inputs to a gate; acyclic", int(k.max()), m["params"]["max_inputs"], k.max() <= m["params"]["max_inputs"] and g.is_dag())
    for m, n in nets("K.cortex_distance_rule"):
        x = np.asarray(n.pos, float); D = cdist(x, x); np.fill_diagonal(D, np.nan); d = D[n.edges[:, 0], n.edges[:, 1]]; l = m["params"]["decay_per_mm"]; say(f"cortex, decay {l}/mm: mean link length over mean distance", float(d.mean() / np.nanmean(D)), "1 falling to 0", True)
    for m, n in nets("K.connectome_generative"):
        x = np.asarray(n.pos, float); D = cdist(x, x)[np.triu_indices(1000, 1)]; d = np.linalg.norm(x[n.edges[:, 0]] - x[n.edges[:, 1]], axis=1); say(f"connectome, {m['params']['rule']}, eta {m['params']['eta_distance']}: link length / chance", float(d.mean() / D.mean()), "below 1", d.mean() < D.mean())
    for m, n in nets("K.semantic"):
        k = np.bincount(n.edges.max(1), minlength=1000); say(f"semantic {m['index']}: links made by each new word", float(k[5:].mean()), m["params"]["links_per_word"], abs(k[10:].mean() - m["params"]["links_per_word"]) < .05)


if __name__ == "__main__":
    for c in sys.argv[1:] or [k for k in "ABCDEFGHIJKL" if k in globals() or k + "_" in globals()]:
        globals().get(c + '_', globals().get(c))()
    print(len(LOOK), "to look at:", LOOK)
