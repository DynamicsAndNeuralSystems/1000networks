"""Layouts and pictures (needs the ``site`` extra: igraph, matplotlib)."""
from __future__ import annotations

import math
import random

import numpy as np

from .net import Net
from .rng import seed_of


def layout(net: Net, name: str = "") -> np.ndarray:
    """2-D positions from the wiring alone, components packed side by side. Deterministic for a given name.

    Each component starts from classical scaling of its shortest-path distances, which unfolds lattices, rings and other
    geometric networks, and is then relaxed by a short Fruchterman-Reingold run, which separates groups and hubs."""
    import igraph as ig
    from scipy.sparse.csgraph import dijkstra
    random.seed(seed_of("layout", name))
    ig.set_random_number_generator(random)
    rng = np.random.default_rng(seed_of("layout", name))
    n = len(net.degrees())
    g = ig.Graph(n=n, edges=np.asarray(net.edges).tolist()).simplify()
    A = net.matrix()
    pos, boxes = np.zeros((n, 2)), []
    for c in sorted(g.connected_components(), key=len, reverse=True):
        c = np.array(c)
        if len(c) == 1:
            boxes.append((c, np.zeros((1, 2)), .35))
            continue
        D = dijkstra(A[c][:, c], directed=False, unweighted=True) ** 2
        J = D - D.mean(0) - D.mean(1)[:, None] + D.mean()
        vals, vecs = np.linalg.eigh(-J / 2)
        xy = vecs[:, -2:] * np.sqrt(np.maximum(vals[-2:], 1e-9)) if len(c) > 2 else np.array([[0., 0], [1, 0]])
        xy = xy / (np.abs(xy).max() or 1) * math.sqrt(len(c)) + rng.normal(0, .02, xy.shape)
        if len(c) > 2:
            xy = np.array(g.induced_subgraph(c.tolist()).layout_fruchterman_reingold(seed=xy.tolist(), niter=300, start_temp=math.sqrt(len(c)) / 8, grid=False).coords)
        xy -= xy.mean(0)
        r = np.quantile(np.linalg.norm(xy, axis=1), .98) or 1
        R = math.sqrt(len(c))
        boxes.append((c, xy / r * R * .9, R))
    placed = []                                           # greedy spiral packing of discs, largest first
    for c, xy, R in boxes:
        t = 0.0
        while True:
            rad = .55 * math.sqrt(t) * 1.2
            p = np.array([rad * math.cos(t * 2.399963), rad * math.sin(t * 2.399963)])
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > (R + s) ** 2 for q, s in placed):
                break
            t += 1
        placed.append((p, R))
        pos[c] = xy + p
    return pos


def _symmetric(net: Net) -> np.ndarray:
    A = net.matrix().toarray() != 0
    return (A | A.T).astype(float)


def _diffusion(A: np.ndarray) -> np.ndarray:
    """Points whose distances compare where short random walks from two nodes end up (1 to 3 steps, half the time at home)."""
    k = np.maximum(A.sum(1), 1)
    P = A / k[:, None]
    P2 = P @ P
    return np.sqrt(((P + P2 + P2 @ P) / 3 + np.eye(len(A))) / 2 / k)            # square roots: a few big entries do not drown the rest


def neighbourhood_map(net: Net) -> np.ndarray:
    """2-D positions that keep neighbourhoods together: t-SNE on random-walk distances, started from the spring-free scaling
    of path lengths. Shows groups, chains and hubs that a spring layout squeezes into a ball."""
    from scipy.sparse.csgraph import dijkstra
    from sklearn.manifold import TSNE
    A = _symmetric(net)
    D = dijkstra(A, directed=False, unweighted=True)
    D[~np.isfinite(D)] = D[np.isfinite(D)].max() + 2
    J = D ** 2
    J = J - J.mean(0) - J.mean(1)[:, None] + J.mean()
    v, U = np.linalg.eigh(-J / 2)
    init = U[:, -2:] * np.sqrt(np.maximum(v[-2:], 1e-9))
    Q = _diffusion(A)
    q = (Q ** 2).sum(1)
    R = np.sqrt(np.maximum(q[:, None] + q - 2 * Q @ Q.T, 0))
    np.fill_diagonal(R, 0)
    return TSNE(2, perplexity=20, metric="precomputed", init=init / init.std() * 1e-2, random_state=0, learning_rate="auto", n_jobs=1).fit_transform(R / R.max())


def found_order(net: Net) -> tuple[np.ndarray, str]:
    """An order of the nodes, found from the wiring alone, that makes the adjacency matrix as patterned as possible.

    Several orderings compete (spectral, bandwidth-reducing, by group, by tree, by degree). The winner puts the links into the
    fewest cells: the largest information gain of block counts over an even spread, summed over three block sizes."""
    import igraph as ig
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    from scipy.spatial.distance import pdist
    import scipy.sparse as sp
    A = _symmetric(net)
    n, k = len(A), A.sum(1)
    d = np.sqrt(np.maximum(k, 1))
    vals, vecs = np.linalg.eigh(A / d[:, None] / d)
    fiedler = vecs[:, -2] / d
    cand = {"spectral": np.argsort(fiedler, kind="stable"), "bandwidth": reverse_cuthill_mckee(sp.csr_array(A), symmetric_mode=True),
            "degree": np.lexsort((fiedler, -k)), "tree": leaves_list(linkage(pdist(_diffusion(A)), "average", optimal_ordering=False))}
    random.seed(1)
    ig.set_random_number_generator(random)
    g = np.array(ig.Graph(n, np.argwhere(np.triu(A)).tolist()).community_multilevel().membership)
    mean = np.array([fiedler[g == j].mean() for j in range(g.max() + 1)])
    cand["groups"] = np.lexsort((-k, g, mean[g]))
    cand["groups, by position"] = np.lexsort((fiedler, g, mean[g]))

    def gain(o):
        B, out = A[np.ix_(o, o)], 0.0
        for b in (20, 40, 100):
            c = B.reshape(n // b, b, n // b, b).sum((1, 3))
            out += (c[c > 0] * np.log(c[c > 0] / (B.sum() / c.size))).sum()
        return out

    score = {name: gain(o) for name, o in cand.items()}
    best = max(score, key=score.get)
    o = np.asarray(cand[best])
    return (o[::-1] if k[o[:n // 2]].sum() < k.sum() / 2 else o), best           # the busier half first


def tied_rank(a: np.ndarray) -> np.ndarray:
    """Ranks from 0 to 1, equal values sharing their mean rank: links of equal weight must look equal."""
    from scipy.stats import rankdata
    return (rankdata(np.round(a, 12)) - .5) / len(a)


def flat(pos: np.ndarray) -> np.ndarray:
    """3-D positions seen from a corner; 2-D positions unchanged."""
    if pos.shape[1] == 2:
        return pos
    a, b = .6, .45
    x, y, z = (pos - pos.mean(0)).T
    u = math.cos(a) * x - math.sin(a) * y
    v = math.sin(a) * x + math.cos(a) * y
    return np.stack([u, math.cos(b) * z + math.sin(b) * v], 1)


def draw(ax, net: Net, pos: np.ndarray, colour="#2a78d6", max_edges: int = 12000, seed: int = 0):
    from matplotlib.collections import LineCollection
    e = np.asarray(net.edges)
    w = net.w
    if len(e) > max_edges:
        k = np.random.default_rng(seed).choice(len(e), max_edges, replace=False)
        e, w = e[k], None if w is None else w[k]
    seg = pos[e]
    span = np.ptp(pos, axis=0).max() or 1
    seg = seg[np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) < 3 * span]
    alpha = float(np.clip(1800 / max(len(e), 1), .05, .8))
    if w is None:
        ax.add_collection(LineCollection(seg, colors=colour, linewidths=.35, alpha=alpha))
    else:
        a = np.abs(w)
        r = tied_rank(a)
        cols = np.where((w < 0)[:, None], np.array([[.85, .25, .15]]), np.array([[.16, .47, .84]]))
        ax.add_collection(LineCollection(seg, colors=np.c_[cols, np.clip(alpha * 2 * r ** 2, .02, .9)], linewidths=.2 + 1.0 * r ** 3))
    d = net.degrees()
    ax.scatter(*pos.T, s=.35 + 5 * d / max(d.max(), 1), c="#16150f", linewidths=0, zorder=3)
    lo, hi = pos.min(0), pos.max(0)
    c, h = (lo + hi) / 2, (hi - lo).max() / 2 * 1.04 or 1
    ax.set_xlim(c[0] - h, c[0] + h), ax.set_ylim(c[1] - h, c[1] + h)
    ax.set_aspect("equal"), ax.axis("off")


def _panel(args):
    net, meta = args
    return flat(np.asarray(net.pos)) if net.pos is not None else layout(net, meta["id"])


def contact_sheet(nets, path: str, cols: int = 8, matrices: bool = False, workers: int = 6):
    """Drawings (positions from the model where it has them, else a force layout), or adjacency matrices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from concurrent.futures import ProcessPoolExecutor
    rows = -(-len(nets) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 2.1 * rows), squeeze=False)
    if not matrices:
        with ProcessPoolExecutor(workers) as ex:
            P = list(ex.map(_panel, nets))
    for j, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if j >= len(nets):
            continue
        net, m = nets[j]
        if matrices:
            A = net.matrix().toarray() > 0
            ax.imshow(A.reshape(200, 5, 200, 5).mean((1, 3)) ** .4, cmap="gray_r", interpolation="nearest")
        else:
            draw(ax, net, P[j])
        ax.set_title(f"{m['family']} {m['index']}  m={net.m}", fontsize=5.5, pad=1.5)
    fig.subplots_adjust(0, 0, 1, .985, .02, .08)
    fig.savefig(path, dpi=150)
    plt.close(fig)
