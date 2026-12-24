"""Which networks and families can be told apart, and where the gaps are.   python scripts/diversity.py

Reads data/corpus/{metadata.json,features.csv}; the features come from a library that is not released yet. Writes data/corpus/embed.json (map and neighbours for the website),
data/corpus/diversity.json and a table on stdout. The account in words is docs/diversity.md.
"""
import json, re, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "corpus"
SIZE = re.compile(r"(^|_)(n_nodes|n_edges|density|mean_degree|total_weight)($|_)|^size", re.I)      # what only counts nodes and links


def gaussianise(X):
    """Rank-normalise each column (ties averaged) to a standard normal, so no feature dominates by its units or outliers."""
    Z = norm.ppf((np.apply_along_axis(rankdata, 0, X) - .5) / len(X))
    return (Z - Z.mean(0)) / Z.std(0)


def space(F, rows, need=.98):
    """Principal components holding 95% of the variance of the usable features on the given networks."""
    X = F.loc[rows]
    keep = [c for c in X if not SIZE.search(c) and not c.startswith("metric_persistence") and X[c].notna().mean() >= need and X[c].nunique() > 5]
    X = X[keep].fillna(X[keep].median()).to_numpy()
    Z = gaussianise(X)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    k = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), .95)) + 1
    return U[:, :k] * s[:k] / np.sqrt(len(keep)), keep


def separability(P, fam, k=5):
    """Leave-one-out k-nearest-neighbour vote for the family: share right, and where the wrong ones go."""
    D = cdist(P, P)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :k]
    size = pd.Series(fam).value_counts()
    pred = []
    for i in range(len(P)):
        v = {}
        for r, j in enumerate(nn[i]):
            v[fam[j]] = v.get(fam[j], 0) + (1 + 1e-3 * (k - r)) / min(size[fam[j]], k)
        pred.append(max(v, key=v.get))
    return np.array(pred), D


if __name__ == "__main__":
    meta = json.loads((OUT / "metadata.json").read_text())
    F = pd.read_csv(OUT / "features.csv", index_col=0).replace([np.inf, -np.inf], np.nan)
    left_out = [m["id"] for m in meta if m["id"] not in F.index]
    if left_out:
        print("NO FEATURES YET, left out:", left_out)
    meta = [m for m in meta if m["id"] in F.index]
    ids = [m["id"] for m in meta]
    fam = np.array([m["family"] for m in meta]); kind = np.array([m["kind"] for m in meta])
    F = F.loc[ids]
    P, keep = space(F, ids)
    print(f"{len(ids)} networks, {len(set(fam))} families; {len(keep)} features shared by all kinds, {P.shape[1]} components")
    D = cdist(P, P); np.fill_diagonal(D, np.inf)
    # noise floor: distance between draws of a model with nothing to vary
    rep = [f for f in ("A.gnp", "A.random_regular", "B.barabasi_albert", "B.uniform_attachment", "G.directed_er") if (fam == f).sum() > 1]
    floor = {f: float(np.median(D[np.ix_(fam == f, fam == f)][np.triu_indices((fam == f).sum(), 1)])) for f in rep}
    print("distance between replicates:", {k: round(v, 3) for k, v in floor.items()}, "| median distance between any two:", round(float(np.median(D[np.isfinite(D)])), 3))
    level = max(floor.values()) if floor else np.quantile(D, .001)
    iu = np.argwhere(np.triu(D < level, 1))
    dup = [(ids[a], ids[b], round(float(D[a, b]), 3)) for a, b in iu if fam[a] != fam[b]]
    same = sum(fam[a] == fam[b] for a, b in iu)
    print(f"pairs closer than replicates: {len(dup)} between families, {same} within")
    pairs = pd.Series([" / ".join(sorted((fam[a], fam[b]))) for a, b in iu if fam[a] != fam[b]]).value_counts()
    print(pairs.head(40).to_string())
    # can families be told apart, within each kind, with every feature that applies to that kind?
    res = {}
    for k in ("U", "D", "W", "DW"):
        r = np.flatnonzero(kind == k)
        if len(r) < 20: continue
        Q, kp = space(F, [ids[i] for i in r], .95)
        pred, _ = separability(Q, fam[r])
        ok = pred == fam[r]
        res[k] = dict(n=len(r), families=len(set(fam[r])), features=len(kp), accuracy=float(ok.mean()))
        print(f"{k}: {len(r)} networks, {len(set(fam[r]))} families, {len(kp)} features: {ok.mean():.0%} assigned to their own family by nearest neighbours")
        t = pd.DataFrame(dict(f=fam[r], p=pred, ok=ok))
        a = t.groupby("f").ok.mean().sort_values()
        for f, v in a[a < .5].items():
            print(f"   {f:28s} {v:.0%}  taken for {t[(t.f == f) & ~t.ok].p.value_counts().head(3).to_dict()}")
        res[k]["per_family"] = a.round(2).to_dict()
    spread = {f: float(np.median(D[np.ix_(fam == f, fam == f)][np.triu_indices((fam == f).sum(), 1)])) for f in sorted(set(fam)) if (fam == f).sum() > 2}
    print("families whose networks barely differ from each other:", [f"{f} {v:.2f}" for f, v in sorted(spread.items(), key=lambda x: x[1]) if v < 1.25 * level])
    nn1 = D.min(1)
    print("most isolated networks:", [(ids[i], round(float(nn1[i]), 2)) for i in np.argsort(-nn1)[:15]])
    from sklearn.manifold import TSNE
    import umap
    ts = TSNE(2, perplexity=25, init="pca", random_state=0, learning_rate="auto").fit_transform(P)
    um = umap.UMAP(n_neighbors=15, min_dist=.25, random_state=0, n_jobs=1).fit_transform(P)
    unit = lambda x: np.round((x - x.min(0)) / np.ptp(x, 0), 4).tolist()
    near = {ids[i]: np.argsort(D[i])[:16].tolist() for i in range(len(ids))}
    (OUT / "embed.json").write_text(json.dumps(dict(ids=ids, xy={"t-SNE": unit(ts), "UMAP": unit(um), "PCA": unit(P[:, :2])}, neighbours=near,
        note=f"Each point is a network, placed by {len(keep)} structural features that apply to every kind of network. Similar networks sit together; distances between clusters mean little.")))
    (OUT / "diversity.json").write_text(json.dumps(dict(floor=floor, level=level, duplicates=dup, kinds=res, spread=spread), indent=1))
