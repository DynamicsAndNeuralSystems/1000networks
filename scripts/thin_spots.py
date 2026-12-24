"""Where the collection is thin: counts of networks over four basic properties of the wiring (direction and weights ignored).

    python scripts/thin_spots.py          writes data/corpus/coverage.csv, prints the table
"""
from concurrent.futures import ProcessPoolExecutor

import igraph as ig
import numpy as np
import pandas as pd

from n1000.build import DATA
from n1000.load import Corpus

_C = []


def job(j):
    if not _C: _C.append(Corpus(DATA))
    n = _C[0][j]
    g = ig.Graph(1000, n.edges.tolist()).simplify()
    k = np.array(g.degree())
    big = g.connected_components().giant()
    return dict(id=_C[0].ids[j], family=_C[0].meta[j]["family"], clustering=g.transitivity_undirected(), degree_cv=k.std() / k.mean(),
                assortativity=g.assortativity_degree(directed=False), distance=big.average_path_length(), modularity=g.modularity(g.community_multilevel()), giant=big.vcount() / 1000)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex: D = pd.DataFrame(ex.map(job, range(1000), chunksize=20))
    D.to_csv(DATA / "coverage.csv", index=False)
    print(D.drop(columns=["id", "family", "giant"]).describe(percentiles=[.05, .25, .5, .75, .95]).round(2).to_string())
    cut = dict(clustering=[-1, .03, .15, .4, 1.1], degree_cv=[-1, .15, .5, 1.2, 99], distance=[0, 3.2, 4.2, 7, 999], assortativity=[-1.1, -.15, .15, 1.1])
    B = pd.DataFrame({c: pd.cut(D[c].fillna(0), e, labels=["low", "mid", "high", "top"][: len(e) - 1]) for c, e in cut.items()})
    T = B.assign(n=1).pivot_table(index=["clustering", "degree_cv"], columns=["assortativity", "distance"], values="n", aggfunc="sum", fill_value=0, observed=False)
    print(T.to_string())
