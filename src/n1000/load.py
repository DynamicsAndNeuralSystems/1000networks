"""Read a built corpus.

    from n1000 import load
    C = load()                       # the corpus
    C["N1000_GROW_barabasi_albert_03"].to_nx()
    C.array()                        # the literal 1000 x 1000 x 1000 boolean array (1 GB)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import N
from .net import Net
from .rng import rng_for


class Corpus:
    def __init__(self, path: Path, shuffle: bool = False):
        z = np.load(path / "networks.npz")
        self.ids = [str(s) for s in z["ids"]]
        self.directed, self.weighted, self.offsets = z["directed"], z["weighted"], z["offsets"]
        self.edges, self.weights = z["edges"], z["weights"]
        self.meta = json.loads((path / "metadata.json").read_text())
        self._node = np.load(path / "nodes.npz")
        self._keys = {}
        for k in self._node.files:
            i, name = k.split("/", 1)
            self._keys.setdefault(i, []).append(name)
        self.index = {s: j for j, s in enumerate(self.ids)}
        self.shuffle = shuffle

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key) -> Net:
        j = self.index[key] if isinstance(key, str) else int(key)
        a, b = self.offsets[j], self.offsets[j + 1]
        e, i = self.edges[a:b].astype(np.int64), self.ids[j]
        node = {k: self._node[f"{i}/{k}"] for k in self._keys.get(i, [])}
        if self.shuffle:       # relabel nodes with a permutation addressed by the network's name
            p = rng_for(i, "shuffle").permutation(N)
            e, node = p[e], {k: v[np.argsort(p)] for k, v in node.items()}
        pos = node.pop("pos", None)
        m = self.meta[j]
        return Net(e, self.weights[a:b] if self.weighted[j] else None, bool(self.directed[j]), m["params"], m["truth"], node, pos)

    def __iter__(self):
        return (self[j] for j in range(len(self)))

    def array(self) -> np.ndarray:
        """Binary adjacency of every network: X[g, u, v] is True if u -> v in network g. One byte per entry."""
        X = np.zeros((len(self), N, N), dtype=bool)
        for j, n in enumerate(self):
            X[j, n.edges[:, 0], n.edges[:, 1]] = True
            if not n.directed:
                X[j, n.edges[:, 1], n.edges[:, 0]] = True
        return X


def load(path=None, shuffle: bool = False) -> Corpus:
    """Networks are stored in the generator's natural node order (age, block, lattice scan ...).
    ``shuffle=True`` relabels the nodes, for methods that must not see that order."""
    from .build import DATA
    return Corpus(Path(path) if path else DATA, shuffle)
