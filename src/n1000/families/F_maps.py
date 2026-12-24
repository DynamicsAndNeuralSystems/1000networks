"""Class F, arithmetic: maps on the integers modulo 1000."""
from __future__ import annotations

import math

import numpy as np

from .. import N
from ..net import Net
from ..registry import family
from ..util import until_matched


@family("F", "function_system", "Four maps on 1000 states", 6, kind="D", order="state", arrow="one of the four functions sends u to v", tags=dict(from_dynamics="yes", deterministic="partly"))
def function_system(i, rng, S):
    """Four functions act on the numbers 0 to 999; each number points to its four images."""
    x = np.arange(N)
    kind = ["random functions", "random permutations", "steps and multiplications", "random affine functions", "doubling and tripling", "squares"][i]
    units = np.array([a for a in range(3, N - 1) if math.gcd(a, N) == 1])

    def draw():
        if kind == "random functions":
            return [rng.integers(N, size=N) for _ in range(4)], None
        if kind == "random permutations":
            return [rng.permutation(N) for _ in range(4)], None
        if kind == "steps and multiplications":                     # a^-1 undoes a, so every arrow has its reverse
            return [(x + 1) % N, (x - 1) % N, 3 * x % N, 667 * x % N], [[1, 1], [1, -1], [3, 0], [667, 0]]
        if kind == "random affine functions":
            c = [[int(rng.choice(units)), int(rng.integers(N))] for _ in range(4)]
            return [(a * x + b) % N for a, b in c], c
        if kind == "doubling and tripling":
            c = [[2, 0], [2, 1], [3, 0], [3, 1]]
            return [(a * x + b) % N for a, b in c], c
        c = rng.choice(N, 4, replace=False).tolist()
        return [(x * x + b) % N for b in c], c

    def make():
        f, c = draw()
        return Net.simple(np.stack([np.tile(x, 4), np.concatenate(f)], 1), directed=True).edges, c
    e, c = until_matched(make)
    return Net(e, directed=True, params=dict(functions=kind, coefficients=c))
