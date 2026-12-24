"""Class F, arithmetic: do the arrows follow the four rules?"""
import math

import numpy as np
import pytest

from n1000 import N
from n1000.build import generate
from n1000.registry import load_all

F = load_all("F")


def pairs(net):
    return set(map(tuple, net.edges.tolist()))


def test_function_arcs():
    n = [generate(F["F.function_system"], i)[0] for i in range(6)]
    x = np.arange(N)
    for i, f in ((2, None), (3, None), (4, None), (5, "sq")):
        c = n[i].params["coefficients"]
        want = {(u, int((u * u + b) % N if f else (b[0] * u + b[1]) % N)) for u in x.tolist() for b in c}
        assert pairs(n[i]) == {(u, v) for u, v in want if u != v}
    into = [np.bincount(k.edges[:, 1], minlength=N) for k in n]
    assert into[1].max() == 4 and into[3].max() == 4 and into[4].max() <= 4 and into[4].min() >= 2
    assert (into[0] == 0).mean() == pytest.approx(math.exp(-4), abs=.015)                         # random functions miss some numbers
    assert (into[5] == 0).mean() > .4
    assert all((v, u) in pairs(n[2]) for u, v in pairs(n[2]))
