"""Seed contract (the one used by the 1000x1000 time-series collection).

Every random draw is addressed by a *name*, ``(CORPUS, class, family, index, ...)``.
The name is hashed with BLAKE2b to a 64-bit integer that seeds a PCG64 generator.
Streams are keyed by name, not by draw order, so adding, removing or re-ordering families changes nobody else's
network, and network 3 of one family can be regenerated alone.
"""
from __future__ import annotations

import math
from hashlib import blake2b
from typing import Any

import numpy as np

from . import CORPUS


def seed_of(*parts: Any) -> int:
    return int.from_bytes(blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest(), "little")


def name_of(*parts: Any) -> str:
    return "/".join(map(str, parts))


def rng_for(*parts: Any) -> np.random.Generator:
    """A generator addressed by name under the corpus root."""
    return np.random.Generator(np.random.PCG64(seed_of(CORPUS, *parts)))


class Strat:
    """Stratified (Latin-hypercube) parameter draws for instance ``i`` of ``n`` in a family.

    ``draw(name, lo, hi)`` falls in bin ``perm[i]`` of ``n`` equal bins, jittered within the bin.
    The permutation is addressed by (family, name), so parameters are stratified independently.
    Use ``order="i"`` to make a parameter increase with the instance index (nice for a family's headline parameter:
    the instances then read as a sweep on the website).
    """

    def __init__(self, fam_name: str, i: int, n: int, rng: np.random.Generator):
        self.fam, self.i, self.n, self.rng = fam_name, i, n, rng

    def _bin(self, name: str, order: str | None) -> int:
        return self.i if order == "i" else int(rng_for(self.fam, "lhs", name).permutation(self.n)[self.i])

    def draw(self, name: str, lo: float, hi: float, log: bool = False, order: str | None = None) -> float:
        u = (self._bin(name, order) + self.rng.uniform()) / self.n
        if log:
            return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))
        return float(lo + u * (hi - lo))

    def choice(self, name: str, values, order: str | None = None):
        values = list(values)
        return values[int(self._bin(name, order) * len(values) / self.n)]

    def integer(self, name: str, lo: int, hi: int, order: str | None = None) -> int:
        """Inclusive integer range, stratified."""
        return int(min(hi, math.floor(self.draw(name, lo, hi + 1, order=order))))
