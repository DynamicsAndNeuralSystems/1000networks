"""The family registry: the single source of truth for what is in the corpus.

A *family* is one generating mechanism with a parameter prior and a fixed quota ``n``.
``@family(...)`` registers ``gen(i, rng, S) -> Net``: ``i`` is the instance index, ``rng`` its named generator and
``S`` its stratified parameter draws (``rng.Strat``).
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

CLASSES = {  # letter: (code shown to people, title, networks)
    "A": ("RAND", "Random graphs with given statistics", 82),
    "B": ("GROW", "Growing networks", 98),
    "C": ("GEOM", "Spatial and geometric networks", 114),
    "D": ("LATT", "Lattices and small worlds", 82),
    "E": ("COMM", "Communities and blocks", 114),
    "F": ("HIER", "Hierarchical, fractal and algebraic networks", 89),
    "G": ("FLOW", "Directed networks: flows, hierarchies and state spaces", 120),
    "H": ("WGHT", "Weighted and signed networks", 82),
    "I": ("MISC", "Miscellaneous: networks made from data", 24),
    "J": ("SOC", "Social and adaptive networks", 65),
    "K": ("NAT", "Biological, ecological and engineered networks", 90),
    "L": ("COMP", "Perturbed, sampled and composite networks", 40),
}

KINDS = {  # kind: (directed, weighted)
    "U": (False, False), "D": (True, False), "W": (False, True), "DW": (True, True),
}

SIZE_RULES = {
    "native": "the model takes the number of nodes as a parameter",
    "stop": "the process runs until it has exactly 1000 nodes",
    "factor": "dimensions or group sizes are chosen so that they multiply or add up to 1000",
    "trim": "a natural size above 1000 is cut back by the stated rule; the natural size is recorded",
}

# What each node index means. Networks are stored in this natural order; ``load(..., shuffle=True)`` hides it.
ORDERS = ("none", "age", "block", "position", "level", "degree", "state", "time", "parent")

# Declared properties of the mechanism (yes / no / partly). Anything measurable is measured instead (see qc.facts).
TAG_NAMES = ("growing", "spatial", "communities", "core_periphery", "hierarchical", "heavy_tailed", "clustered",
             "small_world", "fractal", "deterministic", "adaptive", "from_dynamics", "null_model")
TAG_VALUES = ("yes", "partly", "no")
DOMAINS = ("abstract", "social", "biology", "neuroscience", "ecology", "technology", "transport", "physics", "geoscience", "information", "economics")

# Properties the model guarantees: the build measures each one and fails the network if it does not hold.
GUARANTEES = ("connected", "bipartite", "regular", "acyclic", "triangle_free", "balanced", "vertex_transitive")
# vertex_transitive is not tested exactly: the gate checks that every node has the same degree and number of triangles.

TRUTH_NAMES = (  # numeric ground truth, from theory or by construction (never measured from the instance)
    "degree_exponent", "degree_exponent_in", "degree_exponent_out", "stretching_exponent", "expected_mean_degree", "expected_clustering",
    "expected_reciprocity", "expected_assortativity", "dimension", "fractal_dimension", "walk_dimension", "spectral_dimension",
    "curvature", "temperature", "n_blocks", "mixing", "detectability", "n_levels", "diameter", "girth", "spectral_gap",
    "critical_value", "distance_to_criticality", "n_natural", "holes", "weight_exponent", "strength_degree_exponent",
    "expected_modularity", "hurst", "lyapunov", "frustration", "n_components", "branching_number", "trophic_coherence",
)


@dataclass
class Family:
    cls: str
    key: str
    title: str
    n: int
    kind: str
    gen: Callable
    size: str = "native"
    order: str = "none"
    tags: dict = field(default_factory=dict)
    guarantees: tuple = ()
    domain: str = "abstract"
    variant_of: str | None = None
    fragmented: bool = False   # True if a giant component below 90% of nodes is part of the model
    arrow: str = ""            # directed kinds: what u -> v means
    doc: str = ""
    rank: int = 0

    @property
    def name(self) -> str:
        return f"{self.cls}.{self.key}"

    @property
    def directed(self) -> bool:
        return KINDS[self.kind][0]

    @property
    def weighted(self) -> bool:
        return KINDS[self.kind][1]


FAMILIES: dict[str, Family] = {}


def family(cls: str, key: str, title: str, n: int, kind: str = "U", **kw):
    """Register a generator. Keyword arguments are the fields of ``Family``."""
    assert cls in CLASSES and kind in KINDS, (cls, key, kind)
    fam = Family(cls=cls, key=key, title=title, n=n, kind=kind, gen=None, **kw)
    assert fam.size in SIZE_RULES and fam.order in ORDERS and fam.domain in DOMAINS, (fam.name, fam.size, fam.order, fam.domain)
    assert set(fam.tags) <= set(TAG_NAMES) and set(fam.tags.values()) <= set(TAG_VALUES), (fam.name, fam.tags)
    assert set(fam.guarantees) <= set(GUARANTEES), (fam.name, fam.guarantees)
    assert not fam.directed or fam.arrow, f"{fam.name}: say what an arrow means"

    def deco(fn):
        assert fam.name not in FAMILIES, f"duplicate family {fam.name}"
        fam.gen, fam.doc, fam.rank = fn, (fn.__doc__ or "").strip(), len(FAMILIES)
        FAMILIES[fam.name] = fam
        return fn
    return deco


def load_all(only: str | None = None) -> dict[str, Family]:
    """Import the family modules (registration is a side effect). ``only``: class letters, e.g. "AC"."""
    from . import families
    for m in sorted(pkgutil.iter_modules(families.__path__), key=lambda m: m.name):
        if m.name.startswith("_") or (only and m.name[0] not in only):
            continue
        importlib.import_module(f"{families.__name__}.{m.name}")
    return FAMILIES


def by_class() -> dict[str, list[Family]]:
    out = {c: [] for c in CLASSES}
    for f in FAMILIES.values():
        out[f.cls].append(f)
    return out
