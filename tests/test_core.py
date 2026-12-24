"""Checks that apply to every family: the contract, determinism, quotas and cards."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from n1000 import N, Net
from n1000.build import generate
from n1000.qc import facts, gate
from n1000.registry import CLASSES, FAMILIES, Family, by_class, load_all

load_all()
ROOT = Path(__file__).resolve().parents[1]
CARDS = {f"{p.stem}.{k}": v for p in (ROOT / "docs/cards").glob("*.yaml") for k, v in (yaml.safe_load(p.read_text()) or {}).items()}
NAMES = sorted(FAMILIES)


@pytest.mark.parametrize("name", NAMES)
def test_contract_and_determinism(name):
    """First and last instance: pass the gates, regenerate bit for bit, and have exactly N nodes and node truth of length N."""
    fam = FAMILIES[name]
    for i in {0, fam.n - 1}:
        net, meta = generate(fam, i)
        again, meta2 = generate(fam, i)
        assert meta["sha256"] == meta2["sha256"]
        assert net.matrix().shape == (N, N)
        assert all(np.shape(v) == (N,) for v in net.node.values())
        json.dumps(meta)


@pytest.mark.parametrize("name", NAMES)
def test_card(name):
    c = CARDS[name]
    for field in ("description", "equations", "where", "simulation", "look_for", "finite_size", "references"):
        assert field in c, field
    assert c["description"].strip() and c["simulation"].strip() and c["look_for"].strip()
    assert c["references"] and all(r.get("cite") and (r.get("doi") or r.get("isbn") or r.get("no_doi")) for r in c["references"])


@pytest.mark.parametrize("cls", [c for c in CLASSES if by_class()[c]])
def test_class_quota(cls):
    assert sum(f.n for f in by_class()[cls]) == CLASSES[cls][2]


def test_variants_point_to_families():
    built = {f.cls for f in FAMILIES.values()}
    for f in FAMILIES.values():
        assert f.variant_of is None or f.variant_of in FAMILIES or f.variant_of[0] not in built, f.name


def _fam(**kw):
    return Family("A", "x", "x", 1, "U", None, **{"fragmented": True, **kw})


RING = np.concatenate([np.stack([np.arange(N), (np.arange(N) + s) % N], 1) for s in (1, 3, 5, 7)])     # 8-regular, bipartite


@pytest.mark.parametrize("edges, kw, why", [
    (np.r_[RING[1:], [[0, 0]]], {}, "self-loop"),
    (np.r_[RING[1:], RING[1:2, ::-1]], {}, "repeated"),
    (np.r_[RING[1:], [[0, N]]], {}, "outside"),
    (RING[:3900], {}, "links, not"),
    (np.r_[RING[1:], [[0, 2]]], dict(guarantees=("triangle_free",)), "guarantee"),
    (RING, dict(size="trim"), "n_natural"),
])
def test_gate_rejects(edges, kw, why):
    f = facts(Net(edges)) if edges.max() < N else None
    assert why in gate(_fam(**kw), Net(edges), f)


def test_gate_accepts_and_measures():
    assert gate(_fam(guarantees=("regular", "connected", "bipartite", "triangle_free", "vertex_transitive")), Net(RING)) is None
    assert "bipartite" in gate(_fam(guarantees=("bipartite",)), Net(np.r_[RING[1:], [[0, 2]]]))
    half = np.array([(a, a + s) for a in range(498) for s in range(1, 9) if a + s < 498])
    assert "largest component" in gate(_fam(fragmented=False), Net(np.r_[half, half + 498][:4000]))
    f = facts(Net(RING))
    assert f["n_components"] == 1 and f["regular"] and f["mean_degree"] == 8


def test_balance_check():
    s = np.where(np.arange(N) < 400, 1, -1)
    w = (s[RING[:, 0]] * s[RING[:, 1]]).astype(float)
    fam = Family("H", "x", "x", 1, "W", None, guarantees=("balanced",))
    assert gate(fam, Net(RING, w)) is None
    w[0] *= -1
    assert "balanced" in gate(fam, Net(RING, w))


def test_save_load_roundtrip(tmp_path):
    from n1000 import load
    from n1000.build import save
    nets = [generate(FAMILIES[k], 0) for k in ("A.gnp", "A.directed_config", "A.fitness_threshold")]
    save(tmp_path, nets)
    C = load(tmp_path)
    for j, (net, meta) in enumerate(nets):
        assert C[j].sha() == meta["sha256"]
        assert set(C[meta["id"]].node) == set(net.node)
    S = load(tmp_path, shuffle=True)
    assert S[2].sha() != nets[2][1]["sha256"]
    x, k = S[2].node["fitness"], S[2].degrees()                       # node truth must move with the nodes
    assert (np.diff(k[np.argsort(x)]) >= 0).all()
    X = C.array()
    assert X.shape == (3, N, N) and (X[0] == X[0].T).all() and X.sum((1, 2)).tolist() == [2 * nets[0][0].m, nets[1][0].m, 2 * nets[2][0].m]
