"""Export a built corpus as the data files of the static website (``python -m n1000.site``).

Writes under ``site/data/``: ``index.json`` (classes, families, cards), ``meta.json`` (one record per network), ``net/<id>.bin``
(edges, positions, node truth of one network, loaded on demand), ``thumb/<id>.webp`` and ``mat/<id>.webp`` (alpha masks that the page
tints with the class colour, so they work in light and dark), and ``embed.json`` (map coordinates and neighbours) if
``<corpus>/embed.json`` exists (written by scripts/diversity.py).
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import M, N
from .build import DATA, net_id
from .draw import flat, found_order, layout, neighbourhood_map, tied_rank
from .load import Corpus
from .registry import CLASSES, by_class, load_all

ROOT = Path(__file__).resolve().parents[2]
BLURBS = {
    "A": "Only the bare statistics are fixed: how many links each node has, who mixes with whom, how many triangles. Everything else is chance.",
    "B": "Nodes arrive one at a time and choose where to attach, copy a neighbour, or burn through the network like a fire.",
    "C": "Nodes have places, and links are short. The space may be flat, curved, crowded or hidden.",
    "D": "Perfect order, order with holes, and order with a few shortcuts that make a large world small.",
    "E": "Groups of nodes that link among themselves, avoid each other, overlap, or nest one inside another.",
    "F": "Built by repeating a rule, by arithmetic, or by symmetry, along with the most extreme shapes that 4000 links can make.",
    "G": "Links have a direction: water runs downhill, energy moves up the food chain, and a system steps from one state to the next.",
    "H": "What matters is how strong the links are, and where the strong ones sit. Some links are negative.",
    "I": "The odd ones out. These were not grown or wired by a rule but computed from data, such as a time series read as a landscape.",
    "J": "People choosing friends, leaving friends, sharing offices and catching the same bus.",
    "K": "Models of one kind of real network: food webs, brains, genes, proteins, airlines, software.",
    "L": "Other networks after something happened to them: links missed, nodes sampled, two networks merged.",
}


def raster(pos: np.ndarray, edges: np.ndarray, w: np.ndarray | None, size: int = 440, out: int = 220, pad: float = .04, fade_long: bool = False) -> np.ndarray:
    """Alpha image (uint8) of the drawing: overlapping lines add up and are then compressed, nodes are small dots."""
    from PIL import Image
    lo, hi = pos.min(0), pos.max(0)
    span = (hi - lo).max() or 1
    p = ((pos - (lo + hi) / 2) / span * (1 - 2 * pad) + .5) * size
    p[:, 1] = size - p[:, 1]
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    L = np.linalg.norm(a - b, axis=1)
    n = np.maximum(np.ceil(L).astype(int), 1)
    j = np.repeat(np.arange(len(a)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + .5) / n[j]
    q = a[j] + t[:, None] * (b[j] - a[j]) - .5
    s = np.ones(len(a)) if w is None else .15 + 1.6 * tied_rank(np.abs(w)) ** 2
    if fade_long:                                               # periodic lattices: links that wrap round would hide the rest
        s = s * np.clip(.2 * size / np.maximum(L, 1), .12, 1)
    img = np.zeros((size + 2, size + 2))
    i0 = np.clip(np.floor(q).astype(int), 0, size)
    f = q - i0
    for dx in (0, 1):
        for dy in (0, 1):
            np.add.at(img, (i0[:, 1] + dy, i0[:, 0] + dx), s[j] * np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1]))
    im = img[:size, :size]
    ink = im[im > 0]
    c = 1.1 / max(np.quantile(ink, .9), 1)                      # crowded drawings are thinned so that their texture survives
    alpha = 1 - np.exp(-np.maximum(c, .28) * im)
    yy, xx = np.mgrid[-4:5, -4:5]
    k = np.bincount(edges.ravel(), minlength=len(pos))
    r = 1.0 + 2.2 * np.sqrt(k / max(k.max(), 1))
    for u in range(len(pos)):
        cx, cy = p[u]
        ix, iy = int(cx), int(cy)
        if 4 <= ix < size - 5 and 4 <= iy < size - 5:
            dot = np.clip(r[u] + .5 - np.hypot(xx - (cx - ix), yy - (cy - iy)), 0, 1)
            z = alpha[iy - 4:iy + 5, ix - 4:ix + 5]
            np.maximum(z, dot * .95, out=z)
    return np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).resize((out, out), Image.LANCZOS))


def matrix_mask(net, out: int = 250) -> np.ndarray:
    A = net.matrix().toarray() != 0
    b = N // out
    return (np.clip(A.reshape(out, b, out, b).sum((1, 3)) / 3, 0, 1) ** .6 * 255).astype(np.uint8)


def save_mask(a: np.ndarray, path: Path):
    from PIL import Image
    im = Image.merge("LA", (Image.new("L", a.shape[::-1], 0), Image.fromarray(a))).convert("RGBA")
    im.save(path, "WEBP", quality=60, alpha_quality=70, method=4)


def quantise(xy: np.ndarray) -> np.ndarray:
    lo, hi = xy.min(0), xy.max(0)
    s = (hi - lo).max() or 1
    return np.rint(((xy - (lo + hi) / 2) / s + .5) * 65535).clip(0, 65535).astype("<u2")


def views(net, name: str, sha: str) -> dict:
    """Slow layouts and the found order, cached by the network's hash in data/layouts/."""
    f = DATA.parent / "layouts" / f"{sha}.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        o, how = found_order(net)
        np.savez_compressed(f, springs=layout(net, name).astype(np.float32), map=neighbourhood_map(net).astype(np.float32), order=o.astype(np.uint16), how=how)
    z = np.load(f)
    return {k: z[k] for k in z.files}


def best_view(net) -> str:
    """Neighbourhoods, except for perfectly even networks (nothing to separate) and those with long threads (t-SNE tears them)."""
    k = net.degrees()
    return "springs" if k.min() == k.max() or (k == 2).mean() > .25 else "map"


def pack(net, V: dict, path: Path):
    """[u32 header length][JSON header padded to 4 bytes][map xy][springs xy][found order][model xy][edges][weights][node attributes], little-endian."""
    h, parts = dict(m=net.m, directed=net.directed, how=str(V["how"]), best=best_view(net), buffers=[]), []

    def add(name, arr, **kw):
        h["buffers"].append(dict(name=name, type=arr.dtype.str[1:], len=int(arr.size), **kw))
        b = arr.tobytes()
        parts.append(b + b"\0" * (-len(b) % 4))

    add("map", quantise(V["map"]))
    add("springs", quantise(V["springs"]))
    add("order", V["order"].astype("<u2"))
    if net.pos is not None:
        add("pos", quantise(flat(np.asarray(net.pos, dtype=float))))
    add("edges", net.edges.astype("<u2"))
    if net.w is not None:
        add("w", net.w.astype("<f4"))
    for k, v in list(net.node.items())[:8]:
        v = np.asarray(v)
        if v.dtype.kind in "iub":
            add(k, v.astype("<i4"), node="int")
        elif v.dtype.kind == "f":
            add(k, v.astype("<f4"), node="float")
    js = json.dumps(h).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<I", len(js)) + js + b"".join(parts))


def _export(args):
    j, corpus, out = args
    C = _export.cache = getattr(_export, "cache", None) or Corpus(corpus)
    net, i = C[j], C.ids[j]
    V = views(net, i, C.meta[j]["sha256"])
    pack(net, V, out / "net" / f"{i}.bin")
    drawn = V[best_view(net)]
    k = net.degrees()
    save_mask(raster(flat(np.asarray(net.pos, dtype=float)) if net.pos is not None else drawn, net.edges, net.w, fade_long=net.pos is not None), out / "thumb" / f"{i}.webp")
    save_mask(matrix_mask(net), out / "mat" / f"{i}.webp")
    return i, np.bincount(np.minimum(k, 999)).tolist()


def headline(params: dict) -> list:
    """The few parameters worth showing on a tile: numbers first come first served, long texts dropped."""
    out = []
    for k, v in params.items():
        if v is None or isinstance(v, (list, dict)) or len(str(v)) > 60:
            continue
        out.append([k, v])
    return out[:3]


def export(corpus: Path = DATA, site: Path = ROOT / "site", workers: int = 8, pictures: bool = True):
    t0 = time.time()
    out = site / "data"
    for d in ("net", "thumb", "mat"):
        (out / d).mkdir(parents=True, exist_ok=True)
    load_all()
    cards = {f"{p.stem}.{k}": v for p in (ROOT / "docs" / "cards").glob("*.yaml") for k, v in yaml.safe_load(p.read_text()).items()}
    metas = json.loads((corpus / "metadata.json").read_text())
    hist_path = out / "degrees.json"
    if pictures:
        for v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = "1"
        keep = {m["id"] for m in metas}
        for d in ("net", "thumb", "mat"):
            for f in (out / d).iterdir():
                if f.stem not in keep:
                    f.unlink()
        with ProcessPoolExecutor(workers) as ex:
            hist = dict(ex.map(_export, [(j, corpus, out) for j in range(len(metas))], chunksize=8))
        hist_path.write_text(json.dumps(hist))
    have = {m["family"] for m in metas}
    classes = []
    for c, fams in by_class().items():
        fams = [f for f in fams if f.name in have]
        if fams:
            code, title, _ = CLASSES[c]
            classes.append(dict(letter=c, code=code, title=title, blurb=BLURBS[c], n=sum(m["cls"] == code for m in metas),
                                families=[dict(name=f.name, key=f.key, title=f.title, n=f.n, kind=f.kind, size=f.size, order=f.order, arrow=f.arrow,
                                               variant_of=f.variant_of, domain=f.domain, guarantees=list(f.guarantees), card=cards.get(f.name, {})) for f in fams]))
    (out / "index.json").write_text(json.dumps(dict(N=N, M=M, n=len(metas), classes=classes), ensure_ascii=False))
    rec = [dict(id=m["id"], cls=m["cls"], fam=m["family"], i=m["index"], kind=m["kind"], head=headline(m["params"]), params=m["params"], truth=m["truth"],
                seed=m["seed_name"], tags=[t for t, v in m["tags"].items() if v == "yes"],
                facts={k: m["facts"][k] for k in ("n_edges", "max_degree", "n_components", "giant_fraction", "transitivity", "reciprocity", "n_isolated") if k in m["facts"]})
           for m in metas]
    (out / "meta.json").write_text(json.dumps(rec, ensure_ascii=False))
    if (corpus / "embed.json").exists():
        (out / "embed.json").write_text((corpus / "embed.json").read_text())
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"site data for {len(metas)} networks, {size / 1e6:.0f} MB, {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    export(pictures="--no-pictures" not in sys.argv)
