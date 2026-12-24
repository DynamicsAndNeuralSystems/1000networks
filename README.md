# 1000 networks

*A 1000 × 1000-node network collection.*

A thousand synthetic networks, each with 1000 nodes and 4000 links, from 173 families of generating model, with ground truth.
Size and density are the same everywhere, so the only thing that differs between two networks is how they are wired.
Stacked, the adjacency matrices are a 1000×1000×1000 array.

It is a companion to the [1000×1000 collection](https://dynamicsandneuralsystems.github.io/1000x1000/) of time series.

**Website:** https://dynamicsandneuralsystems.github.io/1000networks/

**Status: draft.**
Networks, families and names may still change, and there is no data release or DOI yet.
Some model definitions have been checked only against summaries or later papers; `docs/notes/` says which.

## Use

```bash
uv venv --python 3.12 ~/.venvs/n1000
uv pip install --python ~/.venvs/n1000/bin/python -e ".[site,dev]"
n1000 manifest                 # classes, families, quotas
n1000 build --workers 10       # makes data/corpus from names alone, in a few minutes
n1000 verify                   # makes everything again and compares SHA-256 hashes
pytest -n 6                    # contract, gates, and the defining property of every family
```

```python
from n1000 import load
C = load()
net = C["N1000_GROW_barabasi_albert_00"]
net.to_nx()                    # networkx graph
net.truth, net.node            # what the model fixes, for the network and for its nodes
C.array()                      # the literal 1000 x 1000 x 1000 boolean array (1 GB)
load(shuffle=True)             # nodes relabelled, for methods that must not see the generator's order
```

## Reproducibility

Every network is a function of its name.
`rng_for(class, family, index)` hashes the name with BLAKE2b and seeds a PCG64 generator, so one network can be made again without the others.
A network that fails a quality gate is drawn again under a name ending in `retry`, and the reason is recorded.
Hashes have been checked on one machine only.

## Website

```bash
python -m n1000.site                          # data and pictures into site/data (slow layouts are cached in data/layouts)
python -m http.server 8791 -d site
```

## Checks

```bash
python scripts/audit.py          # generators against igraph, networkx and brute force
python scripts/check_refs.py     # every DOI against the citation
python scripts/diversity.py      # near-duplicates and map coordinates; needs a feature table that is not public yet
```

## Where things are

| | |
|---|---|
| `src/n1000/rng.py`, `net.py`, `registry.py` | seed contract, network container, family registry |
| `src/n1000/families/` | one module per class |
| `src/n1000/qc.py`, `build.py`, `load.py` | gates, building and hashing, reading |
| `src/n1000/draw.py`, `site.py`, `site/` | layouts and matrix orders, export, the website |
| `docs/design.md` | what was decided and why |
| `docs/cards/` | the description of each family, with references |
| `docs/notes/` | what was changed, dropped or could not be verified, class by class |
| `docs/diversity.md` | what the features say about duplicates and gaps |

## Licence and credits

Code: MIT (see `LICENSE`).
The networks will be released under CC BY 4.0.

Developed by [Ben Fulcher](http://www.benfulcher.com/), [Dynamics and Neural Systems Group](https://dynamicsandneuralsystems.github.io/), School of Physics, The University of Sydney.
The generator code, the website and much of the documentation were written with Claude Code (Anthropic) under the author's direction.
