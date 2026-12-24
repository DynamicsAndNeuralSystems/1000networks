# 1000 networks: design

A thousand synthetic networks, each with exactly 1000 nodes and 4000 links, from 150 generating mechanisms, with ground truth.
Size and density are the same everywhere, so the only thing that differs between two networks is how they are wired.
It is the network counterpart of the [1000×1000 collection](https://dynamicsandneuralsystems.github.io/1000x1000/) of time series: stacked, the adjacency matrices are a 1000×1000×1000 array.

The registry (`src/n1000/families/`) is the single source of truth for what is in the corpus; `n1000 manifest` prints it.
This document gives the reasons.
The starting list, before any network was built, is frozen in `docs/plan_families.psv`; `docs/diversity.md` and `docs/notes/` record what changed and why.

## 1. What it is for

| use | what it decides |
|---|---|
| Seeing the space of network models at once | one size and one density, so every difference is a difference of wiring |
| Testing network statistics and algorithms against known answers | ground truth from the model, never measured from the instance |
| Teaching: what does a trophically coherent flow look like beside a random acyclic graph? | a plain-language card per family, with equations and references |
| A reference cloud to place real networks in | feature values for every network |

Families are matched for size and density but not for degree distribution or clustering, so simple statistics will still separate many of them.

## 2. Are there enough models?

Yes.
The collection has 173 families in 12 classes, even after leaving out everything that cannot have 4000 links.
Of these, 23 are marked `variant_of` another family: the same mechanism with a different ingredient, such as a configuration model with lognormal instead of power-law degrees.
That leaves 150 distinct mechanisms as published.
Fewer than that can be told apart at this size: see `docs/diversity.md`.
The first list, without the density constraint, had 178 families.

Rules used for the count:

- Two models that differ only in a parameter value are one family with a parameter range.
- Two models with the same ensemble are one family, whatever the literature calls them. G(n,p) and G(n,m) are one family. Random redirection with constant probability is left out because it is exactly shifted-linear preferential attachment; the *enhanced* version, which is different, is in.
- A model that is a special case of another but is famous in its own right, or looks quite different, is kept and marked as a variant.
- Models that generate a network directly come first. Networks computed from time series (visibility graphs, recurrence networks, correlation networks) are a miscellaneous class of 24, by choice. A process whose own output is a network, such as a percolation cluster or a chain of states, counts as a direct model.
- The count is of mechanisms as published, not of outcomes. Whether two mechanisms can be told apart at N = 1000 is a separate, measured question (section 8).

| class | networks | families | what it covers |
|---|---|---|---|
| A Random graphs with given statistics | 82 | 16 | only what the ensemble fixes: degrees, mixing, triangles |
| B Growing networks | 98 | 20 | nodes arrive one at a time: attachment, copying, duplication, fire, deletion |
| C Spatial and geometric | 114 | 21 | proximity, hidden hyperbolic space, packings, cheap layouts |
| D Lattices and small worlds | 82 | 13 | order, order with shortcuts, order with holes |
| E Communities and blocks | 114 | 17 | planted groups of every kind |
| F Hierarchical, fractal, algebraic | 89 | 15 | recursion, number theory, groups, extreme shapes |
| G Directed: flows, hierarchies, state spaces | 120 | 18 | where direction is the point, including systems stepping between states |
| H Weighted and signed | 82 | 15 | where the weights sit is the point |
| I Miscellaneous: made from data | 24 | 8 | a small group: time series, recordings and catalogues turned into networks |
| J Social and adaptive | 65 | 9 | choice, homophily, contact |
| K Biological, ecological, engineered | 90 | 15 | models devised for one kind of real network |
| L Perturbed, sampled, composite | 40 | 6 | what measurement and mixing do to the others |

## 3. Exactly 1000 nodes and 4000 links

**Density.**
Density is held fixed so that topology is what distinguishes the networks; a later collection may let it vary.
So every network has 4000 links: undirected links, or arcs if it is directed.
Exactly 4000 where the model can be steered there, and within 1% otherwise; the build rejects anything outside 3960 to 4040.

Why 4000, a mean degree of 8 and four links per node:

- Random geometric networks in the plane fall apart below a mean degree of about 4.5, and random graphs below about 4 leave many nodes isolated; at 8 nearly every model is connected.
- It is sparse, so chance triangles are rare (clustering of 0.008).
- Community structure can be placed on both sides of the detectability limit.
- Many regular structures have exactly eight neighbours: the four-dimensional cubic lattice, the body-centred cubic lattice, king's and knight's moves on a board. Gabriel graphs have mean degree 2^d in d dimensions, which is 8 in three.

How a model is brought to 4000 links, in order of preference:

1. A parameter that only sets density (a radius, a threshold, a number of links per new node) is solved for.
2. Independent-edge models are conditioned on their number of links, which leaves the relative probabilities unchanged.
3. The model is drawn repeatedly until the count is right.

Links are never added or removed afterwards, and a model is not bent out of shape to fit.
What cannot have 4000 links is left out and kept for the future set: trees (999 links), planar networks (at most 2994), and so river networks, street and power grids, leaf veins, foams, Delaunay triangulations, Archimedean and hyperbolic lattices, and complete tournaments.

**Nodes.**
Every family declares one of four size rules.

| rule | meaning | examples |
|---|---|---|
| `native` | the model takes N as a parameter | block models |
| `stop` | the process runs until it has exactly 1000 nodes | growth models |
| `factor` | dimensions or group sizes multiply or add up to 1000 | 5×5×5×8 lattice, 25×40 grid |
| `trim` | a natural size above 1000 is cut back by the rule stated in the card; the natural size is recorded | Kronecker (1024) |

Nothing is ever padded: no dummy node, no link added to connect a component.

## 4. Kinds, connectivity, order

**Kinds.**
A network is directed or weighted only when the model makes it so; weights are never sprinkled on afterwards.
There are 605 undirected binary, 200 directed, 129 weighted and 66 directed weighted networks.

**Connectivity.**
Networks stay as the model makes them.
At least 90 per cent of nodes must be in the largest component, except in families marked `fragmented`, where falling apart is the point.
Isolated nodes are kept and counted.

**Simple graphs.**
No self-loops and no repeated links.
Where a model naturally makes them they are merged, and the card says so.

**Node order.**
Networks are stored in the generator's natural order (age, block, lattice scan, degree), which is what makes the adjacency matrices worth looking at.
That order gives the answer away, so `load(shuffle=True)` relabels the nodes with a permutation derived from the network's name.
Any method that could see node order must be tested on the shuffled version.

## 5. Ground truth

Three things are kept strictly apart.

- **Truth**: what the model guarantees or theory predicts (degree exponent, fractal dimension, planted partition, expected clustering). Never measured from the instance.
- **Facts**: what is measured on the built network (edges, components, transitivity, whether it is a tree).
- **Guarantees**: properties the model promises (acyclic, regular, bipartite, triangle-free, balanced). The build measures each one on every network and rejects the network if it fails.

Node-level truth is stored where it exists: block, position, fitness, age, trophic level, hidden variable.

## 6. What a thousand nodes hide

- **Power laws.** With exponent γ and minimum degree m the largest degree is about m·N^(1/(γ−1)): 1000 for γ = 2, 32m for γ = 3, 10m for γ = 4. There is at most a decade and a half of tail, so γ = 2.9 and γ = 3.1 cannot be separated and a power law can hardly be told from a lognormal. Families with a tail exponent spread it over 2.1 to 3.6, in steps wide enough to see, and `degree_exponent` is documented as the exponent of the ensemble.
- **Phase transitions.** They are smeared over a window of width N^(-1/3) or so, about 10 per cent here. Families with a transition place instances clearly on each side and one near it, and record the distance to the critical value.
- **Community detectability.** For q equal groups with link probabilities c_in/N inside and c_out/N between, and mean degree c = 8, efficient detection fails when |c_in − c_out| < q√c. Block models span both sides and record the ratio |c_in − c_out| / (q√c) as `detectability`. Below 1, no known efficient method finds the planted groups, and for two groups it has been proved that nothing can.
- **Fixed density.** Holding the mean degree at 8 ties other quantities to the parameter being swept: a heavier degree tail must come with a lower smallest degree, and larger groups with a lower internal density. Cards say where this matters.
- **Dimension.** A d-dimensional network of 1000 nodes has side 1000^(1/d): 10 in three dimensions, 3 in six. Above about four dimensions geometry is mostly boundary.
- **Small worlds.** The interesting range of rewiring starts at about one shortcut per network, p ~ 1/(Nk), so p is drawn on a log scale from there.
- **Triangles by chance.** Random graphs have clustering of about 0.008 here, and more if degrees are broad; a clustering claim needs to clear that.

Each card has a `finite_size` line saying what cannot be seen at this size.

## 7. Reproducibility

The corpus is a pure function of names, as in the time-series collection.
Every network is generated from `rng_for(class, family, index)`: BLAKE2b of the name seeds a PCG64 stream.
Parameters are stratified, with the strata assigned by name.
A network that fails a gate is regenerated under `(..., "retry", k)`, and the attempt and reasons are recorded.
`manifest.json` holds a SHA-256 per network over the sorted edge list and the weights rounded to 9 significant digits; `n1000 verify` regenerates and compares.

The hashes have been checked on one machine only.
Integer models should match anywhere; models that threshold floating-point results (correlations, ordinary differential equations) could differ on another platform in rare ties.

## 8. Diversity check

1. Compute a large set of interpretable network features for all 1000 networks and rank-normalise them. Use the features that apply to every kind, and leave out those that only count nodes and links, so that the last 1% of density cannot be used.
2. For each network find its nearest neighbours. Pairs closer than typical same-family pairs are near-duplicates, and are looked at.
3. Ask whether each pair of families can be told apart, by leave-one-out nearest-neighbour classification. Families that cannot be are listed as such, merged, or have their ranges moved.
4. Look for gaps: parts of the feature space that real networks or theory say exist and that nothing in the corpus reaches.
5. Move quotas on that evidence. Every change is recorded in `docs/diversity.md`.

## 9. Files and size

| file | content |
|---|---|
| `networks.npz` | all edge lists end to end (`edges`, uint16), `offsets`, `weights`, `ids`, `directed`, `weighted` |
| `nodes.npz` | node-level truth, `<id>/<name>` |
| `metadata.json`, `metadata.csv` | parameters, truth, facts, tags, seeds |
| `manifest.json` | SHA-256 per network, library versions |

`n1000.load().array()` gives the literal 1000×1000×1000 boolean array.
The edge lists come to about 16 MB before compression, against 1 GB for the array.

## 10. Website

A sibling of the time-series site: same type, same class colours by the same formula, class pages, pop-up card, map, quiz, search, light and dark.

**A garden instead of a zoo.**
The time-series site gives each class an animal.
Networks branch, root and spread, so here each class has a plant, drawn as a small network, with one line that says why.

| class | plant | why |
|---|---|---|
| Random graphs | dandelion | its seeds land anywhere |
| Growing | ivy | new leaves come out where there are leaves already |
| Spatial | water lily | a frog can reach the next pad, but not cross the pond in one jump |
| Lattices | pineapple | every eye has its place |
| Communities | grape | close within the bunch, apart from the next one |
| Hierarchical | fern | each frond is a small fern |
| Directed | Venus flytrap | easy to get in, no way back |
| Weighted | pumpkin | some weigh more than the rest of the patch |
| Miscellaneous, from data | sunflower | it follows something else all day, and its face records where that went |
| Social | clover | never found alone |
| Biological and engineered | mushroom | the network is underground |
| Composite | bouquet | cut from other plants and tied together |

**Drawing 4000 links.**
A thousand nodes and 4000 links in one picture is a hairball for most models, so there are several ways in.

- *Positions*: the model's own coordinates, where it has them. Links that wrap round a periodic box are hidden.
- *Neighbourhoods* (the default): t-SNE on distances between short random walks. Of four methods compared on 14 networks it was the one that separated groups, rings and hubs. Its distances between clusters mean little.
- *Springs*: a force layout started from classical scaling of path lengths. Better for perfectly regular networks.
- *Close-up*: a walker wanders along links, and the 60 nodes nearest to it by random walk are drawn around it, with an inset showing where it is.

**The matrix** is shown in the model's own order, shuffled, or sorted.
Sorting uses the wiring alone: six orderings compete, and the one that packs the links into the fewest cells wins.
A tap zooms in to a 100×100 window.
Weights are shaded and negative links are red.

**The front page** has networks drifting past, each with its whole drawing and a walking close-up; matrices are left to the other pages.
**The cube** stacks all the matrices as slices of a 1000×1000×1000 block.

Layouts and orders are computed once, offline, and cached by the network's hash.
Sound is left for later: the walker, heard as pitch, is the obvious candidate.

## 11. How it was checked

- **By the authors of each class**: a test of the defining property of every family, over 500 tests in all.
- **Independently**: `scripts/audit.py` compares about half of the families with other implementations (igraph, networkx) or with the model's rule worked out again from stored positions, labels and parameters. It shares no code with the generators.
- **References**: every DOI was looked up and its registered author, year and title compared with the citation.
- **By eye**: a drawing or matrix of every family.

Many definitions were read through summaries or later papers, not in the originals, and some constants come from memory.
`docs/notes/` says which, family by family.
Those cards should be read by someone who knows the models before a release.

## 12. Open questions

- Whether the order-revealing storage (section 4) is right, or shuffled should be the default.
- Whether real networks should be overlaid on the map.
- What a later collection with free density should hold: trees, planar networks and lattices only, or also density sweeps of the families here.
