# Class B: growing networks

98 networks in 20 families since round 2 (last section); the sections before it describe round 1, with 115.
All pass the core tests and `tests/test_B_growth.py`.

## Changes to the plan

| change | why |
|---|---|
| `shifted_linear` (7) dropped | Attachment proportional to degree plus a constant is Price's model with the directions removed: `k + s` with four links out of every node is `q + (4 + s)`. The design says that two models with the same ensemble are one family. `price` now sweeps the constant from 0.25 to 16 (exponents 2.06 to 6) and its card credits Dorogovtsev, Mendes and Samukhin. |
| `achlioptas` (3) dropped | The explosive transition happens below mean degree 2. At mean degree 8 nearly nothing is left of the rule: in 30 networks each, degree variance 7.1 against 8.0 for a random graph, no isolated nodes against 0.3, and assortativity, clustering and largest degree equal within the scatter. |
| `deactivation` (6) added | Klemm and Eguíluz (2002): four active nodes, one retires per step. It has exactly four links per node, and it gives a chain of overlapping cliques, which no other family here does. |
| `homophilic_pa` (5) added | Karimi et al. (2018): preferential attachment with two groups. It is the only growing family with a planted partition. |
| `node_deletion` 5 to 4 | Four deletion rates cover the range. |
| `accelerated` is directed (`D`) | The theory is about links received. |

This moves the class total from 86 undirected and 29 directed networks in the plan to 82 and 33.

## The seed

Nine linked nodes (36 links) plus 991 × 4 links give exactly 4000.
Five linked nodes would be closer to the usual start and give 3990.
Compared over 60 networks for attachment exponents 0, 0.5, 1 and 1.3:

- the largest degree changes by less than its scatter (for example 117 ± 15 against 112 ± 15 for proportional attachment);
- the summed degree of the nine largest hubs is 5 to 10 per cent higher with nine;
- the next twenty hubs and the share of nodes of lowest degree do not change.

So nine is used, and the cards say so.
For `copying`, `jackson_rogers` and `enhanced_redirection` every node must have four parents, so the seed is a circle of nine nodes that each point to the next four.
Where a rule condenses (little random copying, strong redirection), the hubs *are* the seed nodes; this would be true of any seed.
`deactivation` and `simplicial_growth` use the start of their papers (four and five linked nodes) and have 3990 links.

## Models with a random number of links

- `forest_fire`, `duplication_divergence`, `merging`: the parameter that sets density was found by bisection on the median number of links over 45 to 200 simulated networks, and is stored as a small table in the module. Each network is then redrawn until it is within 1 per cent of 4000. The tests check two of the tables (forest fire and duplication) against fresh simulations.
- `duplication_divergence` is not self-averaging: a few per cent of runs fall within 1 per cent of 4000, and those are kept. The networks are therefore conditioned on density, which matters more here than in any other family.
- `duplication_divergence`, symmetric version: for ancestor probabilities below 0.5 most runs leave 15 to 60 per cent of nodes outside the largest component, so the sweep starts at 0.55, and some draws were rejected by the 90 per cent rule. Marking the family `fragmented` would allow the lower range.
- `node_deletion`: the number of links per new node follows from the deletion rate; redrawn to within 1 per cent.
- `merging` without growth: a stationary process, stopped at the first time after burn-in at which it has exactly 4000 links.

## Departures from the papers

- Several papers have one link per new node (`nonlinear_pa`, `ageing`) or two; here there are four, to different targets.
- `enhanced_redirection`: the paper has one link per node, and a version with two. Four independent attempts per node, each with one of the target's four parents picked at random, is our extension. The published exponent is not claimed.
- `accelerated`: the paper does not say where links come from; here they come from the new node.
- `merging`: the paper gives neither the range of the number of new links nor the start of the growing version. With growth, we take the extra nodes to come on top of the regenerated one; the paper's wording leaves this open.
- `jackson_rogers`: some networks (four of seven at first, two of five now) use four strangers and four friends with linking probabilities that add up to 1, so that the ratio can be swept at a fixed mean of four links. The formulas were read in the 2005 working paper, not in the published article.
- `duplication_divergence`: two published versions in one family, marked by the parameter `both_lose`.

## Truth values that are ours

- `fitness`: the threshold (power 1) and the constant C for fitness density (λ+1)(1−η)^λ follow from the papers' general condition. C = 1.255 for uniform fitness is reproduced.
- `ageing`: the exponent is a numerical solution of the paper's equation for β, checked by evaluating their equation 10 directly in a second way (α = 0.4, 0.8, 0.9; agreement within 0.3 per cent). It reproduces the paper's expansion near α = 0. The paper's stated limit near α = 1, β ≈ 0.8065 (1 − α), does not follow from that equation: numerically and by hand we get β ≈ ln 2 · (1 − α). Simulated networks of 20,000 nodes at α = 0.9 agree with our mean degree profile within 10 per cent for all but the oldest tenth of nodes, where simulated degrees are higher than ours. At these sizes the slope itself does not settle the question. Only the network with α = 0.8 is near enough to be affected (we record 8.4).
- `deactivation`: the papers' 2 + a/m is the limit of large m. With four active nodes the exponent is 1 + (a+m)/(m+1), which we derived from the requirement that a node receives m links on average. Simulated distributions agree within 15 per cent. No exponent is recorded when some links are random.
- `homophilic_pa`: predicted exponents of the two groups are in `params`, as there is no truth name for them.

## Not verified

- The definitions for `copying` and `local_world` come from descriptions in other papers, because the originals were not accessible.
- The exponent recorded for `accelerated` cannot be seen at this size; the test checks the attachment rule by replaying the growth instead.
- `simplicial_growth` at β = 0.25 has no theory to test against; only the gluing rule is checked. The paper's own pictures use β = 0.1.
- The published exponent of `merging` (2.2 to 2.4) is only checked to lie between 2 and 2.9.

## Families that will be hard to tell apart

With thirteen simple statistics (degrees, clustering, cores, distances; directions ignored) the nearest neighbour of a network is in its own family 56 per cent of the time.

- `price`, `copying`, `jackson_rogers` with four strangers: same distribution of links received, by theory. They differ in shared targets and triangles.
- `barabasi_albert`, `random_walk_attachment` with four or more steps, `local_world` with 50, `nonlinear_pa` near 1, `holme_kim` at its lowest.
- `local_world` with 5 to 16, `nonlinear_pa` below 1, mild `ageing`, `uniform_attachment`.
- `nonlinear_pa` above 1.4, strong `enhanced_redirection`, `price` with the smallest constant.

Clearly separate: `ageing` above 1, `deactivation`, `duplication_divergence`, `forest_fire`, `merging`, `node_deletion`, `accelerated`, `simplicial_growth`, `holme_kim` above 0.3.

## Requests for the core

- Truth names for the exponents of two groups, if homophilic growth is kept.
- `docs/plan_families.psv` and the table in the design still list the dropped families; `docs/diversity.md` should record the changes.

## Round 2: from 115 to 98 networks

Seventeen networks moved to other classes, because many relatives of preferential attachment cannot be told apart (`docs/diversity.md`).
The sweeps were spread again over what is left, not cut at one end.

| family | was | now | parameter values |
|---|---|---|---|
| `price` | 8 | 7 | same range, 0.25 to 16 |
| `nonlinear_pa` | 9 | 7 | 0.2, 0.6, 1.15, 1.3, 1.45, 1.6, 2 |
| `holme_kim` | 7 | 5 | 0.3, 0.5, 0.7, 0.85, 1 |
| `copying` | 7 | 5 | 0.05, 0.15, 0.3, 0.5, 0.8 |
| `jackson_rogers` | 7 | 5 | the two mixtures at equal ratio with four strangers were dropped |
| `fitness` | 6 | 4 | 0, 1.5, 3, 8 |
| `enhanced_redirection` | 5 | 4 | 0.3, 0.6, 0.9, 1.5 |
| `homophilic_pa` | 5 | 4 | homophily 0.05 and 0.95, each with a minority of 20 and of 50 per cent |
| `random_walk_attachment` | 5 | 3 | 1, 2, 3 steps |
| `local_world` | 4 | 2 | 5 and 50 nodes |

The quotas asked for add up to 99, not 98.
The seventeenth network was taken from `price`, which was not on the list, because it has the most look-alikes among the families that were to stay as they were.
To give it back, one network has to go elsewhere.

The class now has 70 undirected and 28 directed networks.

Spreading the sweeps does not remove the overlap: with the same thirteen statistics as before, 52 per cent of networks have their nearest neighbour in their own family (56 before).
`local_world` in particular now has only its two ends, which resemble uniform and preferential attachment.

`simplicial_growth` with flavour −1 and β = 0 is the random three-dimensional Apollonian network, so its card says so.
Both start from five linked nodes with five empty tetrahedra, the outside being one of them, and fill a random empty one at each step.
It equals `F.apollonian` in the limit of a small filling share q; at β = 0.25 the choice depends on node energies and the two differ.
