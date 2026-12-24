# Notes on class H, weighted and signed networks

82 networks, 15 families: the 11 of the plan, `signed_factions`, and the three of round 3.
Every network has exactly 4000 links.

## Changes to the plan

- **Added `signed_factions` (3 networks)**: three or more mutually hostile camps (Davis 1967), a famous weaker form of balance that is not balanced in the two-camp sense.
- To make room, `signed_balanced` went from 7 to 5 and `weighted_config` from 5 to 4.

| family | networks |
|---|---|
| strength_degree | 7 |
| bbv | 6 |
| weak_ties | 7 |
| distance_weights | 6 |
| hidden_groups | 8 |
| random_weights | 6 |
| weighted_config | 4 |
| embedded_backbone | 6 |
| traffic | 6 |
| signed_balanced | 5 |
| signed_factions | 3 |
| signed_frustrated | 5 |
| hollywood | 5 |
| balance_dynamics | 4 |
| adaptive_transport | 4 |

## Built, and how it departs from the papers

- **`bbv`**: the published rule. The strength–degree relation and the growth of weights with age agree with theory. The tail exponents themselves were not measured, since a network of this size cannot show them.
- **`weak_ties`**: the published model and rates. All searches in a step use the network as it stood at the start of the step; I read the paper through a machine summary of its arXiv version and could not settle whether its updates are simultaneous. Links and total weight agree within 12 per cent with a plain one-node-at-a-time version. The run is 12 lifetimes (the paper says 10 to 20 suffice). `p_link` is a table tuned by trial for mean degree 8.
- **`weighted_config`**: a faithful solution was within reach. The 2000 equations converge to a relative error of 1e-8 in one or two seconds.
- **`random_weights`**: Garlaschelli's model itself is not used, because at this density 99 per cent of its weights would be 1. The family is independent weights from several laws.
- **`distance_weights`**: the plan's reference (Bradde et al. 2010) concerns spatial networks in general, so it was replaced by the cortical distance rule and a review. Separate decay lengths for links and weights are our addition. `K.cortex_distance_rule` is the published model.
- **`embedded_backbone`**: the reference gives a filter, not a generator; the construction is ours. For the core and the stars the bare links already show the pattern.
- **`strength_degree`**: the reference reports a relation in data; the generator is ours.
- **`traffic`**: the paper is about load on nodes; the weights are the load on links.
- **`signed_frustrated`**: on a four-dimensional lattice, because the published three-dimensional one has six neighbours. One network of the five is a balanced network with 10 per cent of signs broken, hidden by relabelling.

## Detectability with weights

`hidden_groups` records `detectability` in an extended sense: the square root of the branching number times the average squared second eigenvalue of the group-to-group chain across a link.
It reduces to the design's formula for unweighted groups and to the threshold of Lelarge, Massoulié and Xu for two groups.
Using it for three or more groups, and for random regular networks (branching number 7 instead of 8), is our extension.
One network is below 1 (0.81).
For four two-group networks a spectral test was run: it finds the groups at the three above the threshold and not at 0.81.

## Frustration

`frustration` is recorded as 0 for `signed_balanced`.
It is not recorded for `signed_factions` or `signed_frustrated`, where it would have to be found by optimisation.

## Expected to be hard to tell apart at N = 1000

- On bare links alone, `random_weights`, most of `hidden_groups`, the first three `distance_weights`, the random-link signed networks and `A.gnp` are the same by design.
- `hidden_groups` 0 (below threshold) from `random_weights` with lognormal weights, even with weights.
- `strength_degree` with a power near 0.5 from `weighted_config` 0 and `bbv` with weak reinforcement.

## Speed

`weak_ties` takes about 4 to 7 s per network; `adaptive_transport` 2 to 10 s (the machine was busy when this was timed, and the third network took up to 23 s); everything else is under 3 s.

## Core changes wanted

- An edge-level truth array (for example, which arcs belong to the backbone). At present only the backbone's in- and out-degree of each node are stored.
- `signed_frustrated` has size rule `native`, although three of its networks have lattice dimensions that multiply to 1000; size rules are per family.

## How the papers were checked

The arXiv versions of the papers behind `bbv`, `weak_ties`, `weighted_config` and the labelled block model were read through a web tool that answers questions about a page, not line by line.
The other definitions (weights and degrees, structural balance, factions, spin glasses, the static model, the backbone filter, the cortical distance rule) are from general knowledge and were not compared with the original texts.

## Round 2

`hidden_groups` went from 9 to 8 after the diversity check.
The network with four groups at a detectability of 0.84 was dropped.
It was one of two below the threshold, and the other (two groups, 0.81) is the case for which impossibility is proved.
The other eight keep their settings, but those after the dropped one have new indices and so new random draws.

## Round 3

Three families of direct generative models, 13 networks.

**`hollywood` (5).**
The link count is the stopping rule (the 4000th distinct pair) and the node count is a condition (exactly 1000 seen by then).
Stopping at the 1000th node instead would leave the number of links scattered by several per cent, and most runs would fail the 1 per cent rule.
The feasible range of the discount is about 0 to 0.55: at 0.6 the fewest nodes found for any concentration tried was about 1400, and for negative values under 2 per cent of weights exceed 1.
The largest degree is 389 at discount 0.52 and 118 at 0; it is not monotone between, because hubs depend on early luck.
The strength exponent 1 + discount is in `params`, not in truth, because the truth name `degree_exponent` would be read as the number of distinct neighbours.
The mean number of nodes seen, and seen once, agree with the exact formulas of the urn within 3 per cent.

**`balance_dynamics` (4).**
The paper uses a complete graph; this is a sparse geometric network, and the paper's results do not carry over.
The code reproduces the published stationary share of friends on a complete graph of 45 nodes within 0.02.
The third network is stuck in the sense that no single flip lowers the number of unbalanced triangles; neutral flips are still possible, so it is not frozen.
The share of balanced triangles is about 49, 73, 99.6 and 100 per cent.

**`adaptive_transport` (4).**
In the first network the conductances agree with those computed from the number of nodes beyond each link, without solving for pressures, within 15 per cent on every link.
In the second and third, conductance and mean square flow satisfy the steady-state relation within 10 per cent on 95 per cent of links with a conductance above 0.001.
The iteration for the third stops at 200 steps, near the steady state.
An inflow of 2, as in the paper, was tried for the fourth and gave an almost loopless network; 5 gives loops.
The averaged flow (one open sink at a time) is a common way to model moving demand; whether Hu and Cai average in exactly this way was not established.

**How the papers were checked.**
The equations of Hu and Cai were read in a later paper that restates them, those of Tero and the triad rules through a web tool from copies of the papers.
The page with Crane and Dempsey's paper could not be read; the urn is the standard two-parameter one, which other papers say it uses.
