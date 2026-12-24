# Class F: hierarchical, fractal and algebraic networks

65 networks in 12 families, as planned.
Link counts run from 3965 to 4026.

## Quota changes

- `paley` 3 to 2.
  No other prime close enough to 1000 has a subgroup of eight that keeps the count within 1% after trimming.
  The two networks use differences and sums.
- `extremal_shapes` 7 to 8.

## Departures from the papers

- `ravasz`: the stochastic version in section "Stochastic model and universality" of the paper, checked against its text.
  The paper starts from five nodes; here the clique has 4, 5, 6 or 7, and p is solved for.
  The deterministic version cannot have 4000 links with cliques of 4 or 5, and was not used.
- `song_havlin_makse`: the minimal model gives trees.
  The supplement of the paper adds loops through two constants, y (inside a box) and x (between boxes), with mean degree 2(1 + y) + (x - 1)/m, and that version is used with m = 8.
  At this density only two growth steps fit, so no fractal dimension or degree exponent is claimed.
  The size rule removes one whole box and one more node, because removing single nodes would take away too many links.
- `apollonian`: the version with a filling probability q (Zhang, Rong and Zhou 2006), which contains the deterministic and, in the limit of small q, the random packing.
  The degree exponent is a result for large networks.
- `rmat`: the 10% noise is our choice of size; that the paper adds noise at each level was confirmed only from secondary sources.
- `kronecker` and `rmat`: initiators are milder than the ones usually fitted to real networks, since those leave too many nodes without links.
- `fractal_points`: linking scattered points on a fractal is ours; the reference treats lattices.
  Points are spread evenly instead of independently, which keeps the networks in one piece.
- `de_bruijn`: the third and fourth networks belong to the "consecutive-d digraph" family, which has the first two as special cases (confirmed from later papers, not from the original).
- `number_theoretic`: divisibility and the zero-divisor graph are published.
  The simple-ratio, fourth-power and sum-of-two-is-a-square rules are ours, or folklore.
  The family is marked `fragmented`: large primes have no partner in the first network (73 isolated nodes, 80% in the largest piece), and the second is in many pieces (33% in the largest).
  The zero-divisor graph has 1023 nodes, of which 23 are left out; `n_natural` is recorded for that network only, since the family's size rule is `native`.
- `extremal_shapes`: the references are about the record-breaking versions; with 4000 links the proportions are different, and the card says so.

- `paley`: the reference to Lim and Praeger uses the arXiv DOI, because the journal's registered record misspells the first author as Kim.

## Expected to be hard to tell apart

- `paley`, the non-commutative `cayley_graph` networks, `circulant` with well-spread steps, and `random_regular`: all are locally tree-like or grid-like and regular.
- The first two `de_bruijn` networks and a random digraph with four arrows in and out.
- `apollonian` with q = 0.03 and three-dimensional simplicial growth (`B.simplicial_growth`), which may be the same model for one of its settings.
- The mildest `kronecker` and `rmat` networks and G(n, m).
- The first two `extremal_shapes` differ by six links.

## Core changes wanted

None are needed.
A per-network size rule would let the zero-divisor graph be labelled `trim`.

## Round 2

78 networks in 13 families, after the diversity check.

- `apollonian` 4 to 2, now a variant of `B.simplicial_growth`.
  The claim that random Apollonian packing is simplicial growth with flavour -1 is right, in the limit where empty tetrahedra are filled one at a time.
  The rules are then the same, and 40 networks from each generator had the same mean squared degree, clustering and share of degree-four nodes within sampling error.
  At q = 0.03 the two could just be told apart statistically, and at q = 0.3 clearly.
  The deterministic network (unchanged) and one with q = 0.3 are kept.
- `extremal_shapes` 8 to 15.
  The first eight are unchanged (checked against the hashes of the round 1 corpus).
  New: biclique with a tail, two bicliques far apart, alternating thin and thick layers, beads on a string, ring of windmills, two tiers of hubs, clique with stars.
  The first three have long distances without a single triangle; the ring of windmills has triangles and hubs that are never neighbours.
  The windmill you suggested was there already.
  A chain of K(4,4) was left out because it is nearly the same as the new wire in `D.eight_neighbour`.
- `block_tree` is new: cliques or bicliques, times path, uniform, preferential or star-like trees.
  Terminology: "Husimi tree" means two things in the literature.
  In Leroux's usage a Husimi graph has complete blocks, as here; Harary and Uhlenbeck used "Husimi trees" for cacti, whose blocks are cycles.
  The card therefore speaks of trees of blocks.
  Trees of bicliques are an extension of ours, not a published model as far as we know.
  The uniform trees use a Prüfer-type code for bipartite trees; a test lists every code for a small case and finds each tree exactly once.
  The preferential rule uses attractiveness set for a nominal exponent of 2.35, which is not recorded as truth because there are too few blocks for a tail.
  A plain star, with all blocks sharing one node, would repeat the windmill, so "star" means that the members of one central block carry all the rest.
- Expected to be hard to tell apart: lollipop, barbell and biclique with a tail by any measure dominated by the long path; the two path-like block trees and the thick rings of class D.

## Round 3: `function_system` moved in from class I

Six networks, in `src/n1000/families/F_maps.py`; the four that use random numbers are new draws.

- It is a collection of examples, not one published model.
- "Doubling and tripling" took the place of the rules 4x to 4x + 3, which are arc for arc the first `de_bruijn` network.
- The plan's reference ("Expanding graphs and random functions", Friedman 2008) does not seem to exist.
  The card cites Klawe (1984), Flajolet and Odlyzko (1990) and Friedman (2008) on Alon's conjecture; I read the abstract of Klawe only.
- Random permutations and random affine rules look like a random directed graph with four arcs in and out.

## Round 3

`multifractal` (5) is new, as a variant of `F.kronecker`; the class total of 89 also includes `function_system`, which is in its own module.

- Checked against the paper's text for the measure, the iteration and the random node positions.
- Departure: the paper makes the link strengths add up to one and lets the number of levels set the density.
  At 1000 nodes and mean degree 8 that would leave no freedom, so here the strengths are scaled to 4000 expected links and the links are drawn conditioned on that number.
  The five tables are ours, not the optimised ones of the paper.
- Differences from Kronecker graphs: pieces of unequal width, random numbers of nodes in each piece, and only two or three levels.
  A core-and-periphery table was tried and dropped, because it looked like `F.kronecker` 3.
- The five differ clearly in degree assortativity (from 0.6 to -0.4) and in the spread of degrees (largest degree 18 to 229).
- Expected look-alikes: the first network and nested block models (`E.nested_modules`); the last and `E.core_periphery` or bipartite networks with few hubs.
