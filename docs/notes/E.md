# Notes on class E, communities and blocks

114 networks, 17 families (16 as planned, and `block_chain` from round 2).
Every network has exactly 4000 links.

## Built, and how it departs from the papers

- **Block models** (`sbm_assortative`, `sbm_disassortative`, `core_periphery`, `multi_core_periphery`, `nested_modules`, `directed_blocks` and others): independent links redrawn until exactly 4000 come up, which is exact conditioning at any density.
  `util.exact_edges` is only approximate when some probabilities are large (a core with density 0.87), so the module has its own helper `_independent`.
- **`core_periphery`**: the shells and the continuous version are our own graded forms of the published ideas.
- **`degree_corrected_sbm`**: repeated Poisson links are merged, so hubs lose a little degree.
- **`lfr`**: own implementation, not networkx's.
  Internal and external degrees are fixed first and wired separately; the paper wires everything and then rewires until the mixing is right.
  The mixing was tested for low-degree and high-degree nodes separately.
- **`hierarchical_random_graph`**: the model allows any tree and any probabilities, so the trees and the power of subtree size are our choice.
- **`mixed_membership`**: undirected, where the paper is directed.
- **`affiliation_overlap`**: the paper fits memberships to data; here they are planted.
  Group looseness falls as size to the power −0.8, which is a choice, not a published value.
- **`bter`**: the second phase's number of draws is raised by 2 to 35 per cent to reach 4000 links after merging.
  The paper's code also raises it, by a smaller amount, and treats degree-one nodes specially, which is left out here.
- **`nested_bipartite`**: the reference describes the pattern and gives no generator; the staircase and the random replacement are ours.
- **`directed_blocks`**: no node-level tendencies to send or receive; the mutual-link term is used in one network.

## Detectability

`detectability` is recorded for equal groups with one rate inside and one between.
One network is below 1: assortative at 0.6 (two groups).
A spectral test (non-backtracking matrix) finds the two groups at 2.4 and fails at 0.6.
For the two-group degree-corrected networks the ratio with the degree factor is in `params["detectability_degree_corrected"]`, because the design defines `detectability` for the plain model only.

## Expected to be hard to tell apart at N = 1000

- `sbm_assortative` 0, below the detectability limit, from `A.gnp`.
- `nested_bipartite` 4 (all links random) from `bipartite_config` with Poisson degrees; they are nearly the same ensemble.
- `nested_modules` and the balanced `hierarchical_random_graph`; also `sbm_assortative` with many groups and `mixed_membership` with small alpha.
- `directed_blocks` chain and cycle from `G.feedforward_layers` and `G.cyclic_flow`; here there is background noise and only one network of each.
- `lfr` with low mixing from `degree_corrected_sbm` with many groups.

## Core changes wanted

- A truth name for detectability with a degree factor, if it is thought useful.
- `exact_edges` could say in its docstring that it is not exact conditioning at high density. It does say "for small probabilities".

## How the papers were checked

The arXiv versions of the LFR, BTER, affiliation-graph, geometric-block, degree-corrected, several-core, hierarchical-random-graph and nested-module papers were read through a web tool that answers questions about a page, not line by line.
The definitions for the plain, directed and mixed-membership block models, core–periphery, caveman, bipartite and nested networks are from general knowledge and were not compared with the original texts.

## Round 2

After the diversity check (`docs/diversity.md`) the class went from 115 to 114 networks.

| family | from | to | dropped |
|---|---|---|---|
| `sbm_assortative` | 11 | 8 | detectability 0.8 with four groups, 1.3 with two, 2.2 with eight |
| `mixed_membership` | 7 | 5 | the two most blurred: alpha 1.2 with three groups, 0.25 with six |
| `sbm_disassortative` | 7 | 6 | two groups at 0.7, below the limit |
| `nested_modules` | 5 | 4 | ten large groups of four small ones, the weakest inner level |
| `block_chain` | 0 | 6 | new |

- What to drop was judged from the parameters, matrices and clustering, not from the features.
- `sbm_assortative` 7 is the same network as before (two groups, detectability 2.4), and so are `caveman` 0 and `nested_bipartite` 0; their hashes were compared. Class L uses all three as parents. Because of this, the assortative sweep is not in order of strength at its end.
- `block_chain`: mean distances are 5.8, 5.7, 10.7, 11.5, 26.8 and 33.4, against about 3.6 for a random graph. Clustering is 0.03 to 0.07 in the three networks with links inside blocks, and zero in the others.
- The mean distance is the mean block separation (`params["mean_block_separation"]`, a strict lower bound) plus 0.1 to 0.8 of a step. It is in `params` because there is no truth name for a mean distance. `diameter` is not recorded, because only its lower bound, one less than the number of blocks in a row, is guaranteed.
- `truth["dimension"]` is 1 for the chains, meaning on scales longer than a block.
- No source was found that names this exact block model. The nearest published construction is the chain of coupled random graphs (Hassani, Macris and Urbanke), in the form used for colouring, where links join nodes at the same or nearby positions. It was read through a web tool, not line by line.
- It may resemble thin lattices (`D.eight_neighbour`), but those have a regular local pattern.
