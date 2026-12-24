# Class K: biological, ecological and engineered networks (90 networks, 15 families)

All 14 families of the plan are built, with the planned quotas; a fifteenth was added in round 3 (last section).
Link counts run from 3960 to 4039, and 55 networks have exactly 4000.
Every network takes under 3 seconds.

## Changes from the plan

- `software` holds two mechanisms: copying (three networks) and splitting functions into shared pieces (two networks).
  With copying alone the family would have been close to `B.copying`, although the number of links per file is not fixed here as it is there.
- `food_web_niche` also covers the generalised niche, nested hierarchy and probabilistic niche models.
- `trade` keeps the 4000 largest flows in one network only, because with very unequal regions a quarter to a half of them would fall outside the main piece.
  Two networks keep each region's four main customers and three sample shipments.

## Departures from the papers

- `food_web_cascade`: three of the five distributions of appetite are ours.
- `food_web_niche`: species with identical prey and predators are not replaced.
- `cortex_distance_rule`: the shape of the cortex is invented.
  Connections are the first 4000 pairs to be joined, as in the paper, but axons keep being drawn up to 200,000 to give weights that mean something.
- `connectome_generative`: growth starts from no links.
  The exponents are ours, not fitted; with the stronger topological terms I tried, over 90% of regions could be left out of the main piece.
- `hierarchical_cortex`: a tenth or less of the density in the paper.
- `gene_regulation`: signs and strengths are ours, as is the use of duplication with several regulators in the seed.
  Self-regulation is left out.
- `protein_contact`: a bead chain, not a protein model with an energy function.
  Bonds in the all-sheet fold are off by 0.18 Å on average, and a few dozen pairs of beads are closer than 3.8 Å.
- `internet_as`: positive-feedback preference has at most three links per node in the paper.
  Four are used here, by adding internal links.
- `airline`: see below.
- `metabolic`: the paper has only joining and splitting, with every possible reaction.
  Transfers, carriers and the random choice of reactions are ours.
- `software`: the splitting model is stopped when it has 1000 functions and 4000 calls, before it settles.
  Run to the end with the paper's settings, my version gave 1368 functions and 10,829 calls, against 3721 and 14,335 in the paper.
  Some detail of the folding step must differ, and I do not know which.
- `logic_circuit`: Rent's rule is built in for wires counted one by one.
  Counted as signals (one signal to several gates crossing once), the exponent would be somewhat different; I did not measure it.
- `trade`: outputs, positions and blocs are invented.

## What I could not verify

- `airline`: I could not open the paper.
  Search extracts confirm preferential attachment, a distance term, and the rule that only some airports in each country may have routes abroad.
  The step probabilities and the form of the distance term are mine.
- `semantic`: the rules (start from a clique, choose a word in proportion to its links, link within its neighbourhood in proportion to use) are from memory.
  Search results confirm only the general mechanism.
- `internet_as`: the starting value 0.6447 for beta and the form of the GLP rule are from memory; the exponent formula I rederived.
- `food_web_niche`: the soft feeding range of the probabilistic niche model is from memory and from a later paper that writes it slightly differently.
- `connectome_generative`: the value of epsilon is from memory of the Brain Connectivity Toolbox.
- `hierarchical_cortex`, `software`, `gene_regulation`, `metabolic` and the positive-feedback model were read through a summarising tool, not word for word.
- `logic_circuit` and `protein_contact`: I did not read the papers cited.
  The radius of gyration (2.2 n^0.38 Å) is a standard value from memory.

## Hard to tell apart at N = 1000

- `food_web_cascade` with equal appetites is a uniformly random acyclic graph.
  `G.random_dag` with a large flux, and `G.dominance` with infinite steepness, are close to it or the same.
- The nested hierarchy webs and the generalised cascade.
- `connectome_generative` with common neighbours or degree product: weak rules, close to a soft geometric graph.
- `cortex_distance_rule` with no decay is close to random.
- `logic_circuit` and `hierarchical_cortex` with halves of halves, if direction is ignored.
- The first five protein folds, and three-dimensional random geometric graphs with a path through them.
- `metabolic` with two-way joining has every arc returned, so it holds only 1998 different pairs.

## Reproducibility

`protein_contact` runs 2400 steps of floating-point dynamics.
Rounding differences on another machine could grow and give a different fold, so its hashes are the most likely in this class not to match elsewhere.

## Core changes wanted

- A truth name for the Rent exponent (now `rent_exponent` in `params`) would be useful.

## Round 3: excitatory and inhibitory neurons

`excitatory_inhibitory` (5 networks, directed and weighted, exactly 4000 arcs each) takes the class from 85 to 90 networks.
The five designs are random, random with rates that depend on cell type, broad excitation with local inhibition, the reverse, and excitatory assemblies.

Departures:

- All designs have 800 excitatory and 200 inhibitory neurons; the split is not varied.
- Rajan and Abbott draw weights for every pair, with a mean for each kind of neuron.
  Here most pairs have no synapse, and the strengths of those that exist are lognormal, so that no sign can flip.
- Balance holds on average for each kind of target, not neuron by neuron.
- Assemblies use a connection ratio of 30 instead of 2.5, and ten assemblies of 80 neurons.
- The widths of the spatial kernels are ours.
- The excess of two-way connections found in recordings is left out.

Not verified, or only partly:

- A search confirmed the ratio of 2.5 and the mean probability of 0.2 between excitatory neurons in Litwin-Kumar and Doiron.
  The strength ratio of 1.9, and the 0.5 for pairs with an inhibitory neuron (hence our factor of 2.5), are from memory.
- The lognormal spread (0.9355) comes from a figure caption in Song and colleagues whose notation is ambiguous by a factor of two.
- That inhibition is more local than excitation in cortex rests on search extracts, and it depends on the layer and the kind of interneuron.
  The networks do not distinguish either.
- The test of the eigenvalues uses a formula for the crowding towards the centre that I inferred from its limits, not one I read in the paper.

Hard to tell apart: the two random designs have nearly the same wiring, and differ in the weights and in the degrees of the inhibitory neurons.
Without signs and weights the first is `G.directed_er`.
A truth name for the share of excitatory neurons is not needed; the sign of every neuron is in the node table.
