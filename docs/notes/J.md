# Class J: social and adaptive networks (65 networks, 9 families)

All 9 families are built.
Counts are 4000 exactly in `social_distance`, `segregation`, `coevolving_voter`, `triadic_closure` and `synthetic_population`, 3990 in `popularity_similarity`, and within 0.3% elsewhere.

## Quotas moved

- `triadic_closure` 6 to 3.
  Its only parameter sets the density, so all its networks are statistically identical.
- `coevolving_voter` 8 to 9, `synthetic_population` 7 to 8, `toivonen` 6 to 7.

## How convergence is known

- `coevolving_voter` runs to its absorbing state: no link joins two opinions.
  This took 58 to 3631 updates per person.
- `segregation` with number traits runs for 3000 time units, where a link of length d moves at rate d.
  Links down to d of about 0.001 have turned over several times or more.
  The test compares the result with the equilibrium I derived, independent links with odds c/d.
  The five-type networks are deliberately stopped early, except the last, which runs until nothing can move.
- `triadic_closure` runs for at least 30 mean lifetimes, so about exp(-30) of the first people remain.
  A separate plain implementation in the tests gives the same mean degree and clustering.
- `activity_driven` has no equilibrium: the time window sets the number of links.

## Departures from the papers

- `coevolving_voter`: moves that would repeat a link are skipped; the paper allows repeated links.
  The mean degree is 8 and there are 25 to 100 people per opinion, because 10 per opinion, as in the paper, leaves hardly enough pairs for 4000 different links.
  Our own scan (four runs per value) puts the transition between 0.70 and 0.75; this is a measurement, so it is in the card but not in `truth`.
- `collaboration`: the generating model is the team assembly model of Guimerà and colleagues (2005), because Newman (2001) gives a weighting and data, not a model.
  People never retire.
  The run stops at the 1000th person, and the last team is filled with old hands.
- `activity_driven`: six of nine networks use the memory rule of Karsai and colleagues (2014).
  Without memory nearly all weights are 1.
  The smallest activity is 0.01 of the largest, not 0.001.
- `synthetic_population`: a sketch, with invented numbers. It is not the model of Eubank and colleagues.
- `toivonen`: two values of k are mixed so that the mean number of secondary contacts can take any value.
- `popularity_similarity`: the first five nodes are fully linked, as in the paper, which gives 3990 links.

## What I could not verify

- `segregation`: I could not open the paper.
  A later paper (arXiv 1407.4330) confirms that links are moved at a rate that grows with length and that the replacement is uniform.
  That the rate is proportional to distance, and that the end to move is picked at random, is from memory.
- `coevolving_voter`, `triadic_closure`, `toivonen`, `social_distance`, `popularity_similarity`, `activity_driven` were read through a summarising tool on the HTML versions of the preprints, not word for word.

## Hard to tell apart at N = 1000

- `coevolving_voter` below the transition is a random graph, like `A.gnp`; only the last tiny groups differ.
- `coevolving_voter` far above the transition is a set of separate random graphs, like a block model with no links between blocks.
- `segregation` with one number trait at equilibrium is the same ensemble as `social_distance` with homophily 1 (whose range starts at 1.2). With two traits it is close to random.
- `popularity_similarity` is hyperbolic growth, so it may be close to hyperbolic families in classes B and C.
- `activity_driven` with memory differs from a random graph mostly in its weights.

## Core changes I would like

- None are needed. A truth name for the consensus state or the number of opinions would be useful but is not essential.
