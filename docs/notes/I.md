# Class I: networks made from data (24 networks, 8 families)

A small miscellaneous class: a series, a set of recordings or a catalogue is turned into a network by a rule.
Every network is within 1% of 4000 links.

| family | networks | instances |
|---|---|---|
| visibility | 4 | food chain, tremor model, Ornstein-Uhlenbeck, autoregression with outliers |
| horizontal_visibility | 2 | onset of chaos, independent noise |
| recurrence | 4 | Hénon, torus, Lorenz, Lorenz 96 |
| ordinal_transition | 3 | sine wave, two sine waves, Rössler |
| correlation | 5 | lattice, modules, hidden drivers, short record, unequal memory |
| kuramoto | 2 | nested modules (identical oscillators), ring (unequal) |
| ising | 2 | critical, 2.5 times critical |
| earthquake | 2 | branching number 0.1 and 0.8 |

## History

- Round 1: 95 networks, 12 families, under the name "Networks made from dynamics".
- Round 2: 102 networks. `energy_landscape` added, `horizontal_visibility` cut from 8 to 6.
- Round 3: 24 networks, because the collection is about models that generate a network directly.
  `ulam`, `flow_transport`, `energy_landscape` and `boolean_async` moved to class G (`G_states.py`), and `function_system` to class F (`F_maps.py`); their notes moved too.
  The instances kept were chosen by judgement, from the drawings and the basic statistics, and not by a new feature analysis.
  The longer versions are in git at 0596b0d.

## Choices and departures from the papers

- `visibility`: 14 series of the time-series collection have a graph with 3960 to 4040 links; 4 are used.
- `horizontal_visibility`: runs are redrawn until they have 3960 links, because the ends cost about 45.
  Reversed series are not used, since reversal only mirrors the network.
- `recurrence`, `kuramoto` and `ising` are marked `fragmented`.
  At eight links per node an attractor of dimension well below 2 falls apart: the largest piece of the Hénon network holds 23% of the nodes.
- `ordinal_transition`: measurement noise (2 to 4% of the standard deviation) is added, and its level is solved for 1000 patterns at the 4000th transition.
  I searched orders 5 to 10 and many lags without noise and found no signal that gave both numbers.
- `kuramoto`: similarity is averaged over a time window (and 100 runs); the paper takes snapshots and a fixed threshold.
  The network with unequal frequencies is my addition.
- `ising`: 20 x 50 grid, heat-bath updates, mean degree 8; the paper has 200 x 200, Metropolis updates and mean degrees of about 25 to 130.
- `earthquake`: a simulated catalogue in a flat region, in place of real shocks in three dimensions.
  The paper does not use an aftershock model; the pairing is mine.
- `correlation`: the cases illustrate points made in the cited papers but do not copy their simulations.

## What I could not verify

- `recurrence`: Lyapunov exponents and Kaplan-Yorke dimensions in `truth` are standard published values given from memory, with Sprott's book as the reference; I did not open the book.
- `earthquake`: the constants of the aftershock model are typical choices, not fitted to anything.
- McCullough et al.: I read the abstract only.

## Reproducibility

- Hénon, Lorenz, Lorenz 96, Rössler and logistic trajectories use only additions, multiplications and divisions of Python floats, so they should match on other machines.
- `correlation`, `kuramoto` and `ising` rank correlations computed with BLAS.
  Pairs close to the 4000th place could swap on another machine.
- None of this has been tested on a second machine.

## Hard to tell apart at N = 1000 (my judgement)

- `visibility` networks from different processes, which were selected for the same number of links.
- `correlation` of independent signals with a short record, and a weighted random graph with some triangles.
- `correlation` on the lattice, `ising` when hot, and lattices of class D with a few shortcuts.
