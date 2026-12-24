# Class G: directed networks (90 networks, 14 families)

All 14 families of the plan are built, with the planned quotas.
Every network has 4000 arcs exactly, except `directed_scale_free` (3988 to 4035) and two causal sets (4001 and 4002).

## Changes from the plan

- `trophic_coherence` and `feedforward_layers` are D, not DW.
  The preferential preying model says who eats whom, not how much, and an untrained layered network has no weights that mean anything.
  The class therefore has 7 DW networks (hillslope flow) instead of 22.
- `org_hierarchy` is U, not D, because its links carry messages both ways in the paper.
  It is also `trim`: the tree is cut at 1000 people and `n_natural` is recorded.

## Departures from the papers

- `directed_scale_free`: repeated arcs and self-loops are merged, which loses 4 to 16% of the arcs drawn.
  The stated exponents are those of the endless multigraph.
- `random_dag`: a repeated choice is redrawn, so the matching is not perfectly uniform when few arcs are open.
  The degree sequences are designed here, with the number of open arcs (the flux) as the swept parameter.
- `citation_ageing`: reference counts are lognormal, not taken from data.
- `trophic_coherence`: numbers of prey are rescaled to add up to 4000.
  Even at T = 0.01 the incoherence q is about 0.015, not 0, because high levels hold too few species.
- `cyclic_flow`: three of six networks link only neighbouring groups, which is not in the paper.
- `bow_tie`: the paper describes a shape and gives no generating model, so the parts are planted.
  Its few per cent of disconnected pages are left out.
- `motif_rewired`: the paper uses swaps to randomise; here they are used to enrich.
- `org_hierarchy`: 3001 informal links are far more than the paper adds.
- `causal_set`: the arcs are the transitive reduction, not the full relation.
  Space is periodic, and the ratio of duration to width sets the count.
- `dominance`: the logistic outcome rule is not Landau's.
- `hillslope_flow`: the landscape is periodic and pits are not filled.

## What I could not verify

- `org_hierarchy`: I could not open the paper.
  Search extracts confirm the shared-boss depth, the two parameters, and two of the limits.
  The exact formula, including the distance sqrt(d_i^2 + d_j^2 - 2), is from memory and needs a check against Eq. 1.
- `trophic_coherence`: I saw the rule for choosing prey in later papers by the same group, and not the methods section of the original.
  The Beta parameter (N^2/2L - 1) is the niche-model value and is assumed.
- `hillslope_flow`: secondary sources confirm the contour lengths and that flow is shared in proportion to slope.
  I did not see the original equation.
- `dominance`: I did not read Landau's paper.

## Hard to tell apart at N = 1000

- `reciprocity` at 0, `directed_er`, and `dominance` with steepness 2.
- `dominance` with infinite steepness and an evenly random acyclic graph (`random_dag` with a large flux is close).
- Without directions: the first three `cyclic_flow` networks, most `dominance` networks and `org_hierarchy` "random" all look like `A.gnp`.
  Features that ignore direction will merge them.
- All seven `hillslope_flow` networks have the same undirected skeleton (a king's-move torus).
- `trophic_coherence` with T of 2 and 10.

## Core changes I would like

- A truth name for trophic incoherence q, or a statement that `trophic_coherence` means q. I left it out, since "coherence 0" reads as the opposite.
- A truth name for the number of nodes in the strongly connected core; it is in `params` as `n_core`.

## Round 3: state spaces moved in from class I

32 networks in 4 families, in `src/n1000/families/G_states.py`: `ulam` 9, `flow_transport` 8, `energy_landscape` 9, `boolean_async` 6.
Seeds contain the class letter, so networks that use random numbers are new draws.
The nine `ulam` networks and the flows without randomness are the same as before.

Three things changed with the new draws.

- `boolean_async`: networks with a gene that never changes are now redrawn.
  Such a gene cuts the state space into two halves, and one network failed the 90% rule eight times because of it.
- `energy_landscape`: the two coldest landscapes went from T = 0.06 to 0.05, because the new wells were shallower.
  Settling between the wells now takes about 40,000 steps, against 120 in the smooth funnel.
- `energy_landscape`: the hill inside the ring-shaped valley now has a flat top at energy 1.2.
  Before, the hole held almost no states, and one link jumped straight across it.

Departures from the papers:

- `ulam` uses only maps that stretch by about 3 on the line, or that contract in the plane.
  In two dimensions a cell moved rigidly already touches four cells, so area-preserving maps such as the standard map give about 5500 arcs or more on 40 x 25 cells.
  The baker's map is the exception, because its strips line up with the cells.
- `flow_transport`: a steady double gyre is in two equal pieces that never exchange water, so steady cat's eyes take its place.
  The swinging gyres start when they are furthest to one side, and diffusion was added in three networks.
  4000 arcs mean short transport times, so the famous barriers to mixing do not show.
- `energy_landscape`: the landscapes, the limit on the angle that sets the count, and the swirl are designed here.
  Lie et al. is the source for linking states whose Voronoi cells touch, but the rates here are Metropolis, not their square-root rule.
  In the plane the limit is above 90 degrees, so the network contains the Gabriel graph and is connected; in three dimensions (about 76 degrees) connection is observed and not guaranteed.
  The long-run distribution is left out for the two networks with a swirl, because it can only be computed and not written down.
- `boolean_async`: every gene reads itself.
  Without that, exactly half of all switches are possible whatever the rules, which is 5120 arcs.
  Networks are selected for having about 4000 arcs, which favours genes that hold their own state.

Not verified:

- `boolean_async`: I could not open Harvey and Bossomaier; the one-gene-at-a-time rule comes from later papers that describe it.
- `flow_transport`: the constants of the Bickley jet were checked in Hadjighasem et al. (2016), but I did not open Rypina et al.
  The formula of the double gyre is from memory of Shadden et al., and the swinging convection cells are a simplified form of Solomon and Gollub's flow.
- `energy_landscape`: I saw abstracts or summaries of Prinz et al. and Lie et al., and did not read Bryngelson et al. or Becker and Karplus.

Reproducibility: the random-eddy, cat's-eye, gyre and jet flows and the circle and damped standard maps use the maths library's sines, for a short time only.
A particle on the edge of a cell could fall either way on another machine.

Hard to tell apart: `flow_transport` with strong mixing and a square grid; the seven planar `energy_landscape` networks without their weights, which look like one Gabriel graph of uneven density; the threefold `ulam` expansion and `F.de_bruijn`.
