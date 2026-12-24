# Class D: lattices and small worlds

75 networks in 12 families, as planned.
Every network has 4000 links within 0.2%, and most have exactly 4000.

## Quota changes

- `newman_watts` 5 to 3.
  With 4000 links the reach of the ring fixes the number of shortcuts, so only three different networks exist.
- `oriented_lattice` 5 to 6 (added a downhill rule) and `polycrystal` 5 to 6 (added a three-dimensional one).

## Departures from the papers

- `kleinberg`: undirected, on a torus of 25 by 40, with two long-range contacts per node.
  The paper has directed long-range contacts on a square with edges.
  A contact who is already a neighbour is redrawn, so at large exponents contacts are pushed slightly outwards.
- `bond_switched`: the Wooten–Winer–Weaire switch, but on the body-centred cubic lattice, with atoms that do not move and with squared link length as the energy.
  The original relaxes the atoms after each switch under a Keating potential.
- `quasicrystal`: periodic approximants, not patches of a perfect tiling.
  A patch with open edges cannot have 4000 links: by Euler's formula at most 24 of its 1000 nodes could lie on the boundary.
  Integer line counts were found by a search for the smallest strain (2 to 3%).
  No fivefold or sixfold approximant with exactly 1000 corners turned up, so 2 and 3 corners are removed there.
  Linking tiles across both diagonals is ours, not from the literature.
  The size rule is `trim`; two of the four networks have a natural size of exactly 1000.
- `polycrystal`: a standard Voronoi construction rather than one paper's model.
  The plan's reference (Finney 1970) is about random packings, so it was replaced by Hirel (2015) and Read and Shockley (1950).
- `diluted_lattice`: at mean degree 8 every one of these is far above its percolation threshold.
  Thinning them further numerically, they fall apart at about two links per node.
  The planned sweep of the distance to the threshold is therefore not possible, and the family sweeps dimension and the kind of dilution instead.
- `long_range_percolation`: checked against the paper's definition; the link count is conditioned on, so beta is never set.

## Expected to be hard to tell apart

- The first two or three `watts_strogatz` networks, the first `circulant` and the last `long_range_percolation`: all are thick rings with few or no shortcuts.
- The last `watts_strogatz`, the last `newman_watts` and the first `long_range_percolation`: all are close to random.
- The hottest `bond_switched` network and a random regular graph.
- `oriented_lattice`: the six networks are identical without their arrows, by design.
  Any statistic that ignores direction gives the same value for all six, and the same as for a king's-move lattice.
- The four `quasicrystal` networks among themselves, and with the many-grained `polycrystal` networks.

## Remarks

- `expected_clustering` for `watts_strogatz` is the large-network formula and leaves out the 0.008 or so that arises by chance.
- `circulant` has no `pos`: on a circle the networks look alike, while a force layout shows their shape.
- `critical_value` for `kleinberg` is the exponent at which greedy routing is fast.
  In a quick check the mean number of greedy steps varied from 6.2 to 7.8 over the sweep, with a shallow minimum for exponents of about 1 to 2.
- `oriented_lattice` would benefit from a drawing that shows arrows, or colours nodes by out-degree minus in-degree.

## Core changes wanted

None are needed.

## Round 2

77 networks in 12 families, after the diversity check.
The quota and quasicrystal remarks above describe round 1.

- `eight_neighbour` 7 to 12.
  The first seven are unchanged (checked against the hashes of the round 1 corpus).
  The new ones have no triangles and long distances: the body-centred cubic lattice as a bar, a film, a ribbon and a wire, and knight's moves on a tube.
  Their diameters are 20, 25, 50, 125 and 32.
  A stretched four-dimensional lattice was not possible: each side needs at least four sites for a lattice without triangles or repeated links, and the only other box with 1000 sites, 4 by 5 by 5 by 10, is hardly longer than the present one.
  In the film, ribbon and wire some sites have exactly the same neighbours as another; the wire is a ring of groups of four, each fully linked to the next.
- `quasicrystal` 4 to 3: the 12-fold tiling was dropped, since its degrees were closest to those of the 14-fold one.
- `polycrystal` 6 to 4: 2, 12 and about 80 square grains, and the three-dimensional crystal.
  The networks in both families were drawn again where their index changed.

## Round 3

82 networks in 13 families: `percolation_cluster` (5) is new.

- A critical cluster cannot have mean degree 8 if the links are the bonds along which it percolates.
  Invasion clusters of 1000 sites had mean degrees of 2.4 on the square lattice, 2.3 on the cubic lattice, 2.8 on the face-centred cubic lattice, and at most 4.4 on planar lattices with up to 196 neighbours in reach.
  A ring with 40 neighbours gives more, but it is one-dimensional and has no threshold below full occupation.
- The family therefore separates the two: the cluster grows through nearest neighbours, so it is an ordinary critical cluster, and links join sites within a longer, fixed reach.
  The card says this, and that the rule is ours.
- All steps that make links have an odd coordinate sum, so the networks are bipartite and have no triangles.
  Mean distances are 7 (compact), 9 (cubic), 16 (square), 21 (correlated rock) and 27 (pipe).
- The reach was chosen so that a typical cluster has about 4000 links; draws more than 0.5% off are repeated, so the link count is conditioned on.
  For the correlated network the smoothing length (one lattice spacing) plays that part.
- The growth rule and the claim that invasion without trapping has the fractal structure of ordinary critical clusters were checked in a later paper (Najafi and others 2021, arXiv 2105.00840), not in the text of Wilkinson and Willemsen.
  The tests confirm the thresholds and dimensions on larger clusters.
- The Eden network is there for contrast and is not critical.
- Core changes wanted: none.
