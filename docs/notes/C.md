# Class C: spatial and geometric networks

20 families and 115 networks, with the quotas of the plan.
Nothing was dropped or moved.
In round 1, 103 networks had exactly 4000 links or arcs (99 of 111 after round 2); the other 12 are within 0.4% and are listed under "Counts".

## Departures from the papers

- **gabriel**: the plan's (d = 1, k = 3) case is a plain ring lattice with eight neighbours, whatever the points, so it is not used.
  The claim that the mean degree is 2^d (k+1) for random points without boundary was derived and checked on 12 unconditioned draws for each of (1,3), (2,0), (2,1) and (3,0).
  It needs a region wide enough that the empty balls do not wrap round: a box 0.3 wide gave 3870 links instead of 4000, so the long box is 5 × 0.5 × 0.5.
  Clustered points in three dimensions give 2700 to 3600 links and could not be used.
- **fkp**: the paper makes a tree with one link per node.
  Four links per node is our extension, and the starting group of nine linked nodes is ours too.
- **spatial_pa**: the starting group is nine linked neighbours, not a few random nodes, which gives exactly 4000 links.
- **optimal_distribution**: the weakest family.
  Only the "count the legs" case of Gastner and Newman is done, with a fixed number of links and equal traffic.
  The search compares 17 designs of ours and then moves links at random.
  At the two lowest prices it found nothing better than the starting design, so there the hub pattern is a designed one, chosen by cost, and not something that emerged.
  In a trial on one set of points, a search that started from the shortest links alone ended 1.4 to 1.7 times as costly as the best design.
- **sphere_packing**: contacts from soft balls at rest, not from a pouring simulation.
  In three dimensions 4000 contacts means a packing compressed well past jamming (overlaps of 1.5 to 1.9% of the diameter), which the card says.
  In four dimensions 4000 contacts is almost exactly the jamming point (overlap 0.003%).
  Tests confirm balanced forces for all five, and that the contact network of the first and the four-dimensional one has no floppy modes once loose balls are removed.
- **gravity**: trips are drawn until 4000 different pairs have at least one, which is our way of fixing the number of links.
  Between 63% and 94% of links carry a single trip, so in some of these networks the weights say little.
- **yao** in three dimensions uses the four cones around the corners of a tetrahedron.
- **rgg_dimension** starts at three dimensions; a random line at this density falls into about twenty pieces.
- **rgg_inhomogeneous**: the seven point patterns are ours.
  Contrast is limited by the rule that 90% of nodes must hang together.
- **spatial_scale_free** is on a ring of 1000 or a 25 × 40 grid, so the size rule is `factor`.
- **hyperbolic**, **range_directed**: the density parameter is found by bisection rather than from the published large-N formula.

## Counts

- gabriel is redrawn until within 0.25% of 4000 (3991 to 4003); unconditioned draws vary by about 1%.
- sphere_packing has 3995 to 4014 contacts.
- shape_intersection "rings" has 3999 links, because rings can part again as they grow.

## Hard to tell apart

Judged from the construction and from clustering and degrees, not from a classifier.

- gabriel in the plane and beta_skeleton: nearly the same rule and similar clustering (0.42 against 0.39 to 0.43).
- rgg on a square, on the torus, on the Klein bottle and on the sphere; Möbius strip and annulus.
  They differ only globally.
- fkp at the three highest prices and spatial_pa at the shortest ranges.
- waxman with the smallest beta and G(n,p); spatial_pa with the longest range and ordinary preferential attachment.
- soft_rgg "soft disc" and the middle waxman networks.

## Not verified

- Definitions were checked against readable HTML versions for hyperbolic, spatial_pa, range_directed, soft_rgg and optimal_distribution.
  For spatial_scale_free, line_of_sight and fkp only abstracts, search extracts and later papers were seen.
  For waxman, gabriel, beta_skeleton, yao, gravity, sphere_packing and the continuum models the standard textbook definitions were used without opening the papers.
- The statement on the fkp card that a version with two links per node has been studied rests on a search extract.
- The packings and any network where a threshold falls between two nearly equal distances could differ on another machine.

## Single networks that are unusual draws

- range_directed 5 has a node with several hundred arrows, from a radius that about 1 network in 100 would have at that exponent.
- hyperbolic 7 has radii that differ from their density at p = 0.0006.
  The generator was checked on 160 fresh draws, whose p-values were uniform, so this is chance; the threshold in the test allows for the number of networks tested.

## Wishes for the core

- A way to say that a drawing is periodic (`params["periodic"]` is set here), so that links across the border are not drawn right across the picture.
  This affects gabriel, yao, range_directed and line_of_sight most.
- E
sed -i '' '$d' docs/notes/C.md
~/.venvs/n1000/bin/python - <<'E'
from n1000.build import run,select
import collections
nets,f,s=run([(x.name,i) for x in select('C') for i in range(x.n)],3)
print(len(nets),f,sum(n.m==4000 for n,_ in nets)); print([(m['id'],n.m) for n,m in nets if n.m!=4000])
print({k:round(v,1) for k,v in s.items() if v>5})

## Round 2

After the diversity check (`docs/diversity.md`) the class went from 115 to 111 networks; no family was dropped.

- waxman 5 to 3: beta is now 1, 0.2 and 0.03, the two ends of the old sweep and its middle.
- rgg_inhomogeneous 7 to 6: the bell-shaped cloud is gone, because it lay between the gradient and the disc with a dense centre.
  The two clustered patterns needed a more even background: before, only 13 to 20% of draws had 90% of nodes in one piece, so the redraws were picking unusually well connected ones.
  Now 80 to 88% of draws pass, in 60 trials each.
- spatial_pa 7 to 6: the ranges are now fixed at 0.008, 0.018, 0.04, 0.08, 0.15 and 0.5, because random spacing could put two networks close together at the long end, where they look alike.

All other networks are unchanged, including C.rgg 0 and C.hyperbolic 0, which class L uses.
The first half of these notes describes round 1.

## Round 3

One new family, aggregate (3 networks), takes the class from 111 to 114; nothing else changed.

- The three are diffusion-limited aggregation in the plane and in space, and cluster-cluster aggregation in the plane.
  A low sticking probability was tried first and gave a thick, compact cluster (dimension about 1.8 at 3% sticking), less different from the others.
- **The linking rule is ours.**
  Contacts form a tree with 999 links, so particles closer than 2.2 to 2.8 diameters are linked instead.
  In the three networks 0.9%, 3.6% and 1.2% of links join particles more than four radii apart along the tree, so the arms stay arms.
- Growth is off-lattice, with walkers returning from far away by the exact law, not by being killed and restarted.
- Fractal dimension over 10 fresh clusters each: 1.73 in the plane and 2.52 in space, against published values of 1.71 and about 2.5.
  Clusters made of clusters gave 1.39 over sizes 64 to 1000.
  I found published values of 1.45 to 1.5 for lattice versions and 1.42 for a related hierarchical model, in abstracts only, so no value is recorded as truth.
- The papers let all clusters move at once in a box, or merge clusters of exactly equal size.
  Here the two clusters at the head of a queue are merged, which keeps sizes about equal although 1000 is not a power of two.
