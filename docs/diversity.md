# Diversity check

What the features say about duplicates, look-alikes and gaps, and what was changed because of it.
Scripts: `scripts/diversity.py` (several hundred interpretable features of each network, from a library that is not released yet), `scripts/thin_spots.py` (four basic properties).

## Round 1 (1000 networks, 161 families)

Every network has the same size and density, so no feature that counts nodes or links was used.
273 features apply to every kind of network; rank-normalised, 47 principal components hold 95% of their variance.

**Yardstick.**
Families with nothing to vary (random graph, random regular graph, preferential attachment, uniform attachment, directed random graph) show how far apart two draws of one model are: 0.07 to 0.26, against a median of 1.30 between any two networks.
A pair closer than 0.26 cannot be claimed to be different.

**Look-alikes.**
302 pairs from different families were closer than that, out of about 500,000.
Most fell into a few groups:

- Preferential attachment and its relatives: local-world, random-walk attachment, enhanced redirection, nonlinear attachment near 1, fitness and ageing in mild settings, homophilic attachment, Holme–Kim with few triangles. At N = 1000 and four links per node these mechanisms mostly give one kind of network.
- Weakly structured networks and the plain random graph: block models below or near the detectability limit, mixed membership, mild Kronecker graphs, smooth graphons.
- Three-dimensional Apollonian networks and simplicial growth: the random Apollonian packing *is* one setting of simplicial growth.
- Weighted families on random graphs, when weights are ignored. This is by design: the shared features do not see weights.

**Telling families apart.**
Assigning each network to the family of its nearest neighbours, within its kind and with every feature that applies to that kind, puts 43% of undirected networks in the right one of 99 families, 72% of directed (33), 69% of weighted (20) and 87% of directed weighted (9).
Families are sweeps, so a network can be nearer to another family's than to its own siblings; the figure measures overlap, not error.

**Gaps.**
Cross-tabulating clustering, degree spread, degree assortativity and mean distance, 133 networks shared one cell: hardly any clustering, moderate degree spread, no assortativity, short distances.
Almost empty: little clustering with long distances, high clustering with hubs that avoid each other, assortative networks without triangles.
The networks furthest from all others were the extreme shapes.

## What was changed

| less | from | to | more | from | to |
|---|---|---|---|---|---|
| nonlinear attachment | 9 | 7 | extreme shapes | 8 | 15 |
| Holme–Kim, copying, Jackson–Rogers | 7 each | 5 each | trees of cliques and bicliques (new) | 0 | 8 |
| fitness | 6 | 4 | chain of blocks (new) | 0 | 6 |
| random-walk attachment | 5 | 3 | walks on an energy landscape (new) | 0 | 9 |
| enhanced redirection, homophilic attachment | 5 each | 4 each | eight-neighbour lattices, thin shapes | 7 | 12 |
| local-world | 4 | 2 | degree-correlated | 7 | 10 |
| Price | 8 | 7 | | | |
| assortative blocks | 11 | 8 | | | |
| mixed membership | 7 | 5 | | | |
| disassortative blocks, nested modules | 7, 5 | 6, 4 | | | |
| Waxman | 5 | 3 | | | |
| clustered points, spatial attachment | 7 each | 6 each | | | |
| Apollonian (now a variant of simplicial growth) | 4 | 2 | | | |
| polycrystal, quasicrystal | 6, 4 | 4, 3 | | | |
| hillslope flow | 7 | 5 | | | |
| horizontal visibility | 8 | 6 | | | |
| hidden groups | 9 | 8 | | | |

38 networks moved.

## Round 2 (1000 networks, 164 families)

- At the same distance as in round 1 (0.259), look-alike pairs from different families fell from 302 to 240. By the new yardstick (0.244, the median distance between two random graphs) there are 195.
- 183 networks have a look-alike in another family.
  In eight families every network has one: the random graph, the random regular graph, preferential, local-world and uniform attachment, mixed-membership blocks, and the two signed families with hostile camps.
  For the signed families this is because the shared features ignore weights and signs; the features for weighted networks do tell some of them apart.
- Nearest neighbours put 42% of undirected, 71% of directed, 68% of weighted and 85% of directed weighted networks in their own family, about as before.
- The crowded cell of random-looking networks still holds 127.
  Of these, 87 are in classes E, G and H, where what makes the network special is a planted group, a direction or a weight that these four properties do not see.
- The new extreme shapes and trees of blocks are among the networks furthest from all others.

**What this means for the claim.**
The collection had 142 mechanisms as published at this point.
It did not have 142 kinds of network that can be told apart at 1000 nodes and 4000 links.
The cleanest example is preferential attachment: with the density fixed, half a dozen different stories about growth end in nearly the same network.

**Not checked.**
No real networks were compared, so nothing here says which kinds of real network are missing.
The persistent homology of resistance distances was left out, because it could not be computed in reasonable time on very even networks.
Distances depend on the feature set and the weighting it implies.

## Round 3: network models used directly

The collection is about models that generate a network directly, so networks made by transforming data become a small miscellaneous group.

- Transforms of time series and of simulated recordings (visibility, horizontal visibility, recurrence, ordinal transitions, correlation, oscillator similarity, Ising correlation, earthquake succession) go from 64 to 24. They are now class I, "Miscellaneous: networks made from data".
- Processes whose own output is a network of states (Ulam networks, fluid transport, energy landscapes, asynchronous Boolean networks) move to class G, and maps on the integers to class F.
- The 40 freed places go to direct models in the thin regions: critical percolation clusters and aggregates (little clustering, long distances), onion networks (hubs linked to hubs, few triangles), networks of high girth, multifractal networks, and four weighted or signed families, since weighted kinds overlap least.

**Result (1000 networks, 173 families).**

- Look-alike pairs from different families: 232 at the round 1 distance, against 302 in round 1 and 240 in round 2.
- 181 networks have a look-alike in another family, about as before.
- Median distance to the nearest network of another family, against 0.39 for a typical network: trees of blocks 0.72, adaptive transport 0.51, scale-free on a lattice 0.50, excitatory–inhibitory 0.47, onion 0.45, edge-exchangeable 0.44, chain of blocks 0.43, percolation clusters 0.42, multifractal 0.35.
- Two of the new families are not distinctive by the shared features. Aggregates (0.25) are close to other networks of nearby points, and networks seeking balance (0.18) are random geometric graphs once their signs are ignored.
- Hardly any clustering with long distances is still the rarest combination among common ones.
