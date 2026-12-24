# Class L: perturbed, sampled and composite networks (40 networks, 6 families)

- `measurement_error` and `partly_rewired` start from networks of the collection itself, named in `params["parent"]`, so each can be compared with its original.
  If a parent's generator changes, these change with it.
- In `measurement_error` false links are made equal in number to missed ones, to hold density. Real errors are not so balanced.
- `sampled`, `union` and `patchwork` use small generators of their own; they are not networks of the collection.
- `sparsified` applies five rules to one dense parent. Sampling by effective resistance is done without replacement, unlike the theorem.
- `patchwork` has no paper behind it as a model. The reference is to work on networks whose mixing differs from place to place.
- Rewiring a sharp threshold graph was tried and dropped: its degrees fix every link, so nothing can move.
