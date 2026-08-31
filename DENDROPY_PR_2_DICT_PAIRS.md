# Upstream PR 2: record taxon pairs when compiling from a dict

Status: OPEN as https://github.com/jeetsukumaran/DendroPy/pull/245 (2026-09-01).
Issue: https://github.com/jeetsukumaran/DendroPy/issues/243
Head ab8b3183, base main, mergeable, 2 files, +106 -0. No CI configured
upstream, so the suite runs are the only evidence.
Branch: `fix/pdm-dict-taxon-pairs` (commit ab8b3183), based on `main` at
54a5153.
Title: `fix(phylogeneticdistance): record taxon pairs when compiling from a dict`

Diff: 6 lines in `src/dendropy/calculate/phylogeneticdistance.py`, 100 in
`tests/unittests/test_phylogenetic_distance_matrix.py`.

---

Fixes #243.

## What this changes

`compile_from_dict` populated the matrix's mapped taxa but never its taxon
pairs. `from_csv` builds through `compile_from_dict`, so a matrix loaded from a
CSV file had an empty pair collection, and every method that walks pairs
reported an empty matrix:

```python
pdm = dendropy.PhylogeneticDistanceMatrix.from_csv(src, delimiter=",")
pdm.distances()                       # []
pdm.sum_of_distances()                # 0
pdm.max_pairwise_distance_taxa()      # None
list(pdm.distinct_taxon_pair_iter())  # []
pdm.mean_pairwise_distance()          # raises NullAssemblageException
```

`compile_from_tree` fills both collections, so a matrix built from a tree was
unaffected, and the two construction paths produced objects that behaved
differently.

`compile_from_dict` now records the pairs, the way `compile_from_tree` already
does. Everything it needs is on hand by the end of the method: the taxa are in
`_mapped_taxa` and the distances between them are in
`_taxon_phylogenetic_distances`, so the pairs are read off the distances.

The loop sits after the existing `_mirror_lookups()` call, which fills in
`d[B][A]` wherever the caller supplied only `d[A][B]`. Collecting the pairs
after that means a caller who supplied one triangle of the matrix still gets
every pair. Collecting before it would miss any pair written in the other
direction.

## Scope

The distances themselves always loaded correctly. `patristic_distance()`,
`taxon_iter()` and `mean_nearest_taxon_distance()` reach the data by a different
route and were already right, so this restores the index of pairs rather than
changing any distance.

## Tests

`PhylogeneticDistanceMatrixFromDictTaxonPairsTest` adds eight tests: that the
pairs are exactly every combination of the loaded taxa, that the five affected
methods agree with the source data, that a dict-built matrix and the equivalent
tree-built matrix report the same distances, and that supplying one triangle of
the input still yields every pair. All eight fail without the source change.

## Verification

`tests/unittests`: 905 passed. The five remaining failures are identical to those
on unmodified `main` in this environment (a missing PAUP* binary, and one test
that is flaky under the full suite independently of this change).

## Interaction with the other PR

This overlaps slightly with the taxon-ordering fix in #242. The source files
merge cleanly but the result needs one adjustment: the loop this PR adds must sit
above that PR's `_canonicalize_taxon_order()` call, and its `frozenset([t1, t2])`
should become `(t1, t2)` to match the pair representation used there. The test
files both append a class at the end and will conflict trivially. I will rebase
whichever of the two you prefer to take second.
