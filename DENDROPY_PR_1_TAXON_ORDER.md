# Upstream PR 1: give `PhylogeneticDistanceMatrix` a stable taxon order

Status: OPEN as https://github.com/jeetsukumaran/DendroPy/pull/244 (2026-09-01).
Issue: https://github.com/jeetsukumaran/DendroPy/issues/242
Head 90ed5adc, base main, mergeable, 2 files, +180 -6. No CI configured
upstream, so the suite runs are the only evidence.
Branch: `fix/pdm-deterministic-taxon-order` (commit 90ed5adc), based on
`main` at 54a5153.
Title: `fix(phylogeneticdistance): give PhylogeneticDistanceMatrix a stable taxon order`

Diff: 60 lines in `src/dendropy/calculate/phylogeneticdistance.py`, 126 in
`tests/unittests/test_phylogenetic_distance_matrix.py`.

---

Fixes #242.

## What this changes

`PhylogeneticDistanceMatrix` kept its taxa and its taxon pairs in plain `set`
objects. `Taxon.__hash__` returns `id(self)`, so those sets iterated in memory
address order, which differs in every process. Running the same script on the
same input file twice could therefore return two different trees, and
`write_csv()` could write the same matrix with its rows and columns in a
different order each time.

Both collections are now `container.OrderedSet`, sorted once at the end of
`compile_from_tree` and `compile_from_dict` into taxon namespace order.
`TaxonNamespace.accession_index` is the sort key: it is assigned when a taxon
enters the namespace, so it is stable across runs, and it separates taxa that
share a label, which a sort by label does not. Pairs are oriented by the same
key, so `distinct_taxon_pair_iter` yields its two taxa in namespace order.

## Why not just sort the node pool in `nj_tree`

That was my first attempt. It makes `nj_tree` and `upgma_tree` deterministic and
leaves five other results varying, because they iterate the collections
themselves rather than going through the node pool. Measured on `main`, with an
ordered container substituted for the two sets and permuted:

| result | order-dependent before | after |
| --- | --- | --- |
| `nj_tree()` | yes | no |
| `upgma_tree()` | yes | no |
| `write_csv()` | yes | no |
| `as_data_table()` | yes | no |
| `taxon_iter()` | yes | no |
| `distinct_taxon_pair_iter()` | yes | no |
| `distances()` | yes | no |
| `sum_of_distances()` | no | no |
| `mean_pairwise_distance()` | no | no |
| `max_pairwise_distance_taxa()` | no | no |

## Tests

`PhylogeneticDistanceMatrixTaxonOrderTest` adds ten tests. Two pin the canonical
order directly, so they fail deterministically without the fix. Seven check that
the affected results agree when the same input is built repeatedly. One builds a
five-taxon matrix whose Q values tie exactly and checks that the returned
topology does not change; on `main` that matrix gives two different topologies,
175 and 25 times over 200 builds.

All ten fail without the source change, on each of five consecutive runs.

## Verification

- `tests/unittests`: 908 passed. The same four failures appear on unmodified
  `main` in this environment (three in `test_datamodel_split_bitmasks.py` and one
  in `test_paup.py`, all `FileNotFoundError` from a missing PAUP* binary). A
  fifth,
  `test_datamodel_tree_list.py::TreeListCreatingAndCloning::test_taxon_namespace_scoped_copy`,
  is flaky on `main` independently of this change: it passes when its file runs
  and fails when run alone, both with and without this patch.
- Performance: the sort runs once per compile rather than once per pair, so the
  traversal in `compile_from_tree` is unchanged.

## Note on behavior

Two things that were previously arbitrary now have a defined value, which is the
point of the change but is worth calling out:

- `write_csv()` and `as_data_table()` emit rows and columns in taxon namespace
  order. Any consumer that was relying on the previous order was relying on the
  allocator.
- `PhylogeneticDistanceMatrix.__eq__` compares the two collections, and
  `OrderedSet.__eq__` compares element order. Since both operands must already
  share a taxon namespace to compare equal, and both are sorted by that
  namespace, this does not change which matrices compare equal.

I am happy to adjust the sort key, split this differently, or add a `CHANGES.rst`
entry if you would like one.

## Interaction with the other PR

This overlaps slightly with the `compile_from_dict` fix in #243. The source
files merge cleanly but the result needs one adjustment: the pair-collecting loop
that PR adds must sit above the `_canonicalize_taxon_order()` call, and its
`frozenset([t1, t2])` should become `(t1, t2)` to match the representation used
here. The test files both append a class at the end and will conflict trivially.
I will rebase whichever of the two you prefer to take second.
