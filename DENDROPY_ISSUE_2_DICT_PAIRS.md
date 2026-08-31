# Upstream issue 243: a distance matrix loaded from a CSV file has no pairwise distances

Status: FILED as https://github.com/jeetsukumaran/DendroPy/issues/243 (2026-09-01).
Patch: https://github.com/jeetsukumaran/DendroPy/pull/245, see
`DENDROPY_PR_2_DICT_PAIRS.md`.

---

## Summary

Load a distance matrix from a CSV file and ask it for its distances, and it tells you it has none. `distances()` returns `[]`, `sum_of_distances()` returns `0`, and `mean_pairwise_distance()` raises `NullAssemblageException: No taxa in assemblage`, on an object that lists its taxa correctly and answers `patristic_distance()` correctly for any pair of them.

The data is loaded, but the matrix's list of taxon pairs is missing. `compile_from_dict` never populates `_all_distinct_mapped_taxa_pairs`, and `from_csv` builds through `compile_from_dict`.

`compile_from_tree` does populate it, so a matrix built from a tree works. The consequence is that the same distances give you a working object or a broken one depending on which constructor was used.

Tested on `main` at 54a5153 (5.0.13), Python 3.13.12, Linux.

## Reproducer

```python
import io
import dendropy

csv = """.,A,B,C,D
A,0,1,2,2
B,1,0,2,2
C,2,2,0,1
D,2,2,1,0
"""

pdm = dendropy.PhylogeneticDistanceMatrix.from_csv(
        io.StringIO(csv),
        is_first_row_column_names=True,
        is_first_column_row_names=True,
        is_allow_new_taxa=True,
        delimiter=",")

print("taxa:                        ", [t.label for t in pdm.taxon_iter()])
print("distinct pairs:              ", list(pdm.distinct_taxon_pair_iter()))
print("distances():                 ", pdm.distances())
print("sum_of_distances():          ", pdm.sum_of_distances())
print("max_pairwise_distance_taxa():", pdm.max_pairwise_distance_taxa())
print("mean_pairwise_distance():    ", pdm.mean_pairwise_distance())
```

Observed:

```
taxa:                         ['A', 'C', 'D', 'B']
distinct pairs:               []
distances():                  []
sum_of_distances():           0
max_pairwise_distance_taxa(): None
Traceback (most recent call last):
  ...
dendropy.utility.error.NullAssemblageException: No taxa in assemblage
```

Expected: six pairs, six distances, a sum of 10, `(A, C)` or another distance-2 pair as the maximum, and an MPD of 5/3.

The distances themselves loaded correctly, so only the pair collection is missing:

```python
>>> a, c = [t for t in pdm.taxon_namespace if t.label in ("A", "C")]
>>> pdm.patristic_distance(a, c)
2.0
```

Building an equivalent matrix from a tree gives the populated collection:

```python
>>> t = dendropy.Tree.get(data="((A:0.5,B:0.5):0.5,(C:0.5,D:0.5):0.5);",
...                       schema="newick")
>>> len(t.phylogenetic_distance_matrix().distances())
6
```

## Mechanism

`compile_from_tree` adds to both collections (`calculate/phylogeneticdistance.py:293`, `:304`, `:307`). `compile_from_dict` adds only to `_mapped_taxa` (`:327`) and never touches `_all_distinct_mapped_taxa_pairs`, which `clear()` left empty at `:243`.

## Impact

Everything that iterates `_all_distinct_mapped_taxa_pairs` is affected:

| method | result on a CSV-loaded matrix |
| --- | --- |
| `mean_pairwise_distance()` | raises `NullAssemblageException` |
| `distances()` | `[]` |
| `sum_of_distances()` | `0` |
| `max_pairwise_distance_taxa()` | `None` |
| `distinct_taxon_pair_iter()` | yields nothing |

`patristic_distance()`, `taxon_iter()` and `mean_nearest_taxon_distance()` reach the data by a different route and are correct.

## Proposed fix

`compile_from_dict` should record the pairs, the way `compile_from_tree` already does. Everything required is available  by the end of the method. The taxa are in `_mapped_taxa`, and the distances between them are in `_taxon_phylogenetic_distances`, so the pairs can be read off the distances:

```python
for t1 in self._mapped_taxa:
    for t2 in self._taxon_phylogenetic_distances[t1]:
        if t1 is not t2:
            self._all_distinct_mapped_taxa_pairs.add(frozenset([t1, t2]))
```

`compile_from_dict` ends by calling `_mirror_lookups()`, which fills in `d[B][A]` wherever the caller supplied only `d[A][B]`. Putting the loop after that call means a caller who supplied one triangle of the matrix still gets every pair. Putting it before would miss any pair the caller happened to write in the other direction.

PR to follow.
