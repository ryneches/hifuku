# Upstream issue 242: `PhylogeneticDistanceMatrix` results depend on object memory addresses

Status: FILED as https://github.com/jeetsukumaran/DendroPy/issues/242 (2026-09-01).
The filed text was edited before submission: section headings renamed
("Not intended, I think?", "Impact", "Discovery"), the package-wide sweep
claim softened to "it does not appear that" and "seems to be specific to this
class", and Discovery rewritten around the checkpoint and concurrency hunt.
Patch: https://github.com/jeetsukumaran/DendroPy/pull/244, see
`DENDROPY_PR_1_TAXON_ORDER.md`.

---

## Summary

`PhylogeneticDistanceMatrix` stores its taxa and its taxon pairs in `set` objects. `Taxon.__hash__` returns `id(self)`, so those sets iterate in memory address order, and the address of a taxon changes from one process to the next.

Reading the same file twice can therefore give two different answers. Seven public results are affected, including `nj_tree()`, `upgma_tree()`, and the row and column order that `write_csv()` writes.

For `nj_tree()` this is not limited to branch lengths. When two Q values tie, the tie is broken by whichever taxon happens to sit earlier in memory, so the returned **topology** changes between runs.

`PYTHONHASHSEED` does not affect this. Identity hashing does not go through the randomized hash, so setting the variable is not a workaround.

Tested on `main` at 54a5153 (5.0.13), Python 3.13.12, Linux.

## Reproducer 1: the topology changes

This matrix is symmetric under exchanging `b` and `c`, so `Q(a,b) == Q(a,c)` exactly. Both joins are correct NJ answers; which one is returned should not depend on the allocator.

```python
import dendropy

LABELS = ["a", "b", "c", "d", "e"]
D = {
    ("a", "b"): 1.0, ("a", "c"): 1.0, ("b", "c"): 2.0,
    ("a", "d"): 3.0, ("a", "e"): 3.0,
    ("b", "d"): 3.0, ("c", "d"): 3.0,
    ("b", "e"): 3.0, ("c", "e"): 3.0,
    ("d", "e"): 3.0,
}

def build():
    tns = dendropy.TaxonNamespace()
    taxa = {x: tns.require_taxon(label=x) for x in LABELS}
    d = {t: {t: 0.0} for t in taxa.values()}
    for (a, b), v in D.items():
        d[taxa[a]][taxa[b]] = v
        d[taxa[b]][taxa[a]] = v
    pdm = dendropy.PhylogeneticDistanceMatrix()
    pdm.compile_from_dict(distances=d, taxon_namespace=tns)
    return pdm

def splits(tree):
    out = set()
    for nd in tree:
        leaves = frozenset(t.taxon.label for t in nd.leaf_iter())
        if 1 < len(leaves) < len(LABELS):
            out.add(frozenset([leaves, frozenset(set(LABELS) - leaves)]))
    return frozenset(out)

from collections import Counter
seen = Counter(splits(build().nj_tree()) for _ in range(200))
print("%d distinct topologies from 200 builds of the same matrix" % len(seen))
```

Observed:

```
2 distinct topologies from 200 builds of the same matrix
```

175 of the 200 gave the split `AC|BDE` and 25 gave `AB|CDE`.

## Reproducer 2: the written CSV changes

```python
import io, dendropy

NEWICK = ("(((a:0.11,b:0.07):0.05,(c:0.09,d:0.13):0.04):0.06,"
          "((e:0.12,f:0.08):0.03,(g:0.10,h:0.14):0.05):0.07);")

def header():
    tree = dendropy.Tree.get(data=NEWICK, schema="newick")
    out = io.StringIO()
    tree.phylogenetic_distance_matrix().write_csv(out)
    return out.getvalue().splitlines()[0]

print(len(set(header() for _ in range(200))), "distinct column orders")
```

The same tree writes its columns in different orders across builds.

## Mechanism

1. `clear()` creates `self._mapped_taxa = set()` and `self._all_distinct_mapped_taxa_pairs = set()` (`calculate/phylogeneticdistance.py:242`).
2. `Taxon.__hash__` returns `id(self)` (`datamodel/taxonmodel.py:1720`).
3. Class methods then iterate over those two sets, and each one puts the result in the order it received.

For `nj_tree` specifically, the node pool is built at line 980 and the Q scan at line 1008 uses `if min_q is None or qvalue < min_q`. The strict `<` keeps the first minimum in pool order, so an exact tie resolves by address.

Near-ties are also at risk. The row sums `_nj_xsub` accumulate in pool order at line 997, and each floating-point addition rounds its result, so a sum is only approximately associative: adding the same values in a different order can land a few bits apart. Two runs therefore compute Q values that differ in their last bits, which is enough to flip a comparison between two nearly equal Q values, and which also shows up as branch lengths differing in their final digits.

`upgma_tree` repeats both patterns at lines 1124 and 1142.

## Scope

I substituted an explicitly ordered container for the two sets and permuted it, which separates the question from the accident of where objects land. On a matrix built from a tree, 7 of 11 public results are functions of that order:

| result | depends on iteration order |
| --- | --- |
| `nj_tree()` | yes |
| `upgma_tree()` | yes |
| `write_csv()` | yes |
| `as_data_table()` | yes |
| `taxon_iter()` | yes |
| `distinct_taxon_pair_iter()` | yes |
| `distances()` | yes |
| `sum_of_distances()` | no |
| `mean_pairwise_distance()` | no |
| `max_pairwise_distance_taxa()` | no, unless two pairs tie |

The three that do not vary are order-insensitive reductions over the same data.

I looked around DendoPy for other loops that iterate a set of identity-hashed objects. The other cases are in `model/reconcile.py` and `datamodel/charmatrixmodel.py`. Both are set unions and dictionary deletions, and it does not appear that the order reaches a result. `Bipartition` hashes by its split bitmask rather than by identity, so collections of bipartitions are not affected. So, the problem seems to be specific to this class.

## Not intended, I think?

The published documentation for the class is generated with `autoclass :members:`, so the API documentation is the docstrings. None of them states that the order of taxa is arbitrary or unspecified. `taxon_iter` carries a caveat, but about which taxa are included rather than in what order: "Iterates over taxa in matrix. Note that this could be a subset of the taxa in the associated taxon namespace." The `nj_tree` documentation cites Saitou and Nei (1987) and does not describe a tie-breaking rule.

## Impact

Any workflow that derives a tree from distances and compares it to something else inherits the nondeterminism, and a published analysis reporting an NJ tree from a distance matrix is not reproducible from the same input.

It is worse for concurrent work, and quietly so. Nothing here is a data race, and a single process stays self-consistent, so nothing looks wrong from inside one run. But each worker in a multiprocessing pool, each task in a cluster array, and each retry of a failed job walks its taxa in its own order. Independent replicates of what should be identical work therefore disagree with one another, results cannot be cached or reused across processes because a cache hit is not reproducible, and a checkpointed run resumed in a fresh process does not continue the tree the earlier process built. No seed can restore agreement, because there is no seed.

## Discovery

I encountered this bug when building neighbor-joining trees from each of several gene alignments and using those trees as fixed reference points for a coordinate system. A last-bit difference in one reference tree moves a derived distance by one ulp, which is enough to move a point sitting on a bin boundary into the neighboring bin. This caused all kinds of confusion and suffering when restarting from a checkpoint, and was finally exposed when hunting down concurrency bugs in parallel processes.

## Proposed fix

Store both collections in `dendropy.utility.container.OrderedSet`, and sort them into taxon namespace order once at the end of `compile_from_tree` and `compile_from_dict`. `TaxonNamespace.accession_index` is the natural key. It is assigned when a taxon enters the namespace, so it is stable across runs. It distinguishes taxa that share a label, which a sort by label does not.

Fixing only the node pool in `nj_tree` and `upgma_tree` is not enough. I tried that first, and the two tree builders became deterministic while the other five results did not.

I have a patch and tests, and will open a pull request.
