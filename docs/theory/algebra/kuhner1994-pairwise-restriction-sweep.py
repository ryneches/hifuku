"""Pairwise leaf-set restriction as a masked sweep over the unrestricted tree.

The device holds one walking tree over the gene's taxa and compares it with each
of three anchors.  Each anchor shares a different subset of those taxa, so each
comparison is made on a different restricted tree.  Building three restricted
trees on the device is not practical.  This script checks that the same numbers
come out of one sweep over the unrestricted tree, with the leaves outside the
shared set contributing nothing.

The claim has four parts, for a walking tree T, an anchor R, and their shared
taxa S:

1. Masked XOR.  Give leaf i the value ``_leaf_value(global_index(i))`` when it is
   in S and zero when it is not.  Then the XOR below any node equals the XOR
   below the matching node of ``T.restrict(S)``.  Zero is the identity of XOR, so
   a leaf outside S adds nothing, which is what suppressing it does.

2. Surviving edges.  Edge v of T induces a split of ``T.restrict(S)`` exactly
   when its masked XOR is neither zero nor the whole of S.

3. Chain sums.  Restriction removes each node of degree two and adds its length
   to the survivor, so several edges of T carry one split of ``T.restrict(S)``.
   Those edges form a chain, and a chain is exactly a run of nodes whose masked
   XOR does not change.  Summing along the run gives the restricted length.

4. The branch-score parts.  A, B, the shared-split count, and the
   Robinson-Foulds distance built from the runs equal the ones
   ``branch_score._shared_parts`` reads from the restricted trees.

Every part is checked against that function on real neighbor-joining trees whose
taxon sets differ, and on random trees.

Ref: kuhner1994branch (clade branch score).
Ref: robinson1981rf (topological distance).
"""
from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from hifuku.metric.branch_score import _shared_parts
from hifuku.metric.splits import (_leaf_value, build_split_ref,
                                  combine_leaf_values, complement_value,
                                  split_lengths)


def masked_sweep(walk, anchor, ref_precision="float64"):
    """``(A, B, shared, n_split_walk)`` from one sweep over the unrestricted tree.

    Mirrors what the device would do: mask the leaf values to the shared taxa,
    XOR up the tree, then read one split per run of equal XOR.

    ``ref_precision`` selects how the anchor's split lengths are read.
    ``float64`` isolates the sweep itself.  ``float32`` adds the quantization the
    device reference table carries.
    """
    shared_labels = set(walk.leaf_labels) & set(anchor.leaf_labels)

    # Part 1: the masked leaf values.
    x = np.zeros(walk.n_nodes, dtype=np.uint64)
    for i in range(walk.n_leaves):
        if walk.names[i] in shared_labels:
            x[i] = _leaf_value(int(walk.global_leaf_indices[i]))

    # The value of a node combines the two below it, so one post-order pass
    # fills the tree.
    order = list(walk.node_order) + [walk.root]
    for v in order:
        lc, rc = int(walk.left_child[v]), int(walk.right_child[v])
        x[v] = np.uint64(combine_leaf_values(int(x[lc]), int(x[rc])))
    full = x[walk.root]

    length = np.where(np.isfinite(walk.edge_len), walk.edge_len, 0.0)

    # Part 3: sum along each run of equal value.  A node continues the run of
    # the one child whose value matches its own; the other child holds no shared
    # taxa.
    acc = np.zeros(walk.n_nodes, dtype=np.float64)
    for i in range(walk.n_leaves):
        acc[i] = length[i]
    for v in order:
        lc, rc = int(walk.left_child[v]), int(walk.right_child[v])
        run = 0.0
        if x[lc] != 0 and x[lc] == x[v]:
            run = acc[lc]
        elif x[rc] != 0 and x[rc] == x[v]:
            run = acc[rc]
        acc[v] = length[v] + run

    # Part 2 and the run head: an edge carries a split when its value is neither
    # empty nor everything, and it heads its run when its parent's differs.
    def survives(v):
        return x[v] != 0 and x[v] != full

    def heads_run(v):
        p = int(walk.parent[v])
        return p < 0 or x[p] != x[v]

    lengths_by_key: dict[int, float] = {}
    for v in range(walk.n_nodes):
        if v == walk.root or not survives(v) or not heads_run(v):
            continue
        key = int(min(int(x[v]), complement_value(int(full), int(x[v]))))
        # The two root children are the two halves of one unrooted split and key
        # the same, so this accumulates both into one entry.
        lengths_by_key[key] = lengths_by_key.get(key, 0.0) + acc[v]

    restricted_anchor = anchor.restrict(sorted(shared_labels))
    if ref_precision == "float32":
        # What the device holds: ``build_split_ref`` stores lengths in float32,
        # which sets the accuracy of B on the device.
        ref = build_split_ref(restricted_anchor)
        ref_len = dict(zip(ref.ref_hashes.tolist(), ref.ref_lengths.tolist()))
    else:
        ref_len = split_lengths(restricted_anchor)

    A = sum(L * L for L in lengths_by_key.values())
    B = 0.0
    shared = 0
    for key in sorted(lengths_by_key):
        r = ref_len.get(key)
        if r is not None:
            B += lengths_by_key[key] * float(r)
            shared += 1
    return A, B, shared, len(lengths_by_key)


# The two sides add the same terms in different orders.  The host sums a split
# map in ascending key order, which is part of the contract of
# ``splits.split_lengths``; the sweep sums in node order.  Floating-point
# addition is not associative, so agreement is to round-off over the number of
# splits, not to the last bit.
_REL_TOL = 1e-12


def check(walk, anchor, label):
    """Compare the sweep against the restriction the host metric performs.

    Reports the sweep read at both precisions.  The first column is the sweep
    alone and holds it to round-off.  The second adds the float32 anchor
    reference table the device carries, and is the accuracy the device inherits
    from its storage rather than from this algorithm.
    """
    want = _shared_parts(walk, anchor)
    assert want is not None, f"{label}: too few shared taxa to compare"
    A_want, B_want, C_want, rf_want, n_shared = want

    A_got, B_got, shared_got, n_split_walk = masked_sweep(walk, anchor)
    _, B_f32, shared_f32, _ = masked_sweep(walk, anchor, ref_precision="float32")

    n_split_anchor = len(split_lengths(
        anchor.restrict(sorted(set(walk.leaf_labels) & set(anchor.leaf_labels)))))
    rf_got = n_split_walk + n_split_anchor - 2 * shared_got

    d_A = abs(A_got - A_want) / max(1e-300, abs(A_want))
    d_B = abs(B_got - B_want) / max(1e-300, abs(B_want))
    d_B32 = abs(B_f32 - B_want) / max(1e-300, abs(B_want))
    ok = (d_A <= _REL_TOL and d_B <= _REL_TOL and rf_got == rf_want
          and shared_f32 == shared_got)
    print(f"{label:>34}  n_shared {n_shared:4d}  "
          f"rel err A {d_A:8.1e}  B {d_B:8.1e}  "
          f"B(f32 table) {d_B32:8.1e}  "
          f"RF {rf_got:5.0f} / {rf_want:5.0f}   {'ok' if ok else 'MISMATCH'}")
    return ok


def ncldv_pairs():
    from hifuku.alignment import load_alignment
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable
    D = Path("notebooks/data/ncldv_markers")
    labels = ["pATPase-polinto", "rnapol1", "tf2s", "capsid", "dnapol", "vltf3"]
    tt = TaxonTable()
    trees = {}
    for lbl in labels:
        aln = load_alignment(str(D / f"{lbl}.faa"), tt)
        t = nj_tree(aln, tt)
        from hifuku.archive import _set_global_leaf_indices
        _set_global_leaf_indices(t, tt)
        trees[lbl] = t
    # Both directions.  The sweep runs over the first tree and looks up the
    # second, so the two orders exercise different trees and are not one case.
    for a, b in itertools.permutations(labels, 2):
        yield trees[a], trees[b], f"{a} vs {b}"


def random_pairs(n_pairs=12, n_taxa=40, drop=8, seed=0):
    """Two random trees over overlapping taxon sets, from one shared namespace."""
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    rng = np.random.default_rng(seed)
    tt = TaxonTable()
    names = [f"t{i}" for i in range(n_taxa)]

    def random_tree(labels):
        pool = [f"{lbl}:{rng.uniform(0.01, 0.4):.6f}" for lbl in labels]
        while len(pool) > 1:
            i, j = rng.choice(len(pool), 2, replace=False)
            i, j = int(i), int(j)
            a, b = pool[max(i, j)], pool[min(i, j)]
            for k in sorted((i, j), reverse=True):
                pool.pop(k)
            pool.append(f"({a},{b}):{rng.uniform(0.01, 0.4):.6f}")
        t = read_tree(pool[0].rsplit(":", 1)[0] + ";", tt, from_string=True)
        _set_global_leaf_indices(t, tt)
        return t

    for _ in range(n_pairs):
        keep_a = sorted(rng.choice(names, n_taxa - rng.integers(0, drop),
                                   replace=False))
        keep_b = sorted(rng.choice(names, n_taxa - rng.integers(0, drop),
                                   replace=False))
        yield random_tree(keep_a), random_tree(keep_b), "random pair"


if __name__ == "__main__":
    from hifuku.constants import METRIC_MIN_SHARED_TAXA
    print(f"minimum shared taxa for a defined distance: "
          f"{METRIC_MIN_SHARED_TAXA}\n")
    results = []
    print("neighbor-joining trees of the NCLDV markers")
    for walk, anchor, label in ncldv_pairs():
        if len(set(walk.leaf_labels) & set(anchor.leaf_labels)) \
                < METRIC_MIN_SHARED_TAXA:
            continue
        results.append(check(walk, anchor, label))
    print("\nrandom trees over overlapping taxon sets")
    for walk, anchor, label in random_pairs():
        if len(set(walk.leaf_labels) & set(anchor.leaf_labels)) \
                < METRIC_MIN_SHARED_TAXA:
            continue
        results.append(check(walk, anchor, label))
    print(f"\n{sum(results)} of {len(results)} agree")
    sys.exit(0 if all(results) and results else 1)
