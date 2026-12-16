"""Matching one tree's splits against a reference tree's, for the branch score.

A tree names its own splits.  ``HifukuTree.split_lengths`` gives the map from
split key to total branch length, and ``HifukuTree.split_key`` keys one edge;
the key and the value algebra behind it live with the tree, in ``tree_io``,
because a split is a property of the tree rather than of any comparison.

What lives here is the comparison.  A reference tree is turned once into a
sorted table of its split keys and lengths (:class:`SplitRef`), and a walking
tree is measured against that table: which of its edges carry a split the
reference also holds (:func:`compute_shared`), and what length the reference
gives the split at each of its nodes (:func:`init_ref_len_by_node`).  The device
reads the same table, which is why it is sorted and why the lengths are float32.

Ref: kuhner1994branch (branch score), robinson1981rf (bipartition topology).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hifuku.tree_io import HifukuTree, _collect_subtree_leaves

# FNV-64 constants, for the root-dependent clade hash below.
_FNV_OFFSET: int = 14695981039346656037
_FNV_PRIME: int = 1099511628211
_MASK64: int = 0xFFFFFFFFFFFFFFFF


def _fnv64(leaf_indices: list[int]) -> int:
    """FNV-1a 64-bit hash of a sequence of leaf indices."""
    h = _FNV_OFFSET
    for idx in leaf_indices:
        h = ((h ^ idx) * _FNV_PRIME) & _MASK64
    return h


def clade_hash(tree: HifukuTree, v: int) -> int:
    """64-bit FNV hash of the clade at node v (one side of the split).

    Keyed by ``tree.global_leaf_indices`` so the same biological clade hashes the
    same across genes.  Root-dependent, and over an ordered list of leaves rather
    than combined one leaf at a time, so it names a clade rather than a split.
    The metric uses ``HifukuTree.split_key`` instead.
    """
    g = tree._require_global_indices()
    if v < tree.n_leaves:
        return _fnv64([int(g[v])])
    local_leaves = _collect_subtree_leaves(
        v, tree.left_child, tree.right_child, tree.n_leaves)
    global_leaves = sorted(int(g[l]) for l in local_leaves)
    return _fnv64(global_leaves)


@dataclass
class SplitRef:
    """
    Precomputed reference data for the branch-score metric.

    Attributes
    ----------
    n_nodes : int
        Total nodes in the reference tree (2 * n_leaves - 1).
    n_leaves : int
        Leaf count of the reference tree.
    ref_hashes : np.ndarray
        uint64, sorted ascending.  One entry per unrooted split of the reference
        tree (the two root-child edges share a key, so there are n_nodes - 2).
    ref_lengths : np.ndarray
        float32.  ref_lengths[i] is the total branch length for the split with
        key ref_hashes[i].
    C : float
        sum(ref_lengths^2).  Constant term in the distance formula.
    """
    n_nodes: int
    n_leaves: int
    ref_hashes: np.ndarray   # uint64, sorted
    ref_lengths: np.ndarray  # float32
    C: float


def build_split_ref(tree: HifukuTree) -> SplitRef:
    """
    Build reference data from the reference (anchor) tree.

    Returns a ``SplitRef``: a sorted table of (split_key, total_length) over the
    reference tree's unrooted splits, with the root-child edges merged.

    ``C`` is the sum of the squared float32 lengths, correctly rounded to
    float64.  The square of a float32 value is exact in float64, and
    ``math.fsum`` keeps the sum of the squares exact, then rounds it once.  The
    value is thus fixed by the lengths alone, not by an order of summation, and
    any correctly rounded sum gives the same bits.  The browser computes ``C``
    with its own correctly rounded sum (docs/app/inputs.js).

    Ref: shewchuk1997adaptive (Theorem 7, TWO-SUM; Theorem 10, GROW-EXPANSION).
    """
    acc = tree.split_lengths()        # already in ascending key order
    keys = list(acc)
    ref_hashes = np.array(keys, dtype=np.uint64)
    ref_lengths = np.array([acc[k] for k in keys], dtype=np.float32)
    C = math.fsum(x * x for x in ref_lengths.astype(np.float64).tolist())
    return SplitRef(
        n_nodes=tree.n_nodes,
        n_leaves=tree.n_leaves,
        ref_hashes=ref_hashes,
        ref_lengths=ref_lengths,
        C=C,
    )


def init_ref_len_by_node(tree: HifukuTree, ref: SplitRef) -> np.ndarray:
    """
    Compute ref_len_by_node for a chain tree against a reference.

    Returns float32 (n_nodes,).  Entry v is the reference split length for the
    split at edge v (0.0 if the split is absent from the reference).  The two
    root-child nodes share a key, so each gets the reference's merged length for
    that split.  Root entry is 0.0 (root has no edge).
    """
    full = tree.full_value()
    out = np.zeros(tree.n_nodes, dtype=np.float32)
    for v in range(tree.n_nodes - 1):
        h = np.uint64(tree.split_key(v, full))
        idx = _host_lookup(h, ref.ref_hashes)
        if idx >= 0:
            out[v] = ref.ref_lengths[idx]
    return out


def compute_shared(tree: HifukuTree, ref: SplitRef) -> int:
    """Count the tree's unrooted splits that are also in the reference.

    Counts distinct split keys (the root-child pair counts once), reusing the
    reference lookup.  Leaf splits match for any tree on the same taxa, so they
    cancel out of the Robinson-Foulds count: RF = |S1| + |S2| - 2 * shared.
    """
    full = tree.full_value()
    ref_set = set(int(h) for h in ref.ref_hashes.tolist())
    keys = {tree.split_key(v, full) for v in range(tree.n_nodes - 1)}
    return sum(1 for k in keys if k in ref_set)


def _host_lookup(h: np.uint64, ref_hashes: np.ndarray) -> int:
    """Binary search for h in sorted ref_hashes.  Returns index or -1."""
    lo, hi = 0, len(ref_hashes) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = ref_hashes[mid]
        if v == h:
            return mid
        elif v < h:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
