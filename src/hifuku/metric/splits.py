"""Split identity and reference matching for the branch-score metric.

The rep is a rooted binary tree, but the root is arbitrary, so a split is keyed by
its bipartition, not by one side's clade.  XOR a per-leaf value over the leaves
below a node to get ``clade_xor``; the split key is
``min(clade_xor, full_xor ^ clade_xor)``, where ``full_xor`` is the XOR over all
leaves.  A clade and its complement (the two sides of one split) then key the
same, so the key does not depend on where the root sits.

The virtual root sits on one edge and halves it, so the two root-child edges are
the two halves of one unrooted split.  Their lengths are summed for that split
(the root-edge merge), which ``build_split_ref`` and ``split_lengths`` do by
accumulating edge lengths into a per-key total.

Ref: kuhner1994branch (branch score), robinson1981rf (bipartition topology).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hifuku.tree_io import HifukuTree

# FNV-64 constants.
_FNV_OFFSET: int = 14695981039346656037
_FNV_PRIME: int = 1099511628211
_MASK64: int = 0xFFFFFFFFFFFFFFFF


def _collect_subtree_leaves(
    v: int,
    left_child: np.ndarray,
    right_child: np.ndarray,
    n_leaves: int,
) -> list[int]:
    """Return sorted list of leaf indices in the subtree of node v."""
    stack = [v]
    leaves: list[int] = []
    while stack:
        node = stack.pop()
        if node < n_leaves:
            leaves.append(node)
        else:
            lc = int(left_child[node])
            rc = int(right_child[node])
            if lc >= 0:
                stack.append(lc)
            if rc >= 0:
                stack.append(rc)
    return sorted(leaves)


def _fnv64(leaf_indices: list[int]) -> int:
    """FNV-1a 64-bit hash of a sequence of leaf indices."""
    h = _FNV_OFFSET
    for idx in leaf_indices:
        h = ((h ^ idx) * _FNV_PRIME) & _MASK64
    return h


def _leaf_value(global_index: int) -> int:
    """Well-mixed 64-bit value for a leaf, keyed by its global taxon index."""
    return _fnv64([int(global_index)])


def _require_global_indices(tree: HifukuTree) -> np.ndarray:
    if tree.global_leaf_indices is None:
        raise ValueError(
            "split key requires global_leaf_indices; use read_tree to build the tree."
        )
    return tree.global_leaf_indices


def _full_xor(tree: HifukuTree) -> int:
    """XOR of the per-leaf values over all leaves (the whole-taxon-set key)."""
    g = _require_global_indices(tree)
    x = 0
    for i in range(tree.n_leaves):
        x ^= _leaf_value(int(g[i]))
    return x


def _clade_xor(tree: HifukuTree, v: int) -> int:
    """XOR of the per-leaf values over the leaves below node v."""
    g = _require_global_indices(tree)
    if v < tree.n_leaves:
        return _leaf_value(int(g[v]))
    x = 0
    for l in _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves):
        x ^= _leaf_value(int(g[l]))
    return x


def split_key(tree: HifukuTree, v: int, full_xor: int) -> int:
    """Bipartition key of the edge above node v.

    The same for a clade and its complement, so it does not depend on the root.
    """
    c = _clade_xor(tree, v)
    comp = full_xor ^ c
    return c if c < comp else comp


def split_lengths(tree: HifukuTree) -> dict[int, float]:
    """Map each unrooted split of ``tree`` to its total branch length.

    This is the vector form of a tree under the branch score: a tree is the
    lengths it assigns to its splits, and two trees are compared by comparing
    those lengths split by split.  :func:`hifuku.ordination.split_coordinates`
    builds its coordinate matrix from this map, and
    :func:`hifuku.metric.branch_score.compute_normalizers` sums over it.

    The two root-child edges share a key, because they are the two halves of one
    split, so their lengths sum.  Every other split maps to one edge.  The map
    therefore holds ``n_nodes - 2`` entries and describes the unrooted tree.

    **The keys are in ascending order, and that order is part of the contract.**
    A consumer adds the values in the order given, without sorting them again,
    and gets a result that does not depend on the rooting.  Rooting the same tree
    on another edge, or writing the children of a node the other way round,
    visits the nodes in another order, and floating-point addition is not
    associative.  Ascending key order holds a sum steady to the last bit, which
    keeps a tree that sits on a niche boundary in one niche.

    Parameters
    ----------
    tree : HifukuTree
        A tree with ``global_leaf_indices`` set, so its splits key against the
        shared namespace.

    Returns
    -------
    dict[int, float]
        Split key to total branch length, in ascending key order.
    """
    full = _full_xor(tree)
    totals: dict[int, float] = {}
    for v in range(tree.n_nodes - 1):
        k = split_key(tree, v, full)
        el = float(tree.edge_len[v])
        totals[k] = totals.get(k, 0.0) + (el if math.isfinite(el) else 0.0)
    return {k: totals[k] for k in sorted(totals)}


#: The former private name of :func:`split_lengths`.  Kept so that existing
#: analysis code keeps working; new code uses the public name.
_split_lengths = split_lengths


def clade_hash(tree: HifukuTree, v: int) -> int:
    """64-bit FNV hash of the clade at node v (one side of the split).

    Keyed by ``tree.global_leaf_indices`` so the same biological clade hashes the
    same across genes.  Root-dependent; the metric uses ``split_key`` instead.
    """
    g = _require_global_indices(tree)
    if v < tree.n_leaves:
        return _fnv64([int(g[v])])
    local_leaves = _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves)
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
    """
    acc = split_lengths(tree)          # already in ascending key order
    keys = list(acc)
    ref_hashes = np.array(keys, dtype=np.uint64)
    ref_lengths = np.array([acc[k] for k in keys], dtype=np.float32)
    C = float(np.dot(ref_lengths.astype(np.float64), ref_lengths.astype(np.float64)))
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
    full = _full_xor(tree)
    out = np.zeros(tree.n_nodes, dtype=np.float32)
    for v in range(tree.n_nodes - 1):
        h = np.uint64(split_key(tree, v, full))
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
    full = _full_xor(tree)
    ref_set = set(int(h) for h in ref.ref_hashes.tolist())
    keys = {split_key(tree, v, full) for v in range(tree.n_nodes - 1)}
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
