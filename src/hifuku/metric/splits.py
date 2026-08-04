"""Split identity and reference matching for the branch-score metric.

Each non-root node v of a rooted binary tree defines a clade: the set of leaf
indices in its subtree.  A clade is keyed by the FNV-64 hash of its sorted global
leaf indices, so the same biological clade keys the same regardless of the gene's
local leaf numbering.  ``SplitRef`` holds one tree's clade keys and branch lengths
as a sorted table for O(log n) lookup, shared by the host and device paths.

Root convention: the rep places the virtual root on an internal edge and keys
each root child's clade separately.  This makes the key clade-based rather than
bipartition-based (see PLAN_UNROOTED.md).

Ref: kuhner1994branch (branch score), robinson1981rf (topology score).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hifuku.tree_io import HifukuTree

# FNV-64 constants.
_FNV_OFFSET: int = 14695981039346656037
_FNV_PRIME: int = 1099511628211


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
        h = ((h ^ idx) * _FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def clade_hash(tree: HifukuTree, v: int) -> int:
    """
    64-bit hash identifying the clade at node v using global taxon indices.

    Uses ``tree.global_leaf_indices`` so that the same biological clade
    (same set of taxon labels) produces the same hash regardless of which
    gene's tree it appears in.  ``tree.global_leaf_indices`` must be set
    (i.e. the tree must have been built via ``read_tree``).
    """
    if tree.global_leaf_indices is None:
        raise ValueError(
            "clade_hash requires global_leaf_indices; use read_tree to build the tree."
        )
    if v < tree.n_leaves:
        return _fnv64([int(tree.global_leaf_indices[v])])
    local_leaves = _collect_subtree_leaves(v, tree.left_child, tree.right_child, tree.n_leaves)
    global_leaves = sorted(int(tree.global_leaf_indices[l]) for l in local_leaves)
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
        uint64, shape (n_nodes - 1,), sorted ascending.  One entry per
        non-root node of the reference tree.
    ref_lengths : np.ndarray
        float32, shape (n_nodes - 1,).  ref_lengths[i] is the reference
        branch length for the clade with hash ref_hashes[i].
    C : float
        sum(ref_lengths^2).  Constant term in the distance formula.
    """
    n_nodes: int
    n_leaves: int
    ref_hashes: np.ndarray   # uint64 (n_nodes - 1,) sorted
    ref_lengths: np.ndarray  # float32 (n_nodes - 1,)
    C: float


def build_split_ref(tree: HifukuTree) -> SplitRef:
    """
    Build reference data from the reference (anchor) tree.

    Returns a ``SplitRef``: a sorted hash table of (clade_hash, branch_length)
    pairs over the reference tree's non-root nodes.
    """
    n = tree.n_nodes
    n_entries = n - 1  # all nodes except root

    hashes = np.empty(n_entries, dtype=np.uint64)
    lengths = np.empty(n_entries, dtype=np.float32)

    for v in range(n_entries):
        h = clade_hash(tree, v)
        el = float(tree.edge_len[v])
        hashes[v] = np.uint64(h)
        lengths[v] = np.float32(el if math.isfinite(el) else 0.0)

    order = np.argsort(hashes, kind="stable")
    hashes = hashes[order]
    lengths = lengths[order]

    C = float(np.dot(lengths.astype(np.float64), lengths.astype(np.float64)))

    return SplitRef(
        n_nodes=n,
        n_leaves=tree.n_leaves,
        ref_hashes=hashes,
        ref_lengths=lengths,
        C=C,
    )


def init_ref_len_by_node(tree: HifukuTree, ref: SplitRef) -> np.ndarray:
    """
    Compute ref_len_by_node for a chain tree against a reference.

    Returns float32 (n_nodes,).  Entry v is the reference branch length for
    the clade at edge v (0.0 if the clade is absent from the reference).
    Root entry is 0.0 (root has no edge).
    """
    n = tree.n_nodes
    out = np.zeros(n, dtype=np.float32)
    for v in range(n - 1):
        h = np.uint64(clade_hash(tree, v))
        idx = _host_lookup(h, ref.ref_hashes)
        if idx >= 0:
            out[v] = ref.ref_lengths[idx]
    return out


def compute_shared(tree: HifukuTree, ref: SplitRef) -> int:
    """Count the tree's splits that are also in the reference.

    Counts the non-root nodes v of ``tree`` whose clade hash is found in ``ref``,
    reusing the same lookup as ``init_ref_len_by_node``.  Leaf splits match for
    any tree on the same taxa, so they cancel out of the Robinson-Foulds count
    derived from this: RF = (n1 - 1) + (n2 - 1) - 2 * shared.
    """
    shared = 0
    for v in range(tree.n_nodes - 1):
        h = np.uint64(clade_hash(tree, v))
        if _host_lookup(h, ref.ref_hashes) >= 0:
            shared += 1
    return shared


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
