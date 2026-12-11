"""Reading a walking tree against an anchor's split table, on the device.

A chain names its own splits.  ``chain_tree`` holds the value a leaf carries,
the rule that combines two clades, the complement that canonicalizes a split
against its other side, and the post-order sweeps that fill a whole chain.  This
module reads those values against a reference table.

    ``branch_score_parts_device``  A, the three B values and the three shared
                                   counts of one chain against three anchors
    ``masked_parts_device``        the same parts against one anchor, on the
                                   taxa that anchor shares with the tree
    ``normalized_s_sq_device``     the squared distance those parts give
    ``ref_index_device``           where a key sits in a sorted anchor table

The scalars are read whenever they are wanted rather than carried alongside the
tree, so a move writes the tree and nothing else and the two cannot disagree.

Ref: kuhner1994branch (branch score; equation 1 and rooted extension).
"""
from __future__ import annotations

import math

import numba
from numba import cuda

from hifuku.chain_tree import (
    combine_leaf_values_device,
    complement_value_device,
    fill_clade_value_device,
    leaf_value_device,
    masked_sweep_device,
)
from hifuku.constants import _BRANCH_SCORE_SNAP
from hifuku.precision import anchor_snap

#: The anchor snap's threshold, c0 + c1 n for n splits (precision.anchor_snap).
_ANCHOR_SNAP_C0, _ANCHOR_SNAP_C1 = anchor_snap()


@cuda.jit(device=True)
def ref_index_device(
    h: numba.uint64,
    ref_hashes,       # uint64 (n_ref,)
    n_ref: numba.int32,
) -> numba.int32:
    """
    Position of hash h in ref_hashes, or -1 when the table does not hold it.

    Binary search; ref_hashes must be sorted ascending.  A caller that wants
    both whether the split is shared and what length the reference gives it
    reads the position once rather than searching twice.
    """
    lo = numba.int32(0)
    hi = numba.int32(n_ref) - numba.int32(1)
    while lo <= hi:
        mid = numba.int32((numba.int32(lo) + numba.int32(hi)) >> numba.int32(1))
        v = numba.uint64(ref_hashes[mid])
        if v == h:
            return mid
        elif v < h:
            lo = mid + numba.int32(1)
        else:
            hi = mid - numba.int32(1)
    return numba.int32(-1)


@cuda.jit(device=True)
def lookup_ref_len_device(
    h: numba.uint64,
    ref_hashes,       # uint64 (n_ref,)
    ref_lengths,      # float32 (n_ref,)
    n_ref: numba.int32,
) -> numba.float32:
    """
    Binary search for hash h in ref_hashes.  Returns ref_lengths[idx] or 0.

    ref_hashes must be sorted ascending.  Thread 0 only.
    """
    idx = ref_index_device(h, ref_hashes, n_ref)
    if idx < numba.int32(0):
        return numba.float32(0.0)
    return ref_lengths[idx]


@cuda.jit(device=True)
def ref_contains_device(
    h: numba.uint64,
    ref_hashes,       # uint64 (n_ref,)
    n_ref: numba.int32,
) -> numba.int32:
    """
    Membership test for hash h in ref_hashes: 1 if present, else 0.

    Unlike ``lookup_ref_len_device``, the result does not depend on the stored
    branch length, so a shared split with a zero-length reference edge still
    counts.  Used for the Robinson-Foulds shared-split count.  ref_hashes must
    be sorted ascending.
    """
    if ref_index_device(h, ref_hashes, n_ref) < numba.int32(0):
        return numba.int32(0)
    return numba.int32(1)


@cuda.jit(device=True)
def restricted_root_children_device(m, left_child, right_child, clade_value,
                                    n_leaves, n_nodes):
    """The two edges either side of where the restricted tree is rooted.

    One split of the restricted tree is named twice, by the two edges either
    side of its root, and those two runs join and count once.  That place is not
    always the walking tree's own root: when one side of the root holds none of
    the shared taxa, restriction removes it and the restricted tree is rooted
    further down.  The descent finds the node that carries the whole shared set
    and still has both sides of it below.

    Reads the masked clade values, so a sweep must have filled them.  Runs on
    one thread; the walk down a tree is short beside the parts loop below.
    """
    root = numba.int32(n_nodes) - numba.int32(1)
    full = clade_value[m, root]
    seat = root
    while seat >= numba.int32(n_leaves):
        lc = numba.int32(left_child[m, seat])
        rc = numba.int32(right_child[m, seat])
        if clade_value[m, lc] == full:
            seat = lc
        elif clade_value[m, rc] == full:
            seat = rc
        else:
            break
    return numba.int32(left_child[m, seat]), numba.int32(right_child[m, seat])


@cuda.jit(device=True)
def masked_parts_strided_device(ti, n_threads, m, parent, clade_value, run_len,
                                full, rc1, rc2, ref_hashes, ref_lengths, n_ref,
                                n_nodes):
    """One thread's share of the branch-score parts against one reference.

    Returns ``(A, B, shared, n_split)`` summed over the edges this thread took.
    The edges are independent once the sweep has filled the masked values, so
    each thread takes a stride of them and the caller adds the parts across the
    block.  A single thread reads them all by passing ``ti = 0, n_threads = 1``.

    Each edge keys its own split and looks it up once, which gives both whether
    the reference holds that split and what length it gives it.  That lookup is
    a binary search over the reference table and is what the stride is for.

    An edge carries a split of the restricted tree when its masked value is
    neither empty nor the whole shared set, and it heads its run when its
    parent's value differs from its own.  ``rc1`` and ``rc2`` come from
    :func:`restricted_root_children_device`: the length of the second is added
    onto the first and the second is skipped, so their shared split counts once
    and carries its whole length.

    Ref: kuhner1994branch (branch score distance), robinson1981rf (shared splits).
    """
    A = numba.float64(0.0)
    B = numba.float64(0.0)
    shared = numba.int32(0)
    n_split = numba.int32(0)
    for v in range(ti, numba.int32(n_nodes) - numba.int32(1), n_threads):
        x = clade_value[m, v]
        if x == numba.uint64(0) or x == full:
            continue
        p = numba.int32(parent[m, v])
        if p >= numba.int32(0) and clade_value[m, p] == x:
            continue                      # the run continues above this node
        if numba.int32(v) == rc2:
            continue                      # merged into the other root child
        length = numba.float64(run_len[m, v])
        if numba.int32(v) == rc1:
            length += numba.float64(run_len[m, rc2])
        comp = complement_value_device(numba.uint64(full), x)
        key = x if x < comp else comp
        A += length * length
        n_split += numba.int32(1)
        idx = ref_index_device(key, ref_hashes, numba.int32(n_ref))
        if idx >= numba.int32(0):
            B += length * numba.float64(ref_lengths[idx])
            shared += numba.int32(1)
    return A, B, shared, n_split


@cuda.jit(device=True)
def masked_parts_device(m, node_order, parent, left_child, right_child,
                        edge_len, leaf_value, clade_value, run_len,
                        ref_hashes, ref_lengths, n_ref, n_leaves, n_nodes):
    """Branch-score parts of chain ``m`` against one reference.  One thread.

    Returns ``(A, B, shared, n_split)``, all read on the taxa the two hold in
    common.  ``A`` is the squared length of the tree's split-length vector,
    ``B`` its inner product with the reference's, ``shared`` the count of splits
    they agree on, and ``n_split`` the number of splits the restricted tree
    holds.  These are the numbers ``branch_score._shared_parts`` reads from the
    restricted pair, and the reference table comes from the reference tree
    restricted to the same taxa.

    The three phases run here in order on one thread, which is what a caller
    wants when it holds one tree and no block to spread the work over.  A kernel
    with a block calls them separately, so that the parts loop takes a stride
    per thread.

    Ref: kuhner1994branch (branch score distance), robinson1981rf (shared splits).
    """
    masked_sweep_device(m, node_order, edge_len, leaf_value, n_leaves,
                        clade_value, run_len)
    rc1, rc2 = restricted_root_children_device(
        m, left_child, right_child, clade_value, n_leaves, n_nodes)
    full = clade_value[m, numba.int32(n_nodes) - numba.int32(1)]
    return masked_parts_strided_device(
        numba.int32(0), numba.int32(1), m, parent, clade_value, run_len,
        full, rc1, rc2, ref_hashes, ref_lengths, n_ref, n_nodes)


@cuda.jit(device=True)
def branch_score_parts_device(ti, n_threads, m, left_child, right_child,
                              edge_len, n_nodes, clade_value,
                              rh1, rl1, rh2, rl2, rh3, rl3, n_ref):
    """One thread's share of the branch-score parts of chain ``m``.

    Returns ``(A, B1, B2, B3, shared1, shared2, shared3)`` summed over the edges
    this thread took.  ``A`` is the squared length of the tree's split-length
    vector, ``Bk`` its inner product with anchor ``k``'s, and ``sharedk`` the
    count of splits the two hold in common.  The edges are independent, so each
    thread takes a stride of them and the caller adds the parts across the
    block.  A single thread reads the whole tree by passing
    ``ti = 0, n_threads = 1``.

    Each non-root edge keys its split from the clade table and the key is looked
    up once per anchor, which gives both whether the split is shared and what
    length the anchor gives it.

    The two root-child edges are the two halves of one unrooted split.  Their
    lengths are summed onto the first of them and the second is skipped, so the
    split counts once and carries its whole length.  The distinct-split count is
    then 2 n_leaves - 3, matching the reference tables.

    ``clade_value`` is scratch of shape ``(M, n_nodes)``, one row per walker.  The
    caller fills it with :func:`fill_clade_value_device` and synchronizes the
    block first.

    Ref: kuhner1994branch (the branch score and its A, B and C terms).
    """
    root = numba.int32(n_nodes) - numba.int32(1)
    full = clade_value[m, root]
    keep = numba.int32(left_child[m, root])
    skip = numba.int32(right_child[m, root])
    other = numba.float64(edge_len[m, skip])

    A = numba.float64(0.0)
    B1 = numba.float64(0.0)
    B2 = numba.float64(0.0)
    B3 = numba.float64(0.0)
    c1 = numba.int32(0)
    c2 = numba.int32(0)
    c3 = numba.int32(0)
    for v in range(ti, numba.int32(n_nodes) - numba.int32(1), n_threads):
        if numba.int32(v) == skip:
            continue
        length = numba.float64(edge_len[m, v])
        if numba.int32(v) == keep:
            length += other
        cx = clade_value[m, v]
        comp = complement_value_device(numba.uint64(full), cx)
        key = cx if cx < comp else comp
        A += length * length
        i1 = ref_index_device(key, rh1, numba.int32(n_ref))
        if i1 >= numba.int32(0):
            B1 += length * numba.float64(rl1[i1])
            c1 += numba.int32(1)
        i2 = ref_index_device(key, rh2, numba.int32(n_ref))
        if i2 >= numba.int32(0):
            B2 += length * numba.float64(rl2[i2])
            c2 += numba.int32(1)
        i3 = ref_index_device(key, rh3, numba.int32(n_ref))
        if i3 >= numba.int32(0):
            B3 += length * numba.float64(rl3[i3])
            c3 += numba.int32(1)
    return A, B1, B2, B3, c1, c2, c3


@cuda.jit(device=True)
def normalized_s_sq_device(A, B, C_ref, shared, n_shared, w):
    """Squared distance ``(1-w) (1 - B / sqrt(A C)) + w RF / (2 m - 6)``.

    ``A`` and ``C_ref`` are the squared lengths of the walking tree's and the
    anchor's split-length vectors, and ``B`` is their inner product.  ``shared``
    is the count of splits the two hold in common.  All three are read on the
    ``n_shared`` taxa the walking tree and the anchor both carry, which is the
    taxon set the two restricted trees have in common rather than the walking
    tree's own leaf count.

    Restricting a binary tree to a subset of its taxa gives a binary tree, so
    each restricted tree holds ``2 n_shared - 3`` splits and
    ``RF = 2 (2 n_shared - 3) - 2 shared``.  The ``n_shared`` terminal splits
    always agree, so ``RF`` reaches ``2 n_shared - 6``.

    Both terms are ratios of sums over the same splits, so the taxon count
    cancels and the distance reads dissimilarity alone.  Mirrors
    ``metric.branch_score._branch_score_dist_quality``.  The result is clamped at zero.
    A walker of the anchor's topology whose cosine is within the anchor snap
    of one (``precision.snapped_cosine``) reads as the anchor.

    Ref: kuhner1994branch, robinson1981rf.
    """
    denom = A * C_ref
    if denom > numba.float64(0.0):
        cosine_similarity = B / math.sqrt(denom)
    else:
        cosine_similarity = numba.float64(0.0)
    if cosine_similarity > numba.float64(1.0):
        cosine_similarity = numba.float64(1.0)

    s_count = numba.float64(2) * numba.float64(n_shared) - numba.float64(3)
    rf = numba.float64(2.0) * s_count - numba.float64(2.0) * numba.float64(shared)
    if rf == numba.float64(0.0) and (numba.float64(1.0) - cosine_similarity
                                     <= _ANCHOR_SNAP_C0 + _ANCHOR_SNAP_C1 * s_count):
        cosine_similarity = numba.float64(1.0)
    length_term = numba.float64(1.0) - cosine_similarity
    rf_max = numba.float64(2.0) * numba.float64(n_shared) - numba.float64(6.0)
    topology_term = rf / rf_max if rf_max > numba.float64(0.0) else numba.float64(0.0)

    s_sq = (numba.float64(1.0) - w) * length_term + w * topology_term
    return s_sq if s_sq > numba.float64(0.0) else numba.float64(0.0)
