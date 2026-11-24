"""The split-length sweep, compiled.

A tree is compared to another by the lengths it assigns to its splits, so
mapping every edge to its split key and its length is the inner loop of the
whole metric. At a few thousand taxa the host survey pays it three times an
elite, and the chart position of every stored tree is read through it.

The version this replaces asked each edge for the leaf set below it, which
collects that subtree, so the work summed to the tree's total path length. That
is O(n log n) on a balanced tree and O(n^2) on a caterpillar, against O(n) for a
single post-order sweep that carries each clade's value up to its parent. The
sweep is what the device already does, in ``chain_tree.clade_value_sweep``; this
is the same recurrence for the host.

Split keys are values in a multiset hash: a leaf's value is the SplitMix64
finalizer over its global index, a clade's value is the sum of its leaves'
modulo 2**64, and an unrooted split is keyed by the smaller of a clade's value
and its complement. That is ``tree_io.leaf_value``, ``combine_leaf_values`` and
``complement_value``, and the arithmetic here has to agree with them bit for
bit, which ``tests/test_split_core.py`` checks against the tree the host builds.

Ref: mohamadi2016nthash (per-symbol values and the canonical form of a k-mer).
Ref: clarke2003incremental (the incremental multiset hash the sum realizes).
"""
from __future__ import annotations

import numpy as np
from numba import njit, uint64


@njit(cache=True)
def _leaf_value(global_index):
    """SplitMix64 finalizer over a taxon index, as ``tree_io.leaf_value``.

    Unsigned 64-bit arithmetic wraps in numba as it does under the explicit mask
    the interpreted version applies, so the two agree without one.
    """
    z = uint64(global_index) + uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> uint64(30))) * uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> uint64(27))) * uint64(0x94D049BB133111EB)
    return z ^ (z >> uint64(31))


@njit(cache=True)
def split_keys_and_lengths(left_child, right_child, edge_len,
                           global_idx, n_leaves, n_nodes):
    """``(keys, lengths)`` for every non-root edge, in node order.

    One post-order sweep. Each leaf takes its own value; each internal node
    takes the sum of its children's, which is the multiset hash of the leaves
    below it. The key of the edge above a node is the smaller of that value and
    its complement against the whole leaf set, so a split reads the same from
    either side and the key does not depend on where the tree is rooted.

    A non-finite length counts as zero, as the interpreted version does: the
    root edge carries no length and a restricted tree can leave one unset.

    The caller sorts and groups. The two root-child edges are the two halves of
    one split and so share a key, which is the only repeat a binary tree
    produces.
    """
    clade = np.zeros(n_nodes, dtype=np.uint64)

    # Post-order without recursion: push a node, then visit it again once its
    # children have been done.  A tree of a few thousand taxa would otherwise
    # need a recursion limit raised, and numba has no recursion here anyway.
    stack = np.empty(2 * n_nodes, dtype=np.int64)
    seen = np.zeros(n_nodes, dtype=np.uint8)
    top = 0
    stack[top] = n_nodes - 1          # the root is the last node
    top += 1
    while top > 0:
        top -= 1
        v = stack[top]
        if v < n_leaves:
            clade[v] = _leaf_value(global_idx[v])
            continue
        if seen[v] == 0:
            seen[v] = 1
            stack[top] = v
            top += 1
            lc = left_child[v]
            rc = right_child[v]
            if lc >= 0:
                stack[top] = lc
                top += 1
            if rc >= 0:
                stack[top] = rc
                top += 1
        else:
            total = uint64(0)
            lc = left_child[v]
            rc = right_child[v]
            if lc >= 0:
                total = total + clade[lc]
            if rc >= 0:
                total = total + clade[rc]
            clade[v] = total

    full = clade[n_nodes - 1]

    n_edges = n_nodes - 1
    keys = np.empty(n_edges, dtype=np.uint64)
    lengths = np.empty(n_edges, dtype=np.float64)
    for v in range(n_edges):
        part = clade[v]
        other = full - part
        keys[v] = part if part < other else other
        el = edge_len[v]
        lengths[v] = el if np.isfinite(el) else 0.0
    return keys, lengths


@njit(cache=True)
def masked_split_keys_and_lengths(parent, left_child, right_child, edge_len,
                                  global_idx, leaf_is_shared, n_leaves,
                                  n_nodes):
    """``(keys, lengths, count)`` for the splits a subset of the taxa induces.

    A pair of trees is measured on the taxa they share, which means reading the
    subtree each induces on that set.  Building that subtree is expensive and
    unnecessary: give a leaf outside the set the value zero, which is the
    identity of the combining rule, and the value below a node comes out equal
    to the value below the matching node of the restricted tree.

    Restriction also removes each node of degree two and adds its length to the
    survivor, so several edges of the whole tree carry one split of the
    restricted one.  Those edges are exactly a run of nodes whose masked value
    does not change, so the length is summed along the run and read at its head,
    where the parent's value differs.

    An edge carries a restricted split when its masked value is neither zero nor
    the whole shared set.  Only ``count`` entries of the returned arrays are
    filled; the caller sorts and groups them, and the two root-child edges key
    the same because they are the two halves of one unrooted split.

    This is what the device does over its three anchors at once.  Verified
    against the restricted trees in ``tests/test_split_core.py``, and the device
    sweep against the host in ``tests/test_masked_sweep.py``.
    """
    x = np.zeros(n_nodes, dtype=np.uint64)
    acc = np.zeros(n_nodes, dtype=np.float64)
    for i in range(n_leaves):
        if leaf_is_shared[i]:
            x[i] = _leaf_value(global_idx[i])
        el = edge_len[i]
        acc[i] = el if np.isfinite(el) else 0.0

    stack = np.empty(2 * n_nodes, dtype=np.int64)
    seen = np.zeros(n_nodes, dtype=np.uint8)
    top = 0
    stack[top] = n_nodes - 1
    top += 1
    while top > 0:
        top -= 1
        v = stack[top]
        if v < n_leaves:
            continue
        if seen[v] == 0:
            seen[v] = 1
            stack[top] = v
            top += 1
            lc = left_child[v]
            rc = right_child[v]
            if lc >= 0:
                stack[top] = lc
                top += 1
            if rc >= 0:
                stack[top] = rc
                top += 1
        else:
            lc = left_child[v]
            rc = right_child[v]
            xl = x[lc] if lc >= 0 else uint64(0)
            xr = x[rc] if rc >= 0 else uint64(0)
            total = xl + xr
            x[v] = total
            # The run continues through the one child that holds every shared
            # taxon below this node; the other holds none of them.
            run = 0.0
            if lc >= 0 and xl != uint64(0) and xl == total:
                run = acc[lc]
            elif rc >= 0 and xr != uint64(0) and xr == total:
                run = acc[rc]
            el = edge_len[v]
            acc[v] = (el if np.isfinite(el) else 0.0) + run

    full = x[n_nodes - 1]
    keys = np.empty(n_nodes, dtype=np.uint64)
    lengths = np.empty(n_nodes, dtype=np.float64)
    count = 0
    for v in range(n_nodes - 1):
        xv = x[v]
        if xv == uint64(0) or xv == full:
            continue                      # holds none of the shared taxa, or all
        p = parent[v]
        if p >= 0 and x[p] == xv:
            continue                      # inside a run, not at its head
        other = full - xv
        keys[count] = xv if xv < other else other
        lengths[count] = acc[v]
        count += 1
    return keys, lengths, count


@njit(cache=True)
def longest_masked_run(left_child, right_child, leaf_is_shared, n_leaves,
                       n_nodes):
    """The most edges of the whole tree that restriction merges into one edge.

    Restricting a tree to the taxa in ``leaf_is_shared`` removes each node of
    degree two and adds its edge onto the one below.  A node continues the run of
    the one child that holds every shared taxon below it, as in
    :func:`masked_split_keys_and_lengths`, and the run through a node counts the
    edges from the foot of the run up to that node.  The count of shared taxa
    below a node decides the run as well as the split value does, so this reads
    no taxon indices.

    The device adds each run in float32, and the rounding error of that sum grows
    with the number of edges in it, which is what a tolerance on the residual
    needs from here.  Every run counts, including one that carries no split of
    the restricted tree, so the result can only be larger than the longest run
    that carries one.
    """
    below = np.zeros(n_nodes, dtype=np.int64)
    run = np.ones(n_nodes, dtype=np.int64)
    for i in range(n_leaves):
        below[i] = 1 if leaf_is_shared[i] else 0

    stack = np.empty(2 * n_nodes, dtype=np.int64)
    seen = np.zeros(n_nodes, dtype=np.uint8)
    top = 0
    stack[top] = n_nodes - 1
    top += 1
    longest = 1
    while top > 0:
        top -= 1
        v = stack[top]
        if v < n_leaves:
            continue
        lc = left_child[v]
        rc = right_child[v]
        if seen[v] == 0:
            seen[v] = 1
            stack[top] = v
            top += 1
            if lc >= 0:
                stack[top] = lc
                top += 1
            if rc >= 0:
                stack[top] = rc
                top += 1
        else:
            bl = below[lc] if lc >= 0 else 0
            br = below[rc] if rc >= 0 else 0
            total = bl + br
            below[v] = total
            if lc >= 0 and bl != 0 and bl == total:
                run[v] = run[lc] + 1
            elif rc >= 0 and br != 0 and br == total:
                run[v] = run[rc] + 1
            if run[v] > longest:
                longest = run[v]
    return longest


@njit(cache=True)
def sort_and_group(keys, lengths, count):
    """``(keys, lengths, n)`` sorted by key, with equal keys added together.

    The split map a tree is compared by is read in ascending key order, so that
    the sums over it do not depend on where the tree was rooted.  Sorting here
    rather than over a dictionary of the same pairs keeps the whole map in
    arrays, which is what lets the caller find the shared splits by searching
    rather than by looking each one up.

    A binary tree repeats a key only for the two root-child edges, which are the
    two halves of one unrooted split, so a group is one entry or two and adding
    them has no order to get wrong.  The sort is stable, so a group's terms are
    added in the order the sweep emitted them, which is ascending node order.
    """
    order = np.argsort(keys[:count], kind="mergesort")
    out_keys = np.empty(count, dtype=np.uint64)
    out_lengths = np.empty(count, dtype=np.float64)
    n = 0
    for i in range(count):
        j = order[i]
        k = keys[j]
        if n > 0 and out_keys[n - 1] == k:
            out_lengths[n - 1] += lengths[j]
        else:
            out_keys[n] = k
            out_lengths[n] = lengths[j]
            n += 1
    return out_keys, out_lengths, n
