"""The flat form of a walker's tree, and the niche grid, on the host.

A device survey holds each tree as a flat float32 row: the parent, both
children and the edge length of every node, with the root at node
``n_nodes - 1``.  Every walker and every elite of one survey shares one leaf
order.  This module packs and unpacks that row, puts it in canonical numbering,
relabels trees into the shared leaf order, and lays out the niche grid.  It
imports no device code, so every engine shares it.
"""
from __future__ import annotations

import numpy as np

from hifuku.tree_io import HifukuTree

#: The fitness of an empty pool slot and of a candidate the gate rejected.  It
#: is below any real log-likelihood, and every engine fills its pool with it.
EMPTY_FITNESS = np.float32(-1.0e30)


def state_dim(n_nodes: int) -> int:
    """Length of the flat float32 state vector for a tree with ``n_nodes`` nodes.

    The vector holds the parent, both children and the edge length of every
    node. It is the form a tree takes in an archive niche and in a candidate
    buffer, so it also fixes what those cost.
    """
    return 4 * n_nodes


def flatten_host(parent, left_child, right_child, edge_len,
                 n_nodes: int) -> np.ndarray:
    """Pack one chain's host arrays into the flat float32 state vector."""
    out = np.empty(state_dim(n_nodes), dtype=np.float32)
    out[0 * n_nodes:1 * n_nodes] = parent
    out[1 * n_nodes:2 * n_nodes] = left_child
    out[2 * n_nodes:3 * n_nodes] = right_child
    out[3 * n_nodes:4 * n_nodes] = edge_len
    return out


def canonical_flat(state, n_nodes: int, n_leaves: int) -> np.ndarray:
    """Return a flat state renumbered into canonical form.

    This is the form of :func:`hifuku.tree_io.canonical`, for a tree whose
    leaves are already in the shared leaf order.  The kernel writes every
    candidate in this form.  A tree that enters the pool by another route, such
    as a seed, goes through this function, so every tree in the pool has one
    numbering.
    """
    from hifuku.tree_io import _canonical_permutation

    parent = np.rint(state[0 * n_nodes:1 * n_nodes]).astype(np.int64)
    lc = np.rint(state[1 * n_nodes:2 * n_nodes]).astype(np.int64)
    rc = np.rint(state[2 * n_nodes:3 * n_nodes]).astype(np.int64)
    root = int(np.flatnonzero(parent < 0)[0])
    new_of = _canonical_permutation(lc, rc, root, n_leaves, n_nodes)
    out = np.empty_like(state)
    for block, links in enumerate((parent, lc, rc)):
        out[block * n_nodes + new_of] = np.where(
            links >= 0, new_of[np.maximum(links, 0)], -1)
    out[3 * n_nodes + new_of] = state[3 * n_nodes:4 * n_nodes]
    return out


def canon_leaf_names(tree, taxon_table=None):
    """The shared leaf order for a survey.

    One definition, in :func:`~hifuku.tree_io.reference_leaf_order`, because
    both engines have to number their trees alike for the host survey to be a
    reference for the device survey.  ``taxon_table`` is accepted and unused,
    so that a caller that has one need not know which order is used.
    """
    from hifuku.tree_io import reference_leaf_order

    return reference_leaf_order(tree)


def relabel_to(tree, canon_names, taxon_table):
    """Return the same tree with leaf position ``i`` bound to ``canon_names[i]``.

    A pure re-indexing of the leaf nodes: the topology, the taxa, the branch
    lengths, and the label-based tree distance are unchanged.  Every tree in a
    device survey is relabeled to one shared order, because the walkers share
    one tip-partials array and one leaf-global-index array, so leaf position
    must mean the same taxon in every walker.
    """
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    canon_pos = {nm: i for i, nm in enumerate(canon_names)}
    new_of = np.arange(n_nodes, dtype=np.int64)   # internals and root unchanged
    for j in range(n_leaves):
        new_of[j] = canon_pos[tree.names[j]]
    parent = np.full(n_nodes, -1, dtype=np.int32)
    lc = np.full(n_nodes, -1, dtype=np.int32)
    rc = np.full(n_nodes, -1, dtype=np.int32)
    edge = np.empty(n_nodes, dtype=np.float64)
    names = [""] * n_nodes
    for old in range(n_nodes):
        ni = int(new_of[old])
        p = int(tree.parent[old])
        parent[ni] = int(new_of[p]) if p >= 0 else -1
        cl = int(tree.left_child[old])
        lc[ni] = int(new_of[cl]) if cl >= 0 else -1
        cr = int(tree.right_child[old])
        rc[ni] = int(new_of[cr]) if cr >= 0 else -1
        edge[ni] = float(tree.edge_len[old])
        names[ni] = tree.names[old]
    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(n_leaves):
        glidx[i] = taxon_table.index_of(names[i])
    out = HifukuTree(
        parent=parent, left_child=lc, right_child=rc, edge_len=edge,
        names=names, n_nodes=n_nodes, n_leaves=n_leaves, root=int(new_of[tree.root]),
    )
    out.global_leaf_indices = glidx
    out.node_order = out.compute_node_order()
    return out


def leaf_layout(leaf_names, n_nodes, n_leaves, taxon_table):
    """``(names, global_indices)`` that every tree of one leaf order shares.

    A walker carries the gene's taxa for the whole survey and every elite it
    leaves behind is written in the same leaf order, so the node names and the
    global index of each leaf are the same for all of them.  Reading them once
    saves the taxon table a lookup per leaf per tree, which over a full archive
    is millions of them.
    """
    names = [leaf_names[i] if i < n_leaves else "" for i in range(n_nodes)]
    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(n_leaves):
        glidx[i] = taxon_table.index_of(names[i])
    return names, glidx


def tree_from_state(state, leaf_names, n_nodes, n_leaves, taxon_table,
                    layout=None):
    """Rebuild a HifukuTree from a flat state.

    Unpacks the topology and branch-length arrays into a HifukuTree, sets
    ``node_order`` from ``compute_node_order`` (which reads the topology, so any
    valid index order works), and fills ``global_leaf_indices`` from the taxon
    table.

    ``layout`` is what :func:`leaf_layout` returns, for a caller rebuilding many
    trees of one leaf order.  The names are shared between them, which is safe
    because a tree does not rename its nodes; the index array is copied, so
    anything that writes into one tree's cannot reach another's.
    """
    parent = np.rint(state[0 * n_nodes:1 * n_nodes]).astype(np.int32)
    lc = np.rint(state[1 * n_nodes:2 * n_nodes]).astype(np.int32)
    rc = np.rint(state[2 * n_nodes:3 * n_nodes]).astype(np.int32)
    edge = state[3 * n_nodes:4 * n_nodes].astype(np.float64)
    edge[n_nodes - 1] = np.nan
    if layout is None:
        layout = leaf_layout(leaf_names, n_nodes, n_leaves, taxon_table)
    names, glidx = layout
    tree = HifukuTree(
        parent=parent, left_child=lc, right_child=rc, edge_len=edge,
        names=names, n_nodes=n_nodes, n_leaves=n_leaves, root=n_nodes - 1,
    )
    tree.node_order = tree.compute_node_order()
    tree.global_leaf_indices = glidx.copy()
    tree._keyed_by = taxon_table
    return tree


def device_grid(cell, origin, extent):
    """Dense device allocation for the unbounded niche map.

    Returns ``(n_off, n_side, grid_lo, sink)``.  An archive niche ``(i, j)`` maps
    to the device cell ``(i + n_off, j + n_off)``, a flat index in
    ``[0, n_side**2)``; ``sink = n_side**2`` receives niches outside the
    allocation.  The allocation is a memory bound, not a domain: the
    log-likelihood gate stops the fill inside it.
    """
    n_off = int(round(extent / cell))
    n_side = 2 * n_off
    grid_lo = origin - n_off * cell
    return n_off, n_side, grid_lo, n_side * n_side


def bin_frame(origin, n_off):
    """``(bin_origin, bin_offset)`` for a device's niche binning.

    A point bins as ``floor((lambda - origin) / cell)``, the key the host
    gives it, and the allocation then shifts the key by ``n_off``.  The key
    depends on the point, the origin and the cell, and not on the size of the
    allocation.
    """
    return float(origin), int(n_off)


#: The barycentric coordinates (lambda1, lambda2) of the chart's three
#: vertices, the places of the three anchors.
VERTICES = ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))


def vertex_niches(cell, origin, n_off, n_side, sink) -> tuple:
    """The flat device niche of each vertex of the chart, or ``sink``.

    A tree at squared distance zero from an anchor is placed at that anchor's
    vertex exactly (anchor_triangle.barycentric_from_squared).  Its niche is
    the host's binning of the exact vertex, ``floor((lambda - origin) / cell)``
    by binary64 division as ``EliteArchive.niche_of`` and the CUDA engine's
    niche_of_device compute it, shifted by ``n_off``.  An engine that bins by
    other arithmetic takes these values instead, so that every engine puts an
    anchor tree in one niche.
    """
    out = []
    for lam1, lam2 in VERTICES:
        i = int(np.floor((lam1 - origin) / cell)) + n_off
        j = int(np.floor((lam2 - origin) / cell)) + n_off
        out.append(i * n_side + j if 0 <= i < n_side and 0 <= j < n_side else sink)
    return tuple(out)
