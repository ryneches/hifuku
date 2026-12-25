"""Graft edges are found by marking the pruned subtree once.

A prune-regraft detaches a subtree and reattaches it elsewhere. The edges it may
reattach to are the edges of what is left, so every edge inside the detached
subtree is excluded. Testing an edge by walking from it up to the root costs the
depth of the tree, and the selection tests every edge twice, so the cost grows
with the taxon count times the depth.

Marking the whole subtree in one pass down the tree costs the node count. Which
edge a draw selects is pinned in ``test_chain_tree_2d.py``.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.chain_tree import _build_node_order
from hifuku.synthetic_trees import caterpillar


def chain_arrays(tree, M):
    order, _pos = _build_node_order(tree)
    return dict(
        parent=cuda.to_device(np.tile(tree.parent.astype(np.int32), (M, 1))),
        lc=cuda.to_device(np.tile(tree.left_child.astype(np.int32), (M, 1))),
        rc=cuda.to_device(np.tile(tree.right_child.astype(np.int32), (M, 1))),
        order=cuda.to_device(np.tile(order, (M, 1, 1))),
        below=cuda.to_device(np.zeros((M, tree.n_nodes), dtype=np.int32)),
        n_nodes=tree.n_nodes,
    )


@cuda_required
def test_a_deep_tree_selects_quickly():
    """Walking to the root per edge takes about 16.7 ms for this shape."""
    import numba
    from hifuku.chain_tree import (_select_graft_marked_device,
                                   _mark_pruned_subtree_device)

    @cuda.jit
    def marked_only(parent, lc, rc, order, below, n_nodes, prune_node, reps, out):
        m = cuda.blockIdx.x
        if cuda.threadIdx.x != 0:
            return
        acc = numba.int32(0)
        for r in range(reps):
            _mark_pruned_subtree_device(m, numba.int32(prune_node), order,
                                        lc, rc, numba.int32(n_nodes), below)
            u = numba.float32(r % 97) / numba.float32(97.0)
            acc += _select_graft_marked_device(
                m, u, numba.int32(prune_node), parent, below,
                numba.int32(n_nodes))
        out[m] = acc

    M, REPS = 64, 20
    tree = caterpillar(512)
    d = chain_arrays(tree, M)
    out = cuda.to_device(np.zeros(M, dtype=np.int32))
    args = (d["parent"], d["lc"], d["rc"], d["order"], d["below"],
            d["n_nodes"], tree.n_leaves, REPS, out)
    marked_only[M, 128](*args); cuda.synchronize()
    # One reading bounds whatever else held the device while it was taken,
    # so the shortest of several readings is what bounds the kernel.
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        marked_only[M, 128](*args)
        cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    per = best / REPS
    assert per < 0.004, f"one selection took {per*1e3:.1f} ms"
