"""Graft edges are found by marking the pruned subtree once.

A prune-regraft detaches a subtree and reattaches it elsewhere. The edges it may
reattach to are the edges of what is left, so every edge inside the detached
subtree is excluded. Testing an edge by walking from it up to the root costs the
depth of the tree, and the selection tests every edge twice, so the cost grows
with the taxon count times the depth.

Marking the whole subtree in one pass down the tree costs the node count. The
edge a given draw selects does not change.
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
from hifuku.tree_io import _parse_newick


def caterpillar(n):
    nw = "t0:0.1"
    for i in range(1, n):
        nw = f"({nw},t{i}:0.1)"
    return _parse_newick(nw + ";")


def balanced(n):
    nodes = [f"t{i}:0.1" for i in range(n)]
    while len(nodes) > 1:
        nxt = [f"({nodes[i]},{nodes[i+1]}):0.1" for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return _parse_newick(nodes[0].rsplit(":", 1)[0] + ";")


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


def _compare_kernel():
    import numba
    from hifuku.chain_tree import (_select_graft_device,
                                   _select_graft_marked_device,
                                   _mark_pruned_subtree_device)

    @cuda.jit
    def kernel(parent, lc, rc, order, below, n_nodes, prune_node, us,
               out_old, out_new):
        m = cuda.blockIdx.x
        if cuda.threadIdx.x != 0:
            return
        _mark_pruned_subtree_device(m, numba.int32(prune_node), order, lc, rc,
                                    numba.int32(n_nodes), below)
        for i in range(us.shape[0]):
            out_old[m, i] = _select_graft_device(
                m, us[i], numba.int32(prune_node), parent, numba.int32(n_nodes))
            out_new[m, i] = _select_graft_marked_device(
                m, us[i], numba.int32(prune_node), parent, below,
                numba.int32(n_nodes))

    return kernel


@cuda_required
class TestGraftSelectionIsUnchanged:

    def _both(self, tree, prune_node, M=2):
        d = chain_arrays(tree, M)
        us = cuda.to_device(np.linspace(0.0, 0.999, 64).astype(np.float32))
        old = cuda.to_device(np.zeros((M, 64), dtype=np.int32))
        new = cuda.to_device(np.zeros((M, 64), dtype=np.int32))
        _compare_kernel()[M, 128](
            d["parent"], d["lc"], d["rc"], d["order"], d["below"],
            d["n_nodes"], prune_node, us, old, new)
        cuda.synchronize()
        return old.copy_to_host(), new.copy_to_host()

    def test_same_edge_on_a_balanced_tree(self):
        tree = balanced(64)
        old, new = self._both(tree, prune_node=tree.n_leaves)
        assert np.array_equal(old, new)

    def test_same_edge_on_a_caterpillar(self):
        tree = caterpillar(64)
        old, new = self._both(tree, prune_node=tree.n_leaves + 4)
        assert np.array_equal(old, new)

    def test_same_edge_when_a_leaf_is_pruned(self):
        tree = balanced(32)
        old, new = self._both(tree, prune_node=3)
        assert np.array_equal(old, new)

    def test_same_edge_when_a_root_child_is_pruned(self):
        tree = balanced(32)
        root_child = int(tree.left_child[tree.root])
        old, new = self._both(tree, prune_node=root_child)
        assert np.array_equal(old, new)

    def test_the_selection_reaches_many_distinct_edges(self):
        """A guard on the comparison: agreeing on one repeated answer is weak."""
        tree = balanced(64)
        _old, new = self._both(tree, prune_node=tree.n_leaves)
        assert len(set(new[0].tolist())) > 8

    def test_a_deep_tree_selects_quickly(self):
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
        start = time.perf_counter()
        marked_only[M, 128](*args)
        cuda.synchronize()
        per = (time.perf_counter() - start) / REPS
        assert per < 0.004, f"one selection took {per*1e3:.1f} ms"
