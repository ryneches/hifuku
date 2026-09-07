"""The post-order rebuild holds for a tree of any size the device can store.

A prune-regraft renumbers nodes, so the walk rebuilds the traversal order that
the Felsenstein peel reads. The rebuild walks the tree with two stacks. Holding
those stacks in per-thread local memory fixes their length when the kernel
compiles, which caps the taxon count the engine accepts. Holding them in one
array per walker sizes them with the data instead.
"""
from __future__ import annotations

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


def balanced(n):
    nodes = [f"t{i}:0.1" for i in range(n)]
    while len(nodes) > 1:
        nxt = [f"({nodes[i]},{nodes[i+1]}):0.1" for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return _parse_newick(nodes[0].rsplit(":", 1)[0] + ";")


def _rebuild_kernel():
    import numba
    from hifuku.chain_tree import _rebuild_node_order_dfs_device

    @cuda.jit
    def kernel(lc, rc, node_order, node_order_pos, n_leaves, n_nodes,
               dfs_nd, dfs_ph):
        m = cuda.blockIdx.x
        if cuda.threadIdx.x != 0:
            return
        _rebuild_node_order_dfs_device(
            m, lc, rc, node_order, node_order_pos,
            numba.int32(n_leaves), numba.int32(n_nodes), dfs_nd, dfs_ph)

    return kernel


def run_rebuild(tree, M=2):
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    n_internal = n_nodes - n_leaves
    d = dict(
        lc=cuda.to_device(np.tile(tree.left_child.astype(np.int32), (M, 1))),
        rc=cuda.to_device(np.tile(tree.right_child.astype(np.int32), (M, 1))),
        order=cuda.to_device(np.zeros((M, n_internal, 3), dtype=np.int32)),
        pos=cuda.to_device(np.full((M, n_nodes), -1, dtype=np.int32)),
        nd=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
        ph=cuda.to_device(np.zeros((M, n_nodes), dtype=np.int32)),
    )
    _rebuild_kernel()[M, 128](d["lc"], d["rc"], d["order"], d["pos"],
                              n_leaves, n_nodes, d["nd"], d["ph"])
    cuda.synchronize()
    return d["order"].copy_to_host(), d["pos"].copy_to_host()


@cuda_required
class TestRebuildAtScale:

    @pytest.mark.parametrize("n", [64, 512, 1024, 2048])
    def test_children_come_before_parents(self, n):
        """The peel reads this order, so a parent must never precede a child."""
        tree = balanced(n)
        order, pos = run_rebuild(tree)
        seen = set()
        for row in order[0]:
            node, lc, rc = int(row[0]), int(row[1]), int(row[2])
            for child in (lc, rc):
                if child >= tree.n_leaves:
                    assert child in seen, f"parent {node} came before child {child}"
            seen.add(node)

    @pytest.mark.parametrize("n", [512, 1024, 2048])
    def test_every_internal_node_appears_once(self, n):
        tree = balanced(n)
        order, _pos = run_rebuild(tree)
        nodes = sorted(int(r[0]) for r in order[0])
        assert nodes == sorted(range(tree.n_leaves, tree.n_nodes))

    def test_matches_the_host_order_on_a_large_tree(self):
        tree = balanced(1024)
        want, _pos = _build_node_order(tree)
        got, _got_pos = run_rebuild(tree)
        assert np.array_equal(got[0], want)

    def test_positions_point_back_at_the_rows(self):
        tree = balanced(1024)
        order, pos = run_rebuild(tree)
        for row_index, row in enumerate(order[0]):
            assert pos[0][int(row[0])] == row_index
