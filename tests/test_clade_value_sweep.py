"""Split keys come from one post-order sweep, not one descent per node.

A split key names the bipartition of an edge. The key is built by combining the
values of the leaves below the edge. Reading that by descending the subtree costs
the size of the subtree, and the survey needs a key for every edge, so keying a
whole tree that way costs the square of the taxon count.

The value of a node is the combination of its two children's. One post-order
sweep therefore fills every node in time linear in the taxon count. The keys do
not change.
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


def device_arrays(tree, M):
    """The (M, ...) chain layout the kernels read, one tree repeated."""
    order, _pos = _build_node_order(tree)
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    edge = np.where(np.isfinite(tree.edge_len), tree.edge_len, 0.0)
    return dict(
        lc=cuda.to_device(np.tile(tree.left_child.astype(np.int32), (M, 1))),
        rc=cuda.to_device(np.tile(tree.right_child.astype(np.int32), (M, 1))),
        edge=cuda.to_device(np.tile(edge.astype(np.float32), (M, 1))),
        order=cuda.to_device(np.tile(order, (M, 1, 1))),
        glidx=cuda.to_device(np.arange(n_leaves, dtype=np.int32)),
        clade=cuda.to_device(np.zeros((M, n_nodes), dtype=np.uint64)),
        n_nodes=n_nodes, n_leaves=n_leaves,
    )


def host_shared_counts(tree, glidx, tables):
    """The counts, worked out on the host by descending each subtree.

    This is an independent reading of the same definition: collect the leaves
    below each edge, combine their values, canonicalize against the whole taxon
    set, and look the key up. The two root-child edges are the two halves of one
    unrooted split, so the second one is skipped.

    It reads the leaves of each subtree in turn rather than sweeping once, which
    is what makes it independent of the sweep it checks. It shares the combining
    rule, because that rule is the definition of a key rather than a step of
    either algorithm.
    """
    from hifuku.tree_io import (combine_leaf_values, complement_value,
                                leaf_value as _leaf_value)

    n_leaves, n_nodes = tree.n_leaves, tree.n_nodes

    def leaves_below(v):
        out, stack = [], [v]
        while stack:
            k = stack.pop()
            if k < n_leaves:
                out.append(k)
            else:
                stack.append(int(tree.left_child[k]))
                stack.append(int(tree.right_child[k]))
        return out

    full = 0
    for i in range(n_leaves):
        full = combine_leaf_values(full, _leaf_value(int(glidx[i])))
    skip = int(tree.right_child[tree.root])
    counts = [0, 0, 0]
    for v in range(n_nodes - 1):
        if v == skip:
            continue
        cx = 0
        for leaf in leaves_below(v):
            cx = combine_leaf_values(cx, _leaf_value(int(glidx[leaf])))
        key = min(cx, complement_value(full, cx))
        for t, table in enumerate(tables):
            if key in table:
                counts[t] += 1
    return counts


def _sweep_kernel():
    import numba
    from hifuku.chain_tree import fill_clade_value_device
    from hifuku.metric.device import branch_score_parts_device

    @cuda.jit
    def kernel(lc, rc, edge, order, n_leaves, n_nodes, glidx, clade,
               rh1, rl1, rh2, rl2, rh3, rl3, n_ref, out_new):
        m = cuda.blockIdx.x
        if cuda.threadIdx.x != 0:
            return
        fill_clade_value_device(m, order, numba.int32(n_leaves),
                              numba.int32(n_nodes), glidx, clade)
        _A, _B1, _B2, _B3, b1, b2, b3 = branch_score_parts_device(
            numba.int32(0), numba.int32(1), m, lc, rc, edge,
            numba.int32(n_nodes), clade,
            rh1, rl1, rh2, rl2, rh3, rl3, numba.int32(n_ref))
        out_new[m, 0] = b1; out_new[m, 1] = b2; out_new[m, 2] = b3

    return kernel


def _refs(n_nodes, seed):
    """Three reference tables, each a sorted key column and a length column."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        out.append(cuda.to_device(
            np.sort(rng.integers(0, 2**63, n_nodes).astype(np.uint64))))
        out.append(cuda.to_device(
            rng.uniform(0.01, 0.5, n_nodes).astype(np.float32)))
    return out


def _hash_columns(refs):
    """Just the key columns, for a host-side membership check."""
    return [refs[0], refs[2], refs[4]]


@cuda_required
class TestSharedCountsSweep:

    def _both(self, tree, M=4, seed=1):
        """Device sweep against the host descent, on the same tree and tables."""
        d = device_arrays(tree, M)
        rh = _refs(d["n_nodes"], seed)
        new = cuda.to_device(np.zeros((M, 3), dtype=np.int32))
        _sweep_kernel()[M, 128](
            d["lc"], d["rc"], d["edge"], d["order"], d["n_leaves"],
            d["n_nodes"], d["glidx"], d["clade"], *rh, d["n_nodes"], new)
        cuda.synchronize()
        tables = [set(int(x) for x in t.copy_to_host())
                  for t in _hash_columns(rh)]
        want = host_shared_counts(tree, np.arange(tree.n_leaves), tables)
        got = new.copy_to_host()
        return np.tile(np.array(want, dtype=np.int32), (M, 1)), got

    def test_counts_match_on_a_balanced_tree(self):
        old, new = self._both(balanced(64))
        assert np.array_equal(old, new)

    def test_counts_match_on_a_caterpillar(self):
        old, new = self._both(caterpillar(64))
        assert np.array_equal(old, new)

    def test_counts_match_when_the_tables_hold_real_keys(self):
        """A random table matches almost nothing; this one matches most keys."""
        from hifuku.metric.splits import build_split_ref
        from hifuku.taxa import TaxonTable
        from hifuku.tree_io import read_tree
        nw = balanced(32).as_newick()
        tt = TaxonTable()
        tree = read_tree(nw, tt, from_string=True)
        ref = build_split_ref(tree)
        M = 2
        d = device_arrays(tree, M)
        rh = [cuda.to_device(ref.ref_hashes),
              cuda.to_device(ref.ref_lengths)] * 3
        new = cuda.to_device(np.zeros((M, 3), dtype=np.int32))
        _sweep_kernel()[M, 128](
            d["lc"], d["rc"], d["edge"], d["order"], d["n_leaves"],
            d["n_nodes"], d["glidx"], d["clade"], *rh,
            len(ref.ref_hashes), new)
        cuda.synchronize()
        got_new = new.copy_to_host()
        tables = [set(int(x) for x in ref.ref_hashes)] * 3
        want = host_shared_counts(tree, np.arange(tree.n_leaves), tables)
        assert np.array_equal(got_new[0], np.array(want, dtype=np.int32))
        assert got_new[0, 0] > 0, "the tree should share splits with its own table"

    def test_counts_match_across_many_walkers(self):
        old, new = self._both(caterpillar(96), M=16, seed=7)
        assert np.array_equal(old, new)

    def test_a_large_tree_counts_quickly(self):
        """Descending per node takes about 137 ms for this shape.

        The sweep takes about 5 ms. The bound of 40 ms sits well below the
        descent and well above the sweep.
        """
        import numba
        from hifuku.chain_tree import fill_clade_value_device
        from hifuku.metric.device import branch_score_parts_device

        @cuda.jit
        def sweep_only(lc, rc, edge, order, n_leaves, n_nodes, glidx, clade,
                       rh1, rl1, rh2, rl2, rh3, rl3, n_ref, out):
            m = cuda.blockIdx.x
            if cuda.threadIdx.x != 0:
                return
            fill_clade_value_device(m, order, numba.int32(n_leaves),
                                    numba.int32(n_nodes), glidx, clade)
            _A, _B1, _B2, _B3, c1, c2, c3 = branch_score_parts_device(
                numba.int32(0), numba.int32(1), m, lc, rc, edge,
                numba.int32(n_nodes), clade,
                rh1, rl1, rh2, rl2, rh3, rl3, numba.int32(n_ref))
            out[m, 0] = c1; out[m, 1] = c2; out[m, 2] = c3

        M = 64
        d = device_arrays(caterpillar(512), M)
        rh = _refs(d["n_nodes"], 2)
        out = cuda.to_device(np.zeros((M, 3), dtype=np.int32))
        args = (d["lc"], d["rc"], d["edge"], d["order"], d["n_leaves"],
                d["n_nodes"], d["glidx"], d["clade"], *rh, d["n_nodes"], out)
        sweep_only[M, 128](*args); cuda.synchronize()
        start = time.perf_counter()
        sweep_only[M, 128](*args)
        cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert elapsed < 0.04, f"the sweep took {elapsed*1e3:.0f} ms"
