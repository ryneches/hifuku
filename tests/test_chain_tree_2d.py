"""
Tests for ChainTrees2D initialization and three-anchor CBS device functions.

Strategy: thin CUDA wrapper kernels call each 2D device function on chain 0,
then tests compare the resulting B1, B2, B3 scalars against the CPU oracle
(dot-product of device edge_len with device ref_len_by_node_k) and against an
independent host-side recompute using the split-embedding host functions.

Three anchor trees:
  anchor 1  — NWK_A1: ((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)  [same as chain start]
  anchor 2  — NWK_A2: same topology, different branch lengths
  anchor 3  — NWK_A3: different topology ((A:0.15,C:0.25):0.35,(B:0.45,D:0.55):0.65)
"""
import math
import numpy as np
import pytest

from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree
from hifuku.metric import build_split_ref, init_ref_len_by_node, compute_A, compute_B

NWK_CHAIN = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_A1 = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_A2 = "((A:0.05,B:0.15):0.25,(C:0.35,D:0.45):0.55)"
NWK_A3 = "((A:0.15,C:0.25):0.35,(B:0.45,D:0.55):0.65)"


def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


def _make_tree(nwk, tt=None):
    if tt is None:
        tt = TaxonTable()
    return read_tree(nwk, tt, from_string=True), tt


def _make_ct2d(M=2):
    """Build a ChainTrees2D from the three test anchor trees."""
    from hifuku.chain_tree import ChainTrees2D, init_chain_trees_2d

    tt = TaxonTable()
    chain_tree = read_tree(NWK_CHAIN, tt, from_string=True)
    a1 = read_tree(NWK_A1, tt, from_string=True)
    a2 = read_tree(NWK_A2, tt, from_string=True)
    a3 = read_tree(NWK_A3, tt, from_string=True)

    return (
        init_chain_trees_2d([chain_tree] * M, a1, a2, a3, global_seed=99),
        chain_tree, a1, a2, a3, tt,
    )


def _check_B_consistent(ct2d, label=""):
    """Verify B1, B2, B3 scalars match dot(edge_len, ref_len_by_node_k) on device."""
    h_el = ct2d.edge_len.copy_to_host()
    h_rln1 = ct2d.ref_len_by_node_1.copy_to_host()
    h_rln2 = ct2d.ref_len_by_node_2.copy_to_host()
    h_rln3 = ct2d.ref_len_by_node_3.copy_to_host()
    h_B1 = ct2d.B1.copy_to_host()
    h_B2 = ct2d.B2.copy_to_host()
    h_B3 = ct2d.B3.copy_to_host()
    n_nm1 = ct2d.n_nodes - 1
    el = h_el[0, :n_nm1].astype(np.float64)
    tol = 2e-4  # float32 precision * max(B) ~ 1e-7 * 10 = 1e-6; use 2e-4 for accumulation
    for k, (h_B, h_rln) in enumerate(
        [(h_B1, h_rln1), (h_B2, h_rln2), (h_B3, h_rln3)], 1
    ):
        rln = h_rln[0, :n_nm1].astype(np.float64)
        B_oracle = float(np.dot(el, rln))
        assert abs(float(h_B[0]) - B_oracle) < tol, (
            f"{label} B{k}: GPU {float(h_B[0]):.8f} vs oracle {B_oracle:.8f}"
        )


def _check_A_consistent(ct2d, label=""):
    """Verify A scalar matches sum(edge_len^2)."""
    h_el = ct2d.edge_len.copy_to_host()
    h_A = ct2d.A.copy_to_host()
    n_nm1 = ct2d.n_nodes - 1
    el = h_el[0, :n_nm1].astype(np.float64)
    A_oracle = float(np.dot(el, el))
    assert abs(h_A[0] - A_oracle) < 1e-6, (
        f"{label} A: GPU {h_A[0]:.8f} vs oracle {A_oracle:.8f}"
    )


def _find_internal_non_root(ct2d):
    h_no = ct2d.node_order.copy_to_host()
    root = ct2d.n_nodes - 1
    for i in range(ct2d.n_internal):
        nd = int(h_no[0, i, 0])
        if nd != root:
            return nd
    raise RuntimeError("no internal non-root node found")


# ---------------------------------------------------------------------------
# Kernel stubs (compiled only when CUDA is available)

try:
    from numba import cuda
    import numba
    from hifuku.chain_tree import (
        nni_device_2d,
        branch_slide_device_2d,
        branch_scale_device_2d,
        spr_device_2d,
    )

    @cuda.jit
    def _k_nni_2d(
        m_target, u, swap_left,
        parent, lc, rc, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        A, B1, B2, B3,
        rln1, rln2, rln3,
        h1, l1, h2, l2, h3, l3,
        n_ref, n_leaves, leaf_gidx, dfs_nd, dfs_ph, clade_xor,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        nni_device_2d(
            m, u, swap_left,
            parent, lc, rc, edge_len,
            node_order, node_order_pos, subtree_leaf_cnt,
            A, B1, B2, B3,
            rln1, rln2, rln3,
            h1, l1, h2, l2, h3, l3,
            n_ref, n_leaves, leaf_gidx, dfs_nd, dfs_ph, clade_xor,
        )

    @cuda.jit
    def _k_slide_2d(
        m_target, k, delta,
        edge_len, A, B1, B2, B3,
        rln1, rln2, rln3,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        branch_slide_device_2d(
            m, k, delta, edge_len, A, B1, B2, B3, rln1, rln2, rln3,
        )

    @cuda.jit
    def _k_scale_2d(
        m_target, c, log_hr,
        edge_len, A, B1, B2, B3, n_nodes,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        branch_scale_device_2d(m, c, log_hr, edge_len, A, B1, B2, B3, n_nodes)

    @cuda.jit
    def _k_spr_2d(
        m_target, prune_node, graft_child,
        parent, lc, rc, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        A, B1, B2, B3,
        rln1, rln2, rln3,
        h1, l1, h2, l2, h3, l3,
        n_ref, n_leaves, n_nodes, leaf_gidx, clade_xor, dfs_nd, dfs_ph,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        spr_device_2d(
            m, prune_node, graft_child,
            parent, lc, rc, edge_len,
            node_order, node_order_pos, subtree_leaf_cnt,
            A, B1, B2, B3,
            rln1, rln2, rln3,
            h1, l1, h2, l2, h3, l3,
            n_ref, n_leaves, n_nodes, leaf_gidx, clade_xor, dfs_nd, dfs_ph,
        )

    _KERNELS_OK = True

except Exception:
    _KERNELS_OK = False


# ---------------------------------------------------------------------------
# Helpers for launching kernels

def _launch_nni(ct, m_target, u, swap_left):
    _k_nni_2d[ct.M, 1](
        numba.int32(m_target), numba.int32(u), swap_left,
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        ct.A, ct.B1, ct.B2, ct.B3,
        ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
        ct.d_ref_hashes_1, ct.d_ref_lengths_1,
        ct.d_ref_hashes_2, ct.d_ref_lengths_2,
        ct.d_ref_hashes_3, ct.d_ref_lengths_3,
        numba.int32(ct.n_ref), numba.int32(ct.n_leaves), ct.leaf_global_idx,
        ct.dfs_nd, ct.dfs_ph, ct.clade_xor,
    )


def _launch_slide(ct, m_target, k, delta):
    _k_slide_2d[ct.M, 1](
        numba.int32(m_target), numba.int32(k), numba.float32(delta),
        ct.edge_len, ct.A, ct.B1, ct.B2, ct.B3,
        ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
    )


def _launch_scale(ct, m_target, c):
    _k_scale_2d[ct.M, 1](
        numba.int32(m_target), numba.float64(c), numba.float64(0.0),
        ct.edge_len, ct.A, ct.B1, ct.B2, ct.B3,
        numba.int32(ct.n_nodes),
    )


def _launch_spr(ct, m_target, prune_node, graft_child):
    _k_spr_2d[ct.M, 1](
        numba.int32(m_target), numba.int32(prune_node), numba.int32(graft_child),
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        ct.A, ct.B1, ct.B2, ct.B3,
        ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
        ct.d_ref_hashes_1, ct.d_ref_lengths_1,
        ct.d_ref_hashes_2, ct.d_ref_lengths_2,
        ct.d_ref_hashes_3, ct.d_ref_lengths_3,
        numba.int32(ct.n_ref), numba.int32(ct.n_leaves),
        numba.int32(ct.n_nodes), ct.leaf_global_idx, ct.clade_xor,
        ct.dfs_nd, ct.dfs_ph,
    )


# ---------------------------------------------------------------------------
# Tests

class TestChainTrees2DInit:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")
        self.ct, self.chain_tree, self.a1, self.a2, self.a3, self.tt = _make_ct2d()

    def test_dimensions(self):
        assert self.ct.M == 2
        assert self.ct.n_leaves == 4
        assert self.ct.n_nodes == 7
        assert self.ct.n_internal == 3

    def test_n_ref(self):
        assert self.ct.n_ref == self.ct.n_nodes - 2   # merged: one per unrooted split

    def test_C1_matches_split_ref(self):
        sr = build_split_ref(self.a1)
        assert abs(self.ct.C1 - sr.C) < 1e-8

    def test_C2_matches_split_ref(self):
        sr = build_split_ref(self.a2)
        assert abs(self.ct.C2 - sr.C) < 1e-8

    def test_C3_matches_split_ref(self):
        sr = build_split_ref(self.a3)
        assert abs(self.ct.C3 - sr.C) < 1e-8

    def test_B1_on_init(self):
        sr = build_split_ref(self.a1)
        rln = init_ref_len_by_node(self.chain_tree, sr)
        B1_cpu = float(np.float32(compute_B(self.chain_tree, rln)))
        B1_gpu = float(self.ct.B1.copy_to_host()[0])
        assert abs(B1_gpu - B1_cpu) < 2e-4

    def test_B2_on_init(self):
        sr = build_split_ref(self.a2)
        rln = init_ref_len_by_node(self.chain_tree, sr)
        B2_cpu = float(np.float32(compute_B(self.chain_tree, rln)))
        B2_gpu = float(self.ct.B2.copy_to_host()[0])
        assert abs(B2_gpu - B2_cpu) < 2e-4

    def test_B3_on_init(self):
        sr = build_split_ref(self.a3)
        rln = init_ref_len_by_node(self.chain_tree, sr)
        B3_cpu = float(np.float32(compute_B(self.chain_tree, rln)))
        B3_gpu = float(self.ct.B3.copy_to_host()[0])
        assert abs(B3_gpu - B3_cpu) < 2e-4

    def test_A_on_init(self):
        A_cpu = compute_A(self.chain_tree)
        A_gpu = float(self.ct.A.copy_to_host()[0])
        assert abs(A_gpu - A_cpu) < 1e-8

    def test_self_consistency_on_init(self):
        _check_B_consistent(self.ct, "init")
        _check_A_consistent(self.ct, "init")


class TestChainTrees2DNNI:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_nni_B_consistent_swap_left(self):
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        _check_B_consistent(self.ct, "NNI swap_left")

    def test_nni_B_consistent_swap_right(self):
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, False)
        _check_B_consistent(self.ct, "NNI swap_right")

    def test_nni_A_unchanged(self):
        h_A_before = self.ct.A.copy_to_host()[0]
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        h_A_after = self.ct.A.copy_to_host()[0]
        assert abs(h_A_before - h_A_after) < 1e-10

    def test_nni_chain1_unchanged(self):
        h_B1_before = self.ct.B1.copy_to_host()[1]
        h_B2_before = self.ct.B2.copy_to_host()[1]
        h_B3_before = self.ct.B3.copy_to_host()[1]
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        h_B1_after = self.ct.B1.copy_to_host()[1]
        h_B2_after = self.ct.B2.copy_to_host()[1]
        h_B3_after = self.ct.B3.copy_to_host()[1]
        assert h_B1_before == h_B1_after
        assert h_B2_before == h_B2_after
        assert h_B3_before == h_B3_after

    def test_nni_A_consistent(self):
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        _check_A_consistent(self.ct, "NNI")

    def test_nni_B1_B2_may_differ(self):
        # With three different anchors, at least two of B1/B2/B3 typically differ
        # after NNI; this test just verifies they are finite floats.
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        h = self.ct.B1.copy_to_host()
        assert math.isfinite(float(h[0]))
        h = self.ct.B2.copy_to_host()
        assert math.isfinite(float(h[0]))
        h = self.ct.B3.copy_to_host()
        assert math.isfinite(float(h[0]))


class TestChainTrees2DSlide:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_slide_B_consistent(self):
        _launch_slide(self.ct, 0, 0, 0.05)
        _check_B_consistent(self.ct, "slide")

    def test_slide_A_consistent(self):
        _launch_slide(self.ct, 0, 1, -0.1)
        _check_A_consistent(self.ct, "slide")

    def test_slide_reflects_at_zero(self):
        h_el_before = self.ct.edge_len.copy_to_host()[0, 0]
        _launch_slide(self.ct, 0, 0, -1000.0)
        h_el_after = self.ct.edge_len.copy_to_host()[0, 0]
        assert h_el_after >= 0.0

    def test_slide_chain1_B_unchanged(self):
        h_B2_before = self.ct.B2.copy_to_host()[1]
        _launch_slide(self.ct, 0, 0, 0.05)
        h_B2_after = self.ct.B2.copy_to_host()[1]
        assert h_B2_before == h_B2_after

    def test_slide_multiple_leaves(self):
        for leaf in range(self.ct.n_leaves):
            _launch_slide(self.ct, 0, leaf, 0.01)
        _check_B_consistent(self.ct, "multi-slide")
        _check_A_consistent(self.ct, "multi-slide")


class TestChainTrees2DScale:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_scale_B_consistent(self):
        _launch_scale(self.ct, 0, 1.5)
        _check_B_consistent(self.ct, "scale")

    def test_scale_A_consistent(self):
        _launch_scale(self.ct, 0, 2.0)
        _check_A_consistent(self.ct, "scale")

    def test_scale_doubles_A_quadruples_on_2x(self):
        h_A_before = self.ct.A.copy_to_host()[0]
        _launch_scale(self.ct, 0, 2.0)
        h_A_after = self.ct.A.copy_to_host()[0]
        assert abs(h_A_after - h_A_before * 4.0) < 1e-6

    def test_scale_B1_proportional(self):
        h_B1_before = float(self.ct.B1.copy_to_host()[0])
        _launch_scale(self.ct, 0, 3.0)
        h_B1_after = float(self.ct.B1.copy_to_host()[0])
        assert abs(h_B1_after - h_B1_before * 3.0) < 2e-4

    def test_scale_chain1_unchanged(self):
        h_A1_before = self.ct.A.copy_to_host()[1]
        _launch_scale(self.ct, 0, 2.0)
        h_A1_after = self.ct.A.copy_to_host()[1]
        assert abs(h_A1_before - h_A1_after) < 1e-10


class TestChainTrees2DSPR:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def _find_spr_pair(self):
        """Return a valid (prune_node, graft_child) pair for chain 0."""
        h_par = self.ct.parent.copy_to_host()
        h_lc = self.ct.left_child.copy_to_host()
        n_nodes = self.ct.n_nodes
        root = n_nodes - 1
        for prune in range(n_nodes - 1):
            pp = int(h_par[0, prune])
            if pp == -1:
                continue
            gpar = int(h_par[0, pp])
            if gpar == -1:
                continue
            for graft in range(n_nodes):
                if graft == prune or graft == pp:
                    continue
                if int(h_par[0, graft]) == -1:
                    continue
                return prune, graft
        raise RuntimeError("no valid SPR pair found")

    def test_spr_B_consistent(self):
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        _check_B_consistent(self.ct, "SPR")

    def test_spr_A_consistent(self):
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        _check_A_consistent(self.ct, "SPR")

    def test_spr_chain1_B_unchanged(self):
        h_B1_before = self.ct.B1.copy_to_host()[1]
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        h_B1_after = self.ct.B1.copy_to_host()[1]
        assert h_B1_before == h_B1_after

    def test_spr_then_nni_B_consistent(self):
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        _check_B_consistent(self.ct, "SPR+NNI")
        _check_A_consistent(self.ct, "SPR+NNI")


# ---------------------------------------------------------------------------
# SPR proposal selection


def _subtree_leaf_cnt(parent, n_nodes):
    """Leaves beneath each node, the array the device maintains."""
    n_leaves = (n_nodes + 1) // 2
    cnt = np.zeros((1, n_nodes), dtype=np.int32)

    def count(v):
        if cnt[0, v]:
            return cnt[0, v]
        kids = [c for c in range(n_nodes) if parent[0, c] == v]
        cnt[0, v] = 1 if not kids else sum(count(c) for c in kids)
        return cnt[0, v]

    for v in range(n_leaves):
        cnt[0, v] = 1
    for v in range(n_nodes):
        count(v)
    return cnt


def _draw_prunes(parent, n_nodes, us):
    """Run ``_select_prune_device`` once per uniform draw."""
    from numba import cuda
    import numba
    from hifuku.chain_tree import _select_prune_device

    @cuda.jit
    def _k(par, slc, nl, nn, u_arr, out):
        i = cuda.grid(1)
        if i < u_arr.size:
            out[i] = _select_prune_device(0, u_arr[i], par, slc, nl, nn)

    n_leaves = (n_nodes + 1) // 2
    d_out = cuda.to_device(np.zeros(us.size, dtype=np.int32))
    _k[(us.size + 127) // 128, 128](
        cuda.to_device(parent), cuda.to_device(_subtree_leaf_cnt(parent, n_nodes)),
        numba.int32(n_leaves), numba.int32(n_nodes), cuda.to_device(us), d_out)
    return d_out.copy_to_host()


def _draw_grafts(parent, n_nodes, prune, us):
    """Run ``_select_graft_device`` once per uniform draw."""
    from numba import cuda
    import numba
    from hifuku.chain_tree import _select_graft_device

    @cuda.jit
    def _k(par, nn, pr, u_arr, out):
        i = cuda.grid(1)
        if i < u_arr.size:
            out[i] = _select_graft_device(0, u_arr[i], pr, par, nn)

    d_out = cuda.to_device(np.zeros(us.size, dtype=np.int32))
    _k[(us.size + 127) // 128, 128](
        cuda.to_device(parent), numba.int32(n_nodes), numba.int32(prune),
        cuda.to_device(us), d_out)
    return d_out.copy_to_host()


def _parent_row():
    """The parent array of one chain, on the host."""
    return _make_ct2d(M=1)[0].parent.copy_to_host()[:1]


def _below(parent, v, ancestor):
    k = parent[0, v]
    while k != -1:
        if k == ancestor:
            return True
        k = parent[0, k]
    return False


@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
class TestSPRProposalSelection:
    """The device draws the same proposal the host draws.

    The host picks a prune uniformly from the valid ones, then a graft uniformly
    from the edges of what is left.  The device used to draw a node index for
    each and reject the pair when it was not a legal move, which weighted a
    prune by the number of grafts it admits and wasted the rejected proposals.
    On a 49-taxon marker that left 14.9 percent of pairs dead and pruned a
    47-leaf subtree 42 times less often than the host prunes it.
    """

    def test_every_selected_prune_is_one_the_move_accepts(self):
        parent = _parent_row()
        n_nodes = parent.shape[1]
        n_leaves = (n_nodes + 1) // 2
        cnt = _subtree_leaf_cnt(parent, n_nodes)
        us = np.linspace(0.0, 1.0, 4096, endpoint=False).astype(np.float32)
        sel = _draw_prunes(parent, n_nodes, us)

        assert (sel >= 0).all(), "a binary tree always has a prunable edge"
        for v in np.unique(sel):
            assert parent[0, v] != -1, f"node {v} is the root"
            assert cnt[0, v] <= n_leaves - 2, (
                f"pruning node {v} would leave fewer than two leaves")

    def test_the_prune_draw_is_uniform_over_the_valid_nodes(self):
        parent = _parent_row()
        n_nodes = parent.shape[1]
        valid = sorted(_host_prune_set(parent, n_nodes))

        us = np.linspace(0.0, 1.0, 40000, endpoint=False).astype(np.float32)
        sel = _draw_prunes(parent, n_nodes, us)

        assert set(np.unique(sel).tolist()) == set(valid)
        share = np.bincount(sel, minlength=n_nodes)[valid] / sel.size
        assert np.abs(share - 1.0 / len(valid)).max() < 1e-3

    def test_every_selected_graft_is_one_the_move_accepts(self):
        parent = _parent_row()
        n_nodes = parent.shape[1]
        us = np.linspace(0.0, 1.0, 2048, endpoint=False).astype(np.float32)

        for prune in range(n_nodes):
            p = parent[0, prune]
            if p == -1 or parent[0, p] == -1:
                continue
            sel = _draw_grafts(parent, n_nodes, prune, us)
            assert (sel >= 0).all()
            for g in np.unique(sel):
                assert parent[0, g] != -1
                assert g != prune and g != p
                assert not _below(parent, g, prune)


# ---------------------------------------------------------------------------
# The rule that maps a uniform draw to a candidate

#: A 16-leaf balanced tree and a 16-leaf caterpillar, so the selection rule is
#: exercised on more than the 4-leaf fixture and on two different shapes.
NWK_BALANCED_16 = (
    "((((t01:0.1,t02:0.1):0.1,(t03:0.1,t04:0.1):0.1):0.1,"
    "((t05:0.1,t06:0.1):0.1,(t07:0.1,t08:0.1):0.1):0.1):0.1,"
    "(((t09:0.1,t10:0.1):0.1,(t11:0.1,t12:0.1):0.1):0.1,"
    "((t13:0.1,t14:0.1):0.1,(t15:0.1,t16:0.1):0.1):0.1):0.1)"
)
NWK_CATERPILLAR_16 = ("(t01:0.1," + "".join("(t%02d:0.1," % i for i in range(2, 16))
                      + "t16:0.1" + ")" * 15)


def _parent_row_of(newick):
    """The parent array of a tree given as a Newick string."""
    tt = TaxonTable()
    tree = read_tree(newick, tt, from_string=True)
    return tree.parent.astype(np.int32).reshape(1, -1)


_SHAPES = [("4-leaf fixture", NWK_CHAIN),
           ("16-leaf balanced", NWK_BALANCED_16),
           ("16-leaf caterpillar", NWK_CATERPILLAR_16)]


@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
class TestSelectionEnumerationOrder:
    """Which candidate an index names, and what happens at the top of the range.

    Both selectors walk the node array in ascending index order and return the
    ``target``-th candidate they pass.  The host walks its edges in DFS
    pre-order instead, so one uniform draw names a different edge on the two
    engines.  Only the distribution has to match, and it does, but the device
    rule is pinned here so that a change to it is a decision rather than a
    side effect.
    """

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_the_prune_scan_runs_in_ascending_node_index(self, label, newick):
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        us = np.linspace(0.0, 1.0, 2048, endpoint=False).astype(np.float32)
        sel = _draw_prunes(parent, n_nodes, us)
        assert (np.diff(sel.astype(np.int64)) >= 0).all(), label

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_the_graft_scan_runs_in_ascending_node_index(self, label, newick):
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        us = np.linspace(0.0, 1.0, 1024, endpoint=False).astype(np.float32)
        for prune in range(n_nodes):
            p = parent[0, prune]
            if p == -1 or parent[0, p] == -1:
                continue
            sel = _draw_grafts(parent, n_nodes, prune, us)
            assert (np.diff(sel.astype(np.int64)) >= 0).all(), (label, prune)

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_the_largest_draw_selects_the_last_candidate(self, label, newick):
        """The clamp at the top of the range.

        ``target`` is ``int(n_valid * u)``, which reaches ``n_valid`` only if a
        draw reaches 1.0.  The conversion in ``_uniform_float`` cannot produce
        1.0, so the clamp is unreachable from the walk, but it is what decides
        the last candidate and is pinned here rather than left to chance.
        """
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        valid = sorted(_host_prune_set(parent, n_nodes))
        largest = np.nextafter(np.float32(1.0), np.float32(0.0))
        sel = _draw_prunes(parent, n_nodes, np.array([largest], np.float32))
        assert sel[0] == valid[-1], label

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_a_draw_of_zero_selects_the_first_candidate(self, label, newick):
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        valid = sorted(_host_prune_set(parent, n_nodes))
        sel = _draw_prunes(parent, n_nodes, np.zeros(1, np.float32))
        assert sel[0] == valid[0], label


@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
class TestTheSelectorsNeverStallTheWalker:
    """A selection the move refuses would leave the walker where it was.

    ``spr_device_2d`` returns ``-inf`` for a pair it will not apply, and the
    walk kernel ignores that return value, so a refused pair costs the step
    and repeats the tree.  The selectors are built to make that unreachable.
    Measured on the ten NCLDV markers: 81112 selected pairs, none refused.
    """

    #: Every condition ``spr_device_2d`` tests before it changes anything.
    @staticmethod
    def _guards_pass(parent, prune, graft):
        n_nodes = parent.shape[1]
        n_leaves = (n_nodes + 1) // 2
        p = parent[0, prune]
        if p == -1:
            return False
        if parent[0, graft] == -1:
            return False
        if graft == prune or graft == p:
            return False
        if parent[0, p] == -1:
            # Pruning a root child promotes the sibling, which needs two
            # leaves of its own and has no edge above it once it is the root.
            sib = next(c for c in range(n_nodes)
                       if parent[0, c] == p and c != prune)
            if sib < n_leaves or graft == sib:
                return False
        return not _below(parent, graft, prune)

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_every_selected_pair_passes_every_guard(self, label, newick):
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        us = np.linspace(0.0, 1.0, 512, endpoint=False).astype(np.float32)
        checked = 0
        for prune in np.unique(_draw_prunes(parent, n_nodes, us)):
            for graft in np.unique(_draw_grafts(parent, n_nodes, prune, us)):
                assert self._guards_pass(parent, prune, graft), (
                    label, prune, graft)
                checked += 1
        assert checked > 0

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_a_prunable_node_exists(self, label, newick):
        """Below three leaves there is none, and ``nj_tree`` refuses those."""
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        sel = _draw_prunes(parent, n_nodes, np.zeros(1, np.float32))
        assert sel[0] >= 0, label


def _host_prune_set(parent, n_nodes):
    """The edges the host may prune: child subtree holds at most n - 2 leaves."""
    n_leaves = (n_nodes + 1) // 2

    def leaf_count(v):
        kids = [c for c in range(n_nodes) if parent[0, c] == v]
        return 1 if not kids else sum(leaf_count(c) for c in kids)

    return {v for v in range(n_nodes)
            if parent[0, v] != -1 and leaf_count(v) <= n_leaves - 2}


@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
class TestTheDevicePruneSetAgainstTheHost:
    """Both engines offer the same prune edges.

    The host keeps an edge whose child subtree holds at most ``n_leaves - 2``
    leaves.  The device applies the same rule.  It used to require a
    grandparent as well, which is the same test everywhere except at the two
    children of the root, and those it could not reach: over the ten NCLDV
    markers it offered 940 of the host's 955 prunes.
    """

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_the_two_prune_sets_agree(self, label, newick):
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        us = np.linspace(0.0, 1.0, 4096, endpoint=False).astype(np.float32)
        device = set(np.unique(_draw_prunes(parent, n_nodes, us)).tolist())
        assert device == _host_prune_set(parent, n_nodes), label

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_a_child_of_the_root_is_offered(self, label, newick):
        """The case the grandparent rule excluded."""
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        root = next(v for v in range(n_nodes) if parent[0, v] == -1)
        root_kids = {v for v in range(n_nodes) if parent[0, v] == root}
        wanted = root_kids & _host_prune_set(parent, n_nodes)
        assert wanted, label

        us = np.linspace(0.0, 1.0, 4096, endpoint=False).astype(np.float32)
        device = set(np.unique(_draw_prunes(parent, n_nodes, us)).tolist())
        assert wanted <= device, (label, sorted(wanted - device))

    @pytest.mark.parametrize("label,newick", _SHAPES)
    def test_the_graft_set_excludes_the_new_root(self, label, newick):
        """Pruning a root child promotes its sibling, which has no edge above it.

        The host collects graft edges from the promoted survivor, and a root
        has no parent edge, so the sibling is not among them.
        """
        parent = _parent_row_of(newick)
        n_nodes = parent.shape[1]
        root = next(v for v in range(n_nodes) if parent[0, v] == -1)
        root_kids = sorted(v for v in range(n_nodes) if parent[0, v] == root)
        us = np.linspace(0.0, 1.0, 2048, endpoint=False).astype(np.float32)

        for prune in root_kids:
            if prune not in _host_prune_set(parent, n_nodes):
                continue
            sibling = next(v for v in root_kids if v != prune)
            sel = set(np.unique(_draw_grafts(parent, n_nodes, prune, us)).tolist())
            assert sibling not in sel, (label, prune, sibling)
            assert sel, (label, prune)


@pytest.mark.skipif(not _cuda_available() or not _KERNELS_OK,
                    reason="CUDA required")
class TestPruningAChildOfTheRoot:
    """The move that the grandparent rule used to refuse.

    Detaching a child of the root leaves the root holding one child.  The
    sibling is promoted into the root slot, which every loop over non-root
    nodes depends on, and the slot the sibling vacates becomes the node the
    graft edge splits into.  Node count and leaf slots are unchanged.
    """

    def setup_method(self):
        self.ct, self.chain_tree, self.a1, self.a2, self.a3, self.tt = _make_ct2d()

    def _root_child_pair(self):
        """A prune that is a child of the root, and a graft under its sibling."""
        h_par = self.ct.parent.copy_to_host()
        n_nodes, n_leaves = self.ct.n_nodes, self.ct.n_leaves
        root = n_nodes - 1
        kids = [v for v in range(n_nodes) if h_par[0, v] == root]
        for prune in kids:
            sib = next(v for v in kids if v != prune)
            if sib < n_leaves:
                continue
            for graft in range(n_nodes):
                if graft in (prune, root, sib):
                    continue
                if h_par[0, graft] == -1:
                    continue
                if _below(h_par, graft, prune):
                    continue
                return prune, graft
        raise RuntimeError("no root-child prune available")

    def _structure(self):
        return (self.ct.parent.copy_to_host(),
                self.ct.left_child.copy_to_host(),
                self.ct.right_child.copy_to_host())

    def test_the_move_is_applied(self):
        prune, graft = self._root_child_pair()
        before = self.ct.parent.copy_to_host().copy()
        _launch_spr(self.ct, 0, prune, graft)
        after = self.ct.parent.copy_to_host()
        assert not np.array_equal(before[0], after[0]), "the tree did not change"

    def test_the_root_keeps_its_slot(self):
        prune, graft = self._root_child_pair()
        _launch_spr(self.ct, 0, prune, graft)
        par, _, _ = self._structure()
        root = self.ct.n_nodes - 1
        assert par[0, root] == -1
        assert [v for v in range(self.ct.n_nodes) if par[0, v] == -1] == [root]

    def test_the_result_is_a_binary_tree(self):
        prune, graft = self._root_child_pair()
        _launch_spr(self.ct, 0, prune, graft)
        par, lc, rc = self._structure()
        n_nodes, n_leaves = self.ct.n_nodes, self.ct.n_leaves
        for v in range(n_leaves, n_nodes):
            l, r = int(lc[0, v]), int(rc[0, v])
            assert l != r
            assert par[0, l] == v and par[0, r] == v
        for v in range(n_leaves):
            assert par[0, v] != -1, "a leaf became the root"

    def test_every_leaf_is_still_reachable(self):
        prune, graft = self._root_child_pair()
        _launch_spr(self.ct, 0, prune, graft)
        par, lc, rc = self._structure()
        n_nodes, n_leaves = self.ct.n_nodes, self.ct.n_leaves

        seen, stack = set(), [n_nodes - 1]
        while stack:
            v = stack.pop()
            if v < n_leaves:
                seen.add(v)
                continue
            stack.extend([int(lc[0, v]), int(rc[0, v])])
        assert seen == set(range(n_leaves))

    def test_the_metric_scalars_stay_consistent(self):
        prune, graft = self._root_child_pair()
        _launch_spr(self.ct, 0, prune, graft)
        _check_A_consistent(self.ct, "root-child SPR")
        _check_B_consistent(self.ct, "root-child SPR")

    def test_the_other_chain_is_untouched(self):
        prune, graft = self._root_child_pair()
        before = self.ct.parent.copy_to_host()[1].copy()
        _launch_spr(self.ct, 0, prune, graft)
        assert np.array_equal(before, self.ct.parent.copy_to_host()[1])
