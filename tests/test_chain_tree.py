"""
Tests for chain_tree.ChainTrees initialization and device functions.

Strategy: for each move, a thin CUDA wrapper kernel calls the device function
on chain 0 with explicit parameters, then the test compares results to the CPU
oracle (patristic distances computed directly from the resulting topology arrays).
"""
import math
import numpy as np
import pytest

from hifuku.alignment import Alignment
from hifuku.pruning import log_likelihood as cpu_log_likelihood
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable, AlignmentIndex
from hifuku.tree_io import read_tree
from hifuku.anchor_tree import AnchorTree, _pair_idx
from hifuku.chain_tree import (
    ChainTrees,
    init_chain_trees,
    _patristic,
    _build_node_order,
    _compute_AB,
    _compute_max_depth,
    _build_P_mat_chain,
    _init_partials,
    nni_device,
    branch_slide_device,
    branch_scale_device,
)

NWK_4TAX = "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6)"
NWK_5TAX = "((A:0.1,B:0.2):0.3,(C:0.4,(D:0.5,E:0.6):0.7):0.8)"


def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


def _make_chain_trees(nwk, M=2):
    tt = TaxonTable()
    tree = read_tree(nwk, tt, from_string=True)
    anchor = AnchorTree(tree)
    trees = [tree] * M
    ct = init_chain_trees(trees, anchor, global_seed=42)
    return ct, tree, anchor


def _make_alignment_4tax(tt: TaxonTable) -> Alignment:
    """Minimal 4-taxon DNA alignment (4 patterns, weights sum to 8 sites)."""
    # DNA 4-bit codes: A=1, C=2, G=4, T=8, ambig=15
    patterns = np.array([
        [1, 2, 4, 8],   # A: A C G T
        [1, 4, 8, 2],   # B: A G T C
        [2, 2, 4, 4],   # C: C C G G
        [1, 2, 8, 4],   # D: A C T G
    ], dtype=np.uint8)
    weights = np.array([2, 2, 2, 2], dtype=np.int32)
    idx = AlignmentIndex(tt, ["A", "B", "C", "D"])
    return Alignment(seq_type="DNA", index=idx, patterns=patterns, weights=weights, n_sites=8)


def _make_chain_trees_with_fels(nwk, M=2):
    tt = TaxonTable()
    tree = read_tree(nwk, tt, from_string=True)
    anchor = AnchorTree(tree)
    aln = _make_alignment_4tax(tt)
    model = jc69()
    trees = [tree] * M
    ct = init_chain_trees(trees, anchor, global_seed=42, alignment=aln, model=model)
    return ct, tree, anchor, aln, model


# ---------------------------------------------------------------------------
# Host-side initialization tests (no CUDA required)

class TestChainTreesInit:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")

    def test_dimensions_4tax(self):
        ct, tree, _ = _make_chain_trees(NWK_4TAX)
        assert ct.M == 2
        assert ct.n_leaves == 4
        assert ct.n_nodes == 7
        assert ct.n_internal == 3
        assert ct.n_pairs == 6

    def test_dimensions_5tax(self):
        ct, tree, _ = _make_chain_trees(NWK_5TAX, M=3)
        assert ct.n_leaves == 5
        assert ct.n_nodes == 9
        assert ct.n_internal == 4

    def test_C_ref_matches_anchor(self):
        _, tree, anchor = _make_chain_trees(NWK_4TAX)
        ct, _, _ = _make_chain_trees(NWK_4TAX)
        assert abs(ct.C_ref - anchor.C_ref) < 1e-8


class TestChainTreesHostArrays:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")
        self.ct, self.tree, self.anchor = _make_chain_trees(NWK_4TAX)

    def test_parent_copied(self):
        h_parent = self.ct.parent.copy_to_host()
        expected = self.tree.parent.astype(np.int32)
        np.testing.assert_array_equal(h_parent[0], expected)

    def test_edge_len_finite(self):
        h_el = self.ct.edge_len.copy_to_host()
        # Root edge (index n_nodes-1) stored as 0.0; all others positive
        assert np.all(np.isfinite(h_el))
        assert np.all(h_el >= 0.0)

    def test_subtree_leaf_cnt_leaves(self):
        h_lcnt = self.ct.subtree_leaf_cnt.copy_to_host()
        # All leaf nodes should have count 1
        for k in range(self.ct.n_leaves):
            assert h_lcnt[0, k] == 1, f"leaf {k} has cnt {h_lcnt[0, k]}"

    def test_subtree_leaf_cnt_root(self):
        h_lcnt = self.ct.subtree_leaf_cnt.copy_to_host()
        root = self.ct.n_nodes - 1
        assert h_lcnt[0, root] == self.ct.n_leaves

    def test_node_order_pos_roundtrip(self):
        h_no = self.ct.node_order.copy_to_host()
        h_nop = self.ct.node_order_pos.copy_to_host()
        for i in range(self.ct.n_internal):
            v = int(h_no[0, i, 0])
            assert h_nop[0, v] == i

    def test_A_B_positive(self):
        h_A = self.ct.A.copy_to_host()
        h_B = self.ct.B.copy_to_host()
        assert np.all(h_A > 0)
        assert np.all(h_B > 0)

    def test_A_matches_oracle(self):
        h_parent = self.ct.parent.copy_to_host()
        h_el = self.ct.edge_len.copy_to_host()
        h_A = self.ct.A.copy_to_host()
        A_oracle, _ = _compute_AB(h_parent[0], h_el[0], self.anchor.d_ref_flat, self.ct.n_leaves)
        assert abs(h_A[0] - A_oracle) < 1e-4

    def test_B_matches_oracle(self):
        h_parent = self.ct.parent.copy_to_host()
        h_el = self.ct.edge_len.copy_to_host()
        h_B = self.ct.B.copy_to_host()
        _, B_oracle = _compute_AB(h_parent[0], h_el[0], self.anchor.d_ref_flat, self.ct.n_leaves)
        assert abs(h_B[0] - B_oracle) < 1e-4

    def test_leaf_row_sum_oracle(self):
        from hifuku.chain_tree import _build_leaf_row_sum
        h_parent = self.ct.parent.copy_to_host()
        h_el = self.ct.edge_len.copy_to_host()
        h_lrs = self.ct.leaf_row_sum.copy_to_host()
        oracle = _build_leaf_row_sum(h_parent[0], h_el[0], self.ct.n_leaves)
        np.testing.assert_allclose(h_lrs[0], oracle, rtol=1e-4)

    def test_ref_cross_children_from_anchor(self):
        h_rcc = self.ct.ref_cross_children.copy_to_host()
        np.testing.assert_allclose(
            h_rcc[0], self.anchor.ref_cross, rtol=1e-5
        )


# ---------------------------------------------------------------------------
# CUDA kernel wrappers for device function testing

def _require_cuda():
    if not _cuda_available():
        pytest.skip("CUDA not available")


try:
    from numba import cuda
    import numba

    @cuda.jit
    def _kernel_nni(
        m_target, u, swap_left,
        parent, lc, rc, edge_len,
        node_order, node_order_pos,
        subtree_depth_sum, subtree_leaf_cnt,
        leaf_row_sum, ref_cross_children,
        A, B, d_ref_flat, R_ref, n_leaves,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target:
            return
        if cuda.threadIdx.x != 0:
            return
        nni_device(
            m, u, swap_left,
            parent, lc, rc, edge_len,
            node_order, node_order_pos,
            subtree_depth_sum, subtree_leaf_cnt,
            leaf_row_sum, ref_cross_children,
            A, B, d_ref_flat, R_ref, n_leaves,
        )

    @cuda.jit
    def _kernel_branch_slide(
        m_target, k, delta,
        parent, edge_len,
        subtree_depth_sum, leaf_row_sum,
        R_ref, A, B, d_ref_flat, n_leaves,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target:
            return
        if cuda.threadIdx.x != 0:
            return
        branch_slide_device(
            m, k, delta,
            parent, edge_len,
            subtree_depth_sum, leaf_row_sum,
            R_ref, A, B, d_ref_flat, n_leaves,
        )

    @cuda.jit
    def _kernel_branch_scale(
        m_target, c, log_hr,
        parent, edge_len,
        subtree_depth_sum, leaf_row_sum,
        A, B, n_nodes, n_leaves,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target:
            return
        if cuda.threadIdx.x != 0:
            return
        branch_scale_device(
            m, c, log_hr,
            parent, edge_len,
            subtree_depth_sum, leaf_row_sum,
            A, B, n_nodes, n_leaves,
        )

    _CUDA_KERNELS_DEFINED = True

except Exception:
    _CUDA_KERNELS_DEFINED = False


def _recompute_AB(parent_h, el_h, d_ref_flat, n_leaves):
    """Recompute A and B from chain 0's current host arrays."""
    return _compute_AB(parent_h[0], el_h[0], d_ref_flat, n_leaves)


def _check_AB_consistent(ct, anchor, label=""):
    """Verify A and B match brute-force recomputation from current topology."""
    h_parent = ct.parent.copy_to_host()
    h_el = ct.edge_len.copy_to_host()
    h_A = ct.A.copy_to_host()
    h_B = ct.B.copy_to_host()
    A_oracle, B_oracle = _recompute_AB(h_parent, h_el, anchor.d_ref_flat, ct.n_leaves)
    assert abs(h_A[0] - A_oracle) < 1e-3, f"{label} A: got {h_A[0]:.6f} expected {A_oracle:.6f}"
    assert abs(h_B[0] - B_oracle) < 1e-3, f"{label} B: got {h_B[0]:.6f} expected {B_oracle:.6f}"


def _find_internal_non_root(ct):
    """Return first internal non-root node from chain 0 node_order."""
    h_no = ct.node_order.copy_to_host()
    n_nodes = ct.n_nodes
    root = n_nodes - 1
    for i in range(ct.n_internal):
        v = int(h_no[0, i, 0])
        if v != root:
            return v
    raise ValueError("no non-root internal node found")


# ---------------------------------------------------------------------------
# NNI device function tests

class TestNNIDevice:
    def setup_method(self):
        _require_cuda()
        if not _CUDA_KERNELS_DEFINED:
            pytest.skip("CUDA kernels could not be defined")
        self.ct, self.tree, self.anchor = _make_chain_trees(NWK_4TAX, M=2)

    def _run_nni(self, u, swap_left):
        ct = self.ct
        _kernel_nni[ct.M, 1](
            numba.int32(0), numba.int32(u), bool(swap_left),
            ct.parent, ct.left_child, ct.right_child, ct.edge_len,
            ct.node_order, ct.node_order_pos,
            ct.subtree_depth_sum, ct.subtree_leaf_cnt,
            ct.leaf_row_sum, ct.ref_cross_children,
            ct.A, ct.B, self.anchor.d_d_ref_flat, self.anchor.d_R_ref,
            numba.int32(ct.n_leaves),
        )
        cuda.synchronize()

    def test_nni_ab_consistent_swap_left(self):
        u = _find_internal_non_root(self.ct)
        self._run_nni(u, swap_left=True)
        _check_AB_consistent(self.ct, self.anchor, "NNI swap_left=True")

    def test_nni_ab_consistent_swap_right(self):
        # Re-initialize to get a fresh state
        self.ct, _, _ = _make_chain_trees(NWK_4TAX, M=2)
        u = _find_internal_non_root(self.ct)
        self._run_nni(u, swap_left=False)
        _check_AB_consistent(self.ct, self.anchor, "NNI swap_left=False")

    def test_nni_topology_changed(self):
        h_lc_before = self.ct.left_child.copy_to_host()[0].copy()
        u = _find_internal_non_root(self.ct)
        self._run_nni(u, swap_left=True)
        h_lc_after = self.ct.left_child.copy_to_host()[0]
        # At least one pointer should have changed
        assert not np.array_equal(h_lc_before, h_lc_after)

    def test_nni_leaf_cnt_correct(self):
        """subtree_leaf_cnt must match a brute-force recompute after NNI."""
        u = _find_internal_non_root(self.ct)
        self._run_nni(u, swap_left=True)
        h_par = self.ct.parent.copy_to_host()[0]
        h_lc = self.ct.left_child.copy_to_host()[0]
        h_rc = self.ct.right_child.copy_to_host()[0]
        h_cnt = self.ct.subtree_leaf_cnt.copy_to_host()[0]
        n_leaves = self.ct.n_leaves
        # Brute-force: for each node count leaves in its subtree by BFS
        n_nodes = self.ct.n_nodes
        expected = np.zeros(n_nodes, dtype=np.int32)
        for i in range(n_leaves):
            expected[i] = 1
        for nd in range(n_leaves, n_nodes):
            cnt_nd = 0
            stack = [nd]
            while stack:
                v = stack.pop()
                lc, rc = int(h_lc[v]), int(h_rc[v])
                if lc < n_leaves:
                    cnt_nd += 1
                else:
                    stack.append(lc)
                if rc < n_leaves:
                    cnt_nd += 1
                else:
                    stack.append(rc)
            expected[nd] = cnt_nd
        np.testing.assert_array_equal(h_cnt, expected)

    def test_nni_chain1_unchanged(self):
        """Chain 1 (untouched) should have unchanged A and B."""
        h_A_before = self.ct.A.copy_to_host().copy()
        u = _find_internal_non_root(self.ct)
        self._run_nni(u, swap_left=True)
        h_A_after = self.ct.A.copy_to_host()
        assert h_A_before[1] == h_A_after[1]

    def test_nni_5tax(self):
        ct, tree, anchor = _make_chain_trees(NWK_5TAX, M=2)
        h_no = ct.node_order.copy_to_host()
        root = ct.n_nodes - 1
        u = None
        for i in range(ct.n_internal):
            v = int(h_no[0, i, 0])
            if v != root:
                u = v
                break
        assert u is not None, "no non-root internal node found in 5-taxon tree"
        _kernel_nni[ct.M, 1](
            numba.int32(0), numba.int32(u), True,
            ct.parent, ct.left_child, ct.right_child, ct.edge_len,
            ct.node_order, ct.node_order_pos,
            ct.subtree_depth_sum, ct.subtree_leaf_cnt,
            ct.leaf_row_sum, ct.ref_cross_children,
            ct.A, ct.B, anchor.d_d_ref_flat, anchor.d_R_ref,
            numba.int32(ct.n_leaves),
        )
        cuda.synchronize()
        _check_AB_consistent(ct, anchor, "NNI 5-taxon")

    def test_nni_node_order_valid_post_order(self):
        """node_order must remain a valid DFS post-order after NNI on the 5-taxon tree.

        On the 5-taxon tree the first non-root internal node in post-order (u) has
        a sibling that is itself an internal node (C_node) currently sitting at a
        HIGHER row index than u.  This is the D-019 scenario: a partial path update
        would leave C_node after its new parent u, corrupting subtree_depth_sum.
        The fix (_rebuild_node_order_dfs_device) must restore a valid post-order in
        all cases.
        """
        ct, tree, anchor = _make_chain_trees(NWK_5TAX, M=1)
        h_no = ct.node_order.copy_to_host()
        root = ct.n_nodes - 1
        u = None
        for i in range(ct.n_internal):
            v = int(h_no[0, i, 0])
            if v != root:
                u = v
                break
        assert u is not None
        _kernel_nni[ct.M, 1](
            numba.int32(0), numba.int32(u), True,
            ct.parent, ct.left_child, ct.right_child, ct.edge_len,
            ct.node_order, ct.node_order_pos,
            ct.subtree_depth_sum, ct.subtree_leaf_cnt,
            ct.leaf_row_sum, ct.ref_cross_children,
            ct.A, ct.B, anchor.d_d_ref_flat, anchor.d_R_ref,
            numba.int32(ct.n_leaves),
        )
        cuda.synchronize()
        h_no_after = ct.node_order.copy_to_host()
        n_leaves = ct.n_leaves
        n_internal = ct.n_internal
        # Every internal child must appear before its parent in post-order.
        for row in range(n_internal):
            nd = int(h_no_after[0, row, 0])
            assert nd >= n_leaves, f"row {row}: leaf {nd} in node_order"
            emitted = {int(h_no_after[0, r, 0]) for r in range(row)}
            lc = int(h_no_after[0, row, 1])
            rc = int(h_no_after[0, row, 2])
            if lc >= n_leaves:
                assert lc in emitted, (
                    f"internal lc {lc} not emitted before parent {nd} at row {row}"
                )
            if rc >= n_leaves:
                assert rc in emitted, (
                    f"internal rc {rc} not emitted before parent {nd} at row {row}"
                )


# ---------------------------------------------------------------------------
# Branch slide device function tests

class TestBranchSlideDevice:
    def setup_method(self):
        _require_cuda()
        if not _CUDA_KERNELS_DEFINED:
            pytest.skip("CUDA kernels could not be defined")
        self.ct, self.tree, self.anchor = _make_chain_trees(NWK_4TAX, M=2)

    def _run_slide(self, k, delta):
        ct = self.ct
        _kernel_branch_slide[ct.M, 1](
            numba.int32(0), numba.int32(k), numba.float32(delta),
            ct.parent, ct.edge_len,
            ct.subtree_depth_sum, ct.leaf_row_sum,
            self.anchor.d_R_ref, ct.A, ct.B,
            self.anchor.d_d_ref_flat,
            numba.int32(ct.n_leaves),
        )
        cuda.synchronize()

    def test_slide_AB_positive_delta(self):
        self._run_slide(k=0, delta=0.05)
        _check_AB_consistent(self.ct, self.anchor, "branch_slide +delta")

    def test_slide_AB_negative_delta(self):
        self._run_slide(k=1, delta=-0.05)
        _check_AB_consistent(self.ct, self.anchor, "branch_slide -delta")

    def test_slide_reflection(self):
        # Large negative delta causes reflection: edge_len should stay positive
        h_el_before = self.ct.edge_len.copy_to_host()[0, 0]
        self._run_slide(k=0, delta=-10.0)
        h_el_after = self.ct.edge_len.copy_to_host()[0, 0]
        assert h_el_after >= 0.0
        assert h_el_after != h_el_before

    def test_slide_AB_consistent_after_reflection(self):
        self._run_slide(k=0, delta=-10.0)
        _check_AB_consistent(self.ct, self.anchor, "branch_slide reflection")

    def test_slide_chain1_unchanged(self):
        h_A_before = self.ct.A.copy_to_host().copy()
        self._run_slide(k=2, delta=0.01)
        h_A_after = self.ct.A.copy_to_host()
        assert h_A_before[1] == h_A_after[1]

    def test_slide_multiple_leaves(self):
        for k in range(self.ct.n_leaves):
            ct, _, anchor = _make_chain_trees(NWK_4TAX, M=2)
            _kernel_branch_slide[ct.M, 1](
                numba.int32(0), numba.int32(k), numba.float32(0.03),
                ct.parent, ct.edge_len,
                ct.subtree_depth_sum, ct.leaf_row_sum,
                anchor.d_R_ref, ct.A, ct.B,
                anchor.d_d_ref_flat,
                numba.int32(ct.n_leaves),
            )
            cuda.synchronize()
            _check_AB_consistent(ct, anchor, f"slide leaf {k}")


# ---------------------------------------------------------------------------
# Branch scale device function tests

class TestBranchScaleDevice:
    def setup_method(self):
        _require_cuda()
        if not _CUDA_KERNELS_DEFINED:
            pytest.skip("CUDA kernels could not be defined")
        self.ct, self.tree, self.anchor = _make_chain_trees(NWK_4TAX, M=2)

    def _run_scale(self, U):
        ct = self.ct
        c = np.float64(math.exp(U))
        n_branches = np.int32(ct.n_leaves + ct.n_internal - 1)
        log_hr = np.float64(n_branches * U)
        _kernel_branch_scale[ct.M, 1](
            numba.int32(0), numba.float64(c), numba.float64(log_hr),
            ct.parent, ct.edge_len,
            ct.subtree_depth_sum, ct.leaf_row_sum,
            ct.A, ct.B,
            numba.int32(ct.n_nodes), numba.int32(ct.n_leaves),
        )
        cuda.synchronize()

    def test_scale_AB_positive_U(self):
        self._run_scale(U=0.1)
        _check_AB_consistent(self.ct, self.anchor, "branch_scale +U")

    def test_scale_AB_negative_U(self):
        self._run_scale(U=-0.1)
        _check_AB_consistent(self.ct, self.anchor, "branch_scale -U")

    def test_scale_A_equals_c_squared(self):
        h_A_before = self.ct.A.copy_to_host()[0]
        U = 0.2
        c = math.exp(U)
        self._run_scale(U=U)
        h_A_after = self.ct.A.copy_to_host()[0]
        expected = h_A_before * c * c
        assert abs(h_A_after - expected) / expected < 1e-4

    def test_scale_B_equals_c(self):
        h_B_before = self.ct.B.copy_to_host()[0]
        U = 0.15
        c = math.exp(U)
        self._run_scale(U=U)
        h_B_after = self.ct.B.copy_to_host()[0]
        expected = h_B_before * c
        assert abs(h_B_after - expected) / expected < 1e-4

    def test_scale_chain1_unchanged(self):
        h_A_before = self.ct.A.copy_to_host().copy()
        self._run_scale(U=0.05)
        h_A_after = self.ct.A.copy_to_host()
        assert h_A_before[1] == h_A_after[1]

    def test_scale_edge_lens_positive(self):
        self._run_scale(U=0.3)
        h_el = self.ct.edge_len.copy_to_host()
        assert np.all(h_el >= 0.0)


# ---------------------------------------------------------------------------
# Felsenstein initialization tests (host-side helpers + init_chain_trees with model)

class TestComputeMaxDepth:
    def test_4tax_balanced(self):
        tt = TaxonTable()
        tree = read_tree(NWK_4TAX, tt, from_string=True)
        # 4-taxon balanced: root at depth 0, 2 internals at depth 1, 4 leaves at depth 2
        h_parent = tree.parent.astype(np.int32)
        d = _compute_max_depth(h_parent, tree.n_nodes)
        assert d == 2

    def test_5tax(self):
        tt = TaxonTable()
        tree = read_tree(NWK_5TAX, tt, from_string=True)
        h_parent = tree.parent.astype(np.int32)
        d = _compute_max_depth(h_parent, tree.n_nodes)
        assert d == 3  # deepest leaf (D or E) is 3 edges from root

    def test_single_internal(self):
        # Star topology: all leaves directly under root (depth 1)
        tt = TaxonTable()
        tree = read_tree(NWK_4TAX, tt, from_string=True)
        h_parent = tree.parent.astype(np.int32)
        d = _compute_max_depth(h_parent, tree.n_nodes)
        assert d >= 1


class TestBuildPMatChain:
    def setup_method(self):
        self.tt = TaxonTable()
        self.tree = read_tree(NWK_4TAX, self.tt, from_string=True)
        self.model = jc69()

    def test_shape(self):
        h_edge_len = np.where(
            np.isfinite(self.tree.edge_len),
            self.tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        P = _build_P_mat_chain(h_edge_len, self.tree.n_nodes, self.model)
        assert P.shape == (self.tree.n_nodes, 4, 4)
        assert P.dtype == np.float32

    def test_rows_sum_to_one(self):
        h_edge_len = np.where(
            np.isfinite(self.tree.edge_len),
            self.tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        P = _build_P_mat_chain(h_edge_len, self.tree.n_nodes, self.model)
        n_branches = self.tree.n_nodes - 1
        row_sums = P[:n_branches].sum(axis=2)  # (n_branches, 4)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_root_row_is_zeros(self):
        h_edge_len = np.zeros(self.tree.n_nodes, dtype=np.float32)
        P = _build_P_mat_chain(h_edge_len, self.tree.n_nodes, self.model)
        root = self.tree.n_nodes - 1
        np.testing.assert_array_equal(P[root], np.zeros((4, 4), dtype=np.float32))

    def test_matches_model_p_t(self):
        h_edge_len = np.where(
            np.isfinite(self.tree.edge_len),
            self.tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        P = _build_P_mat_chain(h_edge_len, self.tree.n_nodes, self.model)
        for k in range(self.tree.n_nodes - 1):
            expected = self.model.p_t(float(h_edge_len[k])).astype(np.float32)
            np.testing.assert_allclose(P[k], expected, atol=1e-5)


class TestInitPartials:
    def setup_method(self):
        self.tt = TaxonTable()
        self.tree = read_tree(NWK_4TAX, self.tt, from_string=True)
        self.model = jc69()
        self.aln = _make_alignment_4tax(self.tt)
        h_edge_len = np.where(
            np.isfinite(self.tree.edge_len),
            self.tree.edge_len.astype(np.float32),
            np.float32(0.0),
        )
        self.P_mat = _build_P_mat_chain(h_edge_len, self.tree.n_nodes, self.model)
        node_order, _ = _build_node_order(self.tree)
        from hifuku.pruning import _tip_partials_dna
        aln_row = {lbl: j for j, lbl in enumerate(self.aln.index.labels)}
        raw_tip = _tip_partials_dna(self.aln.patterns)
        tip = np.zeros((self.tree.n_leaves, 4, self.aln.patterns.shape[1]), dtype=np.float32)
        for i in range(self.tree.n_leaves):
            tip[i] = raw_tip[aln_row[self.tree.names[i]]]
        self.tip = tip
        self.node_order = node_order
        self.weights = self.aln.weights.astype(np.float64)

    def test_partials_shape(self):
        partials, log_scale, _ = _init_partials(
            self.tip, self.P_mat, self.node_order, self.model.freqs, self.weights,
        )
        assert partials.shape == (self.tree.n_nodes, 4, self.aln.patterns.shape[1])
        assert partials.dtype == np.float32

    def test_log_scale_shape(self):
        _, log_scale, _ = _init_partials(
            self.tip, self.P_mat, self.node_order, self.model.freqs, self.weights,
        )
        assert log_scale.shape == (self.aln.patterns.shape[1],)
        assert log_scale.dtype == np.float64

    def test_log_L_matches_cpu(self):
        _, _, log_L = _init_partials(
            self.tip, self.P_mat, self.node_order, self.model.freqs, self.weights,
        )
        expected = cpu_log_likelihood(self.tree, self.aln, self.model)
        assert abs(log_L - expected) < 1e-4, f"log_L={log_L:.6f} vs cpu={expected:.6f}"

    def test_tip_partials_preserved(self):
        partials, _, _ = _init_partials(
            self.tip, self.P_mat, self.node_order, self.model.freqs, self.weights,
        )
        for i in range(self.tree.n_leaves):
            np.testing.assert_array_equal(partials[i], self.tip[i])


class TestInitChainTreesFelsenstein:
    def setup_method(self):
        if not _cuda_available():
            pytest.skip("CUDA not available")
        self.ct, self.tree, self.anchor, self.aln, self.model = (
            _make_chain_trees_with_fels(NWK_4TAX, M=2)
        )

    def test_fels_fields_not_none(self):
        ct = self.ct
        assert ct.partials is not None
        assert ct.P_mat is not None
        assert ct.log_scale is not None
        assert ct.log_L is not None
        assert ct.scratch is not None
        assert ct.scratch_log_scale is not None
        assert ct.proposal_log_L is not None
        assert ct.save_parent is not None
        assert ct.save_edge_len is not None

    def test_n_states(self):
        assert self.ct.n_states == 4

    def test_n_patterns(self):
        assert self.ct.n_patterns == self.aln.patterns.shape[1]

    def test_partials_shape(self):
        h = self.ct.partials.copy_to_host()
        M, n_nodes, n_states, n_patterns = h.shape
        assert M == self.ct.M
        assert n_nodes == self.ct.n_nodes
        assert n_states == 4
        assert n_patterns == self.ct.n_patterns

    def test_P_mat_shape(self):
        h = self.ct.P_mat.copy_to_host()
        assert h.shape == (self.ct.M, self.ct.n_nodes, 4, 4)

    def test_scratch_shape(self):
        h = self.ct.scratch.copy_to_host()
        assert h.shape == (self.ct.M, self.ct.n_nodes, 4, self.ct.n_patterns)

    def test_scratch_log_scale_shape(self):
        h = self.ct.scratch_log_scale.copy_to_host()
        assert h.shape == (self.ct.M, self.ct.n_patterns)

    def test_proposal_log_L_shape(self):
        h = self.ct.proposal_log_L.copy_to_host()
        assert h.shape == (self.ct.M,)

    def test_log_L_matches_cpu(self):
        h_log_L = self.ct.log_L.copy_to_host()
        expected = cpu_log_likelihood(self.tree, self.aln, self.model)
        for m in range(self.ct.M):
            assert abs(h_log_L[m] - expected) < 1e-4, (
                f"chain {m}: log_L={h_log_L[m]:.6f} vs cpu={expected:.6f}"
            )

    def test_P_mat_rows_sum_to_one(self):
        h = self.ct.P_mat.copy_to_host()
        n_branches = self.ct.n_nodes - 1
        for m in range(self.ct.M):
            row_sums = h[m, :n_branches].sum(axis=2)  # (n_branches, 4)
            np.testing.assert_allclose(row_sums, 1.0, atol=1e-5,
                                       err_msg=f"chain {m} P_mat rows")

    def test_no_fels_when_no_alignment(self):
        tt = TaxonTable()
        tree = read_tree(NWK_4TAX, tt, from_string=True)
        anchor = AnchorTree(tree)
        ct = init_chain_trees([tree] * 2, anchor, global_seed=0)
        assert ct.partials is None
        assert ct.n_states == 0
        assert ct.n_patterns == 0
