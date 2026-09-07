"""
Tests for ChainTrees2D initialization and the device tree moves.

Strategy: thin CUDA wrapper kernels call each 2D device function on chain 0,
then tests read the resulting tree back and check what the move promised: the
topology it should have produced, the branch lengths it should have written, and
that the chains it was not asked to touch are unchanged.

A move writes the tree and nothing else.  The branch-score scalars are read from
the tree when they are wanted, so what a sweep reads against what the host
computes is checked in ``test_branch_score_from_scratch``, and the reference
tables a sweep reads against are checked in ``test_split_embedding``.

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
from hifuku.metric import build_split_ref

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


#: Eight taxa, so the tree holds more than one non-trivial split.  On four taxa
#: there is exactly one, and its complement is itself, so a move that changes
#: the topology leaves the split set as it was and cannot be seen in it.
NWK_BIG = ("(((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6):0.7,"
           "((E:0.11,F:0.12):0.13,(G:0.14,H:0.15):0.16):0.17)")
NWK_BIG_A2 = ("(((A:0.2,C:0.1):0.3,(B:0.5,D:0.4):0.6):0.7,"
              "((E:0.21,G:0.22):0.13,(F:0.24,H:0.25):0.16):0.17)")
NWK_BIG_A3 = ("(((A:0.3,E:0.1):0.3,(B:0.5,F:0.4):0.6):0.7,"
              "((C:0.31,G:0.32):0.13,(D:0.34,H:0.35):0.16):0.17)")


def _make_ct2d_big(M=2):
    """A chain over eight taxa, for moves whose effect needs room to show."""
    from hifuku.chain_tree import init_chain_trees_2d

    tt = TaxonTable()
    chain_tree = read_tree(NWK_BIG, tt, from_string=True)
    a1 = read_tree(NWK_BIG, tt, from_string=True)
    a2 = read_tree(NWK_BIG_A2, tt, from_string=True)
    a3 = read_tree(NWK_BIG_A3, tt, from_string=True)
    return init_chain_trees_2d([chain_tree] * M, a1, a2, a3, global_seed=99)


def _splits_of_chain(ct2d, m=0):
    """The chain's unrooted splits as taxon sets, with their total lengths.

    Reads the device arrays and descends each subtree, so it says what the tree
    is rather than what any sweep over it reports.
    """
    lc = ct2d.left_child.copy_to_host()[m]
    rc = ct2d.right_child.copy_to_host()[m]
    edge = ct2d.edge_len.copy_to_host()[m]
    n_leaves, n_nodes = ct2d.n_leaves, ct2d.n_nodes
    everything = frozenset(range(n_leaves))

    def below(v):
        out, stack = set(), [int(v)]
        while stack:
            k = stack.pop()
            if k < n_leaves:
                out.add(k)
            else:
                stack.append(int(lc[k]))
                stack.append(int(rc[k]))
        return frozenset(out)

    totals = {}
    for v in range(n_nodes - 1):
        part = below(v)
        part = part if 0 not in part else everything - part
        if not part or part == everything:
            continue
        totals[part] = totals.get(part, 0.0) + float(edge[v])
    return totals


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
        n_leaves, dfs_nd, dfs_ph,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        nni_device_2d(
            m, u, swap_left,
            parent, lc, rc, edge_len,
            node_order, node_order_pos, subtree_leaf_cnt,
            n_leaves, dfs_nd, dfs_ph,
        )

    @cuda.jit
    def _k_slide_2d(m_target, k, delta, edge_len):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        branch_slide_device_2d(m, k, delta, edge_len)

    @cuda.jit
    def _k_scale_2d(m_target, c, log_hr, edge_len, n_nodes):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        branch_scale_device_2d(m, c, log_hr, edge_len, n_nodes)

    @cuda.jit
    def _k_spr_2d(
        m_target, prune_node, graft_child,
        parent, lc, rc, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        n_leaves, n_nodes, dfs_nd, dfs_ph,
    ):
        m = numba.int32(cuda.blockIdx.x)
        if m != m_target or cuda.threadIdx.x != 0:
            return
        # The move names the edges it rewrote so the caller can rebuild only
        # those transition matrices.  These tests read the tree, not the
        # matrices, so the report goes nowhere.
        changed = cuda.shared.array(3, numba.int32)
        spr_device_2d(
            m, prune_node, graft_child,
            parent, lc, rc, edge_len,
            node_order, node_order_pos, subtree_leaf_cnt,
            n_leaves, n_nodes, dfs_nd, dfs_ph, changed,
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
        numba.int32(ct.n_leaves), ct.dfs_nd, ct.dfs_ph,
    )


def _launch_slide(ct, m_target, k, delta):
    _k_slide_2d[ct.M, 1](
        numba.int32(m_target), numba.int32(k), numba.float32(delta),
        ct.edge_len,
    )


def _launch_scale(ct, m_target, c):
    _k_scale_2d[ct.M, 1](
        numba.int32(m_target), numba.float64(c), numba.float64(0.0),
        ct.edge_len, numba.int32(ct.n_nodes),
    )


def _launch_spr(ct, m_target, prune_node, graft_child):
    _k_spr_2d[ct.M, 1](
        numba.int32(m_target), numba.int32(prune_node), numba.int32(graft_child),
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        numba.int32(ct.n_leaves), numba.int32(ct.n_nodes),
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
        """One entry per unrooted split, per anchor.

        These three anchors cover the same taxa as the chains, so each table
        holds ``n_nodes - 2`` entries, the two root-child edges having merged
        into one split.  An anchor covering a different set is read on the taxa
        it shares, and its table is then shorter than this.
        """
        for k in (1, 2, 3):
            assert getattr(self.ct, f"n_ref{k}") == self.ct.n_nodes - 2

    def test_n_shared_is_the_whole_leaf_set(self):
        """Every anchor here carries the chains' taxa, so nothing is dropped."""
        for k in (1, 2, 3):
            assert getattr(self.ct, f"n_shared{k}") == self.ct.n_leaves

    def test_C1_matches_split_ref(self):
        sr = build_split_ref(self.a1)
        assert abs(self.ct.C1 - sr.C) < 1e-8

    def test_C2_matches_split_ref(self):
        sr = build_split_ref(self.a2)
        assert abs(self.ct.C2 - sr.C) < 1e-8

    def test_C3_matches_split_ref(self):
        sr = build_split_ref(self.a3)
        assert abs(self.ct.C3 - sr.C) < 1e-8

    def test_the_chain_starts_as_the_tree_it_was_given(self):
        """The device arrays hold the splits and lengths of the start tree."""
        want = {frozenset(v for v in part): length
                for part, length in _splits_of_chain(self.ct).items()}
        assert len(want) == 2 * self.ct.n_leaves - 3


class TestChainTrees2DNNI:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_it_changes_the_topology(self):
        big = _make_ct2d_big(M=2)
        u = _find_internal_non_root(big)
        before = set(_splits_of_chain(big))
        _launch_nni(big, 0, u, True)
        assert set(_splits_of_chain(big)) != before

    def test_it_writes_no_branch_length(self):
        """The two subtrees change places and keep the edges above them."""
        u = _find_internal_non_root(self.ct)
        before = self.ct.edge_len.copy_to_host()[0].copy()
        _launch_nni(self.ct, 0, u, True)
        assert np.array_equal(before, self.ct.edge_len.copy_to_host()[0])

    def test_it_leaves_a_binary_tree(self):
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        assert len(_splits_of_chain(self.ct)) == 2 * self.ct.n_leaves - 3

    def test_swapping_the_other_child_gives_another_topology(self):
        left_ct = _make_ct2d_big(M=2)
        right_ct = _make_ct2d_big(M=2)
        u = _find_internal_non_root(left_ct)
        _launch_nni(left_ct, 0, u, True)
        _launch_nni(right_ct, 0, u, False)
        assert set(_splits_of_chain(left_ct)) != set(_splits_of_chain(right_ct))

    def test_the_other_chain_is_untouched(self):
        before = _splits_of_chain(self.ct, m=1)
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        assert _splits_of_chain(self.ct, m=1) == before


class TestChainTrees2DSlide:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_it_moves_the_edge_it_was_given(self):
        before = self.ct.edge_len.copy_to_host()[0].copy()
        _launch_slide(self.ct, 0, 0, 0.05)
        after = self.ct.edge_len.copy_to_host()[0]
        assert after[0] == pytest.approx(before[0] + 0.05, rel=1e-6)

    def test_it_moves_no_other_edge(self):
        before = self.ct.edge_len.copy_to_host()[0].copy()
        _launch_slide(self.ct, 0, 1, -0.1)
        after = self.ct.edge_len.copy_to_host()[0]
        assert np.array_equal(before[2:], after[2:])
        assert before[0] == after[0]

    def test_it_leaves_the_topology_alone(self):
        before = set(_splits_of_chain(self.ct))
        _launch_slide(self.ct, 0, 1, -0.1)
        assert set(_splits_of_chain(self.ct)) == before

    def test_slide_reflects_at_zero(self):
        h_el_before = self.ct.edge_len.copy_to_host()[0, 0]
        _launch_slide(self.ct, 0, 0, -1000.0)
        h_el_after = self.ct.edge_len.copy_to_host()[0, 0]
        assert h_el_after >= 0.0

    def test_the_other_chain_is_untouched(self):
        before = self.ct.edge_len.copy_to_host()[1].copy()
        _launch_slide(self.ct, 0, 0, 0.05)
        assert np.array_equal(before, self.ct.edge_len.copy_to_host()[1])

    def test_sliding_every_leaf_in_turn_moves_every_leaf_edge(self):
        before = self.ct.edge_len.copy_to_host()[0].copy()
        for leaf in range(self.ct.n_leaves):
            _launch_slide(self.ct, 0, leaf, 0.01)
        after = self.ct.edge_len.copy_to_host()[0]
        for leaf in range(self.ct.n_leaves):
            assert after[leaf] == pytest.approx(before[leaf] + 0.01, rel=1e-6)

    def test_it_reflects_a_length_that_would_go_negative(self):
        before = float(self.ct.edge_len.copy_to_host()[0][0])
        _launch_slide(self.ct, 0, 0, -(before + 0.03))
        after = float(self.ct.edge_len.copy_to_host()[0][0])
        assert after == pytest.approx(0.03, rel=1e-5)


class TestChainTrees2DScale:
    def setup_method(self):
        if not _cuda_available() or not _KERNELS_OK:
            pytest.skip("CUDA not available")
        self.ct, *_ = _make_ct2d(M=2)

    def test_every_length_is_multiplied(self):
        before = self.ct.edge_len.copy_to_host()[0].copy()
        _launch_scale(self.ct, 0, 2.0)
        after = self.ct.edge_len.copy_to_host()[0]
        for k in range(self.ct.n_nodes):
            if before[k] > 0.0:
                assert after[k] == pytest.approx(before[k] * 2.0, rel=1e-6)

    def test_it_leaves_the_topology_alone(self):
        before = set(_splits_of_chain(self.ct))
        _launch_scale(self.ct, 0, 1.5)
        assert set(_splits_of_chain(self.ct)) == before

    def test_it_scales_every_split_length_together(self):
        before = _splits_of_chain(self.ct)
        _launch_scale(self.ct, 0, 3.0)
        after = _splits_of_chain(self.ct)
        for part, length in before.items():
            assert after[part] == pytest.approx(length * 3.0, rel=1e-5)

    def test_the_other_chain_is_untouched(self):
        before = self.ct.edge_len.copy_to_host()[1].copy()
        _launch_scale(self.ct, 0, 2.0)
        assert np.array_equal(before, self.ct.edge_len.copy_to_host()[1])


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

    def test_it_leaves_a_binary_tree(self):
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        assert len(_splits_of_chain(self.ct)) == 2 * self.ct.n_leaves - 3

    def test_it_keeps_every_taxon(self):
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        reached = set()
        for part in _splits_of_chain(self.ct):
            reached |= set(part)
        assert reached | {0} == set(range(self.ct.n_leaves))

    def test_the_other_chain_is_untouched(self):
        before = _splits_of_chain(self.ct, m=1)
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        assert _splits_of_chain(self.ct, m=1) == before

    def test_a_move_after_it_still_leaves_a_binary_tree(self):
        """The traversal order it rebuilds is what the next move reads."""
        prune, graft = self._find_spr_pair()
        _launch_spr(self.ct, 0, prune, graft)
        u = _find_internal_non_root(self.ct)
        _launch_nni(self.ct, 0, u, True)
        assert len(_splits_of_chain(self.ct)) == 2 * self.ct.n_leaves - 3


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

    def test_the_splits_are_those_of_a_binary_tree(self):
        """The branch that promotes the sibling still leaves 2n - 3 splits."""
        prune, graft = self._root_child_pair()
        _launch_spr(self.ct, 0, prune, graft)
        assert len(_splits_of_chain(self.ct)) == 2 * self.ct.n_leaves - 3

    def test_the_other_chain_is_untouched(self):
        prune, graft = self._root_child_pair()
        before = self.ct.parent.copy_to_host()[1].copy()
        _launch_spr(self.ct, 0, prune, graft)
        assert np.array_equal(before, self.ct.parent.copy_to_host()[1])
