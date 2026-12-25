"""A move that changes a few branch lengths rebuilds a few transition matrices.

A transition matrix depends only on the length of the edge above its node, so a
move leaves every matrix whose edge it did not touch still correct. Rebuilding
all of them costs the cube of the state count for every node in the tree, which
measurement puts at most of the walk kernel's time, so the saving is worth the
bookkeeping.

A prune-regraft writes at most three branch lengths: the edge above the pruned
subtree's former sibling, the edge above the graft point, and the edge above the
node the graft edge splits into. Two properties hold the shortcut together. The
move reports every edge it changed, and rebuilding the reported nodes gives what
rebuilding every node gives.

Ref: felsenstein1981pruning (the transition matrix of one edge).
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    from numba import cuda
    import numba
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.constants import _N_CHANGED_EDGES as N_CHANGED
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _newick(n_leaves, seed):
    """A random binary tree on ``n_leaves`` taxa, with varied branch lengths."""
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{rng.uniform(0.02, 0.5):.6f}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{rng.uniform(0.02, 0.5):.6f}")
    return pool[0].rsplit(":", 1)[0] + ";"


def _chains(n_leaves=24, M=2):
    """A ``ChainTrees2D`` over a random tree and three random anchors."""
    from hifuku.chain_tree import init_chain_trees_2d
    tt = TaxonTable()
    walk = read_tree(_newick(n_leaves, 0), tt, from_string=True)
    anchors = [read_tree(_newick(n_leaves, s), tt, from_string=True)
               for s in (1, 2, 3)]
    return init_chain_trees_2d([walk] * M, *anchors, global_seed=7)


if _CUDA:
    from hifuku.chain_tree import spr_device_2d

    @cuda.jit
    def _spr_kernel(prune_node, graft_child,
                    parent, lc, rc, edge_len,
                    node_order, node_order_pos, subtree_leaf_cnt,
                    n_leaves, n_nodes, dfs_nd, dfs_ph, changed_out):
        m = numba.int32(cuda.blockIdx.x)
        if cuda.threadIdx.x != 0:
            return
        changed = cuda.shared.array(N_CHANGED, numba.int32)
        spr_device_2d(
            m, prune_node, graft_child,
            parent, lc, rc, edge_len,
            node_order, node_order_pos, subtree_leaf_cnt,
            n_leaves, n_nodes, dfs_nd, dfs_ph, changed,
        )
        for i in range(N_CHANGED):
            changed_out[m, i] = changed[i]


def _run_spr(ct, prune, graft):
    """Apply one prune-regraft to every chain, and report what it changed."""
    out = cuda.to_device(np.full((ct.M, N_CHANGED), -1, dtype=np.int32))
    _spr_kernel[ct.M, 1](
        numba.int32(prune), numba.int32(graft),
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        numba.int32(ct.n_leaves), numba.int32(ct.n_nodes),
        ct.dfs_nd, ct.dfs_ph, out,
    )
    cuda.synchronize()
    return out.copy_to_host()


def _valid_pairs(ct, limit=40):
    """Prune-regraft pairs the move accepts, over both of its branches.

    Includes pairs whose prune point sits under the root, which is the branch
    that promotes the sibling into the root slot.
    """
    par = ct.parent.copy_to_host()[0]
    lc = ct.left_child.copy_to_host()[0]
    rc = ct.right_child.copy_to_host()[0]
    n_nodes, n_leaves = ct.n_nodes, ct.n_leaves
    out = []
    for prune in range(n_nodes - 1):
        pp = int(par[prune])
        if pp < 0:
            continue
        sib = int(rc[pp]) if int(lc[pp]) == prune else int(lc[pp])
        if int(par[pp]) < 0 and (sib < n_leaves):
            continue                      # the root branch needs a sibling
        for graft in range(n_nodes - 1):
            if graft in (prune, pp) or int(par[graft]) < 0:
                continue
            if int(par[pp]) < 0 and graft == sib:
                continue                  # the promoted sibling has no edge
            k = int(par[graft])
            under = False
            while k >= 0:
                if k == prune:
                    under = True
                    break
                k = int(par[k])
            if under:
                continue
            out.append((prune, graft))
            if limit is not None and len(out) >= limit:
                return out
    return out


_TOPOLOGY = ("parent", "left_child", "right_child", "edge_len", "node_order",
             "node_order_pos", "subtree_leaf_cnt")


def _pair_cases(ct):
    """One valid prune-regraft pair for each branch of the move.

    The cases are a leaf prune and an internal prune below the root's
    children, each grafted on a leaf edge, on an internal edge and on the
    edge above its sibling, and a prune of a root child whose sibling is
    internal, grafted on a leaf edge, on an internal edge and on an edge
    below that sibling.
    """
    par = ct.parent.copy_to_host()[0]
    lc = ct.left_child.copy_to_host()[0]
    rc = ct.right_child.copy_to_host()[0]
    n_leaves = ct.n_leaves

    def sibling(v):
        p = int(par[v])
        return int(rc[p]) if int(lc[p]) == v else int(lc[p])

    def root_child(v):
        return int(par[int(par[v])]) < 0

    def case(p, g):
        if root_child(p):
            prune = "root-child prune"
            if int(par[g]) == sibling(p):
                return f"{prune}, graft below the sibling"
        else:
            prune = "leaf prune" if p < n_leaves else "internal prune"
            if g == sibling(p):
                return f"{prune}, sibling graft"
        return f"{prune}, {'leaf' if g < n_leaves else 'internal'} graft"

    names = [f"{prune}, {graft}"
             for prune in ("leaf prune", "internal prune")
             for graft in ("leaf graft", "internal graft", "sibling graft")]
    names += [f"root-child prune, {graft}" for graft in
              ("leaf graft", "internal graft", "graft below the sibling")]
    cases = dict.fromkeys(names)
    for p, g in _valid_pairs(ct, limit=None):
        if cases[case(p, g)] is None:
            cases[case(p, g)] = (p, g)
    return cases


@cuda_required
class TestTheMoveReportsWhatItChanged:

    def test_every_changed_edge_is_reported(self):
        """A rebuild driven by the report must cover every length that moved."""
        ct = _chains()
        root = ct.n_nodes - 1
        start = {name: getattr(ct, name).copy_to_host() for name in _TOPOLOGY}
        cases = _pair_cases(ct)
        missing = [name for name, pair in cases.items() if pair is None]
        assert not missing, f"no valid pair for {missing}"
        par = start["parent"][0]
        assert any(int(par[int(par[p])]) < 0 for p, _ in cases.values()), (
            "no pair prunes a child of the root")
        for name, (prune, graft) in cases.items():
            for array in _TOPOLOGY:
                getattr(ct, array).copy_to_device(start[array])
            before = start["edge_len"][0]
            reported = _run_spr(ct, prune, graft)[0]
            after = ct.edge_len.copy_to_host()[0]
            assert any(int(i) >= 0 for i in reported), (
                f"{name}: prune {prune} graft {graft} was refused")
            moved = {int(i) for i in np.nonzero(before != after)[0]
                     if int(i) != root}
            said = {int(i) for i in reported if i >= 0 and int(i) != root}
            assert moved <= said, (
                f"{name}: prune {prune} graft {graft}: {sorted(moved - said)} "
                f"changed but were not reported")

    def test_the_report_stays_small(self):
        """Reporting every node would satisfy the cover, and save nothing."""
        ct = _chains()
        prune, graft = _valid_pairs(ct)[0]
        reported = _run_spr(ct, prune, graft)[0]
        assert len({int(i) for i in reported if i >= 0}) <= N_CHANGED

    def test_a_rejected_move_reports_nothing(self):
        """Grafting onto the pruned subtree is refused, and changes no length."""
        ct = _chains()
        par = ct.parent.copy_to_host()[0]
        lc = ct.left_child.copy_to_host()[0]
        prune = next(v for v in range(ct.n_leaves, ct.n_nodes - 1)
                     if int(par[v]) >= 0 and int(par[int(par[v])]) >= 0)
        graft = int(lc[prune])           # inside the subtree being pruned
        before = ct.edge_len.copy_to_host()[0].copy()
        reported = _run_spr(ct, prune, graft)[0]
        after = ct.edge_len.copy_to_host()[0]
        assert np.array_equal(before, after)
        assert all(int(i) < 0 for i in reported)


@cuda_required
class TestTheTargetedRebuild:

    def test_it_matches_rebuilding_every_node(self):
        """The point of the shortcut: the same matrices, less work."""
        from hifuku.gpu_walk import (_recompute_all_p_mat_kernel_for,
                                     _recompute_p_mat_rows_kernel_for)
        model = jc69()
        n_states = model.n_states
        ct = _chains()
        prune, graft = _valid_pairs(ct)[0]
        args = (cuda.to_device(model.U), cuda.to_device(model.eigvals),
                cuda.to_device(1.0 / np.sqrt(model.freqs)),
                cuda.to_device(np.sqrt(model.freqs)))

        full_kernel = _recompute_all_p_mat_kernel_for(n_states)
        rows_kernel = _recompute_p_mat_rows_kernel_for(n_states)

        # Every matrix current for the tree before the move.
        P = cuda.to_device(np.zeros((ct.M, ct.n_nodes, n_states, n_states),
                                    dtype=np.float32))
        full_kernel[ct.M, 128](ct.edge_len, P, *args, numba.int32(ct.n_nodes))
        cuda.synchronize()

        reported = _run_spr(ct, prune, graft)
        assert any(i >= 0 for i in reported[0]), "the move was refused"

        # One rebuild of the reported nodes only, against one of everything.
        rows_kernel[ct.M, 128](
            cuda.to_device(reported), numba.int32(N_CHANGED),
            ct.edge_len, P, *args, numba.int32(ct.n_nodes))
        want = cuda.to_device(np.zeros_like(P.copy_to_host()))
        full_kernel[ct.M, 128](ct.edge_len, want, *args,
                               numba.int32(ct.n_nodes))
        cuda.synchronize()

        got = P.copy_to_host()[:, :ct.n_nodes - 1]
        oracle = want.copy_to_host()[:, :ct.n_nodes - 1]
        assert np.array_equal(got, oracle)
