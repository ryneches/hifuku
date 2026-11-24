"""Reading a distance on the taxa one pair shares, without building the subtree.

The host restricts both trees to their shared taxa and measures the restricted
pair (``branch_score._shared_parts``). The device holds one walking tree and
three anchors at once, each sharing a different subset, so building three
restricted trees on the device would mean three more node numberings to keep
correct through every move.

It does not have to. Give a leaf outside the shared set a value of zero. Zero is
the identity of XOR, so the XOR below a node equals the XOR below the matching
node of the restricted tree. An edge carries a restricted split when its masked
XOR is neither zero nor the whole shared set, and the edges that restriction
merges are exactly a run of nodes whose masked XOR does not change, so summing
along the run gives the restricted branch length.

Checked against the host on marker genes whose taxon sets differ, and on random
trees over overlapping taxon sets.  The host sweep is checked against the
restricted trees in ``tests/test_split_core.py``.

Ref: kuhner1994branch (branch score distance).
Ref: robinson1981rf (topological distance).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

try:
    from numba import cuda
    import numba
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.alignment import load_alignment
from hifuku.chain_tree import _build_node_order
from hifuku.metric.branch_score import _shared_parts
from hifuku.metric.splits import build_split_ref
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

_MARKERS = Path(__file__).resolve().parents[1] / "notebooks" / "data" / \
    "ncldv_markers"
NAMES = ("pATPase-polinto", "rnapol1", "tf2s", "capsid", "dnapol")

pytestmark = pytest.mark.skipif(
    not (_MARKERS / f"{NAMES[0]}.faa").exists(),
    reason="NCLDV marker alignments absent")


@pytest.fixture(scope="module")
def trees():
    tt = TaxonTable()
    out = {}
    for name in NAMES:
        aln = load_alignment(str(_MARKERS / f"{name}.faa"), tt)
        out[name] = nj_tree(aln, tt)
    return tt, out


def _random_pair(seed, max_drop=8):
    """Two random binary trees whose taxon sets overlap but differ.

    Each tree drops between 1 and ``max_drop`` taxa from one namespace.  Edge
    lengths are uniform on [0.01, 0.4].  The namespace holds
    ``METRIC_MIN_SHARED_TAXA + 2 * max_drop`` names, so the two trees always
    share enough taxa for the distance to be defined.
    """
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.constants import METRIC_MIN_SHARED_TAXA
    from hifuku.tree_io import read_tree

    n_taxa = METRIC_MIN_SHARED_TAXA + 2 * max_drop
    rng = np.random.default_rng(seed)
    tt = TaxonTable()
    names = [f"t{i}" for i in range(n_taxa)]

    def random_tree(labels):
        pool = [f"{lbl}:{rng.uniform(0.01, 0.4):.6f}" for lbl in labels]
        while len(pool) > 1:
            i, j = (int(k) for k in rng.choice(len(pool), 2, replace=False))
            a, b = pool[i], pool[j]
            for k in sorted((i, j), reverse=True):
                pool.pop(k)
            pool.append(f"({a},{b}):{rng.uniform(0.01, 0.4):.6f}")
        t = read_tree(pool[0].rsplit(":", 1)[0] + ";", tt, from_string=True)
        _set_global_leaf_indices(t, tt)
        return t

    def subset():
        drop = int(rng.integers(1, max_drop + 1))
        return sorted(rng.choice(names, n_taxa - drop, replace=False))

    # Each tree must hold a taxon the other lacks.  Otherwise the mask on the
    # walking tree is a no-op and the case does not test it.
    while True:
        keep_a, keep_b = subset(), subset()
        if set(keep_a) - set(keep_b) and set(keep_b) - set(keep_a):
            return random_tree(keep_a), random_tree(keep_b)


def _device_parts(walk, anchor):
    """``(A, B, shared, n_splits)`` from one masked sweep on the device."""
    from hifuku.metric.device import masked_parts_device

    shared = sorted(set(walk.leaf_labels) & set(anchor.leaf_labels))
    ref = build_split_ref(anchor.restrict(shared))
    order, _pos = _build_node_order(walk)
    n_nodes, n_leaves = walk.n_nodes, walk.n_leaves

    d = dict(
        order=cuda.to_device(order[None, ...].copy()),
        parent=cuda.to_device(walk.parent.astype(np.int32)[None, :].copy()),
        lc=cuda.to_device(walk.left_child.astype(np.int32)[None, :].copy()),
        rc=cuda.to_device(walk.right_child.astype(np.int32)[None, :].copy()),
        edge=cuda.to_device(
            np.where(np.isfinite(walk.edge_len), walk.edge_len, 0.0)
            .astype(np.float32)[None, :].copy()),
        leafval=cuda.to_device(walk.masked_leaf_values(shared)),
        xor=cuda.to_device(np.zeros((1, n_nodes), dtype=np.uint64)),
        run=cuda.to_device(np.zeros((1, n_nodes), dtype=np.float32)),
        rh=cuda.to_device(ref.ref_hashes),
        rl=cuda.to_device(ref.ref_lengths),
        out=cuda.to_device(np.zeros(4, dtype=np.float64)),
    )

    @cuda.jit
    def kernel(order, parent, lc, rc, edge, leafval, xor, run, rh, rl,
               n_ref, n_leaves, n_nodes, out):
        m = numba.int32(0)
        if cuda.threadIdx.x != 0:
            return
        A, B, shared_ct, n_split = masked_parts_device(
            m, order, parent, lc, rc, edge, leafval, xor, run,
            rh, rl, numba.int32(n_ref), numba.int32(n_leaves),
            numba.int32(n_nodes))
        out[0] = A
        out[1] = B
        out[2] = numba.float64(shared_ct)
        out[3] = numba.float64(n_split)

    kernel[1, 32](d["order"], d["parent"], d["lc"], d["rc"], d["edge"],
                  d["leafval"], d["xor"], d["run"], d["rh"], d["rl"],
                  len(ref.ref_hashes), n_leaves, n_nodes, d["out"])
    cuda.synchronize()
    A, B, shared_ct, n_split = d["out"].copy_to_host()
    return float(A), float(B), int(shared_ct), int(n_split), len(shared)


@cuda_required
class TestTheSweepReadsWhatTheHostReads:

    @pytest.mark.parametrize("pair", list(itertools.permutations(NAMES, 2)))
    def test_the_branch_score_parts_agree(self, trees, pair):
        _tt, t = trees
        walk, anchor = t[pair[0]], t[pair[1]]
        want = _shared_parts(walk, anchor)
        if want is None:
            pytest.skip("too few shared taxa for a defined distance")
        A_want, B_want, _C, rf_want, n_shared = want

        A, B, shared_ct, n_split, n_shared_got = _device_parts(walk, anchor)
        assert n_shared_got == n_shared
        # float32 edge lengths and a float32 reference table set the tolerance.
        assert A == pytest.approx(A_want, rel=1e-5)
        assert B == pytest.approx(B_want, rel=1e-5)
        rf = 2.0 * n_split - 2.0 * shared_ct
        assert rf == rf_want

    def test_a_restricted_tree_holds_the_splits_a_binary_tree_holds(self, trees):
        """The run heads are the splits of the restricted tree, so they count.

        A binary tree on ``n`` leaves holds ``2n - 3`` unrooted splits.  Reading
        that count off the run heads is what lets the Robinson-Foulds maximum
        come from the shared taxon count alone.
        """
        _tt, t = trees
        for a, b in itertools.permutations(NAMES, 2):
            if _shared_parts(t[a], t[b]) is None:
                continue
            *_rest, n_split, n_shared = _device_parts(t[a], t[b])
            assert n_split == 2 * n_shared - 3, (a, b)

    @pytest.mark.parametrize("seed", range(6))
    def test_the_parts_agree_on_random_trees(self, seed):
        """Random topologies on overlapping but different taxon sets.

        The marker-gene trees are neighbor-joining trees, so their shapes are
        not arbitrary.  Random trees put the shared taxa at any depth and in
        any arrangement, which is where a merged run of edges is most varied.
        """
        walk, anchor = _random_pair(seed)
        want = _shared_parts(walk, anchor)
        assert want is not None
        A_want, B_want, _C, rf_want, n_shared = want

        A, B, shared_ct, n_split, n_shared_got = _device_parts(walk, anchor)
        assert n_shared_got == n_shared
        assert A == pytest.approx(A_want, rel=1e-5)
        assert B == pytest.approx(B_want, rel=1e-5)
        assert 2.0 * n_split - 2.0 * shared_ct == rf_want

    def test_an_identical_pair_needs_no_restriction(self, trees):
        """A tree against itself: every split shared, no distance."""
        _tt, t = trees
        walk = t[NAMES[0]]
        A, B, shared_ct, n_split, n_shared = _device_parts(walk, walk)
        assert n_shared == walk.n_leaves
        assert shared_ct == n_split
        assert A == pytest.approx(B, rel=1e-5)
