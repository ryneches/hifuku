"""The tree is the whole state, and the branch-score scalars are read from it.

A walker holds a topology and a set of branch lengths. Everything the metric
needs follows from those: A is the squared length of the tree's split-length
vector, B its inner product with an anchor's, and the shared-split count the
number of keys the two hold in common. One sweep over the nodes reads all three,
and that sweep already runs each step to count shared splits.

Holding the tree alone means the scalars agree with it by construction. These
tests hold the representation to that:

    the flat archive state carries four numbers per node, the topology and the
    branch length, and nothing besides

    the scalars a sweep reads equal the ones the host computes from the same
    tree

    the metric package offers no rule for adjusting a scalar in place, and the
    chain state carries no scalar to adjust

Ref: kuhner1994branch (the branch-score scalars A, B and C).
"""
from __future__ import annotations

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
from hifuku.metric import build_split_ref, compute_shared
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "fixtures" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def trees():
    tt = TaxonTable()
    out = {}
    for gene in ("A", "B", "C"):
        aln = load_alignment(str(_SYNTH / f"gene{gene}.fasta"), tt)
        out[gene] = nj_tree(aln, tt)
    return tt, out


class TestTheFlatStateCarriesTheTreeAlone:

    def test_it_holds_four_numbers_per_node(self, trees):
        """A parent, two children and the length of the edge above the node.

        An archive keeps one of these rows per niche, so its size is what a
        survey can afford to hold in device memory.
        """
        from hifuku.walk_state import state_dim
        for n_nodes in (7, 97, 1023):
            assert state_dim(n_nodes) == 4 * n_nodes

    def test_a_tree_survives_the_round_trip(self, trees):
        """Flatten and read back: the same topology and the same lengths."""
        from hifuku.walk_state import flatten_host, tree_from_state
        tt, t = trees
        tree = t["A"]
        flat = flatten_host(tree.parent, tree.left_child, tree.right_child,
                            tree.edge_len, tree.n_nodes)
        back = tree_from_state(np.asarray(flat, dtype=np.float32),
                               tree.leaf_labels, tree.n_nodes, tree.n_leaves,
                               tt)
        assert list(back.parent) == list(tree.parent)
        assert list(back.left_child) == list(tree.left_child)
        assert list(back.right_child) == list(tree.right_child)
        finite = np.isfinite(tree.edge_len)
        assert np.allclose(np.asarray(back.edge_len)[finite],
                           np.asarray(tree.edge_len)[finite], rtol=1e-6)


class TestTheTreeIsTheOnlyState:
    """A scalar that is stored can disagree with the tree; one that is read
    cannot.  These two hold the state down to the tree, so that a move has only
    the topology and the branch lengths to keep straight."""

    def test_the_metric_package_offers_no_rule_for_adjusting_a_scalar(self):
        from hifuku import metric
        for name in ("update_A_branch_device", "update_B_branch_device",
                     "update_scale_device", "update_nni_b3_device"):
            assert name not in metric.__all__, name
            assert not hasattr(metric, name), name

    def test_the_chain_state_carries_no_scalar_to_adjust(self):
        from hifuku.chain_tree import ChainTrees2D
        fields = set(ChainTrees2D.__dataclass_fields__)
        for name in ("A", "B1", "B2", "B3", "ref_len_by_node_1",
                     "ref_len_by_node_2", "ref_len_by_node_3"):
            assert name not in fields, name


@cuda_required
class TestTheSweepReadsWhatTheHostComputes:
    """One taxon set, so no restriction: the plain branch-score scalars."""

    def parts(self, walk, anchor):
        from hifuku.chain_tree import _build_node_order
        from hifuku.metric.device import masked_parts_device

        ref = build_split_ref(anchor)
        order, _pos = _build_node_order(walk)
        n_nodes, n_leaves = walk.n_nodes, walk.n_leaves
        edge = np.where(np.isfinite(walk.edge_len), walk.edge_len, 0.0)

        args = dict(
            order=cuda.to_device(order[None, ...].copy()),
            parent=cuda.to_device(walk.parent.astype(np.int32)[None, :].copy()),
            lc=cuda.to_device(walk.left_child.astype(np.int32)[None, :].copy()),
            rc=cuda.to_device(walk.right_child.astype(np.int32)[None, :].copy()),
            edge=cuda.to_device(edge.astype(np.float32)[None, :].copy()),
            leafval=cuda.to_device(walk.masked_leaf_values(walk.leaf_labels)),
            xor=cuda.to_device(np.zeros((1, n_nodes), dtype=np.uint64)),
            run=cuda.to_device(np.zeros((1, n_nodes), dtype=np.float32)),
            rh=cuda.to_device(ref.ref_hashes),
            rl=cuda.to_device(ref.ref_lengths),
            out=cuda.to_device(np.zeros(4, dtype=np.float64)),
        )

        @cuda.jit
        def kernel(order, parent, lc, rc, edge, leafval, xor, run, rh, rl,
                   n_ref, n_leaves, n_nodes, out):
            if cuda.threadIdx.x != 0:
                return
            A, B, shared, n_split = masked_parts_device(
                numba.int32(0), order, parent, lc, rc, edge, leafval, xor, run,
                rh, rl, numba.int32(n_ref), numba.int32(n_leaves),
                numba.int32(n_nodes))
            out[0] = A
            out[1] = B
            out[2] = numba.float64(shared)
            out[3] = numba.float64(n_split)

        kernel[1, 32](args["order"], args["parent"], args["lc"], args["rc"],
                      args["edge"], args["leafval"], args["xor"], args["run"],
                      args["rh"], args["rl"], len(ref.ref_hashes), n_leaves,
                      n_nodes, args["out"])
        cuda.synchronize()
        A, B, shared, n_split = args["out"].copy_to_host()
        return float(A), float(B), int(shared), int(n_split), ref

    @pytest.mark.parametrize("walk_gene,anchor_gene",
                             [("A", "A"), ("A", "B"), ("B", "C"), ("C", "A")])
    def test_a_matches_the_host(self, trees, walk_gene, anchor_gene):
        """A is the squared length of the split-length vector.

        It is summed over splits, so the two root-child edges contribute their
        total once rather than each of them separately.  That is the quantity
        ``branch_score._parts_of`` reads and the one the distance is built from.
        """
        _tt, t = trees
        A, _B, _s, _n, _ref = self.parts(t[walk_gene], t[anchor_gene])
        want = sum(v * v for v in t[walk_gene].split_lengths().values())
        assert A == pytest.approx(want, rel=1e-5)

    @pytest.mark.parametrize("walk_gene,anchor_gene",
                             [("A", "A"), ("A", "B"), ("B", "C"), ("C", "A")])
    def test_b_matches_the_host(self, trees, walk_gene, anchor_gene):
        """B is the inner product of the two split-length vectors."""
        _tt, t = trees
        _A, B, _s, _n, _ref = self.parts(t[walk_gene], t[anchor_gene])
        mine = t[walk_gene].split_lengths()
        theirs = t[anchor_gene].split_lengths()
        want = sum(length * theirs[k] for k, length in mine.items()
                   if k in theirs)
        assert B == pytest.approx(want, rel=1e-5)

    @pytest.mark.parametrize("walk_gene,anchor_gene",
                             [("A", "A"), ("A", "B"), ("B", "C"), ("C", "A")])
    def test_the_shared_count_matches_the_host(self, trees, walk_gene,
                                               anchor_gene):
        _tt, t = trees
        _A, _B, shared, _n, ref = self.parts(t[walk_gene], t[anchor_gene])
        assert shared == compute_shared(t[walk_gene], ref)
