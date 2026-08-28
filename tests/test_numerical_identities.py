"""
Tests: algebraic identities the numerics must hold at their edge cases.

Every check here states a property that is true by construction and asks
whether the implementation still delivers it once rounding is involved.  A
failure means the code computes something that is not the quantity its
docstring names.

The transition-matrix checks cover ``t = 0``, where the eigendecomposition
reconstructs the identity by cancellation and a rounding error can put an
entry below zero.  A negative entry reaches ``log`` through the Felsenstein
root reduction and turns a whole log-likelihood into NaN, which loses every
comparison and is therefore dropped in silence.

Ref: felsenstein1981pruning (peeling recursion).
Ref: ayres2019beagle3 (rescaling).
"""

from __future__ import annotations

import numpy as np
import pytest

from hifuku.metric import CBSMetric
from hifuku.pruning import log_likelihood
from hifuku.substitution import jc69, jtt, lg, wag
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

#: Branch lengths that exercise the reconstruction, including both zeros.
_TIMES = (0.0, -0.0, 1e-12, 1e-8, 1e-4, 0.01, 0.1, 1.0, 5.0, 20.0, 100.0)

_MODELS = (("jc69", jc69), ("lg", lg), ("wag", wag), ("jtt", jtt))


def _model_ids():
    return [name for name, _ in _MODELS]


@pytest.fixture(params=[m for _, m in _MODELS], ids=_model_ids())
def model(request):
    return request.param()


# ---------------------------------------------------------------------------
# Transition matrices


class TestTransitionMatrix:
    """P(t) is a stochastic matrix for every branch length."""

    def test_no_negative_entries(self, model):
        for t in _TIMES:
            P = model.p_t(t)
            assert P.min() >= 0.0, f"P({t}) has a negative entry {P.min():.3e}"

    def test_rows_sum_to_one(self, model):
        for t in _TIMES:
            P = model.p_t(t)
            assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)

    def test_p_of_zero_is_identity(self, model):
        P = model.p_t(0.0)
        assert np.allclose(P, np.eye(P.shape[0]), atol=1e-12)

    def test_equilibrium_frequencies_are_a_distribution(self, model):
        assert model.freqs.min() > 0.0
        assert model.freqs.sum() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# The likelihood of a tree carrying a zero-length branch


def _tree_with_zero_branch(tt: TaxonTable):
    """A 4-taxon tree whose first tip sits at distance zero from its parent."""
    return read_tree("((A:0.0,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt, from_string=True)


def _alignment_for(tt: TaxonTable, tmp_path):
    """A protein alignment over the four taxa, written where load_alignment reads."""
    from hifuku.alignment import load_alignment

    path = tmp_path / "four.faa"
    path.write_text(
        ">A\nMKVLAAGIVGLSTA\n"
        ">B\nMKVLAAGIVGLSTC\n"
        ">C\nMKILAAGIVGLNTA\n"
        ">D\nMKILAAGIVGLNTC\n"
    )
    return load_alignment(str(path), tt)


class TestZeroLengthBranch:
    """A zero-length branch is a legal tree, so its likelihood is a number."""

    def test_log_likelihood_is_finite(self, tmp_path):
        tt = TaxonTable()
        aln = _alignment_for(tt, tmp_path)
        tree = _tree_with_zero_branch(tt)
        value = log_likelihood(tree, aln, lg())
        assert np.isfinite(value), f"log-likelihood is {value}"


# ---------------------------------------------------------------------------
# Metric axioms


def _make_tree(newick: str, tt: TaxonTable):
    local = TaxonTable()
    tree = read_tree(newick, local, from_string=True)
    for label in tree.leaf_labels:
        tt.require(label)
    idx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        idx[i] = tt.index_of(tree.names[i])
    tree.global_leaf_indices = idx
    return tree


@pytest.fixture
def four_trees():
    tt = TaxonTable()
    return [
        _make_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt),
        _make_tree("((A:0.2,C:0.3):0.05,(B:0.1,D:0.4):0.05);", tt),
        _make_tree("((A:0.9,D:0.1):0.25,(B:0.7,C:0.2):0.15);", tt),
        _make_tree("((A:0.4,B:0.6):0.30,(C:0.5,D:0.1):0.20);", tt),
    ]


@pytest.mark.parametrize("w", [0.0, 0.5, 1.0])
class TestMetricAxioms:
    """The tree metric is a metric."""

    def test_symmetric(self, four_trees, w):
        m = CBSMetric(w=w)
        for a in four_trees:
            for b in four_trees:
                assert m(a, b)[0] == pytest.approx(m(b, a)[0], abs=0.0)

    def test_triangle_inequality(self, four_trees, w):
        m = CBSMetric(w=w)
        for a in four_trees:
            for b in four_trees:
                for c in four_trees:
                    assert m(a, c)[0] <= m(a, b)[0] + m(b, c)[0] + 1e-9

    def test_distance_to_self_is_zero(self, four_trees, w):
        m = CBSMetric(w=w)
        for t in four_trees:
            assert m(t, t)[0] == 0.0


def _caterpillar(n_taxa: int, seed: int):
    """A caterpillar on ``n_taxa`` tips with varied branch lengths."""
    rng = np.random.default_rng(seed)
    newick = "(T0:%.6f,T1:%.6f)" % (rng.uniform(0.05, 2), rng.uniform(0.05, 2))
    for i in range(2, n_taxa):
        newick = "(%s:%.6f,T%d:%.6f)" % (
            newick, rng.uniform(0.05, 2), i, rng.uniform(0.05, 2))
    return _make_tree(newick + ";", TaxonTable())


@pytest.mark.parametrize("w", [0.0, 0.5])
def test_distance_to_self_is_zero_on_a_large_tree(w):
    """A tree is at distance zero from itself however many splits it has.

    ``d^2`` is computed in the expanded form ``A - 2B + C``, which builds a
    result that should be zero as the difference of three terms near ``A``.  Few
    splits cancel exactly, but past roughly 60 the residual survives and read
    about 2.4e-07, a float32 quantum rather than a distance.  Anchors sit at
    their own chart vertices, so that was the reading a gene surveyed on a chart
    it anchors received.

    The expanded form buys the device an O(1) update per move and is kept.  A
    squared score below ``_BRANCH_SCORE_SNAP`` of ``A + C`` is rounding and
    reads as zero.
    """
    tree = _caterpillar(64, seed=64)
    assert CBSMetric(w=w)(tree, tree)[0] == 0.0


# ---------------------------------------------------------------------------
# The other three P builders must agree with p_t, including its clamp

try:
    from numba import cuda as _cuda

    _CUDA = _cuda.is_available()
except Exception:  # pragma: no cover - numba absent
    _CUDA = False


class TestEveryTransitionMatrixBuilder:
    """Four code paths build P.  A clamp on one is a clamp on all of them."""

    @pytest.mark.parametrize("build", ["gpu_pruning", "chain_tree"])
    def test_host_batch_builders_match_p_t(self, build, tmp_path):
        from hifuku.chain_tree import _build_P_mat_chain
        from hifuku.gpu_pruning import _build_P_mat_batch

        tt = TaxonTable()
        tree = _tree_with_zero_branch(tt)
        m = lg()
        if build == "gpu_pruning":
            P_mat = _build_P_mat_batch(tree, m)
        else:
            P_mat = _build_P_mat_chain(np.asarray(tree.edge_len), tree.n_nodes, m)

        assert P_mat.min() >= 0.0, f"{build} emits {P_mat.min():.3e}"
        for k in range(tree.n_nodes - 1):
            expected = np.maximum(m.p_t(float(tree.edge_len[k])), 0.0)
            assert np.allclose(P_mat[k], expected.astype(np.float32), atol=1e-6)

    @pytest.mark.skipif(not _CUDA, reason="CUDA required")
    def test_device_builder_matches_p_t(self):
        from numba import cuda

        from hifuku.gpu_walk import _recompute_p_mat_device

        m = lg()
        n = m.n_states
        times = np.array([0.0, 1e-8, 0.05, 1.0, 20.0], dtype=np.float32)

        @cuda.jit
        def _k(edge_len, P_mat, U, eigvals, inv_sqrt_pi, sqrt_pi, n_states):
            for k in range(edge_len.shape[1]):
                _recompute_p_mat_device(0, k, edge_len, P_mat, U, eigvals,
                                        inv_sqrt_pi, sqrt_pi, n_states)

        d_edge = cuda.to_device(times.reshape(1, -1))
        d_P = cuda.to_device(np.zeros((1, times.size, n, n), dtype=np.float32))
        _k[1, 1](d_edge, d_P, cuda.to_device(m.U), cuda.to_device(m.eigvals),
                 cuda.to_device(m.inv_sqrt_pi), cuda.to_device(m.sqrt_pi), n)
        P_mat = d_P.copy_to_host()[0]

        assert P_mat.min() >= 0.0, f"device emits {P_mat.min():.3e}"
        for i, t in enumerate(times):
            expected = np.maximum(m.p_t(float(t)), 0.0)
            assert np.allclose(P_mat[i], expected.astype(np.float32), atol=1e-5)


# ---------------------------------------------------------------------------
# Reductions must not be poisoned by a NaN
#
# A NaN loses every comparison, so a reduction written with `>` drops it in
# silence rather than reporting it.  Worse, a reduction written on a packed
# integer key can rank it above every real value.  Each check below feeds one
# NaN into one reduction and asks whether the result still describes the data.


class TestNaNPoisonedReductions:

    def test_usable_mask_margin_survives_a_nan(self):
        """One NaN must not empty the mask for every other elite."""
        from hifuku.utils import usable_mask

        logL = np.array([-100.0, -101.0, np.nan, -103.0])
        mask = usable_mask(logL, logl_margin=5.0)
        assert not bool(mask[2]), "a NaN elite is not usable"
        assert mask[:2].all(), "a NaN must not drop the elites near the best"
        assert bool(mask[3]), "-103 is within 5 nats of -100"

    def test_best_logL_does_not_depend_on_elite_order(self):
        """max() over a generator returns the NaN or not, by position alone."""
        from hifuku.archive import Elite, EliteArchive

        def build(order):
            arch = EliteArchive(cell=0.5, origin=0.0)
            for i, value in enumerate(order):
                arch.elites[(i, 0)] = Elite(logL=value, tree=None, z=0.0)
            return arch.best_logL()

        assert build([-100.0, float("nan"), -102.0]) == build(
            [float("nan"), -100.0, -102.0])

    def test_read_stats_does_not_depend_on_elite_order(self):
        """The driver reads best and range from here, so it needs the same rule."""
        from hifuku.archive import Elite, EliteArchive
        from hifuku.cpu_backend import CpuBackend, CpuHandle

        def stats(order):
            arch = EliteArchive(cell=0.5, origin=0.0)
            for i, value in enumerate(order):
                arch.elites[(i, 0)] = Elite(logL=value, tree=None, z=0.0)
                arch.keys.append((i, 0))
            handle = CpuHandle(ctx=None, params=None, archive=arch, rng=None)
            s = CpuBackend().read_stats(handle)
            return s.best, s.elite_range

        assert stats([-100.0, float("nan"), -102.0]) == stats(
            [float("nan"), -100.0, -102.0])

    def test_classical_scaling_rejects_a_non_finite_distance(self):
        """A NaN eigenvalue sorts to the front and becomes the top coordinate."""
        from hifuku.ordination import mds

        D = np.array([[0.0, 1.0, 2.0],
                      [1.0, 0.0, np.nan],
                      [2.0, np.nan, 0.0]])
        with pytest.raises(ValueError, match="finite"):
            mds(D, dim=2)


@pytest.mark.skipif(not _CUDA, reason="CUDA required")
def test_a_nan_candidate_does_not_win_its_niche():
    """The device ranks a NaN fitness above every real one.

    ``gpu_archive`` selects a niche winner with an atomic maximum over a packed
    key, whose high word is ``_ordered_u32(fitness)``.  That map is
    order-preserving over the floats, and a positive NaN has a bit pattern above
    ``+inf``, so it packs to 0xFFC00000 and wins.  The host does the opposite: a
    NaN loses every ``>`` and is dropped.  The two engines therefore disagree on
    the same input.

    A NaN fitness cannot currently reach here, because the P clamp and the
    site_L floor make every likelihood finite.  The guard keeps the two engines
    agreeing if one ever does.
    """
    from numba import cuda

    from hifuku.gpu_archive import _ordered_u32

    @cuda.jit
    def _k(vals, out):
        i = cuda.grid(1)
        if i < vals.size:
            out[i] = _ordered_u32(vals[i])

    vals = np.array([np.nan, np.inf, 1e30, 0.0, -1e30, -np.inf], dtype=np.float32)
    out = np.zeros(vals.size, dtype=np.uint32)
    d_out = cuda.to_device(out)
    _k[1, 32](cuda.to_device(vals), d_out)
    packed = d_out.copy_to_host()

    assert packed[0] < packed[1:].max(), (
        f"NaN packs to 0x{packed[0]:08X}, above every real value")
