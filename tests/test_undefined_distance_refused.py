"""A chart that cannot measure the gene is refused before the survey starts.

The distance between two trees is read on the taxa they share. Below
``METRIC_MIN_SHARED_TAXA`` of them the restricted trees hold too little topology
for the distance to mean anything, and the metric returns NaN.

A walker carries the surveyed gene's taxa for the whole survey and never changes
which taxa it holds. Whether an anchor shares enough of them is therefore fixed
once the chart and the gene are chosen, and it is the same answer for every
candidate the survey will ever propose. Both engines settle it while they
prepare.

Refusing at one point matters because the two engines used to disagree about
what to do with the undefined value. The host raised, and the device routed the
resulting NaN to the sink niche. Neither engine now reaches that path, so they
agree by construction rather than by matching two error paths.

Ref: kuhner1994branch (the branch score over a shared taxon set).
"""
from __future__ import annotations

import numpy as np
import pytest

from hifuku.constants import METRIC_MIN_SHARED_TAXA
from hifuku.metric import (
    BranchScoreMetric,
    pair_is_measurable,
    require_measurable_anchors,
)
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from tests.test_metric_properties import tree_on as _tree_on

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")


def _random_tree(labels, tt, seed):
    """A tree over ``labels``, built from a random distance matrix."""
    from hifuku.alignment import Alignment, AlignmentIndex

    rng = np.random.default_rng(seed)
    n_patterns = 60
    patterns = rng.integers(0, 20, size=(len(labels), n_patterns)).astype(np.uint8)
    weights = np.ones(n_patterns, dtype=np.int32)
    aln = Alignment(seq_type="AA", index=AlignmentIndex(tt, list(labels)),
                    patterns=patterns, weights=weights,
                    n_sites=int(weights.sum()))
    return nj_tree(aln, tt), aln


class TestTheConditionItself:

    def test_one_taxon_set_is_always_measurable(self):
        """No floor applies when the two cover the same taxa.

        The two then read the same splits with no restriction, so the distance
        is exact rather than estimated over a subset, however few taxa there
        are.  This is the case a small unit-test tree exercises.
        """
        tt = TaxonTable()
        labels = [f"t{i}" for i in range(4)]
        a, _ = _random_tree(labels, tt, 0)
        b, _ = _random_tree(labels, tt, 1)
        assert len(labels) < METRIC_MIN_SHARED_TAXA
        assert pair_is_measurable(a, b)

    def test_differing_sets_need_the_floor(self):
        tt = TaxonTable()
        wide = [f"t{i}" for i in range(METRIC_MIN_SHARED_TAXA + 20)]
        narrow = wide[:5]
        a, _ = _random_tree(wide, tt, 0)
        b, _ = _random_tree(narrow, tt, 1)
        assert not pair_is_measurable(a, b)

    def test_enough_shared_taxa_is_measurable(self):
        tt = TaxonTable()
        wide = [f"t{i}" for i in range(METRIC_MIN_SHARED_TAXA + 20)]
        most = wide[:METRIC_MIN_SHARED_TAXA + 5]
        a, _ = _random_tree(wide, tt, 0)
        b, _ = _random_tree(most, tt, 1)
        assert pair_is_measurable(a, b)

    def test_it_agrees_with_what_the_metric_can_read(self):
        """``_shared_parts`` returns None exactly when this returns False."""
        from hifuku.metric.branch_score import _shared_parts

        tt = TaxonTable()
        wide = [f"t{i}" for i in range(METRIC_MIN_SHARED_TAXA + 20)]
        for cut in (5, METRIC_MIN_SHARED_TAXA - 1, METRIC_MIN_SHARED_TAXA,
                    METRIC_MIN_SHARED_TAXA + 5):
            a, _ = _random_tree(wide, tt, 0)
            b, _ = _random_tree(wide[:cut], tt, 1)
            assert (_shared_parts(a, b) is None) is not pair_is_measurable(a, b)


class TestTheMetricReturnsNoDistance:
    """What the metric itself does with a pair it cannot measure.

    The predicate above decides the condition; these say what the metric
    returns when it holds.  Both are needed: a predicate that disagreed with
    the metric would refuse pairs the metric could read, or admit pairs it
    could not.
    """

    def _two(self, n_shared):
        from hifuku.metric.branch_score import BranchScoreMetric  # noqa: F401
        rng = np.random.default_rng(3)
        tt = TaxonTable()
        left = [f"a{i:03d}" for i in range(60)]
        right = [f"b{i:03d}" for i in range(60)]
        shared = [f"s{i:03d}" for i in range(n_shared)]
        return (_tree_on(left + shared, rng, tt),
                _tree_on(right + shared, rng, tt))

    def test_no_shared_taxa_gives_no_distance(self):
        """Two trees sharing no taxon share no topology, so nothing is defined.

        Zero would break identity of indiscernibles and leave an exact negative
        eigenvalue in the embedded matrix.
        """
        import math
        a, b = self._two(0)
        assert math.isnan(BranchScoreMetric(w=0.5)(a, b)[0])

    def test_too_few_shared_taxa_gives_no_distance(self):
        import math
        a, b = self._two(6)
        assert math.isnan(BranchScoreMetric(w=0.5)(a, b)[0])

    def test_enough_shared_taxa_gives_a_distance(self):
        import math
        a, b = self._two(60)
        assert math.isfinite(BranchScoreMetric(w=0.5)(a, b)[0])

    def test_the_shared_count_is_reported(self):
        """Chart selection and the weighted embedding both read this."""
        a, b = self._two(40)
        assert BranchScoreMetric(w=0.5).shared_taxa(a, b) == 40


@pytest.fixture(scope="module")
def unmeasurable():
    """A gene and three anchors, one of which shares too few taxa with it."""
    tt = TaxonTable()
    wide = [f"t{i:03d}" for i in range(METRIC_MIN_SHARED_TAXA + 25)]
    gene_tree, gene_aln = _random_tree(wide, tt, 0)
    good1, _ = _random_tree(wide, tt, 1)
    good2, _ = _random_tree(wide, tt, 2)
    # The third anchor carries taxa of its own, sharing only a handful.
    sparse = wide[:4] + [f"x{i:03d}" for i in range(METRIC_MIN_SHARED_TAXA)]
    bad, _ = _random_tree(sparse, tt, 3)
    return {"tt": tt, "gene_tree": gene_tree, "aln": gene_aln,
            "anchors": (good1, good2, bad)}


class TestTheGuardFires:

    def test_it_names_the_anchor_and_the_count(self, unmeasurable):
        with pytest.raises(ValueError, match="shares 4 taxa"):
            require_measurable_anchors(unmeasurable["gene_tree"],
                                       unmeasurable["anchors"])

    def test_a_measurable_chart_passes(self, unmeasurable):
        good = unmeasurable["anchors"][:2]
        require_measurable_anchors(unmeasurable["gene_tree"],
                                   (*good, unmeasurable["gene_tree"]))


def _context(unmeasurable):
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.backend import RunContext
    from hifuku.substitution import lg

    good = unmeasurable["anchors"][:2]
    triangle = AnchorTriangle.from_anchors(*good, unmeasurable["gene_tree"])
    return RunContext(anchors=unmeasurable["anchors"],
                      alignment=unmeasurable["aln"], model=lg(),
                      start_trees=[unmeasurable["gene_tree"]],
                      triangle=triangle,
                      taxon_table=unmeasurable["tt"])


def _params(backend):
    from hifuku.params import ArchiveParams
    return ArchiveParams.resolve(backend.caps.defaults, dict(
        cell=0.1, n_iters=256, seed=0, logl_margin=25.0,
        checkpoint_every=128, converge=False))


class TestBothEnginesRefuseAtPrepare:
    """The refusal is the same on both, and it happens before any survey work."""

    def test_the_host_refuses(self, unmeasurable):
        from hifuku.cpu_backend import CpuBackend
        backend = CpuBackend()
        with pytest.raises(ValueError, match="cannot measure"):
            backend.prepare(_context(unmeasurable), _params(backend))

    @cuda_required
    def test_the_device_refuses(self, unmeasurable):
        from hifuku.gpu_backend import CudaBackend
        backend = CudaBackend()
        with pytest.raises(ValueError, match="cannot measure"):
            backend.prepare(_context(unmeasurable), _params(backend))
