"""Charts whose anchors do not share one taxon set.

Many viruses carry no gene that every member has, so a chart built from three
marker genes has three different taxon sets and no core. The distance between a
walking tree and an anchor is then read on the taxa that pair shares, and each
of the three pairs shares a different set.

Two things follow, and they are what this file holds to.

An anchor tree is not a candidate. Its taxa are its own, so its likelihood on
the surveyed gene's alignment is computed over a different number of taxa than
every other candidate, and a likelihood over fewer taxa is larger for that
reason alone. The archive ranks a niche by likelihood, so seeding it with an
anchor hands that niche to whichever tree covers the least data. Seeds come from
the surveyed gene.

The device has to read the same distance the host reads. The host restricts each
pair before measuring, in ``branch_score._shared_parts``. The device holds one
walking tree and measures it against three anchors at once, so it carries the
restriction per anchor rather than per tree.

Ref: kuhner1994branch (branch score distance).
Ref: robinson1981rf (topological distance).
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

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import EliteArchive, locate_tree
from hifuku.constants import METRIC_MIN_SHARED_TAXA
from hifuku.nj import nj_tree
from hifuku.substitution import lg
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import NCLDV_MARKERS as _MARKERS  # noqa: E402
from tests.scheduling import shared_object  # noqa: E402
#: Three markers with no taxon common to all three, every pair still sharing
#: enough taxa for the distance to be defined.
ANCHORS = ("pATPase-polinto", "rnapol1", "tf2s")
GENE = "rnapol1"

pytestmark = pytest.mark.skipif(
    not (_MARKERS / f"{ANCHORS[0]}.faa").exists(),
    reason="NCLDV marker alignments absent")


@pytest.fixture(scope="module")
def chart():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_MARKERS / f"{g}.faa"), tt) for g in ANCHORS}
    trees = {g: nj_tree(alns[g], tt) for g in ANCHORS}
    triangle = AnchorTriangle.from_anchors(*(trees[g] for g in ANCHORS))
    return {"tt": tt, "alns": alns, "trees": trees, "triangle": triangle,
            "model": lg(), "aln": alns[GENE], "gene_tree": trees[GENE]}


def _context(chart):
    from hifuku.backend import RunContext
    return RunContext(anchors=tuple(chart["trees"][g] for g in ANCHORS),
                      alignment=chart["aln"], model=chart["model"],
                      start_trees=[chart["gene_tree"]],
                      triangle=chart["triangle"], taxon_table=chart["tt"])


def _params(backend, **kw):
    from hifuku.params import ArchiveParams
    base = dict(cell=0.1, n_iters=2048, seed=0, logl_margin=25.0,
                checkpoint_every=512, halt=False)
    base.update(kw)
    return ArchiveParams.resolve(backend.caps.defaults, base)


class TestTheAnchorsReallyDiffer:
    """The fixture has to exercise the case, or everything below is vacuous."""

    def test_no_taxon_is_in_all_three(self, chart):
        sets = [set(chart["trees"][g].leaf_labels) for g in ANCHORS]
        assert set.intersection(*sets) != sets[0]

    def test_each_pair_shares_enough_taxa_for_a_distance(self, chart):
        import itertools
        for a, b in itertools.combinations(ANCHORS, 2):
            shared = (set(chart["trees"][a].leaf_labels)
                      & set(chart["trees"][b].leaf_labels))
            assert len(shared) >= METRIC_MIN_SHARED_TAXA, (a, b, len(shared))

    def test_the_gene_carries_taxa_an_anchor_lacks(self, chart):
        gene = set(chart["gene_tree"].leaf_labels)
        other = set(chart["trees"]["pATPase-polinto"].leaf_labels)
        assert gene - other, "the gene is a subset, so nothing is exercised"
        assert other - gene, "the anchor is a subset, so nothing is exercised"


@pytest.fixture
def host_survey(chart, tmp_path_factory):
    """One host survey of the gene, run once per suite run, as the elite
    count, the best log-likelihood and the leaf count of each elite.

    The archive is seeded with the one start tree, so an archive of two or
    more elites also holds trees that the walk placed.  512 iterations give
    such an archive; more iterations add elites, not branches."""
    def build():
        from hifuku.cpu_backend import CpuBackend
        from hifuku.driver import run_survey
        backend = CpuBackend()
        archive = run_survey(backend, _context(chart),
                             _params(backend, n_iters=512, checkpoint_every=128)).archive
        return {"n_filled": archive.n_filled, "best_logL": archive.best_logL(),
                "n_leaves": {key: elite.tree.n_leaves
                             for key, elite in archive.elites.items()}}
    return shared_object(tmp_path_factory, "test_pairwise_leaf_sets-host_survey", build)


class TestTheHostEngine:

    def test_it_surveys_the_gene(self, host_survey):
        assert host_survey["n_filled"] >= 1
        assert np.isfinite(host_survey["best_logL"])

    def test_every_elite_covers_the_gene(self, chart, host_survey):
        """A tree over fewer taxa would win on likelihood without deserving it.
        The elites hold the seed and trees from walk steps."""
        assert host_survey["n_filled"] >= 2
        want = len(chart["gene_tree"].leaf_labels)
        for key, n_leaves in host_survey["n_leaves"].items():
            assert n_leaves == want, key


@cuda_required
class TestTheDeviceReadsTheSameChart:

    def test_it_places_trees_where_the_host_places_them(self, chart):
        """The device metric against the host metric, on the same trees."""
        from hifuku.gpu_walk import evaluate_gpu
        from hifuku.moves import nni_move
        rng = np.random.default_rng(0)
        trees, t = [], chart["gene_tree"]
        for _ in range(4):
            t, _ = nni_move(t, chart["tt"], rng)
            trees.append(t)

        # One cell size for both engines.  A niche index means nothing without
        # the grid that produced it, so comparing an index read at one cell
        # against an index read at another compares two different questions.
        cell = 0.1
        fit, ij = evaluate_gpu(trees, *(chart["trees"][g] for g in ANCHORS),
                               chart["aln"], chart["model"], chart["triangle"],
                               chart["tt"], cell=cell)
        arch = EliteArchive(cell=cell)
        for tree, (gi, gj) in zip(trees, ij):
            lam1, lam2, _z = locate_tree(tree, chart["tt"], chart["triangle"])
            want = arch.niche_of(lam1, lam2)
            assert abs(int(gi) - want[0]) <= 1 and abs(int(gj) - want[1]) <= 1

    def test_its_log_likelihoods_match_the_host(self, chart):
        from hifuku.gpu_walk import evaluate_gpu
        from hifuku.pruning import log_likelihood
        trees = [chart["gene_tree"]]
        fit, _ij = evaluate_gpu(trees, *(chart["trees"][g] for g in ANCHORS),
                                chart["aln"], chart["model"], chart["triangle"],
                                chart["tt"])
        want = [log_likelihood(t, chart["aln"], chart["model"]) for t in trees]
        assert np.max(np.abs(np.asarray(fit) - np.asarray(want))) < 1e-2

    def test_it_surveys_the_gene(self, chart):
        from hifuku.driver import run_survey
        from hifuku.gpu_backend import CudaBackend
        backend = CudaBackend()
        result = run_survey(backend, _context(chart), _params(backend))
        assert result.archive.n_filled >= 1
        assert np.isfinite(result.archive.best_logL())
