"""Tests for choosing an anchor pool by scoring a random sample of candidates.

The pools a gene set admits number C(n, k), which no exhaustive search can
score past a small n.  The search scores a sample and reports how its best draw
ranks, which is the claim verified in
``docs/theory/algebra/bergstra2012random-sample-confidence.py``: the best of m
draws is a top-q pool with probability 1 - (1 - q)^m.

Ref: bergstra2012random.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices, _vary
from hifuku.framework_search import (SearchResult, draws_for_confidence,
                                     search_frameworks)
from hifuku.metric import BranchScoreMetric
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def small_pool():
    """Six gene trees on one namespace: three genes and three variants."""
    tt = TaxonTable()
    trees, labels = [], []
    for gene in ("A", "B", "C"):
        aln = load_alignment(str(_SYNTH / f"gene{gene}.fasta"), tt)
        trees.append(nj_tree(aln, tt))
        labels.append(gene)
    rng = np.random.default_rng(0)
    while len(trees) < 6:
        child, _kind = _vary(trees[len(trees) % 3], tt, rng, 0.3, 0.5,
                             ArchiveParams().move_thresholds)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            trees.append(child)
            labels.append(f"v{len(trees)}")
    return trees, labels, BranchScoreMetric(w=0.5)


# ---- what a sample earns ---------------------------------------------------

def test_the_draw_count_matches_the_verified_identity():
    """59 draws earn 95% confidence of the best 5%."""
    assert draws_for_confidence(0.05, 0.95) == 59


def test_more_confidence_costs_more_draws():
    assert (draws_for_confidence(0.05, 0.99)
            > draws_for_confidence(0.05, 0.95))


def test_a_narrower_quantile_costs_more_draws():
    assert (draws_for_confidence(0.01, 0.95)
            > draws_for_confidence(0.05, 0.95))


# ---- the search ------------------------------------------------------------

def test_the_search_returns_the_best_pool_it_scored(small_pool):
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=5, seed=1)
    assert result.score == pytest.approx(min(s for _pool, s in result.scored))
    best = min(result.scored, key=lambda pair: pair[1])[0]
    assert result.pool.tolist() == list(best)


def test_fewer_draws_earn_less_confidence(small_pool):
    """The claim follows the draws taken, not the draws asked for.

    A caller who cuts the draws cuts the claim with them, and the result has to
    say so: 8 draws put the best of them in the best 5% with probability
    1 - 0.95^8, which is a third, not the 95% that 59 draws would earn.
    """
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=8, seed=1)
    assert not result.exhaustive
    assert result.confidence == pytest.approx(1.0 - 0.95 ** 8)


def test_an_exhaustive_search_is_certain(small_pool):
    """Scoring every pool leaves nothing to be uncertain about."""
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=10_000,
                               seed=0)
    assert result.exhaustive
    assert result.confidence == pytest.approx(1.0)


def test_the_search_repeats_from_its_seed(small_pool):
    trees, labels, metric = small_pool
    a = search_frameworks(trees, labels, metric, k=3, draws=5, seed=7)
    b = search_frameworks(trees, labels, metric, k=3, draws=5, seed=7)
    assert a.pool.tolist() == b.pool.tolist()
    assert a.score == pytest.approx(b.score)


def test_the_search_charts_every_gene(small_pool):
    """A framework is for the whole gene set, not only for its anchors."""
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=5, seed=1)
    assert sorted(g for names in result.genes for g in names) == sorted(labels)


def test_a_loose_anchor_frame_is_recorded_and_not_refused(small_pool):
    """select already warns about it, and the search keeps the pool."""
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=5, seed=1)
    assert isinstance(result.loose_frame, bool)


def test_the_heuristic_pool_is_scored_too(small_pool):
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=5, seed=1)
    assert isinstance(result.heuristic_won, bool)
    assert result.score <= result.heuristic_score + 1e-12


def test_the_search_starts_no_subprocess(small_pool):
    """The scoring stays in this process.

    The pools are independent, so they could be scored apart, but a process per
    pool pays to start an interpreter and to copy the trees into it, and the
    work inside one pool is already NumPy over small matrices.
    """
    import multiprocessing

    trees, labels, metric = small_pool
    before = len(multiprocessing.active_children())
    search_frameworks(trees, labels, metric, k=3, draws=6, seed=3)
    assert len(multiprocessing.active_children()) == before


# ---- what the search refuses -----------------------------------------------

def test_a_gene_set_smaller_than_the_anchor_count_is_refused(small_pool):
    trees, labels, metric = small_pool
    with pytest.raises(ValueError, match="anchors out of"):
        search_frameworks(trees, labels, metric, k=len(trees) + 1, draws=5)


def test_fewer_than_three_anchors_is_refused(small_pool):
    trees, labels, metric = small_pool
    with pytest.raises(ValueError, match="three anchors"):
        search_frameworks(trees, labels, metric, k=2, draws=5)


def test_a_search_that_can_never_draw_a_usable_pool_stops(small_pool):
    """Redrawing is bounded, and the error says how many were tried."""
    trees, labels, metric = small_pool
    with pytest.raises(ValueError, match="discarded"):
        search_frameworks(trees, labels, metric, k=3, draws=2, seed=0,
                          q_min=2.0)          # no triple can pass


def test_asking_for_more_draws_than_pools_scores_every_pool(small_pool):
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=10_000,
                               seed=0)
    assert result.exhaustive
    assert result.draws == math.comb(len(trees), 3)


def test_a_sampled_search_is_not_called_exhaustive(small_pool):
    trees, labels, metric = small_pool
    result = search_frameworks(trees, labels, metric, k=3, draws=4, seed=0)
    assert not result.exhaustive
    assert result.draws == 4


def test_the_result_is_a_search_result(small_pool):
    trees, labels, metric = small_pool
    assert isinstance(
        search_frameworks(trees, labels, metric, k=3, draws=3), SearchResult)
