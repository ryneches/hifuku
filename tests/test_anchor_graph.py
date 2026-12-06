"""Tests for the N-anchor graph that chart selection measures.

A chart is three anchors, but choosing charts means measuring every valid triple
drawn from a pool of N anchors.  That needs the pairwise graph over the whole
pool, which the three-anchor helpers cannot express.

The three-anchor results must not move.  The metric invariant says distances
agree with ``TreeMetric`` to floating point, and the stored surveys were charted
with the existing forms.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import (
    anchor_distances,
    compute_anchor_distances,
    embed_anchor_triangle,
    triangle_quality,
    triple_quality,
)
from hifuku.metric import BranchScoreMetric
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "fixtures" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def anchors():
    tt = TaxonTable()
    trees, labels = [], []
    for gene in ("A", "B", "C"):
        aln = load_alignment(str(_SYNTH / f"gene{gene}.fasta"), tt)
        trees.append(nj_tree(aln, tt))
        labels.append(gene)
    # Two more anchors by varying, so the pool is bigger than one triple.
    from hifuku.archive import _set_global_leaf_indices, _vary
    from hifuku.params import ArchiveParams
    mix = ArchiveParams().move_thresholds
    rng = np.random.default_rng(0)
    while len(trees) < 6:
        child, _kind = _vary(trees[len(trees) % 3], tt, rng, 0.2, 0.4, mix)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            trees.append(child)
            labels.append(f"v{len(trees)}")
    return trees, labels, BranchScoreMetric(w=0.5)


# ---- the N-anchor graph ----------------------------------------------------

def test_the_graph_is_square_over_the_pool(anchors):
    trees, _labels, metric = anchors
    dist, qual = anchor_distances(trees, metric)
    assert dist.shape == (len(trees), len(trees))
    assert qual.shape == (len(trees), len(trees))


def test_the_graph_is_symmetric_with_a_zero_diagonal(anchors):
    trees, _labels, metric = anchors
    dist, qual = anchor_distances(trees, metric)
    assert np.array_equal(dist, dist.T)
    assert np.array_equal(qual, qual.T)
    assert np.all(np.diag(dist) == 0.0)
    assert np.all(np.diag(qual) == 1.0)


def test_the_graph_agrees_with_the_metric(anchors):
    trees, _labels, metric = anchors
    dist, qual = anchor_distances(trees, metric)
    for i, j in itertools.combinations(range(len(trees)), 2):
        s, q = metric(trees[i], trees[j])
        assert dist[i, j] == float(s)
        assert qual[i, j] == float(q)


def test_the_three_anchor_form_is_the_graph_restricted(anchors):
    """Behavior preservation: the existing entry point must not move."""
    trees, _labels, metric = anchors
    old_dist, old_qual = compute_anchor_distances(trees[0], trees[1], trees[2],
                                                  metric)
    new_dist, new_qual = anchor_distances(trees[:3], metric)
    assert np.array_equal(old_dist, new_dist)
    assert np.array_equal(old_qual, new_qual)


def test_a_pool_of_two_still_works(anchors):
    trees, _labels, metric = anchors
    dist, _qual = anchor_distances(trees[:2], metric)
    assert dist.shape == (2, 2)


# ---- per-triple quality ----------------------------------------------------

def test_triple_quality_matches_embedding_then_measuring(anchors):
    """The convenience must equal the two calls it replaces."""
    trees, _labels, metric = anchors
    dist, _qual = anchor_distances(trees, metric)
    for a, b, c in itertools.combinations(range(len(trees)), 3):
        P1, P2, P3 = embed_anchor_triangle(dist[a, b], dist[a, c], dist[b, c])
        want, _lo, _hi = triangle_quality(P1, P2, P3)
        assert triple_quality(dist, a, b, c) == want


def test_triple_quality_does_not_depend_on_the_order_of_the_three(anchors):
    """Q is a property of the triangle, not of which anchor is written first."""
    trees, _labels, metric = anchors
    dist, _qual = anchor_distances(trees, metric)
    for a, b, c in itertools.combinations(range(len(trees)), 3):
        values = [triple_quality(dist, *p) for p in itertools.permutations((a, b, c))]
        assert max(values) - min(values) < 1e-9, (a, b, c, values)


def test_a_degenerate_triple_reports_no_quality(anchors):
    """Three anchors that do not admit a planar triangle are not a chart."""
    trees, _labels, metric = anchors
    dist, _qual = anchor_distances(trees, metric)
    broken = dist.copy()
    broken[0, 1] = broken[1, 0] = 0.0          # two identical anchors
    assert np.isnan(triple_quality(broken, 0, 1, 2))


def test_quality_is_highest_for_the_most_equilateral_triple():
    """Q is 1 at the equilateral triangle and falls toward collinear."""
    equilateral = np.array([[0.0, 1.0, 1.0],
                            [1.0, 0.0, 1.0],
                            [1.0, 1.0, 0.0]])
    flat = np.array([[0.0, 1.0, 2.0],
                     [1.0, 0.0, 1.0],
                     [2.0, 1.0, 0.0]])
    assert triple_quality(equilateral, 0, 1, 2) == pytest.approx(1.0, abs=1e-9)
    assert triple_quality(flat, 0, 1, 2) == pytest.approx(0.0, abs=1e-9)
