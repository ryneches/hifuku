"""Tests for the projection quality measures and the intrinsic dimension.

The targets come from the source papers.  Facco et al. report 2.01 for a Swiss
roll, a two-dimensional sheet embedded in three dimensions, so a correct TWO-NN
returns about 2 there.  Venna and Kaski define trustworthiness so that a
projection which moves nothing scores 1 and the worst possible one scores 0,
which the scaling verification in
``docs/theory/algebra/venna2001neighborhood-trustworthiness.py`` derives.

Ref: venna2001neighborhood, facco2017twonn.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from hifuku.ordination import (
    Faithfulness,
    faithfulness,
    intrinsic_dimension,
    mds,
    project_landmarks,
)


def _swiss_roll(n=800, seed=0):
    """A two-dimensional sheet rolled into three dimensions."""
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    height = 21.0 * rng.random(n)
    X = np.column_stack([t * np.cos(t), height, t * np.sin(t)])
    return X, np.column_stack([t, height])          # the true 2-D parameters


def _gaussian(n=800, dim=5, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim))


# ---- intrinsic dimension ---------------------------------------------------

def test_two_nn_returns_about_two_for_a_swiss_roll():
    """Facco et al. report 2.01 for this construction."""
    X, _ = _swiss_roll(1500, seed=0)
    d = intrinsic_dimension(squareform(pdist(X)))
    assert 1.7 < d < 2.4, d


def test_two_nn_returns_about_five_for_a_five_dimensional_gaussian():
    X = _gaussian(1500, dim=5, seed=1)
    d = intrinsic_dimension(squareform(pdist(X)))
    assert 4.0 < d < 6.0, d


def test_two_nn_separates_a_plane_from_a_volume():
    flat = intrinsic_dimension(squareform(pdist(_gaussian(1200, dim=2, seed=2))))
    solid = intrinsic_dimension(squareform(pdist(_gaussian(1200, dim=8, seed=2))))
    assert flat < solid


def test_the_discard_threshold_changes_a_heavy_tailed_estimate():
    """The paper discards the top decile because a heavy tail wrecks the fit."""
    rng = np.random.default_rng(0)
    heavy = rng.standard_cauchy(size=(1200, 6))
    D = squareform(pdist(heavy))
    assert intrinsic_dimension(D, discard=0.0) != intrinsic_dimension(D, discard=0.1)


def test_intrinsic_dimension_is_positive():
    d = intrinsic_dimension(squareform(pdist(_gaussian(400, dim=3, seed=3))))
    assert d > 0.0


# ---- faithfulness ----------------------------------------------------------

def test_an_exact_embedding_is_perfectly_trustworthy():
    """Nothing enters and nothing leaves, so both measures are 1."""
    X = _gaussian(200, dim=2, seed=4)
    D = squareform(pdist(X))
    f = faithfulness(D, X, k=10)
    assert f.trustworthiness == pytest.approx(1.0, abs=1e-12)
    assert f.continuity == pytest.approx(1.0, abs=1e-12)


def test_an_exact_embedding_returns_the_ideal_mean_rank():
    X = _gaussian(200, dim=2, seed=5)
    D = squareform(pdist(X))
    f = faithfulness(D, X, k=10)
    assert f.ideal_rank == pytest.approx(5.5)          # (k + 1) / 2
    assert np.allclose(f.neighbor_rank, f.ideal_rank)
    assert f.false_neighbor_rate == pytest.approx(0.0)


def test_a_faithful_projection_scores_higher_than_a_random_one():
    """At 200 points the measures of MDS (0.89, 0.97) lie far above those of
    noise (0.52, 0.53).  More points do not change the order."""
    X, _ = _swiss_roll(200, seed=6)
    D = squareform(pdist(X))
    good = faithfulness(D, mds(D, dim=2), k=15)
    rubbish = faithfulness(D, np.random.default_rng(7).normal(size=(200, 2)), k=15)
    assert good.trustworthiness > rubbish.trustworthiness
    assert good.continuity > rubbish.continuity


def test_a_random_projection_puts_false_neighbors_on_the_map():
    X = _gaussian(400, dim=5, seed=8)
    D = squareform(pdist(X))
    f = faithfulness(D, np.random.default_rng(9).normal(size=(400, 2)), k=15)
    assert f.false_neighbor_rate > 0.5
    assert f.neighbor_rank.mean() > 10 * f.ideal_rank


def test_a_five_dimensional_cloud_cannot_be_flattened_faithfully():
    """The plan's claim: a 5-D Gaussian has no trustworthy 2-D map.

    The claim is about the dimension, not the cloud size.  At 200 points the
    trustworthiness is 0.78, well below the bound."""
    X = _gaussian(200, dim=5, seed=10)
    D = squareform(pdist(X))
    flat = faithfulness(D, mds(D, dim=2), k=15)
    assert flat.trustworthiness < 0.95
    assert flat.neighbor_rank.mean() > flat.ideal_rank


def test_the_measures_lie_between_zero_and_one():
    X = _gaussian(300, dim=6, seed=11)
    D = squareform(pdist(X))
    for embedding in (mds(D, dim=2), np.random.default_rng(12).normal(size=(300, 2))):
        f = faithfulness(D, embedding, k=12)
        assert 0.0 <= f.trustworthiness <= 1.0
        assert 0.0 <= f.continuity <= 1.0


def test_faithfulness_reports_one_rank_per_point():
    X = _gaussian(150, dim=4, seed=13)
    D = squareform(pdist(X))
    f = faithfulness(D, mds(D, dim=2), k=10)
    assert isinstance(f, Faithfulness)
    assert f.neighbor_rank.shape == (150,)
    assert f.k == 10


def test_a_neighborhood_of_half_the_cloud_is_refused():
    """Venna and Kaski state the scaling for k < N / 2 only."""
    X = _gaussian(40, dim=3, seed=14)
    D = squareform(pdist(X))
    with pytest.raises(ValueError, match="k"):
        faithfulness(D, mds(D, dim=2), k=20)


# ---- landmarks -------------------------------------------------------------

def test_a_landmark_at_a_cloud_point_lands_on_that_point():
    X = _gaussian(200, dim=4, seed=15)
    coords = mds(squareform(pdist(X)), dim=2)
    placed = project_landmarks(coords, X, X[:3], sigma=1e-6)
    assert np.allclose(placed, coords[:3], atol=1e-6)


def test_landmarks_return_one_row_each():
    X = _gaussian(200, dim=4, seed=16)
    coords = mds(squareform(pdist(X)), dim=2)
    placed = project_landmarks(coords, X, X[:5] + 0.1)
    assert placed.shape == (5, 2)


def test_a_wide_kernel_over_every_point_pulls_a_landmark_toward_the_centroid():
    X = _gaussian(200, dim=4, seed=17)
    coords = mds(squareform(pdist(X)), dim=2)
    placed = project_landmarks(coords, X, X[:1] + 0.1, sigma=1e6, k=len(X))
    assert np.allclose(placed[0], coords.mean(axis=0), atol=1e-6)


def test_a_landmark_lands_among_its_nearest_points_not_between_clusters():
    """A large cluster a little farther away must not pull a landmark off the
    small cluster it is nearest to.

    An embedding such as t-SNE keeps neighborhoods and not distances, so two
    clusters can lie far apart on the map at any separation in the original
    space.  The landmark is 1.0 from the center of the small cluster A and 1.3
    from the center of the large cluster B.  Averaged over every point, B
    outweighs A by its size and the landmark lands between the two clusters on
    the map, among no point at all.
    """
    rng = np.random.default_rng(18)
    a = rng.normal(scale=0.05, size=(30, 4))
    b = rng.normal(scale=0.05, size=(600, 4)) + np.array([2.3, 0, 0, 0])
    X = np.vstack([a, b])
    coords = np.vstack([np.zeros((30, 2)), np.full((600, 2), 100.0)])
    coords += rng.normal(scale=0.5, size=coords.shape)
    landmark = np.array([[1.0, 0, 0, 0]])
    placed = project_landmarks(coords, X, landmark)
    assert np.linalg.norm(placed[0]) < 3.0, placed


def test_the_cumulate_runs_over_every_ratio():
    """Facco step 4 builds F over all N ratios, before the decile is discarded.

    Dropping the ratios of exactly 1 first would change N and shift F for every
    remaining point, which moves the fitted slope.  Those points are dropped
    from the fit instead, where they sit at the origin and say nothing.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    D = squareform(pdist(X))
    # Duplicate a few points, which makes r1 == r2 for their neighbors and so
    # puts ratios of exactly 1 into the sample.
    X_dup = np.vstack([X, X[:20]])
    D_dup = squareform(pdist(X_dup))

    def cumulate_over_survivors_only(D, discard=0.1):
        """The rejected form: filter to mu > 1, then build F."""
        n = D.shape[0]
        part = np.partition(D + np.diag(np.full(n, np.inf)), 1, axis=1)[:, :2]
        r1, r2 = part[:, 0], part[:, 1]
        mu = r2[r1 > 0] / r1[r1 > 0]
        mu = np.sort(mu[mu > 1.0])
        F = np.arange(1, mu.size + 1) / mu.size
        keep = min(max(2, int(round(mu.size * (1 - discard)))), mu.size - 1)
        x, y = np.log(mu[:keep]), -np.log1p(-F[:keep])
        return float((x @ y) / (x @ x))

    # With no tied ratios the two agree; with them, the order matters.
    assert intrinsic_dimension(D) == pytest.approx(
        cumulate_over_survivors_only(D), rel=1e-12)
    assert intrinsic_dimension(D_dup) != pytest.approx(
        cumulate_over_survivors_only(D_dup), rel=1e-9)


def test_coincident_points_do_not_break_the_estimate():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    X = np.vstack([X, X[:30]])          # thirty exact duplicates
    d = intrinsic_dimension(squareform(pdist(X)))
    assert np.isfinite(d) and d > 0
