"""
Tests for anchor_triangle.py (Steps A2/A3).
"""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree
from hifuku.constants import B_FRAC_THRESHOLD, ANCHOR_Q_MIN, METRIC_W
from hifuku.anchor_triangle import (
    compute_anchor_distances,
    embed_anchor_triangle,
    triangle_quality,
    TreeMetric,
    BranchScoreMetric,
    AnchorTriangle,
    barycentric,
    gdop,
)
from hifuku.metric import _branch_score_dist_quality


# ---------------------------------------------------------------------------
# Helpers

def _make_tree(newick: str, taxon_table: TaxonTable) -> HifukuTree:
    local_tt = TaxonTable()
    tree = read_tree(newick, local_tt, from_string=True)
    for lbl in tree.leaf_labels:
        taxon_table.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = taxon_table.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


def _three_trees():
    """Three 4-taxon trees with distinct topologies on a shared TaxonTable."""
    tt = TaxonTable()
    t1 = _make_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt)
    t2 = _make_tree("((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);", tt)
    t3 = _make_tree("((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);", tt)
    return t1, t2, t3


def _eq_tri() -> AnchorTriangle:
    """AnchorTriangle with equilateral geometry (side=1, no real trees needed)."""
    P1 = np.array([0.0, 0.0])
    P2 = np.array([1.0, 0.0])
    P3 = np.array([0.5, math.sqrt(3.0) / 2.0])
    d = 1.0
    dist = np.array([[0.0, d, d], [d, 0.0, d], [d, d, 0.0]])
    qual = np.ones((3, 3))
    return AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=None, r2=None, r3=None,
                          dist=dist, qual=qual)


# ---------------------------------------------------------------------------
# TestBranchScoreDistQuality

class TestBranchScoreDistQuality:
    def test_self_distance_zero(self):
        t1, _, _ = _three_trees()
        s, _ = _branch_score_dist_quality(t1, t1)
        assert s == pytest.approx(0.0, abs=1e-6)  # float32 branch lengths

    def test_self_quality_one(self):
        t1, _, _ = _three_trees()
        _, q = _branch_score_dist_quality(t1, t1)
        assert q == pytest.approx(1.0, abs=1e-6)  # float32 branch lengths

    def test_different_topology_positive_distance(self):
        t1, t2, _ = _three_trees()
        s, _ = _branch_score_dist_quality(t1, t2)
        assert s > 0.0

    def test_quality_in_unit_interval(self):
        t1, t2, t3 = _three_trees()
        for ta, tb in [(t1, t2), (t1, t3), (t2, t3)]:
            _, q = _branch_score_dist_quality(ta, tb)
            assert 0.0 <= q <= 1.0

    def test_distance_symmetric(self):
        t1, t2, _ = _three_trees()
        s12, q12 = _branch_score_dist_quality(t1, t2)
        s21, q21 = _branch_score_dist_quality(t2, t1)
        assert s12 == pytest.approx(s21, rel=1e-8)
        assert q12 == pytest.approx(q21, rel=1e-8)


# ---------------------------------------------------------------------------
# TestComputeAnchorDistances

class TestComputeAnchorDistances:
    def test_shape(self):
        dist, qual = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        assert dist.shape == (3, 3)
        assert qual.shape == (3, 3)

    def test_dist_diagonal_zero(self):
        dist, _ = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        np.testing.assert_allclose(np.diag(dist), 0.0, atol=1e-10)

    def test_qual_diagonal_one(self):
        _, qual = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        np.testing.assert_allclose(np.diag(qual), 1.0, atol=1e-10)

    def test_dist_symmetric(self):
        dist, _ = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        np.testing.assert_allclose(dist, dist.T, atol=1e-12)

    def test_qual_symmetric(self):
        _, qual = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        np.testing.assert_allclose(qual, qual.T, atol=1e-12)

    def test_off_diagonal_positive(self):
        dist, _ = compute_anchor_distances(*_three_trees(), BranchScoreMetric())
        for i in range(3):
            for j in range(3):
                if i != j:
                    assert dist[i, j] > 0.0


# ---------------------------------------------------------------------------
# TestEmbedAnchorTriangle

class TestEmbedAnchorTriangle:
    def test_p1_at_origin(self):
        P1, _, _ = embed_anchor_triangle(1.0, 1.0, 1.0)
        np.testing.assert_allclose(P1, [0.0, 0.0])

    def test_p2_on_x_axis(self):
        _, P2, _ = embed_anchor_triangle(1.0, 1.0, 1.0)
        assert P2[1] == pytest.approx(0.0, abs=1e-12)
        assert P2[0] > 0.0

    def test_p2_distance_equals_d12(self):
        P1, P2, _ = embed_anchor_triangle(1.5, 1.0, 1.2)
        assert np.linalg.norm(P2 - P1) == pytest.approx(1.5, rel=1e-10)

    def test_equilateral_p3_position(self):
        P1, P2, P3 = embed_anchor_triangle(1.0, 1.0, 1.0)
        assert P3[0] == pytest.approx(0.5, rel=1e-10)
        assert P3[1] == pytest.approx(math.sqrt(3.0) / 2.0, rel=1e-10)

    def test_345_right_triangle_distances(self):
        P1, P2, P3 = embed_anchor_triangle(3.0, 4.0, 5.0)
        assert np.linalg.norm(P2 - P1) == pytest.approx(3.0, rel=1e-10)
        assert np.linalg.norm(P3 - P1) == pytest.approx(4.0, rel=1e-10)
        assert np.linalg.norm(P3 - P2) == pytest.approx(5.0, rel=1e-10)

    def test_zero_d12_raises(self):
        with pytest.raises(ValueError, match="tree distance zero"):
            embed_anchor_triangle(0.0, 1.0, 1.0)

    def test_triangle_inequality_violated_raises(self):
        # d12=1, d13=1, d23=3: cannot form a planar triangle
        with pytest.raises(ValueError, match="radicand"):
            embed_anchor_triangle(1.0, 1.0, 3.0)

    def test_p3_nonneg_y(self):
        _, _, P3 = embed_anchor_triangle(2.0, 1.5, 1.0)
        assert P3[1] >= 0.0

    @given(
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=200)
    def test_distances_preserved_hypothesis(self, a, b, c):
        assume(a + b > c + 1e-9 and a + c > b + 1e-9 and b + c > a + 1e-9)
        P1, P2, P3 = embed_anchor_triangle(a, b, c)
        assert np.linalg.norm(P2 - P1) == pytest.approx(a, rel=1e-8)
        assert np.linalg.norm(P3 - P1) == pytest.approx(b, rel=1e-8)
        assert np.linalg.norm(P3 - P2) == pytest.approx(c, rel=1e-8)

    @given(
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_p3_nonneg_y_hypothesis(self, a, b, c):
        assume(a + b > c + 1e-9 and a + c > b + 1e-9 and b + c > a + 1e-9)
        _, _, P3 = embed_anchor_triangle(a, b, c)
        assert P3[1] >= -1e-12


# ---------------------------------------------------------------------------
# TestTriangleQuality

class TestTriangleQuality:
    def test_equilateral_q_one(self):
        P1 = np.array([0.0, 0.0])
        P2 = np.array([1.0, 0.0])
        P3 = np.array([0.5, math.sqrt(3.0) / 2.0])
        Q, _, _ = triangle_quality(P1, P2, P3)
        assert Q == pytest.approx(1.0, rel=1e-8)

    def test_collinear_lmin_zero(self):
        P1 = np.array([0.0, 0.0])
        P2 = np.array([1.0, 0.0])
        P3 = np.array([0.5, 0.0])
        Q, lmin, lmax = triangle_quality(P1, P2, P3)
        assert lmin == pytest.approx(0.0, abs=1e-12)
        assert Q == pytest.approx(0.0, abs=1e-12)

    def test_general_q_in_unit_interval(self):
        P1 = np.array([0.0, 0.0])
        P2 = np.array([1.0, 0.0])
        P3 = np.array([0.3, 0.4])
        Q, lmin, lmax = triangle_quality(P1, P2, P3)
        assert 0.0 <= Q <= 1.0

    def test_eigenvalues_nonneg(self):
        P1 = np.array([0.0, 0.0])
        P2 = np.array([1.0, 0.0])
        P3 = np.array([0.5, 0.8])
        _, lmin, lmax = triangle_quality(P1, P2, P3)
        assert lmin >= -1e-14
        assert lmax > 0.0

    def test_all_identical_raises(self):
        P = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="identical"):
            triangle_quality(P, P.copy(), P.copy())

    @given(
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=200)
    def test_q_in_zero_one_hypothesis(self, a, b, c):
        assume(a + b > c + 1e-9 and a + c > b + 1e-9 and b + c > a + 1e-9)
        P1, P2, P3 = embed_anchor_triangle(a, b, c)
        Q, lmin, lmax = triangle_quality(P1, P2, P3)
        assert -1e-10 <= Q <= 1.0 + 1e-10


# ---------------------------------------------------------------------------
# TestBarycentric

class TestBarycentric:
    def test_at_p1(self):
        tri = _eq_tri()
        s2 = float(np.linalg.norm(tri.P2 - tri.P1))
        s3 = float(np.linalg.norm(tri.P3 - tri.P1))
        lambdas, z = barycentric(0.0, s2, s3, tri)
        assert lambdas[0] == pytest.approx(1.0, abs=1e-8)
        assert lambdas[1] == pytest.approx(0.0, abs=1e-8)
        assert lambdas[2] == pytest.approx(0.0, abs=1e-8)
        assert z == pytest.approx(0.0, abs=1e-7)

    def test_at_p2(self):
        tri = _eq_tri()
        s1 = float(np.linalg.norm(tri.P1 - tri.P2))
        s3 = float(np.linalg.norm(tri.P3 - tri.P2))
        lambdas, z = barycentric(s1, 0.0, s3, tri)
        assert lambdas[0] == pytest.approx(0.0, abs=1e-8)
        assert lambdas[1] == pytest.approx(1.0, abs=1e-8)
        assert lambdas[2] == pytest.approx(0.0, abs=1e-8)
        assert z == pytest.approx(0.0, abs=1e-7)

    def test_at_p3(self):
        tri = _eq_tri()
        s1 = float(np.linalg.norm(tri.P1 - tri.P3))
        s2 = float(np.linalg.norm(tri.P2 - tri.P3))
        lambdas, z = barycentric(s1, s2, 0.0, tri)
        assert lambdas[0] == pytest.approx(0.0, abs=1e-8)
        assert lambdas[1] == pytest.approx(0.0, abs=1e-8)
        assert lambdas[2] == pytest.approx(1.0, abs=1e-8)
        assert z == pytest.approx(0.0, abs=1e-7)

    def test_at_centroid_equal_lambdas(self):
        tri = _eq_tri()
        centroid = (tri.P1 + tri.P2 + tri.P3) / 3.0
        s1 = float(np.linalg.norm(centroid - tri.P1))
        s2 = float(np.linalg.norm(centroid - tri.P2))
        s3 = float(np.linalg.norm(centroid - tri.P3))
        lambdas, z = barycentric(s1, s2, s3, tri)
        for lam in lambdas:
            assert lam == pytest.approx(1.0 / 3.0, abs=1e-8)
        assert z == pytest.approx(0.0, abs=1e-7)

    def test_out_of_plane_gives_nonzero_z(self):
        """Point at height h=1 above the centroid → z=1, lambdas=(1/3,1/3,1/3)."""
        tri = _eq_tri()
        h = 1.0
        centroid = (tri.P1 + tri.P2 + tri.P3) / 3.0
        r = float(np.linalg.norm(centroid - tri.P1))
        s_off = math.sqrt(r * r + h * h)
        lambdas, z = barycentric(s_off, s_off, s_off, tri)
        assert z == pytest.approx(h, abs=1e-8)
        for lam in lambdas:
            assert lam == pytest.approx(1.0 / 3.0, abs=1e-8)

    def test_lambdas_sum_to_one(self):
        tri = _eq_tri()
        X = np.array([0.4, 0.3])
        s1 = float(np.linalg.norm(X - tri.P1))
        s2 = float(np.linalg.norm(X - tri.P2))
        s3 = float(np.linalg.norm(X - tri.P3))
        lambdas, _ = barycentric(s1, s2, s3, tri)
        assert sum(lambdas) == pytest.approx(1.0, abs=1e-8)

    @given(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=200)
    def test_roundtrip_inside_triangle(self, u, v):
        """Random X inside the equilateral triangle: recovered X matches original."""
        if u + v > 1.0:
            u, v = 1.0 - u, 1.0 - v
        w = 1.0 - u - v
        tri = _eq_tri()
        X = u * tri.P1 + v * tri.P2 + w * tri.P3
        s1 = float(np.linalg.norm(X - tri.P1))
        s2 = float(np.linalg.norm(X - tri.P2))
        s3 = float(np.linalg.norm(X - tri.P3))
        lambdas, _ = barycentric(s1, s2, s3, tri)
        assert sum(lambdas) == pytest.approx(1.0, abs=1e-8)
        X_rec = lambdas[0] * tri.P1 + lambdas[1] * tri.P2 + lambdas[2] * tri.P3
        np.testing.assert_allclose(X_rec, X, atol=1e-8)

    def test_inside_triangle_all_nonneg(self):
        tri = _eq_tri()
        centroid = (tri.P1 + tri.P2 + tri.P3) / 3.0
        s1 = float(np.linalg.norm(centroid - tri.P1))
        s2 = float(np.linalg.norm(centroid - tri.P2))
        s3 = float(np.linalg.norm(centroid - tri.P3))
        lambdas, _ = barycentric(s1, s2, s3, tri)
        for lam in lambdas:
            assert lam >= -1e-8


# ---------------------------------------------------------------------------
# TestGDOP

class TestGDOP:
    def test_at_anchor_is_inf(self):
        tri = _eq_tri()
        assert math.isinf(gdop(tri.P1.copy(), tri))

    def test_centroid_equilateral_value(self):
        tri = _eq_tri()
        centroid = (tri.P1 + tri.P2 + tri.P3) / 3.0
        g = gdop(centroid, tri)
        # GDOP at centroid of equilateral triangle = 2/sqrt(3)
        assert g == pytest.approx(2.0 / math.sqrt(3.0), rel=1e-6)

    def test_far_point_larger_than_centroid(self):
        tri = _eq_tri()
        centroid = (tri.P1 + tri.P2 + tri.P3) / 3.0
        g_center = gdop(centroid, tri)
        g_far = gdop(np.array([100.0, 100.0]), tri)
        assert g_far > g_center

    def test_nonneg_or_inf(self):
        tri = _eq_tri()
        g = gdop(np.array([0.3, 0.3]), tri)
        assert g >= 0.0 or math.isinf(g)


# ---------------------------------------------------------------------------
# TestFromAnchors

def _dist_qual(d12, d13, d23, q12=0.9, q13=0.9, q23=0.9):
    """Symmetric (dist, qual) pair from the three off-diagonal values."""
    dist = np.array([[0.0, d12, d13], [d12, 0.0, d23], [d13, d23, 0.0]])
    qual = np.array([[1.0, q12, q13], [q12, 1.0, q23], [q13, q23, 1.0]])
    return dist, qual


class TestFromAnchors:
    def test_valid_returns_triangle(self):
        tri = AnchorTriangle.from_anchors(*_three_trees())
        assert isinstance(tri, AnchorTriangle)
        assert tri.metric is not None
        assert tri.r1 is not None and tri.r2 is not None and tri.r3 is not None

    def test_shapes(self):
        tri = AnchorTriangle.from_anchors(*_three_trees())
        assert tri.P1.shape == (2,)
        assert tri.P2.shape == (2,)
        assert tri.P3.shape == (2,)
        assert tri.dist.shape == (3, 3)
        assert tri.qual.shape == (3, 3)

    def test_it_carries_through_the_embedding_frame(self):
        """The frame ``embed_anchor_triangle`` fixes reaches the triangle.

        ``TestEmbedAnchorTriangle`` states what that frame is, over chosen
        distances.  This asks the narrower question of whether the coordinates
        built from three real trees arrive in it, which is a wiring check on
        ``from_anchors`` rather than a second statement of the convention.
        """
        tri = AnchorTriangle.from_anchors(*_three_trees())
        np.testing.assert_allclose(tri.P1, [0.0, 0.0])
        assert tri.P2[1] == pytest.approx(0.0, abs=1e-12)

    #: A pair the metric genuinely cannot read.  Neighbor-joining trees from
    #: 20-site alignments give B_frac near 0.007; real trees over the
    #: nucleocytoplasmic large DNA virus genes give 0.304 at the lowest.  The
    #: floor sits between those, so this fixture has to be down among the
    #: degenerate values rather than merely low.
    _UNREADABLE_B_FRAC = 0.01

    def test_metric_saturation_raises(self):
        bad = _dist_qual(1.0, 1.0, 1.0, q12=self._UNREADABLE_B_FRAC)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=bad):
            with pytest.raises(ValueError, match="Metric saturation"):
                AnchorTriangle.from_anchors(*_three_trees())

    def test_metric_saturation_error_names_pair(self):
        bad = _dist_qual(1.0, 1.0, 1.0, q12=self._UNREADABLE_B_FRAC)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=bad):
            with pytest.raises(ValueError, match=r"r1.*r2|r2.*r1"):
                AnchorTriangle.from_anchors(*_three_trees())

    def test_a_low_but_readable_pair_is_admitted(self):
        """The floor catches a degenerate pair, not merely a distant one.

        The lowest B_frac among real anchor pairs measured here is 0.304, at a
        distance of 0.655 against a ceiling of 1.0.  A floor that rejected it
        would be refusing pairs for being far apart.
        """
        ok = _dist_qual(1.0, 1.0, 1.0, q12=0.304)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=ok):
            AnchorTriangle.from_anchors(*_three_trees())

    def test_chartability_failure_raises(self):
        # d12=0.5, d13=0.5, d23=5.0: 0.5+0.5 < 5.0 violates triangle inequality
        bad = _dist_qual(0.5, 0.5, 5.0)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=bad):
            with pytest.raises(ValueError, match="radicand"):
                AnchorTriangle.from_anchors(*_three_trees())

    def test_triangle_quality_low_raises(self):
        # d12=1.0, d13=0.5, d23=0.5 → P3 at midpoint → collinear, Q=0
        bad = _dist_qual(1.0, 0.5, 0.5)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=bad):
            with pytest.raises(ValueError, match="quality"):
                AnchorTriangle.from_anchors(*_three_trees())

    def test_error_order_saturation_before_chartability(self):
        """Metric saturation must be checked before chartability."""
        # One bad B_frac and also non-embeddable distances: saturation wins.
        bad = _dist_qual(5.0, 0.5, 5.0, q12=self._UNREADABLE_B_FRAC)
        with patch("hifuku.anchor_triangle.compute_anchor_distances", return_value=bad):
            with pytest.raises(ValueError, match="Metric saturation"):
                AnchorTriangle.from_anchors(*_three_trees())


# ---------------------------------------------------------------------------
# TestBranchScoreMetric

class TestBranchScoreMetric:
    def test_is_treemetric_protocol(self):
        assert isinstance(BranchScoreMetric(), TreeMetric)

    def test_callable(self):
        t1, _, _ = _three_trees()
        result = BranchScoreMetric()(t1, t1)
        assert len(result) == 2

    def test_self_distance_zero(self):
        t1, _, _ = _three_trees()
        s, q = BranchScoreMetric()(t1, t1)
        assert s == pytest.approx(0.0, abs=1e-6)   # float32 branch lengths
        assert q == pytest.approx(1.0, abs=1e-6)

    def test_different_trees(self):
        t1, t2, _ = _three_trees()
        s, q = BranchScoreMetric()(t1, t2)
        assert s > 0.0
        assert 0.0 < q <= 1.0


class TestNormalizedBranchScore:
    """d^2 = (1-w)(1 - B/sqrt(A C)) + w RF/(2m-6): a topology/length dial.

    Each term is a ratio of sums over the same splits, so the taxon count
    cancels and both land in [0, 1].
    """

    def test_w_zero_is_the_angle_between_the_split_lengths(self):
        import math
        from hifuku.metric.branch_score import _shared_parts
        t1, t2, _ = _three_trees()
        A, B, C, _rf, _m = _shared_parts(t1, t2)
        want = math.sqrt(1.0 - B / math.sqrt(A * C))
        assert _branch_score_dist_quality(t1, t2, w=0.0)[0] == pytest.approx(want, rel=1e-8)

    def test_w_one_is_the_fraction_of_splits_that_differ(self):
        import math
        from hifuku.metric.branch_score import _shared_parts
        t1, t2, _ = _three_trees()
        _A, _B, _C, rf, m = _shared_parts(t1, t2)
        assert rf == 2                                # one unrooted split differs
        want = math.sqrt(rf / (2 * m - 6))
        assert _branch_score_dist_quality(t1, t2, w=1.0)[0] == pytest.approx(want, rel=1e-8)

    def test_same_topology_vanishes_at_w_one(self):
        # Same topology, different branch lengths: RF = 0, so at pure topology d = 0.
        tt = TaxonTable()
        ta = _make_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt)
        tb = _make_tree("((A:0.3,B:0.2):0.10,(C:0.15,D:0.25):0.07);", tt)
        assert _branch_score_dist_quality(ta, tb, w=0.0)[0] > 0.0           # length differs
        assert _branch_score_dist_quality(ta, tb, w=1.0)[0] == pytest.approx(0.0, abs=1e-6)

    def test_convex_combination(self):
        import math
        from hifuku.metric.branch_score import _shared_parts
        t1, t2, _ = _three_trees()
        A, B, C, rf, m = _shared_parts(t1, t2)
        w = 0.3
        d = _branch_score_dist_quality(t1, t2, w=w)[0]
        want = ((1 - w) * (1.0 - B / math.sqrt(A * C))
                + w * rf / (2 * m - 6))
        assert d * d == pytest.approx(want, rel=1e-8)

    def test_both_terms_lie_within_one(self):
        """w then interpolates two quantities on one scale, on any data set."""
        t1, t2, _ = _three_trees()
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            d = _branch_score_dist_quality(t1, t2, w=w)[0]
            assert 0.0 <= d <= 1.0

    def test_portable_under_branch_scaling(self):
        # Scaling all branch lengths by k scales A and C by k^2 and B by k^2, so
        # B / sqrt(A C) and the distance are invariant to a uniform branch-length
        # rescale (RF is topological, unchanged).
        tt = TaxonTable()
        a = _make_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt)
        b = _make_tree("((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);", tt)
        ak = _make_tree("((A:1.0,B:1.0):0.5,(C:1.0,D:1.0):0.5);", tt)   # 10x lengths
        bk = _make_tree("((A:1.0,C:1.0):0.5,(B:1.0,D:1.0):0.5);", tt)
        m = BranchScoreMetric(w=0.5)
        mk = BranchScoreMetric(w=0.5)
        assert m(a, b)[0] == pytest.approx(mk(ak, bk)[0], rel=1e-5)

    def test_default_weight(self):
        t1, t2, _ = _three_trees()
        assert BranchScoreMetric().w == METRIC_W
        assert BranchScoreMetric()(t1, t2)[0] == pytest.approx(
            _branch_score_dist_quality(t1, t2, w=METRIC_W)[0], rel=1e-8)

    def test_zero_weight_is_the_length_term_alone(self):
        t1, t2, _ = _three_trees()
        assert BranchScoreMetric(w=0.0)(t1, t2)[0] == pytest.approx(
            _branch_score_dist_quality(t1, t2, w=0.0)[0], rel=1e-8)

class TestRootInvariance:
    """The metric must not depend on the arbitrary root."""

    def test_metric_is_root_invariant(self):
        # Two rootings of ONE unrooted 4-taxon tree with identical unrooted branch
        # lengths (A,B,C,D pendants 0.1, internal edge 0.2).  Rooting on the
        # internal edge splits it 0.1+0.1; rooting on A's pendant splits it
        # 0.05+0.05.  A correct unrooted metric gives distance 0 either way.
        tt = TaxonTable()
        r_internal = _make_tree("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);", tt)
        r_pendant = _make_tree("(A:0.05,(B:0.1,(C:0.1,D:0.1):0.2):0.05);", tt)
        d_len = _branch_score_dist_quality(r_internal, r_pendant, w=0.0)[0]
        d_gen = _branch_score_dist_quality(r_internal, r_pendant, w=0.5)[0]
        assert d_len == pytest.approx(0.0, abs=1e-4)   # length root-invariance
        assert d_gen == pytest.approx(0.0, abs=1e-4)   # topology root-invariance (RF=0)
