"""Whether the measured pairs fix the shape, or leave it free to flex.

The weighted embedding places points from the pairs that carry a distance. Those
pairs must do more than join every point to every other: they must hold the
configuration still. A square measured only along its four sides stays a square
in name only, because it folds into a rhombus without changing any measured
length, and the embedding then returns one of its shapes arbitrarily.

Laman's condition decides this for the plane. A graph on n points holds the shape
when it carries 2n-3 independent edges, where independence asks that no subgraph
on n' points carries more than 2n'-3 edges. The edge count alone does not decide
it: a rigid part with a spare edge and a loose part elsewhere reaches 2n-3 and
still flexes.

The condition decides the graph rather than one placement of it. Laman's example
3.1 shows a triangle whose three points lie on a line, which its three distances
do not hold still, and his theorem 6.5 says a graph meeting the condition holds
still for a general placement.

Ref: laman1970rigidity (theorem 5.6, theorem 6.5, example 3.1).
Ref: jacobs1997pebble (the pebble game of section 2.2).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from hifuku.charts import independent_edge_count, rigid_in_plane


def weights(n, edges):
    W = np.zeros((n, n))
    for i, j in edges:
        W[i, j] = W[j, i] = 1.0
    return W


class TestShapesWithKnownAnswers:

    def test_a_triangle_holds_its_shape(self):
        assert rigid_in_plane(weights(3, [(0, 1), (0, 2), (1, 2)]))

    def test_a_path_of_three_points_folds(self):
        assert not rigid_in_plane(weights(3, [(0, 1), (1, 2)]))

    def test_a_square_measured_only_on_its_sides_folds(self):
        """It becomes a rhombus without changing any measured length."""
        assert not rigid_in_plane(weights(4, [(0, 1), (1, 2), (2, 3), (3, 0)]))

    def test_a_square_with_one_diagonal_holds(self):
        assert rigid_in_plane(
            weights(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]))

    def test_a_fully_measured_set_of_four_holds(self):
        edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        assert rigid_in_plane(weights(4, edges))

    def test_two_triangles_joined_at_one_point_turn_about_it(self):
        edges = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]
        assert not rigid_in_plane(weights(5, edges))


class TestTheEdgeCountDoesNotDecideIt:

    def test_enough_edges_but_a_dangling_point(self):
        """Four points fully measured, and a fifth held by one distance.

        Five points need 2*5-3 = 7 edges and this graph has exactly 7, yet the
        fifth point swings on its single distance.
        """
        edges = [(i, j) for i in range(4) for j in range(i + 1, 4)] + [(0, 4)]
        W = weights(5, edges)
        assert int(W.sum() // 2) == 2 * 5 - 3
        assert not rigid_in_plane(W)

    def test_the_same_edge_budget_spent_well_does_hold(self):
        """Seven edges again, spread so that no point swings."""
        edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
        W = weights(5, edges)
        assert int(W.sum() // 2) == 2 * 5 - 3
        assert rigid_in_plane(W)


class TestTheCountOfIndependentEdges:

    def test_a_spare_edge_is_not_counted_twice(self):
        """Four points fully measured carry 6 distances but only 5 count."""
        edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        assert independent_edge_count(weights(4, edges)) == 2 * 4 - 3

    def test_it_never_exceeds_the_bound(self):
        rng = np.random.default_rng(0)
        for n in (4, 6, 9):
            for _ in range(20):
                W = (rng.random((n, n)) < 0.6).astype(float)
                W = np.triu(W, 1); W = W + W.T
                assert independent_edge_count(W) <= 2 * n - 3

    def test_a_disconnected_graph_is_not_rigid(self):
        edges = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
        assert not rigid_in_plane(weights(6, edges))


class TestWhatAChartSetHolds:
    """A chart is a triangle and measures its own three anchor pairs. A set of
    charts stitches into one frame only when the pairs they measure hold every
    anchor still."""

    def table(self, triples):
        from hifuku.charts import ChartTable
        n = 6
        rng = np.random.default_rng(0)
        points = rng.normal(size=(n, 2))
        D = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
        return ChartTable(labels=[f"g{i}" for i in range(n)],
                          D=D, B=np.ones((n, n)),
                          triples=np.array(triples, dtype=int),
                          Q=np.ones(len(triples)),
                          genes=[f"g{i}" for i in range(n)],
                          fit=np.zeros((n, len(triples))))

    def test_covered_pairs_names_the_three_pairs_of_each_chart(self):
        t = self.table([(0, 1, 2)])
        W = t.covered_pairs([0])
        assert int(W.sum() // 2) == 3
        assert W[0, 1] and W[0, 2] and W[1, 2]

    def test_two_charts_sharing_an_edge_hold_their_four_anchors(self):
        """Six anchors, but only the four these charts name are constrained."""
        t = self.table([(0, 1, 2), (1, 2, 3)])
        W = t.covered_pairs([0, 1])[:4, :4]
        from hifuku.charts import rigid_in_plane
        assert rigid_in_plane(W)

    def test_two_charts_meeting_at_one_anchor_turn_about_it(self):
        t = self.table([(0, 1, 2), (2, 3, 4)])
        assert not t.frame_holds([0, 1])

    def test_a_set_that_leaves_an_anchor_unnamed_does_not_hold(self):
        """Anchor 5 appears in no chart, so nothing says where it sits."""
        t = self.table([(0, 1, 2), (1, 2, 3), (2, 3, 4)])
        assert not t.frame_holds([0, 1, 2])

    def test_selection_warns_when_the_frame_it_returns_does_not_hold(self):
        """A caller who stitches charts has to be told the frame is loose.

        ``select`` returns the charts it chose whether or not they hold the
        anchors, because a caller reading each chart on its own needs no frame.
        The warning is what tells a caller who stitches them that some anchors
        sit where the starting configuration put them.

        It carries its own category so that such a caller can quiet it without
        silencing every other ``RuntimeWarning``.  The suite's configuration
        ignores it, because several fixtures trip it incidentally;
        ``pytest.warns`` names it here and so sees it regardless.
        """
        from hifuku.charts import LooseAnchorFrameWarning

        t = self.table([(0, 1, 2), (2, 3, 4)])
        with pytest.warns(LooseAnchorFrameWarning, match="free to turn"):
            chosen = t.select()
        assert not t.frame_holds(chosen)

    def test_selection_is_quiet_when_the_frame_holds(self):
        """The warning reports a real condition, so a held frame raises none."""
        from hifuku.charts import LooseAnchorFrameWarning

        t = self.table([(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)])
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            chosen = t.select()
        if t.frame_holds(chosen):
            assert [w for w in seen
                    if issubclass(w.category, LooseAnchorFrameWarning)] == []


class TestSmallInputs:

    def test_two_points_with_a_distance_hold(self):
        assert rigid_in_plane(weights(2, [(0, 1)]))

    def test_two_points_without_a_distance_do_not(self):
        assert not rigid_in_plane(weights(2, []))

    def test_one_point_holds(self):
        assert rigid_in_plane(np.zeros((1, 1)))
