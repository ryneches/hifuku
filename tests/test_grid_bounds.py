"""The niche grid follows the metric rather than the memory.

Two bounds fix the grid, and both are derived rather than chosen.

From below, the resolution.  One nearest-neighbor interchange replaces a single
split, so the Robinson-Foulds count against a fixed anchor changes by exactly
-2, 0 or +2, and the topology term of the metric moves in quanta of
``w / (m - 3)``.  Carried through the distance and the barycentric solve, one
topological move steps ``w / (2 d h (m - 3))`` across the chart.  A cell wider
than that is a cell the survey cannot leave.

From above, the domain.  Branch lengths are non-negative, so the length term
``1 - B / sqrt(A C)`` lies in [0, 1], and the Robinson-Foulds count is at most
``2(m - 3)``, which is what the topology term divides by, so that term is at
most 1.  Every distance is therefore at most 1 for every ``w``, and every tree
lies within 1 of all three anchors.

Derived and asserted in
``docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py`` and
``docs/theory/algebra/kuhner1994-robinson1981-chart-domain-bound.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.anchor_triangle import (AnchorTriangle, chart_altitudes,
                                    chart_window, grid_extent, resonant_cell)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

# Three anchors over eight taxa, and a rider that is none of them.
NWK_A1 = ("(((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6):0.7,"
          "((E:0.11,F:0.12):0.13,(G:0.14,H:0.15):0.16):0.17)")
NWK_A2 = ("(((A:0.2,C:0.1):0.3,(B:0.5,D:0.4):0.6):0.7,"
          "((E:0.21,G:0.22):0.13,(F:0.24,H:0.25):0.16):0.17)")
NWK_A3 = ("(((A:0.3,E:0.1):0.3,(B:0.5,F:0.4):0.6):0.7,"
          "((C:0.31,G:0.32):0.13,(D:0.34,H:0.35):0.16):0.17)")
NWK_RIDER = ("(((A:0.15,D:0.25):0.3,(B:0.45,C:0.35):0.6):0.7,"
             "((E:0.16,H:0.17):0.13,(F:0.18,G:0.19):0.16):0.17)")


@pytest.fixture
def chart():
    tt = TaxonTable()
    trees = [read_tree(n, tt, from_string=True)
             for n in (NWK_A1, NWK_A2, NWK_A3, NWK_RIDER)]
    tri = AnchorTriangle.from_anchors(*trees[:3])
    return tri, trees[3], tt


class TestTheDomainIsBounded:
    """Every tree lies within 1 of every anchor."""

    def test_the_window_is_centered_on_one_half(self, chart):
        """A tidy consequence: the midpoint does not depend on the triangle.

        The bounds are ``1 - R/h`` and ``R/h``, whose midpoint is one half
        whatever the anchors are, because the three coordinates sum to one.
        """
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        assert (lo + hi) / 2.0 == pytest.approx(0.5)

    def test_the_window_follows_the_altitude(self, chart):
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        h = float(np.min(chart_altitudes(tri)))
        assert hi == pytest.approx(1.0 / h)
        assert lo == pytest.approx(1.0 - 1.0 / h)

    def test_a_stated_reach_widens_the_window(self, chart):
        """Legacy replays size their allocation from the reach sqrt(2 - w)."""
        tri, _rider, _tt = chart
        w = tri.tree_metric.w
        h = float(np.min(chart_altitudes(tri)))
        lo, hi = chart_window(tri, math.sqrt(2.0 - w))
        assert hi == pytest.approx(math.sqrt(2.0 - w) / h)
        assert lo == pytest.approx(1.0 - math.sqrt(2.0 - w) / h)

    def test_no_pair_of_trees_is_further_apart_than_one(self, chart):
        """The reach the window is built on holds for every pair at hand."""
        tri, rider, _tt = chart
        trees = (tri.r1, tri.r2, tri.r3, rider)
        for i, a in enumerate(trees):
            for b in trees[i + 1:]:
                d, _quality = tri.tree_metric(a, b)
                assert d <= 1.0

    def test_a_wider_triangle_reaches_fewer_chart_units(self, chart):
        """Anchors further apart make one chart unit cover more of the metric."""
        tri, _rider, _tt = chart
        wide = AnchorTriangle(P1=tri.P1 * 2, P2=tri.P2 * 2, P3=tri.P3 * 2,
                              r1=tri.r1, r2=tri.r2, r3=tri.r3,
                              dist=tri.dist, qual=tri.qual, metric=tri.metric)
        assert chart_window(wide)[1] < chart_window(tri)[1]

    def test_the_window_holds_the_anchors(self, chart):
        """Each anchor sits at a vertex, so the window has to contain 0 and 1."""
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        assert lo <= 0.0 and hi >= 1.0


class TestTheExtentCoversTheWindow:
    """The lattice is anchored at the origin, which the window is not centered on."""

    def test_it_reaches_both_ends(self, chart):
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        extent = grid_extent(tri, origin=0.0)
        assert -extent <= lo and extent >= hi

    def test_it_is_the_further_end(self, chart):
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        assert grid_extent(tri, 0.0) == pytest.approx(max(abs(hi), abs(lo)))

    def test_centering_the_lattice_would_cost_less(self, chart):
        """Anchoring at zero buys an interpretable lattice with spare cells.

        Niche ``(0, 0)`` then starts at an anchor vertex.  Centering on the
        window instead would need a smaller extent, which is the price.
        """
        tri, _rider, _tt = chart
        lo, hi = chart_window(tri)
        centered = grid_extent(tri, origin=(lo + hi) / 2.0)
        assert centered < grid_extent(tri, origin=0.0)


class TestTheCellFollowsTheQuantum:

    def test_the_cell_is_the_step_of_one_topological_move(self, chart):
        tri, rider, tt = chart
        cell = resonant_cell(tri, rider, tt)
        w = tri.tree_metric.w
        # The finest of the three: the largest product of distance, altitude
        # and shared splits gives the smallest quantum.
        alts = chart_altitudes(tri)
        worst = 0.0
        for anchor, h in zip((tri.r1, tri.r2, tri.r3), alts):
            d, _q = tri.tree_metric(rider, anchor)
            m = type(tri.tree_metric).shared_taxa(rider, anchor)
            worst = max(worst, 2.0 * d * h * (m - 3))
        assert cell == pytest.approx(w / worst)

    def test_a_larger_tree_asks_for_a_finer_cell(self, chart):
        """The quantum falls as one over the taxon count, so the cell must too."""
        tri, rider, tt = chart
        cell = resonant_cell(tri, rider, tt)
        # The same geometry read at ten times the taxon count.
        wider = resonant_cell(tri, rider, tt, taxa_override=80)
        assert wider < cell
        assert wider == pytest.approx(cell * (8 - 3) / (80 - 3), rel=0.05)

    def test_the_resonance_scales_the_cell(self, chart):
        """Below one the survey resolves more finely and moves more slowly."""
        tri, rider, tt = chart
        one = resonant_cell(tri, rider, tt, resonance=1.0)
        half = resonant_cell(tri, rider, tt, resonance=0.5)
        assert half == pytest.approx(one * 0.5)

    def test_the_cell_is_positive_and_finite(self, chart):
        tri, rider, tt = chart
        cell = resonant_cell(tri, rider, tt)
        assert cell > 0.0 and math.isfinite(cell)


class TestTheTwoBoundsTogether:

    def test_the_grid_is_finite_and_square(self, chart):
        tri, rider, tt = chart
        extent = grid_extent(tri)
        cell = resonant_cell(tri, rider, tt)
        n_side = 2 * round(extent / cell)
        assert n_side > 0
        assert math.isfinite(n_side)

    def test_the_window_does_not_move_with_the_cell(self, chart):
        """The reachable interval is a property of the chart alone."""
        tri, rider, tt = chart
        before = chart_window(tri)
        _cell = resonant_cell(tri, rider, tt, resonance=0.1)
        assert chart_window(tri) == before
