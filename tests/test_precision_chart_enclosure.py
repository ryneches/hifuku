"""Two readings of the chart quality and of the chart misfit stay within their bounds.

:func:`hifuku.precision.chart_quality_error` and
:func:`hifuku.precision.quartet_misfit_error` enclose every float64 reading of
the triangle quality Q and of the misfit of ``hifuku.charts._chart_misfit``
whose distances lie within given bounds of the distances of a first reading.
The tests evaluate the program of the package at distances moved within the
bounds and check that each value is within the bound of the first one.

Derived in docs/theory/algebra/higham2002accuracy-chart-quality-misfit-enclosure.py.
"""
from __future__ import annotations

import itertools
import math
import types

import numpy as np
import pytest

from hifuku.anchor_triangle import (barycentric_from_squared, embed_anchor_triangle,
                                    triangle_quality, triple_quality)
from hifuku.precision import (chart_quality_error, quartet_distance_error,
                              quartet_misfit_error)


def _misfit(anchor, gene) -> float:
    """The misfit of ``hifuku.charts._chart_misfit`` from the three anchor
    distances d12, d13, d23 and the three distances of a gene to the anchors."""
    try:
        P1, P2, P3 = embed_anchor_triangle(*anchor)
    except ValueError:
        return float("nan")
    triangle = types.SimpleNamespace(P1=P1, P2=P2, P3=P3)
    try:
        _lam, z = barycentric_from_squared(*(s * s for s in gene), triangle)
    except np.linalg.LinAlgError:
        return float("nan")
    _q, lam_min, lam_max = triangle_quality(P1, P2, P3)
    anisotropy = math.sqrt(max(lam_max, 0.0)) - math.sqrt(max(lam_min, 0.0))
    return float(math.hypot(abs(float(z)), anisotropy))


def _quality(d) -> float:
    D = np.array([[0.0, d[0], d[1]], [d[0], 0.0, d[2]], [d[1], d[2], 0.0]])
    return triple_quality(D, 0, 1, 2)


def _points(rng, spread=1.0):
    """Four points in three dimensions: the six distances of a chart and a gene."""
    X = rng.normal(size=(4, 3)) * spread
    d = lambda i, j: float(np.linalg.norm(X[i] - X[j]))  # noqa: E731
    return [d(1, 2), d(1, 3), d(2, 3)], [d(0, 1), d(0, 2), d(0, 3)]


def _moved(values, bounds, rng):
    """The values moved within their bounds, to random corners and points."""
    out = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        out.append([v + s * b for v, s, b in zip(values, signs, bounds)])
    for _ in range(64):
        out.append([v + b * rng.uniform(-1.0, 1.0) for v, b in zip(values, bounds)])
    return out


@pytest.mark.parametrize("seed", range(6))
def test_the_quality_of_moved_distances_is_within_the_bound(seed):
    rng = np.random.default_rng(seed)
    anchor, _gene = _points(rng)
    bounds = [1e-9 * d for d in anchor]
    q = _quality(anchor)
    bound = chart_quality_error(q, anchor, bounds)
    assert 0.0 < bound < 1e-6
    for moved in _moved(anchor, bounds, rng):
        assert abs(_quality(moved) - q) <= bound


def test_the_quality_bound_holds_its_rounding_at_zero_width():
    anchor = [1.0, 0.8, 0.7]
    q = _quality(anchor)
    bound = chart_quality_error(q, anchor, [0.0, 0.0, 0.0])
    assert 0.0 < bound < 1e-13


def test_the_quality_bound_refuses_a_box_that_both_embeds_and_does_not():
    anchor = [1.0, 0.5, 0.5 + 1e-14]
    with pytest.raises(ValueError, match="both ways"):
        chart_quality_error(_quality(anchor), anchor, [1e-12] * 3)


def test_the_quality_bound_is_zero_when_no_reading_embeds():
    anchor = [1.0, 0.2, 0.2]
    assert math.isnan(_quality(anchor))
    assert chart_quality_error(float("nan"), anchor, [1e-9] * 3) == 0.0


def test_the_quality_bound_refuses_a_value_that_the_program_does_not_give():
    anchor = [1.0, 0.8, 0.7]
    with pytest.raises(ValueError, match="outside"):
        chart_quality_error(_quality(anchor) * (1.0 + 1e-6), anchor, [0.0] * 3)


#: Seeds whose anchor triangle has a quality above 0.1.  A chart search keeps
#: no thinner triangle, so the misfit bound is tested on these alone.
_SEEDS_ABOVE_QUALITY_FLOOR = (102, 103, 106, 107)


@pytest.mark.parametrize("seed", _SEEDS_ABOVE_QUALITY_FLOOR)
def test_the_misfit_of_moved_distances_is_within_the_bound(seed):
    rng = np.random.default_rng(seed)
    anchor, gene = _points(rng)
    assert 0.1 < _quality(anchor)
    a_bounds = [1e-10 * d for d in anchor]
    g_bounds = [1e-10 * s for s in gene]
    m = _misfit(anchor, gene)
    bound = quartet_misfit_error(m, anchor, a_bounds, gene, g_bounds)
    assert 0.0 < bound < 1e-5 * m
    corners = _moved(anchor + gene, a_bounds + g_bounds, rng)
    for moved in corners:
        assert abs(_misfit(moved[:3], moved[3:]) - m) <= bound


def test_the_misfit_of_an_anchor_reads_the_triangle_alone():
    # A gene that is an anchor is at distance zero from it, and every reading
    # snaps it to the vertex: the misfit is the anisotropy of the triangle.
    anchor = [1.0, 0.9, 0.6]
    gene = [0.0, 1.0, 0.9]
    m = _misfit(anchor, gene)
    bound = quartet_misfit_error(m, anchor, [1e-12] * 3, gene, [0.0, 1e-12, 1e-12])
    assert 0.0 < bound < 1e-9
    rng = np.random.default_rng(3)
    for moved in _moved(anchor, [1e-12] * 3, rng):
        assert abs(_misfit(moved, gene) - m) <= bound


def test_the_misfit_bound_refuses_a_value_that_the_program_does_not_give():
    rng = np.random.default_rng(7)
    anchor, gene = _points(rng)
    m = _misfit(anchor, gene)
    with pytest.raises(ValueError, match="outside"):
        quartet_misfit_error(m * (1.0 + 1e-6), anchor, [0.0] * 3, gene, [0.0] * 3)


def test_a_distance_bound_with_a_scale_error_is_larger():
    plain = quartet_distance_error(2000, "float64", 0.3, 40)
    assert quartet_distance_error(2000, "float64", 0.3, 40, k_error=0.0) == plain
    assert quartet_distance_error(2000, "float64", 0.3, 40, k_error=1e-12) > plain
    with pytest.raises(ValueError, match="k_error"):
        quartet_distance_error(2000, "float64", 0.3, 40, k_error=1.0)
