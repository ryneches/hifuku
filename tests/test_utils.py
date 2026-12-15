"""Tests for the coordinate helpers in hifuku.utils.

The barycentric <-> Cartesian conversions must round-trip, broadcast over array
and Series inputs, and accept either an AnchorTriangle-like object or a raw
(3, 2) array.  The out-of-plane residual must recover a known perpendicular
lift.  The elite-archive extractors must produce aligned columns and a dataframe.
The affine and residual identities are proven symbolically in
docs/theory/algebra/barycentric_cartesian.py.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from hifuku.archive import Elite, EliteArchive
from hifuku.utils import (
    _shepard_weight,
    anchor_corners,
    barycentric_to_cartesian,
    cartesian_to_barycentric,
    density_radius,
    elite_arrays,
    elite_frame,
    out_of_plane_residual,
    shepard_grid,
    triangle_path,
    usable_mask,
    wendland_grid,
    wendland_weight,
)


def _grid(ext, n):
    xs = np.linspace(ext[0], ext[1], n)
    ys = np.linspace(ext[2], ext[3], n)
    return np.meshgrid(xs, ys)


class TestShepard:
    def test_weight_compact_support(self):
        r = 0.3
        w = _shepard_weight(np.array([0.05, r / 3, 0.2, r, 0.5]), r)
        assert w[-1] == 0.0                        # beyond r
        assert np.isclose(w[1], 3.0 / r)           # s(r/3) = 3/r
        assert np.all(w[:2] > 0)

    def test_density_radius_formula(self):
        r = density_radius(7, 1.0)                  # 7 points over unit area
        assert np.isclose(np.pi * r * r, 1.0)       # pi r^2 = 7 A / N

    def test_single_value_is_constant(self):
        X, Y = _grid((0, 1, 0, 1), 16)
        Z = shepard_grid([[0.5, 0.5]], [-42.0], X, Y, radius=0.3)
        assert np.allclose(Z.compressed(), -42.0)

    def test_interpolation_bounded(self):
        X, Y = _grid((0, 1, 0, 1), 24)
        Z = shepard_grid([[0.25, 0.25], [0.75, 0.75]], [-100.0, -50.0], X, Y, radius=0.4)
        u = Z.compressed()
        assert u.min() >= -100.0 - 1e-6 and u.max() <= -50.0 + 1e-6

    def test_blank_beyond_support(self):
        X, Y = _grid((0, 1, 0, 1), 16)
        Z = shepard_grid([[0.2, 0.2]], [-10.0], X, Y, radius=0.1)
        assert Z.mask[15, 15]                       # far corner blank
        assert Z.count() > 0

    def test_z_downweight_leans_to_faithful(self):
        X, Y = _grid((0, 1, 0, 1), 24)
        pts, vals, z = [[0.25, 0.5], [0.75, 0.5]], [-100.0, -50.0], [0.0, 0.5]
        plain = shepard_grid(pts, vals, X, Y, radius=0.5)
        weighted = shepard_grid(pts, vals, X, Y, radius=0.5, z=z, z_scale=0.1)
        assert weighted.mean() < plain.mean()       # pulled toward the low-z -100

    def test_empty_all_masked(self):
        X, Y = _grid((0, 1, 0, 1), 8)
        Z = shepard_grid(np.empty((0, 2)), np.empty(0), X, Y)
        assert Z.mask.all()


class TestWendland:
    def test_the_weight_is_wendlands_c2_function(self):
        r = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
        w = wendland_weight(r)
        assert np.allclose(w[:4], (1 - r[:4]) ** 4 * (4 * r[:4] + 1))
        assert w[0] == 1.0 and w[3] == 0.0 and w[4] == 0.0
        assert np.all(np.diff(w) <= 0)

    def test_the_surface_lies_between_the_values_and_smooths_them(self):
        X, Y = _grid((0, 1, 0, 1), 41)
        pts, vals = [[0.25, 0.5], [0.75, 0.5]], [-100.0, -50.0]
        Z = wendland_grid(pts, vals, X, Y, support=0.6)
        u = Z.compressed()
        assert u.min() >= -100.0 - 1e-9 and u.max() <= -50.0 + 1e-9
        # At the first point the second, within the support, pulls it up: a
        # smoother, not an interpolant.
        at_first = float(Z[20, 10])
        assert -100.0 < at_first < -75.0

    def test_a_single_value_is_constant(self):
        X, Y = _grid((0, 1, 0, 1), 16)
        Z = wendland_grid([[0.5, 0.5]], [-42.0], X, Y, support=0.3)
        assert np.allclose(Z.compressed(), -42.0)

    def test_blank_where_no_sample_lies_within_the_support(self):
        X, Y = _grid((0, 1, 0, 1), 16)
        Z = wendland_grid([[0.2, 0.2]], [-10.0], X, Y, support=0.1)
        assert Z.mask[15, 15] and Z.count() > 0

    def test_the_archive_surface_offers_both_methods(self, tmp_path):
        from hifuku.archive import Elite, EliteArchive
        arch = EliteArchive(cell=0.1, origin=0.0)
        for k, (i, j) in enumerate([(1, 1), (2, 1), (1, 2), (3, 3)]):
            arch.place((i, j), Elite(logL=-100.0 + k, tree=None, z=0.0,
                                     lam=(0.1 * i + 0.03, 0.1 * j + 0.07)))
        _, _, smooth = arch.surface(n=12, method="wendland")
        _, _, exact = arch.surface(n=12, method="shepard")
        assert smooth.count() > 0 and exact.count() > 0
        with pytest.raises(ValueError, match="method"):
            arch.surface(method="nearest")

# A scalene, non-right anchor triangle (rows r1, r2, r3).
_PTS = np.array([[0.0, 0.0], [2.0, 0.0], [0.5, 1.5]])
_TRI = types.SimpleNamespace(P1=_PTS[0], P2=_PTS[1], P3=_PTS[2])


class TestConversions:
    def test_forward_corners_map_to_anchors(self):
        for (l1, l2), p in [((1, 0), _PTS[0]), ((0, 1), _PTS[1]), ((0, 0), _PTS[2])]:
            x, y = barycentric_to_cartesian(l1, l2, _TRI)
            assert np.allclose([float(x), float(y)], p)

    def test_roundtrip_identity(self):
        rng = np.random.default_rng(0)
        l1 = rng.uniform(-0.5, 1.5, 500)
        l2 = rng.uniform(-0.5, 1.5, 500)
        x, y = barycentric_to_cartesian(l1, l2, _TRI)
        b1, b2 = cartesian_to_barycentric(x, y, _TRI)
        assert np.allclose(b1, l1)
        assert np.allclose(b2, l2)

    def test_vectorized_shape_and_broadcast(self):
        l1 = np.linspace(0, 1, 6).reshape(2, 3)
        x, y = barycentric_to_cartesian(l1, 0.25, _TRI)
        assert x.shape == (2, 3) and y.shape == (2, 3)

    def test_accepts_raw_point_array(self):
        x1, y1 = barycentric_to_cartesian(0.3, 0.4, _TRI)
        x2, y2 = barycentric_to_cartesian(0.3, 0.4, _PTS)
        assert np.allclose([x1, y1], [x2, y2])

    def test_pandas_series_input(self):
        import pandas as pd
        s1 = pd.Series([0.2, 0.5, 1.0])
        s2 = pd.Series([0.1, 0.3, 0.0])
        x, y = barycentric_to_cartesian(s1, s2, _TRI)
        xe, ye = barycentric_to_cartesian(s1.to_numpy(), s2.to_numpy(), _TRI)
        assert np.allclose(x, xe) and np.allclose(y, ye)

    def test_bad_anchor_shape_raises(self):
        with pytest.raises(ValueError):
            barycentric_to_cartesian(0.3, 0.3, np.zeros((2, 2)))


class TestResidual:
    def test_recovers_perpendicular_lift(self):
        # In-plane point plus a known out-of-plane height h.
        rng = np.random.default_rng(1)
        xq = rng.uniform(0, 2, 200)
        yq = rng.uniform(0, 1.5, 200)
        h = rng.uniform(0, 0.4, 200)
        s = []
        for p in _PTS:
            s.append(np.sqrt((xq - p[0]) ** 2 + (yq - p[1]) ** 2 + h ** 2))
        z = out_of_plane_residual(s[0], s[1], s[2], _TRI)
        assert np.allclose(z, h, atol=1e-9)

    def test_planar_point_has_zero_residual(self):
        s = [np.hypot(0.7 - p[0], 0.6 - p[1]) for p in _PTS]
        z = out_of_plane_residual(s[0], s[1], s[2], _TRI)
        assert float(z) < 1e-9


class TestOverlays:
    def test_anchor_corners_cartesian_and_barycentric(self):
        assert np.allclose(anchor_corners(_TRI, "cartesian"), _PTS)
        assert np.allclose(anchor_corners(_TRI, "barycentric"),
                           [[1, 0], [0, 1], [0, 0]])

    def test_triangle_path_is_closed_loop(self):
        x, y = triangle_path(_TRI, "cartesian")
        assert x.shape == (4,) and y.shape == (4,)
        assert x[0] == x[-1] and y[0] == y[-1]

    def test_bad_space_raises(self):
        with pytest.raises(ValueError):
            anchor_corners(_TRI, "polar")


class TestUsableMask:
    def test_absolute_floor(self):
        m = usable_mask(np.array([-100.0, -90.0, -80.0, -70.0]), logl_floor=-85.0)
        assert list(m) == [False, False, True, True]

    def test_relative_margin(self):
        m = usable_mask(np.array([-100.0, -90.0, -80.0, -70.0]), logl_margin=15.0)
        assert list(m) == [False, False, True, True]   # best -70, floor -85

    def test_z_ceiling(self):
        m = usable_mask(np.zeros(3), np.array([0.1, 0.5, 0.9]), z_max=0.6)
        assert list(m) == [True, True, False]

    def test_z_max_requires_z(self):
        with pytest.raises(ValueError):
            usable_mask(np.zeros(3), z_max=0.5)

    def test_combined_on_series(self):
        import pandas as pd
        df = pd.DataFrame({"logL": [-100.0, -80.0, -72.0, -70.0],
                           "z": [0.1, 0.2, 0.9, 0.1]})
        m = usable_mask(df["logL"], df["z"], logl_margin=15.0, z_max=0.5)
        assert list(m) == [False, True, False, True]


class TestEliteExtractors:
    def _archive(self):
        a = EliteArchive(cell=0.25, origin=-0.5)
        a.place((1, 2), Elite(logL=-100.0, tree=object(), z=0.1))
        a.place((5, 5), Elite(logL=-90.0, tree=object(), z=0.0))
        a.place((7, 0), Elite(logL=-110.0, tree=object(), z=0.3))
        return a

    def test_elite_arrays_columns_and_alignment(self):
        a = self._archive()
        cols = elite_arrays(a, anchors=_TRI)
        assert set(cols) >= {"niche_i", "niche_j", "lam1", "lam2", "lam3",
                             "logL", "z", "x", "y"}
        assert len(cols["logL"]) == a.n_filled == 3
        # niche center matches the grid, and lam3 closes to one.
        assert np.allclose(cols["lam1"] + cols["lam2"] + cols["lam3"], 1.0)
        assert np.allclose(cols["lam1"][0], a.origin + (1 + 0.5) * a.cell)
        # x, y are the Cartesian image of lam1, lam2.
        xe, ye = barycentric_to_cartesian(cols["lam1"], cols["lam2"], _TRI)
        assert np.allclose(cols["x"], xe) and np.allclose(cols["y"], ye)

    def test_elite_arrays_no_anchors_omits_xy(self):
        cols = elite_arrays(self._archive())
        assert "x" not in cols and "y" not in cols

    def test_elite_frame_pandas(self):
        import pandas as pd
        df = elite_frame(self._archive(), anchors=_TRI, backend="pandas")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert {"lam1", "lam2", "logL", "z", "x", "y"} <= set(df.columns)

    def test_elite_frame_polars(self):
        import polars as pl
        df = elite_frame(self._archive(), anchors=_TRI, backend="polars")
        assert isinstance(df, pl.DataFrame)
        assert df.height == 3

    def test_elite_frame_bad_backend_raises(self):
        with pytest.raises(ValueError):
            elite_frame(self._archive(), backend="dask")
