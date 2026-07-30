"""Tests for the offline Shepard render of an elite archive (Phase C)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hifuku.archive import Elite, EliteArchive
from hifuku.archive_render import (
    _shepard_weight,
    render_elevation,
    support_radius,
)


def _archive(pairs, cell=0.125, origin=0.0):
    a = EliteArchive(cell=cell, origin=origin)
    for (i, j), logL, z in pairs:
        a.place((i, j), Elite(logL, object(), z))
    return a


# ---------------------------------------------------------------------------
# Weight and radius

class TestWeightAndRadius:
    def test_weight_compact_support(self):
        r = 0.3
        d = np.array([0.05, r / 3, 0.2, r, 0.5])
        w = _shepard_weight(d, r)
        assert w[-1] == 0.0                  # beyond r
        assert np.isclose(w[1], 3.0 / r)     # s(r/3) = 3/r
        assert np.all(w[:2] > 0)

    def test_support_radius_formula(self):
        xy = np.zeros((7, 2))                 # N = 7 over a unit square
        r = support_radius(xy, (0.0, 1.0, 0.0, 1.0))
        assert np.isclose(np.pi * r * r, 7.0 * 1.0 / 7.0)   # pi r^2 = 7 A / N


# ---------------------------------------------------------------------------
# Rendering

class TestRenderElevation:
    def test_shape_and_type(self):
        a = _archive([((4, 4), -42.0, 0.0)])
        img = render_elevation(a, n_pixels=16, radius=0.3)
        assert img.shape == (16, 16)
        assert isinstance(img, np.ma.MaskedArray)

    def test_single_elite_is_constant(self):
        # One elite: every supported pixel is the weighted average of one value.
        a = _archive([((4, 4), -42.0, 0.0)])
        img = render_elevation(a, n_pixels=16, radius=0.3)
        assert np.allclose(img.compressed(), -42.0)

    def test_interpolation_is_bounded(self):
        # Shepard is a weighted average, so values stay within the data range.
        a = _archive([((2, 2), -100.0, 0.0), ((5, 5), -50.0, 0.0)])
        img = render_elevation(a, n_pixels=24, radius=0.4)
        u = img.compressed()
        assert u.min() >= -100.0 - 1e-6
        assert u.max() <= -50.0 + 1e-6

    def test_blank_beyond_support(self):
        # A pixel farther than the radius from any elite is masked.
        a = _archive([((1, 1), -10.0, 0.0)])          # niche center ~ (0.19, 0.19)
        img = render_elevation(a, n_pixels=16, radius=0.1, extent=(0.0, 1.0, 0.0, 1.0))
        assert img.mask[15, 15]                        # far corner is blank
        assert img.count() > 0                         # but near the elite is painted

    def test_empty_archive_all_masked(self):
        a = EliteArchive(cell=0.125)
        img = render_elevation(a, n_pixels=8)
        assert img.mask.all()

    def test_z_downweighting_leans_to_faithful(self):
        # A high-z elite contributes less, so the render leans to the low-z one.
        a = _archive([((2, 4), -100.0, 0.0), ((6, 4), -50.0, 0.5)])
        plain = render_elevation(a, n_pixels=24, radius=0.5, z_scale=None)
        weighted = render_elevation(a, n_pixels=24, radius=0.5, z_scale=0.1)
        assert weighted.mean() < plain.mean()          # pulled toward the -100 elite


# ---------------------------------------------------------------------------
# Integration on a survey archive

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"


@pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(), reason="fixture absent")
def test_render_survey_archive():
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle, validate_anchors
    from hifuku.archive import run_archive
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable

    tt = TaxonTable()
    alns = [load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt) for g in ("A", "B", "C")]
    r1, r2, r3 = (nj_tree(a, tt) for a in alns)
    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    tri = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3, dist=dist, qual=qual)
    res = run_archive(
        r1=r1, r2=r2, r3=r3, alignment=alns[0], model=jc69(),
        start_trees=[r1], triangle=tri, taxon_table=tt,
        cell=0.125, n_iters=3000, seed=0,
    )
    img = render_elevation(res.archive, n_pixels=48)
    vals = [e.logL for e in res.archive.elites.values()]
    assert img.count() > 0                                  # something is painted
    assert np.all(np.isfinite(img.compressed()))
    assert img.min() >= min(vals) - 1e-6
    assert img.max() <= max(vals) + 1e-6
