"""elevation_map: per-cell logL quantile, bias independence, and masking."""
from types import SimpleNamespace

import numpy as np

from hifuku.analysis2d import elevation_map


def _surface(lam1, lam2, logL, h=0.05, delta_T=10.0):
    return SimpleNamespace(
        lambda1=np.asarray(lam1, dtype=np.float64),
        lambda2=np.asarray(lam2, dtype=np.float64),
        logL=np.asarray(logL, dtype=np.float64),
        h=float(h),
        delta_T=float(delta_T),
    )


def test_cell_elevation_matches_direct_quantile():
    rng = np.random.default_rng(0)
    lam1 = np.concatenate([np.full(200, 0.1), np.full(200, 0.8)])
    lam2 = np.concatenate([np.full(200, 0.1), np.full(200, 0.8)])
    logL = np.concatenate([rng.normal(-100, 5, 200), rng.normal(-50, 5, 200)])
    elev = elevation_map(_surface(lam1, lam2, logL), n_grid=8, quantile=0.9)
    vals = np.sort(elev.compressed())
    assert elev.count() == 2
    assert np.isclose(vals[0], np.quantile(logL[:200], 0.9), atol=1e-9)
    assert np.isclose(vals[-1], np.quantile(logL[200:], 0.9), atol=1e-9)


def test_independent_of_delta_T():
    lam1 = np.linspace(0.0, 1.0, 100)
    lam2 = np.linspace(0.0, 1.0, 100)
    logL = np.linspace(-100.0, -50.0, 100)
    a = elevation_map(_surface(lam1, lam2, logL, delta_T=5.0), n_grid=8)
    b = elevation_map(_surface(lam1, lam2, logL, delta_T=500.0), n_grid=8)
    assert np.array_equal(a.mask, b.mask)
    assert np.allclose(a.compressed(), b.compressed())


def test_empty_cells_masked():
    elev = elevation_map(_surface([0.5], [0.5], [-42.0], h=0.1), n_grid=8)
    assert elev.count() == 1
    assert np.isclose(elev.compressed()[0], -42.0)


def test_threshold_masks_low_cells():
    elev = elevation_map(
        _surface([0.1, 0.9], [0.1, 0.9], [-100.0, -50.0]), n_grid=8, threshold=-70.0
    )
    assert elev.count() == 1
    assert np.isclose(elev.compressed()[0], -50.0)


def test_datum_offset_subtracts():
    surf = _surface([0.1, 0.9], [0.1, 0.9], [-100.0, -50.0])
    raw = elevation_map(surf, n_grid=8)
    shifted = elevation_map(surf, n_grid=8, datum=float(np.max([-100.0, -50.0])))
    assert np.allclose(shifted.compressed(), raw.compressed() - (-50.0))
