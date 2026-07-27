"""z_fidelity_map: aliasing vs genuine roughness, and masking."""
from types import SimpleNamespace

import numpy as np

from hifuku.analysis2d import z_fidelity_map


def _surface(lam1, lam2, z, cid, n_chains, h=0.05):
    return SimpleNamespace(
        lambda1=np.asarray(lam1, dtype=np.float64),
        lambda2=np.asarray(lam2, dtype=np.float64),
        z_residual=np.asarray(z, dtype=np.float64),
        chain_id=np.asarray(cid, dtype=np.int64),
        n_chains=int(n_chains),
        h=float(h),
    )


def test_two_stacked_sheets_flag_aliasing():
    z = np.concatenate([np.full(10, 0.1), np.full(10, 0.5)])
    cid = np.concatenate([np.zeros(10, int), np.ones(10, int)])
    surf = _surface(np.full(20, 0.5), np.full(20, 0.5), z, cid, n_chains=2)
    fid = z_fidelity_map(surf, n_grid=8)
    assert fid.count() == 1
    assert np.isclose(fid.compressed()[0], 1.0, atol=1e-6)


def test_single_rough_sheet_is_real():
    z = np.tile([0.1, 0.5], 10)
    cid = np.zeros(20, int)
    surf = _surface(np.full(20, 0.5), np.full(20, 0.5), z, cid, n_chains=1)
    fid = z_fidelity_map(surf, n_grid=8)
    assert fid.count() == 1
    assert np.isclose(fid.compressed()[0], 0.0, atol=1e-6)


def test_flat_z_cell_masked():
    surf = _surface(
        np.full(5, 0.5), np.full(5, 0.5), np.full(5, 0.2), np.zeros(5, int), n_chains=1
    )
    fid = z_fidelity_map(surf, n_grid=8)
    assert fid.count() == 0


def test_sparse_cell_masked_by_min_samples():
    surf = _surface([0.5], [0.5], [0.2], [0], n_chains=1)
    fid = z_fidelity_map(surf, n_grid=8, min_samples=2)
    assert fid.count() == 0


def test_indicator_in_unit_interval():
    rng = np.random.default_rng(1)
    n = 500
    surf = _surface(
        rng.uniform(0.0, 1.0, n),
        rng.uniform(0.0, 1.0, n),
        rng.uniform(0.0, 0.4, n),
        rng.integers(0, 4, n),
        n_chains=4,
    )
    vals = z_fidelity_map(surf, n_grid=8).compressed()
    assert np.all(vals >= -1e-9)
    assert np.all(vals <= 1.0 + 1e-9)
