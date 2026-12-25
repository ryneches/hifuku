"""The niche of a chart point depends on the point, the origin and the cell.

The host bins a point as ``floor((lambda - origin) / cell)``.  The device holds
the niche map as a dense allocation that runs ``n_off`` cells either side of
the origin, and it must give every point the same key the host gives it.  The
size of the allocation is a memory bound: it decides which points the device can
hold, never which niche a point is in.

The points tested lie on and beside cell edges, where a division rounds one way
or the other.  A device that bins against the lower edge of its allocation,
``floor((lambda - grid_lo) / cell)`` with ``grid_lo = origin - n_off * cell``,
rounds those points differently as ``n_off`` changes, so one point can move to
the neighboring niche when the extent does.

CUDA required; skipped otherwise.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

pytestmark = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.archive import EliteArchive

CELL = 0.1
ORIGINS = (0.0, 0.37)
EXTENTS = (6.0, 11.0, 37.3)
EDGES = 50


def _edge_points(origin):
    """Every cell edge within ``EDGES`` cells of the origin, and its neighbors."""
    pts = []
    for j in range(-EDGES, EDGES + 1):
        x = origin + j * CELL
        pts += [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]
    return np.array(pts, dtype=np.float64)


def _host_keys(lams, origin):
    host = SimpleNamespace(origin=origin, cell=CELL)
    return [EliteArchive.niche_of(host, x, x)[0] for x in lams]


_KERNEL = None


def _bin_kernel():
    """A kernel that bins each point with the device function the survey uses."""
    global _KERNEL
    if _KERNEL is None:
        from hifuku.gpu_walk import niche_of_device

        @cuda.jit
        def kernel(lams, bin_origin, bin_offset, cell, n_grid, sink, out):
            k = cuda.grid(1)
            if k < lams.size:
                out[k] = niche_of_device(lams[k], lams[k], bin_origin,
                                         bin_offset, cell, n_grid, sink)
        _KERNEL = kernel
    return _KERNEL


def _device_keys(lams, origin, extent):
    from hifuku.walk_state import bin_frame, device_grid
    n_off, n_side, _grid_lo, sink = device_grid(CELL, origin, extent)
    bin_origin, bin_offset = bin_frame(origin, n_off)
    d_lams = cuda.to_device(lams)
    d_out = cuda.device_array(lams.size, dtype=np.int32)
    _bin_kernel()[(lams.size + 127) // 128, 128](
        d_lams, np.float64(bin_origin), np.int32(bin_offset), np.float64(CELL),
        np.int32(n_side), np.int32(sink), d_out)
    flat = d_out.copy_to_host()
    assert (flat != sink).all(), "every test point lies inside the allocation"
    return [int(f) // n_side - n_off for f in flat]


@pytest.mark.parametrize("origin", ORIGINS)
@pytest.mark.parametrize("extent", EXTENTS)
def test_the_device_key_is_the_host_key_whatever_the_extent(origin, extent):
    lams = _edge_points(origin)
    assert _device_keys(lams, origin, extent) == _host_keys(lams, origin)


@pytest.mark.parametrize("origin", ORIGINS)
def test_the_edge_points_move_when_binned_against_the_allocation_edge(origin):
    """The edge points are cases where binning against the allocation's edge
    gives a different key under a different extent, so the test above cannot
    pass by testing nothing."""
    from hifuku.walk_state import device_grid
    lams = _edge_points(origin)
    keys = []
    for extent in EXTENTS:
        n_off, _n_side, grid_lo, _sink = device_grid(CELL, origin, extent)
        keys.append([int(np.floor((x - grid_lo) / CELL)) - n_off
                     for x in lams])
    assert any(k != keys[0] for k in keys[1:])


def test_a_device_survey_finds_the_same_niches_under_two_extents():
    """Two device surveys that differ only in the extent fill the same niches
    with the same elites.

    Equal niche sets hold at any length.  A gate of 40 log-likelihood units
    lets 4096 variations fill 13 niches, over i from 1 to 8 and j from -2 to
    5, under both extents (measured on an NVIDIA GB10).  The count assertion
    says how much of the grid the comparison covers.  A gate of 15 leaves only
    four niches at any length.
    """
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.gpu_walk import run_archive_gpu
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable

    from tests.fixture_inputs import SYNTHETIC_2D as synth
    tt = TaxonTable()
    alns = {g: load_alignment(str(synth / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    runs = [run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                            cell=0.125, seed=3, n_iters=4096,
                            logl_margin=40.0, halt=False, extent=extent)
            for extent in (4.0, 9.0)]
    a, b = (r.archive for r in runs)
    assert len(a.elites) >= 10
    assert set(a.elites) == set(b.elites)
    assert all(a.elites[k].logL == b.elites[k].logL for k in a.elites)
