"""Map-sanity smoke on the committed synthetic 2D-CV dataset.

The synthetic dataset in datasets/synthetic_2d/ is produced by
scripts/generate_test_dataset.py (a scaled-down copy of the 2D demo notebook).
This module loads it, runs a small CPU surface, and checks that the rendered
map reads sensibly: elevation tracks the log-likelihood, the shoreline is a real
coastline, the fidelity indicator is in range, and the convergence verdict from
the stored surface matches the map-fidelity criteria.

The shared check functions are reused by the real-data smoke in
test_smoke_realdata.py.
"""

from pathlib import Path

import numpy as np
import pytest

_SYNTH = Path(__file__).parent.parent / "datasets" / "synthetic_2d"


# ---------------------------------------------------------------------------
# Shared map-sanity checks (also used by the real-data smoke).

def assert_elevation_tracks_logL(surf, n_grid=20):
    from hifuku.analysis2d import elevation_map
    elev = elevation_map(surf, n_grid=n_grid)
    vals = elev.compressed()
    assert vals.size > 0
    assert np.all(np.isfinite(vals))
    # Elevation is a per-cell log-likelihood quantile, so it lies in the range.
    assert vals.min() >= float(surf.logL.min()) - 1e-6
    assert vals.max() <= float(surf.logL.max()) + 1e-6
    rng = float(surf.logL.max()) - float(surf.logL.min())
    assert vals.max() >= float(surf.logL.max()) - 0.2 * rng     # the top is near the summit


def assert_shoreline_is_coastline(surf, n_grid=20):
    from hifuku.analysis2d import elevation_map
    elev = elevation_map(surf, n_grid=n_grid)
    sampled = ~elev.mask
    data = elev.data[sampled]
    # A display waterline at the midpoint of the observed elevation range.
    waterline = 0.5 * (data.min() + data.max())
    land = int(np.count_nonzero(data >= waterline))
    sea = int(np.count_nonzero(data < waterline))
    assert land > 0 and sea > 0                                 # a genuine coastline


def assert_fidelity_in_range(surf, n_grid=20):
    from hifuku.analysis2d import z_fidelity_map
    fid = z_fidelity_map(surf, n_grid=n_grid)
    vals = fid.compressed()
    if vals.size:
        assert np.all((vals >= -1e-9) & (vals <= 1.0 + 1e-9))


def assert_convergence_verdict(surf):
    from hifuku.convergence2d import map_fidelity
    out = map_fidelity(surf)
    assert isinstance(out["converged"], bool)
    interior, footprint = out["interior"], out["footprint"]
    assert np.isnan(interior) or (-1.0 <= interior <= 1.0)
    assert np.isnan(footprint) or (0.0 <= footprint <= 1.0)
    # The offline verdict matches the surface's in-loop convergence flag.
    assert out["converged"] == bool(surf.converged)


def check_all(surf):
    assert_elevation_tracks_logL(surf)
    assert_shoreline_is_coastline(surf)
    assert_fidelity_in_range(surf)
    assert_convergence_verdict(surf)


# ---------------------------------------------------------------------------
# Synthetic surface fixture (always runs; the dataset is committed).

@pytest.fixture(scope="module")
def synthetic_surfaces():
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle, validate_anchors
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69
    from hifuku.surface import run_surface
    from hifuku.taxa import TaxonTable

    tt = TaxonTable()
    alns = [load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt) for g in ("A", "B", "C")]
    model = jc69()
    anchors = [nj_tree(a, tt) for a in alns]
    r1, r2, r3 = anchors
    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                              dist=dist, qual=qual)
    surfaces, _ = run_surface(
        r1=r1, r2=r2, r3=r3, alignments=alns, models=[model] * 3,
        start_trees=anchors, triangle=triangle, taxon_table=tt,
        n_chains=4, n_rounds=12, steps_per_round=6, n_probe=20, n_max=32,
        seed=0, kT=1.0, delta_T=30.0, w=1.0, device="cpu",
    )
    return surfaces


class TestSyntheticMapSanity:
    def test_dataset_present(self):
        for g in ("A", "B", "C"):
            assert (_SYNTH / f"gene{g}.fasta").exists()

    def test_elevation_tracks_logL(self, synthetic_surfaces):
        for surf in synthetic_surfaces:
            assert_elevation_tracks_logL(surf)

    def test_shoreline_is_coastline(self, synthetic_surfaces):
        for surf in synthetic_surfaces:
            assert_shoreline_is_coastline(surf)

    def test_fidelity_in_range(self, synthetic_surfaces):
        for surf in synthetic_surfaces:
            assert_fidelity_in_range(surf)

    def test_convergence_verdict(self, synthetic_surfaces):
        for surf in synthetic_surfaces:
            assert_convergence_verdict(surf)
