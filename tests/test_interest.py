"""Tests for the interest-state features and adaptive elevation bands."""

import numpy as np
import pytest

from hifuku.constants import (
    INTEREST_BAND_RAMP_CAP,
    INTEREST_N_BANDS_MAX,
    INTEREST_N_BANDS_MIN,
)
from hifuku.interest import ElevationBands, InterestState


# ---------------------------------------------------------------------------
# TestElevationBands

class TestElevationBands:
    def test_warm_start_seeds_global_spread(self):
        probe = np.array([-10.0, -8.0, -6.0, -4.0, -2.0])
        bands = ElevationBands(warm_logL=probe)
        assert bands.global_std == pytest.approx(np.std(probe))

    def test_cold_start_no_spread(self):
        bands = ElevationBands()
        assert bands.global_std == 0.0
        # With no structure the band count stays at the minimum.
        bands.recompute(walker_logL=[1.0, 1.0, 1.0], per_walker_std=[0.0, 0.0, 0.0])
        assert bands.n_bands == INTEREST_N_BANDS_MIN
        assert bands.coefficient == 0.0

    def test_equal_occupancy_edges(self):
        # Twelve walkers, three bands -> four walkers per band.
        walker = np.arange(12, dtype=float)
        bands = ElevationBands()
        for x in walker:
            bands.update_global(float(x))
        bands._sorted = np.sort(walker)          # bypass count for a direct edge test
        bands.n_bands = 3
        qs = np.array([1 / 3, 2 / 3])
        bands._edges = np.quantile(walker, qs)
        counts = np.bincount(
            [bands.band_of(x) for x in walker], minlength=3
        )
        assert counts.tolist() == [4, 4, 4]

    def test_open_outer_bands(self):
        bands = ElevationBands()
        bands.n_bands = 3
        bands._edges = np.array([0.0, 10.0])
        assert bands.band_of(-1e6) == 0            # far below -> bottom band
        assert bands.band_of(1e6) == 2             # far above -> top band

    def test_band_count_grows_with_spread(self):
        # Wide whole-run spread, small per-walker spread -> many bands.
        rng = np.random.default_rng(3)
        wide = rng.normal(0.0, 50.0, 500)
        bands = ElevationBands(warm_logL=wide)
        walker = rng.normal(0.0, 50.0, 64)
        bands.recompute(walker_logL=walker, per_walker_std=np.full(64, 1.0))
        assert bands.n_bands == INTEREST_N_BANDS_MAX     # ratio ~50, clamps at max
        assert bands.coefficient > 0.0

    def test_coefficient_ramps_and_caps(self):
        # ratio -> large gives coefficient approaching the cap, never exceeding it.
        bands = ElevationBands(warm_logL=np.random.default_rng(1).normal(0, 100, 400))
        bands.recompute(walker_logL=np.arange(32.0), per_walker_std=np.full(32, 0.5))
        assert 0.0 < bands.coefficient <= INTEREST_BAND_RAMP_CAP

    def test_recompute_scales_with_logL_spread(self):
        # The same relative height gives the same band under different absolute scales.
        for scale, offset in [(1.0, 0.0), (100.0, 5000.0)]:
            walker = offset + scale * np.arange(9, dtype=float)
            bands = ElevationBands()
            for x in walker:
                bands.update_global(float(x))
            bands.recompute(walker_logL=walker, per_walker_std=np.full(9, 0.1))
            top = offset + scale * 8.0
            bottom = offset + scale * 0.0
            assert bands.band_of(top) == bands.n_bands - 1
            assert bands.band_of(bottom) == 0


# ---------------------------------------------------------------------------
# TestInterestState

class TestInterestState:
    def _bands(self, samples):
        b = ElevationBands()
        for x in samples:
            b.update_global(float(x))
        b.recompute(walker_logL=samples, per_walker_std=np.full(len(samples), 0.1))
        return b

    def test_gradient_high_on_slope(self):
        bands = self._bands(np.arange(20.0))
        st = InterestState(sigma=1.0)
        for logL in np.arange(20.0):        # rises by one sigma each step
            st.update(logL, z=0.0, bands=bands)
        assert st.gradient > 0.5

    def test_gradient_low_on_plateau(self):
        bands = self._bands(np.linspace(0.0, 10.0, 20))
        st = InterestState(sigma=1.0)
        for _ in range(20):                 # constant log-likelihood
            st.update(5.0, z=0.0, bands=bands)
        assert st.gradient < 1e-6

    def test_stagnation_counts_and_resets(self):
        bands = self._bands(np.linspace(0.0, 10.0, 20))
        st = InterestState(sigma=1.0)
        for _ in range(6):
            st.update(5.0, z=0.0, bands=bands)   # no change
        assert st.stagnation >= 5
        st.update(9.0, z=0.0, bands=bands)       # a jump of four sigma
        assert st.stagnation == 0

    def test_peak_and_wasteland_classify(self):
        samples = np.arange(30.0)
        bands = self._bands(samples)
        st = InterestState(sigma=1.0)
        st.update(29.0, z=0.0, bands=bands)      # near the summit
        assert st.band == bands.n_bands - 1
        assert st.elevation_quantile > 0.9
        st.update(0.0, z=0.0, bands=bands)       # the wasteland
        assert st.band == 0
        assert st.elevation_quantile < 0.1

    def test_local_std_from_window(self):
        bands = self._bands(np.arange(10.0))
        st = InterestState(sigma=1.0)
        rng = np.random.default_rng(0)
        vals = rng.normal(0.0, 2.0, 40)
        for v in vals:
            st.update(v, z=0.0, bands=bands)
        assert st.local_std > 0.0
