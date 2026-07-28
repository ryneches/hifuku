"""Phase 8 constant declarations: presence and range checks."""
from hifuku import constants as C


def test_migration_constants_present_and_in_range():
    assert 0.0 <= C.BIAS_MONITOR_CURVATURE_WEIGHT <= 1.0
    assert 0.0 < C.BIAS_DEADBAND_QUANTILE < 0.5
    assert C.BIAS_MIGRATION_INTERVAL >= 1
    assert C.BIAS_MIGRATION_COOLDOWN >= 0


def test_reserve_target_present_and_in_range():
    assert 1 <= C.BIAS_RESERVE_TARGET < C.DEFAULT_N_PARTICLES


def test_interest_state_constants_present_and_in_range():
    assert C.INTEREST_N_ELEVATION_BANDS >= 2
    assert C.INTEREST_STAGNATION_PATIENCE >= 1
    assert 1.0 < C.INTEREST_LEVY_MU <= 3.0        # flight exponent (viswanathan1999levy)
    assert C.INTEREST_LEVY_MAX_MOVES >= 1
    assert 0.0 < C.INTEREST_CONTOUR_FRAC <= 1.0
    assert 0.0 <= C.INTEREST_LOWZ_WEIGHT <= 1.0


def test_adaptive_band_constants_present_and_in_range():
    assert 1 <= C.INTEREST_N_BANDS_MIN <= C.INTEREST_N_BANDS_MAX
    assert 0.0 < C.INTEREST_BAND_RAMP_CAP <= 1.0
    assert C.INTEREST_STD_WINDOW >= 2
    assert 0.0 < C.INTEREST_GRADIENT_EMA <= 1.0
    assert C.INTEREST_BAND_RECOMPUTE_INTERVAL >= 1


def test_mode_controller_constants_present_and_in_range():
    assert 0.0 < C.MODE_RAMBLE_BETA < 1.0
    assert C.MODE_BASIN_STEP_SCALE > 1.0
    assert 0.0 < C.MODE_EXTREMUM_STEP_SCALE < 1.0
    assert 0.0 <= C.MODE_BASIN_TOPO_PROB <= 1.0
    assert 0.0 <= C.MODE_EXTREMUM_TOPO_PROB <= 1.0
    assert 0.0 < C.MODE_QUANTILE_BASIN < C.MODE_QUANTILE_EXTREMUM < 1.0


def test_elevation_quantile_present_and_in_range():
    assert 0.0 < C.DEFAULT_ELEVATION_QUANTILE <= 1.0


def test_split_offset_frac_present_and_in_range():
    assert 0.0 < C.BIAS_SPLIT_OFFSET_FRAC < 1.0


def test_migration_deficit_ratio_present_and_in_range():
    assert C.BIAS_MIGRATION_DEFICIT_RATIO > 1.0
