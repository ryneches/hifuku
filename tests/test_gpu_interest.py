"""Parity of the GPU interest-state and mode device functions (Step E3a)."""

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA not available")

from hifuku.constants import (
    INTEREST_STAGNATION_PATIENCE,
    MODE_QUANTILE_BASIN,
    MODE_QUANTILE_EXTREMUM,
)
from hifuku.interest import ElevationBands, InterestState
from hifuku.modes import Mode, log_alpha


def _ref_select(stag, q, coeff, u):
    if stag >= INTEREST_STAGNATION_PATIENCE:
        return int(Mode.TELEPORT)
    if u >= coeff:
        return int(Mode.BASIN)
    if q < MODE_QUANTILE_BASIN:
        return int(Mode.BASIN)
    if q < MODE_QUANTILE_EXTREMUM:
        return int(Mode.RAMBLE)
    return int(Mode.EXTREMUM)


@cuda_required
def test_band_of_and_quantile_match_cpu():
    from hifuku.gpu_surface import _band_of_device, _elevation_quantile_device

    bands = ElevationBands()
    samples = np.arange(30.0)
    for x in samples:
        bands.update_global(float(x))
    bands.recompute(samples, np.full(samples.size, 0.1))
    edges = np.asarray(bands._edges, dtype=np.float64)
    if edges.size == 0:
        edges = np.zeros(1, dtype=np.float64)
    sorted_logL = np.sort(samples).astype(np.float64)

    @cuda.jit
    def _k(logLs, edges, n_bands, sorted_logL, n, out_band, out_q):
        i = cuda.grid(1)
        if i < logLs.size:
            out_band[i] = _band_of_device(logLs[i], edges, n_bands)
            out_q[i] = _elevation_quantile_device(logLs[i], sorted_logL, n)

    logLs = np.array([-5.0, 0.0, 7.0, 15.0, 29.0, 100.0])
    d_out_b = cuda.device_array(logLs.size, np.int32)
    d_out_q = cuda.device_array(logLs.size, np.float64)
    _k[1, 32](
        cuda.to_device(logLs), cuda.to_device(edges), np.int32(bands.n_bands),
        cuda.to_device(sorted_logL), np.int32(sorted_logL.size), d_out_b, d_out_q,
    )
    gpu_b = d_out_b.copy_to_host()
    gpu_q = d_out_q.copy_to_host()
    cpu_b = np.array([bands.band_of(x) for x in logLs])
    cpu_q = np.array([bands.elevation_quantile(x) for x in logLs])
    assert np.array_equal(gpu_b, cpu_b)
    assert np.allclose(gpu_q, cpu_q)


@cuda_required
def test_select_mode_device_matches_reference():
    from hifuku.gpu_surface import _select_mode_device

    rng = np.random.default_rng(0)
    stag = rng.integers(0, INTEREST_STAGNATION_PATIENCE + 5, 200).astype(np.int32)
    q = rng.random(200)
    coeff = rng.random(200)
    u = rng.random(200)

    @cuda.jit
    def _k(stag, q, coeff, u, out):
        i = cuda.grid(1)
        if i < stag.size:
            out[i] = _select_mode_device(stag[i], q[i], coeff[i], u[i])

    d_out = cuda.device_array(stag.size, np.int32)
    _k[(stag.size + 63) // 64, 64](
        cuda.to_device(stag), cuda.to_device(q), cuda.to_device(coeff),
        cuda.to_device(u), d_out,
    )
    gpu = d_out.copy_to_host()
    ref = np.array([_ref_select(int(s), float(qq), float(c), float(uu))
                    for s, qq, c, uu in zip(stag, q, coeff, u)])
    assert np.array_equal(gpu, ref)


@cuda_required
def test_select_mode_occupancy_is_sane():
    from hifuku.gpu_surface import _select_mode_device

    rng = np.random.default_rng(3)
    n = 5000
    stag = np.where(
        rng.random(n) < 0.05, INTEREST_STAGNATION_PATIENCE + 1, 0
    ).astype(np.int32)
    q = rng.random(n)
    coeff = np.full(n, 0.7)            # banding fully on
    u = rng.random(n)

    @cuda.jit
    def _k(stag, q, coeff, u, out):
        i = cuda.grid(1)
        if i < stag.size:
            out[i] = _select_mode_device(stag[i], q[i], coeff[i], u[i])

    d_out = cuda.device_array(n, np.int32)
    _k[(n + 63) // 64, 64](
        cuda.to_device(stag), cuda.to_device(q), cuda.to_device(coeff),
        cuda.to_device(u), d_out,
    )
    frac = np.bincount(d_out.copy_to_host(), minlength=4) / n
    assert np.all(frac > 0.0)          # all four modes appear
    assert frac[0] > frac[1]           # basin dominates via the coefficient softening
    assert frac[3] < 0.15              # teleport is rare (only the stagnation cases)


@cuda_required
def test_mode_log_alpha_device_matches_cpu():
    from hifuku.gpu_surface import _mode_log_alpha_device

    cases = [
        (Mode.BASIN, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        (Mode.RAMBLE, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        (Mode.EXTREMUM, 3.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    ]

    @cuda.jit
    def _k(mode, dlogL, bias, dz, log_hr, out):
        i = cuda.grid(1)
        if i < mode.size:
            out[i] = _mode_log_alpha_device(mode[i], dlogL[i], bias[i], dz[i], log_hr[i])

    modes = np.array([int(c[0]) for c in cases], np.int32)
    dlogL = np.array([c[1] - c[2] for c in cases])
    bias = np.array([(c[3] - c[4]) / c[8] for c in cases])
    dz = np.array([c[5] - c[6] for c in cases])
    log_hr = np.array([c[7] for c in cases])
    d_out = cuda.device_array(len(cases), np.float64)
    _k[1, 8](
        cuda.to_device(modes), cuda.to_device(dlogL), cuda.to_device(bias),
        cuda.to_device(dz), cuda.to_device(log_hr), d_out,
    )
    gpu = d_out.copy_to_host()
    for i, c in enumerate(cases):
        cpu = log_alpha(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
        assert gpu[i] == pytest.approx(cpu, rel=1e-9)


@cuda_required
def test_levy_length_device_heavy_tailed_and_matches_cpu():
    from hifuku.constants import INTEREST_LEVY_MAX_MOVES, INTEREST_LEVY_MU
    from hifuku.gpu_surface import _levy_length_device

    def _cpu_levy(u, mu=INTEREST_LEVY_MU, cap=INTEREST_LEVY_MAX_MOVES):
        v = min(max(u, 1e-12), 1.0)
        length = v ** (-1.0 / (mu - 1.0))
        return max(1, min(int(round(length)), cap))

    @cuda.jit
    def _k(u, out):
        i = cuda.grid(1)
        if i < u.size:
            out[i] = _levy_length_device(u[i])

    rng = np.random.default_rng(0)
    u = rng.random(20000)
    d_out = cuda.device_array(u.size, np.int32)
    _k[(u.size + 63) // 64, 64](cuda.to_device(u), d_out)
    gpu = d_out.copy_to_host().astype(int)
    cpu = np.array([_cpu_levy(float(x)) for x in u])

    assert np.all(np.abs(gpu - cpu) <= 1)          # match up to the rounding boundary
    assert np.median(gpu) <= 2                       # most jumps are short
    assert gpu.max() == INTEREST_LEVY_MAX_MOVES      # the cap is reached
    assert np.percentile(gpu, 99) >= 10              # the tail reaches far


@cuda_required
def test_update_interest_device_matches_cpu():
    from hifuku.gpu_surface import _update_interest_device

    rng = np.random.default_rng(1)
    logLs = np.cumsum(rng.normal(0.0, 2.0, 30))
    sigma = 3.0

    @cuda.jit
    def _k(logLs, sigma, grad, stag, prev, hasp):
        for i in range(logLs.size):
            _update_interest_device(0, logLs[i], sigma, grad, stag, prev, hasp)

    d_grad = cuda.to_device(np.zeros(1))
    d_stag = cuda.to_device(np.zeros(1, np.int32))
    d_prev = cuda.to_device(np.zeros(1))
    d_hasp = cuda.to_device(np.zeros(1, np.int32))
    _k[1, 1](cuda.to_device(logLs), np.float64(sigma), d_grad, d_stag, d_prev, d_hasp)

    bands = ElevationBands()
    st = InterestState(sigma=sigma)
    for x in logLs:
        st.update(float(x), 0.0, bands)
    assert d_grad.copy_to_host()[0] == pytest.approx(st.gradient, rel=1e-9)
    assert int(d_stag.copy_to_host()[0]) == st.stagnation
