"""
Tests: the two engines draw from the same distributions, and their walkers do not.

The host survey draws from ``numpy.random.Generator``, which is PCG64, and the
device survey draws from xoroshiro128+ in ``numba.cuda.random``.  Both are
library generators, and matching their streams would need one of them
reimplemented for the other's platform.  What has to agree is the distribution,
which is testable without any shared state, and what has to differ is what any
two walkers draw.

Ref: blackman2021scrambled (the device generator and its scrambler),
goualard2022drawing (turning draws into floats), lecuyer2007testu01 (the
practice of testing a generator against its claimed distribution).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

try:
    from numba import cuda

    _CUDA = cuda.is_available()
except Exception:  # pragma: no cover - numba absent
    _CUDA = False

#: Draws per sample.  Large enough that a real departure shows and small enough
#: that the suite stays quick.
_N = 200_000

#: A two-sided test at this level, so a passing generator fails about once in a
#: thousand runs.  The seeds are fixed, so a run is reproducible either way.
_ALPHA = 1e-3

pytestmark = pytest.mark.skipif(not _CUDA, reason="CUDA required")


if _CUDA:
    from hifuku.chain_tree import _normal_float, _uniform_float

    @cuda.jit
    def _uniforms_kernel(states, out):
        m = cuda.grid(1)
        if m < out.shape[0]:
            for i in range(out.shape[1]):
                out[m, i] = _uniform_float(states, m)

    @cuda.jit
    def _normals_kernel(states, out):
        if cuda.grid(1) == 0:
            for i in range(out.size):
                out[i] = _normal_float(states, 0)


def _device_uniforms(n, seed=0, walkers=1, per_walker=None):
    """``(walkers, per_walker)`` uniforms from the device generator."""
    from numba.cuda.random import create_xoroshiro128p_states

    per_walker = per_walker or n
    states = create_xoroshiro128p_states(walkers, seed=seed)
    out = cuda.to_device(np.zeros((walkers, per_walker), dtype=np.float32))
    _uniforms_kernel[(walkers + 63) // 64, 64](states, out)
    return out.copy_to_host()


def _device_normals(n, seed=0):
    """``n`` standard normal draws from the device Box-Muller."""
    from numba.cuda.random import create_xoroshiro128p_states

    states = create_xoroshiro128p_states(1, seed=seed)
    out = cuda.to_device(np.zeros(n, dtype=np.float32))
    _normals_kernel[1, 1](states, out)
    return out.copy_to_host()


class TestTheDeviceUniformStaysInRange:
    """The draw is a fraction of a container, so one is out of bounds."""

    def test_never_reaches_one(self):
        u = _device_uniforms(_N, seed=7).ravel()
        assert u.max() < 1.0
        assert u.min() >= 0.0

    def test_the_largest_representable_draw_stays_below_one(self):
        """The boundary the float64 conversion rounds up.

        Converting through float64 and narrowing gives exactly 1.0 here, which
        is why the conversion keeps only as many bits as the significand holds.
        """
        from hifuku.constants import _UNIT_FLOAT32_SCALE

        worst = np.uint64(2 ** 64 - 1)
        u = np.float32(worst >> np.uint64(40)) * np.float32(_UNIT_FLOAT32_SCALE)
        assert u < 1.0
        assert u == np.float32((2 ** 24 - 1) * 2.0 ** -24)

    @pytest.mark.nested
    def test_the_draw_covers_the_unit_interval(self):
        u = _device_uniforms(_N, seed=11).ravel()
        assert u.min() < 0.01
        assert u.max() > 0.99


class TestTheTwoEnginesAgreeInDistribution:
    """Same distribution, by test rather than by shared implementation."""

    def test_the_device_uniform_is_uniform(self):
        u = _device_uniforms(_N, seed=1).ravel()
        assert stats.kstest(u, "uniform").pvalue > _ALPHA

    @pytest.mark.milestone
    def test_the_host_uniform_is_uniform(self):
        u = np.random.default_rng(1).random(_N)
        assert stats.kstest(u, "uniform").pvalue > _ALPHA

    @pytest.mark.engines_agree
    def test_the_two_uniforms_are_the_same_distribution(self):
        d = _device_uniforms(_N, seed=2).ravel()
        h = np.random.default_rng(2).random(_N)
        assert stats.ks_2samp(d, h).pvalue > _ALPHA

    def test_the_device_normal_is_standard_normal(self):
        z = _device_normals(_N, seed=3)
        assert stats.kstest(z, "norm").pvalue > _ALPHA

    @pytest.mark.engines_agree
    def test_the_two_normals_are_the_same_distribution(self):
        d = _device_normals(_N, seed=4)
        h = np.random.default_rng(4).standard_normal(_N)
        assert stats.ks_2samp(d, h).pvalue > _ALPHA


@pytest.mark.milestone
class TestTheWalkersDrawDifferently:
    """Walkers explore in parallel, so shared draws would be shared trajectories.

    ``create_xoroshiro128p_states`` seeds walker m with the state of walker m-1
    advanced 2**64 steps, so the walkers hold disjoint stretches of one sequence
    and the separation is a property of the seeding rather than of luck.
    """

    def test_no_two_walkers_draw_the_same_sequence(self):
        u = _device_uniforms(0, seed=5, walkers=16, per_walker=2000)
        for a in range(u.shape[0]):
            for b in range(a + 1, u.shape[0]):
                assert not np.array_equal(u[a], u[b])

    def test_walker_draws_are_uncorrelated(self):
        u = _device_uniforms(0, seed=6, walkers=16, per_walker=20_000)
        c = np.corrcoef(u)
        off = c[~np.eye(c.shape[0], dtype=bool)]
        # 20000 paired draws put the standard error near 1/sqrt(n); five of
        # those is a wide berth and still far below any real coupling.
        assert np.abs(off).max() < 5.0 / np.sqrt(u.shape[1])

    def test_every_walker_draws_from_the_same_distribution(self):
        u = _device_uniforms(0, seed=8, walkers=8, per_walker=20_000)
        for m in range(u.shape[0]):
            assert stats.kstest(u[m], "uniform").pvalue > _ALPHA
