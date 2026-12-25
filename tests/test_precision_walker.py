"""The bounds of a walker's fitness on a WebGPU device and against the CUDA engine."""
import math

import numpy as np
import pytest

from hifuku.constants import FF_LOW_PART_MIN
from hifuku.precision import FF_MUL_RELATIVE_ERROR, UNIT_ROUNDOFF


def test_a_walker_product_carries_every_weight_and_one_tree():
    # One workgroup multiplies the chains of all patterns, then W - 1 products.
    from hifuku.precision import walker_product_log_error
    weights = np.array([1, 3, 7, 2] * 100)
    per = (1 + FF_MUL_RELATIVE_ERROR) * (1 + 2 * FF_LOW_PART_MIN) - 1
    K = weights.sum() + 64 - 1
    expected = -math.log1p(-math.expm1(K * math.log1p(per)))
    assert walker_product_log_error(weights, 64) == pytest.approx(expected, rel=1e-12)


def test_the_fitness_log_bound_holds_the_builtin_log():
    # The float32 log of the high part errs by up to 2^-21 (w3c2026wgsl).
    from hifuku.precision import fitness_log_error
    assert fitness_log_error(0.0) >= 2.0 ** -21
    assert fitness_log_error(1e5) > fitness_log_error(0.0)
    assert fitness_log_error(1e5) < 1e-5


def test_a_fitness_bound_holds_a_float32_unit_of_the_fitness():
    from hifuku.precision import walker_fitness_error
    weights = np.ones(400)
    magnitudes = np.full(400, 10.0)
    bound = walker_fitness_error(32, 4, "float32", weights, magnitudes, 64, 0.0)
    assert bound >= float(np.spacing(np.float32(4000.0)))


def test_a_fitness_bound_counts_the_cuda_reduction():
    # The CUDA total adds gamma_k(v) sum w |l| with k = 1 + ceil(n/T) + log2(T).
    from hifuku.precision import walker_fitness_error
    weights = np.ones(400)
    small = walker_fitness_error(32, 4, "float32", weights, np.full(400, 1.0), 64, 0.0)
    large = walker_fitness_error(32, 4, "float32", weights, np.full(400, 2.0), 64, 0.0)
    k = 1 + math.ceil(400 / 128) + 7
    v = UNIT_ROUNDOFF["float64"]
    assert large - small >= k * v / (1 - k * v) * 400
