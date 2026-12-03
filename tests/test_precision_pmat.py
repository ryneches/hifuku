"""The bounds of the float-float expm1 and of a rebuilt transition matrix entry."""
import math

import pytest

from hifuku.constants import FF_EXPM1_FLOOR, FF_EXPM1_TERMS


def test_the_expm1_bound_is_far_below_float32_rounding():
    from hifuku.precision import ff_expm1_error
    relative, absolute = ff_expm1_error()
    assert relative < 1e-11 and absolute <= 2.0 ** -119


def test_the_taylor_degree_and_floor_meet_their_conditions():
    # The truncation and the saturation, checked here in float64 at the edges
    # of their domains: the derivation proves them, this guards the constants.
    r = math.log(2) / 2 * (1 + 1e-6)
    tail = r ** FF_EXPM1_TERMS * math.exp(2 * r) / math.factorial(FF_EXPM1_TERMS + 1)
    assert tail < 2.0 ** -48
    assert math.exp(FF_EXPM1_FLOOR) <= 2.0 ** -50


def test_an_entry_bound_scales_with_its_terms():
    from hifuku.precision import transition_matrix_error
    one = transition_matrix_error(1.0, "float-float", 20)
    two = transition_matrix_error(2.0, "float-float", 20)
    # The bound is linear in the terms, with a constant part far below them.
    assert two - one == pytest.approx(one, rel=1e-3)
    assert transition_matrix_error(1.0, "float64", 20) < 1e-13
    assert one < 1e-11


def test_an_entry_bound_refuses_an_unknown_kind():
    from hifuku.precision import transition_matrix_error
    with pytest.raises(ValueError, match="float32"):
        transition_matrix_error(1.0, "float32", 4)
