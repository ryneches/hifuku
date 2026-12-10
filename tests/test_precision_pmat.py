"""The bounds of the float-float expm1 and of a rebuilt transition matrix entry."""
import math

import pytest

from hifuku.constants import FF_EXPM1_FLOOR, FF_EXPM1_TERMS


def test_the_expm1_bound_is_far_below_float32_rounding():
    from hifuku.precision import ff_expm1_error
    relative, absolute = ff_expm1_error()
    assert relative < 1e-11 and absolute <= 2.0 ** -119


def test_the_expm1_bound_scales_the_reduction_error_by_2_to_the_k():
    # The reduction error grows as |k| ln 2 but reaches the result scaled by
    # 2^k, so it is largest at |k| of 1 or 2, near 1e-13, not at |k| = 50.
    from hifuku.precision import ff_expm1_error
    relative, _ = ff_expm1_error()
    assert relative < 2e-13


def test_the_float64_bound_covers_the_rounding_of_lambda_t():
    # exp(fl(lambda t)) errs by |lambda t| e^(lambda t) v relative to the
    # term's coefficient, at most v / e, even where the term itself is tiny.
    from hifuku.constants import UNIT_ROUNDOFF
    from hifuku.precision import transition_matrix_error
    assert (transition_matrix_error(0.0, "float64", 20, coefficients=1.0)
            >= UNIT_ROUNDOFF["float64"] / math.e)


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


def test_the_form_difference_covers_the_nonorthogonality_of_u():
    # The exp and expm1 forms of the same float64 eigensystem differ by
    # R_ij (U U^T)_ij - delta_ij; at t = 0 the exp form is exactly that plus I.
    import numpy as np
    from hifuku.precision import form_difference
    from hifuku.substitution import jc69, wag
    for model in (jc69(), wag()):
        R = model.inv_sqrt_pi[:, None] * model.sqrt_pi[None, :]
        at_zero = R * (model.U @ model.U.T)
        omega = form_difference(model)
        assert omega.shape == (model.n_states,) * 2
        assert np.all(np.abs(at_zero - np.eye(model.n_states)) <= omega)
    # A 20-state U computed in binary64 is orthonormal only to rounding, so
    # the bound is not zero.
    assert form_difference(wag()).max() > 0.0


def test_an_entry_bound_refuses_an_unknown_kind():
    from hifuku.precision import transition_matrix_error
    with pytest.raises(ValueError, match="float32"):
        transition_matrix_error(1.0, "float32", 4)
