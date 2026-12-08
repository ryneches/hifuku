"""The startup self-test rejects a broken variant, and the choice follows it.

These tests do not depend on the device's quirks: each broken variant is
broken in its source, and the choice is driven by stand-in checks.
"""
import pytest

from hifuku.wgsl.arithmetic import ARITHMETICS, wgsl_source
from tests.wgsl_support import needs_device

BROKEN_TWO_SUM = """
fn ff_two_sum(a: f32, b: f32) -> vec2<f32> {
    return vec2<f32>(a + b, 0.0);
}
"""

# What an fma that rounds twice gives: the product, and no error term.
BROKEN_TWO_PROD = """
fn ff_two_prod(a: f32, b: f32) -> vec2<f32> {
    return vec2<f32>(a * b, 0.0);
}
"""


def _broken_library(arithmetic, name="ff_two_sum", body=BROKEN_TWO_SUM):
    """The library of ``arithmetic`` with ``name`` replaced by ``body``."""
    source = wgsl_source(arithmetic)
    start = source.index(f"fn {name}(")
    end = source.index("\n}\n", start) + 3
    return source[:start] + body + source[end:]


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_a_two_sum_without_its_error_fails(arithmetic):
    from hifuku.wgsl.device import error_free_reason
    from hifuku.wgsl.likelihood import product_kernel_source, run_product, self_test
    library = _broken_library(arithmetic)
    assert "TwoSum is inexact" in error_free_reason(arithmetic, library)
    source = product_kernel_source(library)
    reason = self_test(arithmetic, run=lambda sites, weights: run_product(
        source, sites, weights, arithmetic))
    assert reason is not None and "bound" in reason


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_a_two_prod_without_its_error_fails(arithmetic):
    # Both checks catch it: the error-free probe on its pairs, and the
    # product check.
    from hifuku.wgsl.device import error_free_reason
    from hifuku.wgsl.likelihood import product_kernel_source, run_product, self_test
    library = _broken_library(arithmetic, "ff_two_prod", BROKEN_TWO_PROD)
    assert "TwoProduct is inexact" in error_free_reason(arithmetic, library)
    source = product_kernel_source(library)
    reason = self_test(arithmetic, run=lambda sites, weights: run_product(
        source, sites, weights, arithmetic))
    assert reason is not None and "bound" in reason


def test_the_first_variant_that_passes_is_chosen():
    from hifuku.wgsl.likelihood import choose_arithmetic
    rejected = {ARITHMETICS[0]}
    chosen = choose_arithmetic(check=lambda a: "rejected" if a in rejected else None,
                               rounding=lambda: True,
                               fused=lambda: True)
    assert chosen == ARITHMETICS[1]


def test_no_variant_passing_is_an_error_that_names_each():
    from hifuku.wgsl.likelihood import choose_arithmetic
    with pytest.raises(RuntimeError) as info:
        choose_arithmetic(check=lambda a: f"{a} failed", rounding=lambda: True,
                          fused=lambda: True)
    for arithmetic in ARITHMETICS:
        assert str(arithmetic) in str(info.value)


def test_a_device_that_does_not_round_to_nearest_is_refused():
    from hifuku.wgsl.likelihood import choose_arithmetic
    with pytest.raises(RuntimeError, match="nearest"):
        choose_arithmetic(check=lambda a: None, rounding=lambda: False,
                          fused=lambda: True)


def test_a_variant_that_does_not_compile_is_skipped():
    from hifuku.wgsl.likelihood import choose_arithmetic

    def check(arithmetic):
        if arithmetic == ARITHMETICS[0]:
            raise RuntimeError("shader compilation failed")
        return None

    assert choose_arithmetic(check=check, rounding=lambda: True,
                             fused=lambda: True) == ARITHMETICS[1]


def test_a_variant_that_needs_a_fused_fma_is_refused_without_a_self_test():
    # A self-test is a sample, and could pass by chance; a device that does
    # not fuse fma is refused for the fma TwoProduct whatever it shows.
    from hifuku.wgsl.likelihood import choose_arithmetic
    checked = []

    def check(arithmetic):
        checked.append(arithmetic)
        return None

    chosen = choose_arithmetic(check=check, rounding=lambda: True, fused=lambda: False)
    assert not chosen.needs_fused_fma
    assert all(not a.needs_fused_fma for a in checked)
    with pytest.raises(RuntimeError, match="does not fuse fma"):
        choose_arithmetic(candidates=tuple(a for a in ARITHMETICS if a.needs_fused_fma),
                          check=check, rounding=lambda: True, fused=lambda: False)
