"""The startup self-test rejects a broken variant, and the choice follows it."""
import pytest

from hifuku.wgsl.arithmetic import ARITHMETICS, wgsl_source
from tests.wgsl_support import needs_device

BROKEN_TWO_SUM = """
fn ff_two_sum(a: f32, b: f32) -> vec2<f32> {
    return vec2<f32>(a + b, 0.0);
}
"""


def _broken_library(arithmetic):
    """The library of ``arithmetic`` with a TwoSum that drops its error term."""
    source = wgsl_source(arithmetic)
    start = source.index("fn ff_two_sum(")
    end = source.index("\n}\n", start) + 3
    return source[:start] + BROKEN_TWO_SUM + source[end:]


@needs_device
def test_every_exact_variant_passes():
    from hifuku.wgsl.device import fused_fma
    from hifuku.wgsl.likelihood import self_test
    for arithmetic in ARITHMETICS:
        if arithmetic.two_prod == "fma" and not fused_fma():
            continue
        assert self_test(arithmetic) is None, arithmetic


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_a_two_sum_without_its_error_fails(arithmetic):
    from hifuku.wgsl.likelihood import product_kernel_source, run_product, self_test
    source = product_kernel_source(_broken_library(arithmetic))
    reason = self_test(arithmetic, run=lambda sites, weights: run_product(
        source, sites, weights, arithmetic))
    assert reason is not None and "bound" in reason


def test_the_first_variant_that_passes_is_chosen():
    from hifuku.wgsl.likelihood import choose_arithmetic
    rejected = {ARITHMETICS[0]}
    chosen = choose_arithmetic(check=lambda a: "rejected" if a in rejected else None,
                               rounding=lambda: True)
    assert chosen == ARITHMETICS[1]


def test_no_variant_passing_is_an_error_that_names_each():
    from hifuku.wgsl.likelihood import choose_arithmetic
    with pytest.raises(RuntimeError) as info:
        choose_arithmetic(check=lambda a: f"{a} failed", rounding=lambda: True)
    for arithmetic in ARITHMETICS:
        assert str(arithmetic) in str(info.value)


def test_a_device_that_does_not_round_to_nearest_is_refused():
    from hifuku.wgsl.likelihood import choose_arithmetic
    with pytest.raises(RuntimeError, match="nearest"):
        choose_arithmetic(check=lambda a: None, rounding=lambda: False)


def test_a_variant_that_does_not_compile_is_skipped():
    from hifuku.wgsl.likelihood import choose_arithmetic

    def check(arithmetic):
        if arithmetic == ARITHMETICS[0]:
            raise RuntimeError("shader compilation failed")
        return None

    assert choose_arithmetic(check=check, rounding=lambda: True) == ARITHMETICS[1]
