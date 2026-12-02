"""Tests of hifuku.wgsl.arithmetic that need no GPU and no wgpu."""
import pytest

from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic, wgsl_source

FUNCTIONS = ("fn ff_prelude", "fn ff_two_sum", "fn ff_two_prod", "fn ff_add",
             "fn ff_mul(", "fn ff_mul_f", "fn ff_renorm")


def test_variants_run_fastest_first():
    assert ARITHMETICS == (Arithmetic("fast", "fma"), Arithmetic("fast", "split"),
                           Arithmetic("int", "split"))


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_source_defines_every_function_once(arithmetic):
    code = wgsl_source(arithmetic)
    for name in FUNCTIONS:
        assert code.count(name) == 1, name


def test_runtime_binding_only_for_the_fast_two_sum():
    assert Arithmetic("fast", "split").needs_runtime
    assert not Arithmetic("int", "split").needs_runtime
    assert "ff_runtime" in wgsl_source(Arithmetic("fast", "split"))
    assert "ff_runtime" not in wgsl_source(Arithmetic("int", "split"))


@pytest.mark.parametrize("arithmetic", [Arithmetic("plain", "split"), Arithmetic("int", "dekker")],
                         ids=str)
def test_unknown_form_is_refused(arithmetic):
    with pytest.raises(ValueError, match="form"):
        wgsl_source(arithmetic)
