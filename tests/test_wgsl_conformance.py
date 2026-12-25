"""Does this device meet the WGSL specification?

Each test runs one rule probe of :mod:`hifuku.wgsl.profile`: an accuracy rule
of the specification that the kernels rely on (section 15.7.4.1, and 15.7.6
for the conversion to an integer), checked on the inputs the probe holds.  A
failure means the device or its driver computes outside the specification:
not a fault of the code, but a device whose results the error bounds of the
kernels do not cover.

What the specification leaves to the device (the rounding mode, whether fma
is fused, whether subnormal values are flushed) is not tested here.  The
pytest header reports it, and test_wgsl_support.py checks that the kernels
adapt to it.

Ref: w3c2026wgsl (sections 15.7.4 and 15.7.6), as in the Editor's Draft of
4 December 2026 (gpuweb commit 3a0b16f).
"""
import numpy as np
import pytest

from hifuku.wgsl.profile import behavior_probes, rule_probes
from tests.wgsl_support import needs_device

RULES = rule_probes()


@needs_device
@pytest.mark.parametrize("probe", RULES, ids=lambda p: p.name)
def test_the_device_meets_the_rule(probe):
    from hifuku.wgsl.profile import run
    result = run(probe)
    assert result["violations"] == 0, (probe.rule, result)


@needs_device
@pytest.mark.parametrize("name, broken", [
    # One unit in the last place too many: outside "Correctly rounded".
    ("add", "(x[i] + y[i]) * (1.0 + 2.0 * 1.1920929e-7)"),
    # Four units in the last place: outside 3 + 2 |x| ULP near x = 0.
    ("exp", "exp(x[i]) * (1.0 + 4.0 * 1.1920929e-7)"),
    # Exact functions allow no error at all.
    ("floor", "floor(x[i]) + 1.0"),
])
def test_a_result_outside_the_rule_is_a_violation(name, broken):
    from dataclasses import replace

    from hifuku.wgsl.profile import run
    probe = next(p for p in RULES if p.name == name)
    assert run(replace(probe, expression=broken))["violations"] > 0


def test_each_rule_interval_holds_its_exact_value():
    for probe in RULES:
        assert np.all(probe.lo <= probe.exact) and np.all(probe.exact <= probe.hi), probe.name


def test_the_rounding_probes_tell_every_mode_apart():
    # Each rounding mode gives different words on the inputs, so the outcome
    # names the mode.
    from hifuku.wgsl.profile import _MODES
    for probe in behavior_probes():
        if probe.name.startswith("rounding_"):
            assert set(probe.outcomes) == set(_MODES), probe.name


def test_the_rounding_of_a_tie_follows_the_mode():
    from hifuku.wgsl.profile import rounded
    one, u = 1.0, 2.0 ** -23
    assert rounded(one + u / 2, "nearest-even") == np.float32(one)
    assert rounded(one + u / 2, "nearest-away") == np.float32(one + u)
    assert rounded(-(one + u / 4), "toward-zero") == np.float32(-one)
    assert rounded(-(one + u / 4), "downward") == np.float32(-(one + u))
