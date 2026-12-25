"""Do the kernels support this device?

Production picks its float-float variant with ``choose_arithmetic()``.  These
tests check that choice on the device at hand: the device meets the
requirement that every variant shares, production chooses the first variant
the device supports, and every variant the device does not support is
refused for a reason that holds when the variant is run anyway.

A failure here is a fault in how the code adapts to the device, or a device
the kernels cannot use.  Whether the code is correct is the business of the
kernel tests, which run every supported variant; whether the device meets
the WGSL specification is the business of test_wgsl_conformance.py.
"""
from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic
from tests.wgsl_support import needs_device, unsupported_reason

pytestmark = needs_device


def test_the_device_rounds_to_nearest():
    # WGSL leaves the rounding mode to the device (section 15.7.2), and every
    # variant needs rounding to nearest for its error-free transformations.
    from hifuku.wgsl.device import rounds_to_nearest
    assert rounds_to_nearest()


def test_the_variant_exact_by_the_specification_is_supported():
    # The integer TwoSum and the split TwoProduct use only correctly rounded
    # operations and integer arithmetic, so on a device that rounds to
    # nearest the specification makes them exact, whatever the compiler.
    assert unsupported_reason(Arithmetic("int", "split")) is None


def test_production_chooses_the_first_supported_variant():
    from hifuku.wgsl.likelihood import choose_arithmetic
    supported = [a for a in ARITHMETICS if unsupported_reason(a) is None]
    assert choose_arithmetic() == supported[0]


def test_each_refused_variant_fails_when_run_anyway():
    # A refusal by a probe alone could be too cautious.  The self-test, run
    # past the probe, must show the variant inexact on this device.  If it
    # does not, the probe refuses a variant that the self-test cannot fault
    # here, which is worth knowing.  A device that supports every variant
    # refuses none, and the test then has nothing to check.  A device that
    # does not round to nearest fails test_the_device_rounds_to_nearest.
    from hifuku.wgsl.likelihood import self_test
    refused = {str(a): (a, unsupported_reason(a)) for a in ARITHMETICS}
    for name, (arithmetic, reason) in refused.items():
        if reason is None or reason == "float32 addition not rounded to nearest":
            continue
        assert self_test(arithmetic) is not None, (
            f"{name} was refused ({reason}), but its self-test passes on this device")
