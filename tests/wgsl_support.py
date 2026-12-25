"""Shared skips for the tests that run WGSL on a device.

The WGSL tests answer three questions, each in its own place:

- Is the code correct?  The kernel tests (test_wgsl_*.py) run against
  analytic bounds, in the float-float variant that production chooses on
  this device, and in every other supported variant with
  --optional=arithmetic_variants.  The float-float library tests run every
  supported variant by default.
- Do the kernels support this device?  test_wgsl_support.py: the variant
  that production chooses is one the device supports, and every variant the
  device does not support is refused, for a reason that holds.
- Does the device meet the WGSL specification?  test_wgsl_conformance.py
  probes the rules of section 15.7 that the kernels rely on.  What the
  specification leaves to the device is reported in the pytest header.
"""
import pytest


def _default_probe():
    from hifuku.wgsl.device import default_device
    default_device()


def device_reason(probe=_default_probe):
    """Return why the WGSL device tests cannot run here, or None.

    Any error of the probe becomes a reason to skip: wgpu raises errors that
    are not RuntimeError, and an error at import would stop the collection of
    the whole test suite, not only of these tests.
    """
    try:
        probe()
    except ImportError:
        return "wgpu is not installed (the extra hifuku[wgsl])"
    except Exception as exc:
        return f"no usable WebGPU device: {type(exc).__name__}: {exc}"
    return None


_REASON = device_reason()
needs_device = pytest.mark.skipif(_REASON is not None, reason=_REASON or "")


def unsupported_reason(arithmetic):
    """Return why this device does not support ``arithmetic``, or None.

    The answer is the one production gets (``variant_support``).
    """
    from hifuku.wgsl.likelihood import variant_support
    state = variant_support()[str(arithmetic)]
    return None if state == "supported" else state


def skip_unsupported(arithmetic):
    """Skip the calling test when this device does not support ``arithmetic``.

    Whether the refusal is right is the business of test_wgsl_support.py,
    which runs every variant that a device refuses and checks that it fails.
    """
    reason = unsupported_reason(arithmetic)
    if reason is not None:
        pytest.skip(f"this device does not support {arithmetic}: {reason}")


#: The substitution models that the default suite runs through the WGSL
#: kernels: one for each state count.  The other models run the same kernel
#: source with other matrix entries, and test_wgsl_pmat.py checks the entries
#: of every model.  Both have unequal frequencies, so a misread frequency or
#: transposed frequency ratio shows; in jc69 both are uniform.
ONE_MODEL_PER_STATE_COUNT = ("gtr", "lg")


def model_params(names):
    """``names`` as test parameters.  A model that is not in
    ONE_MODEL_PER_STATE_COUNT is in the group wgsl_full."""
    return [pytest.param(name, id=name) if name in ONE_MODEL_PER_STATE_COUNT
            else pytest.param(name, id=name, marks=pytest.mark.wgsl_full)
            for name in names]


def device_report():
    """Lines for the pytest header: the device, and what WGSL leaves to it.

    The specification leaves the rounding mode, the fusion of fma and the
    flushing of subnormal values to the device (section 15.7), so none is a
    failure; the kernels adapt to each, and the header says what this
    device does and which float-float variants it supports.
    """
    if _REASON is not None:
        return [f"wgsl: {_REASON}"]
    try:
        from hifuku.wgsl.profile import profile, report_lines
        return [f"wgsl: {line}" for line in report_lines(profile())]
    except Exception as exc:
        return [f"wgsl: the device report failed: {type(exc).__name__}: {exc}"]
