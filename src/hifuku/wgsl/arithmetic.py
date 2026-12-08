"""Float-float (double-single) arithmetic for WGSL kernels.

WGSL has no 64-bit float, and its specification lets a compiler reassociate
floating-point operations (section 15.7.5).  Float-float arithmetic carries a
value as the unevaluated sum of two float32 values, which needs error-free
transformations: TwoSum and TwoProduct, each of which returns a rounded result
and its exact error.  A compiler that regroups their operations removes the
error, so each comes in more than one form.

TwoSum forms:

- ``"fast"``: FastTwoSum, with the operands ordered by a branch and every
  intermediate behind an opaque runtime zero.  Exact on every device tested,
  but the specification does not guarantee it.  It reads a runtime value in
  bind group :data:`~hifuku.constants.WGSL_RUNTIME_GROUP`.
- ``"int"``: the error computed in integers.  Exact on any device that
  rounds to nearest, whatever its compiler does with floating-point
  expressions.

Every form assumes that the device rounds float32 arithmetic to nearest.
WGSL does not specify a rounding mode, and
:func:`hifuku.wgsl.device.rounds_to_nearest` checks it.

TwoProduct forms:

- ``"fma"``: one fused multiply-add.  Exact only where the device fuses fma.
- ``"split"``: Dekker's product by splitting, with the split done by masking
  bits.  Needs no fma.

Ref: knuth1997seminumerical (section 4.2.2); dekker1971floating;
joldes2017tight.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

_TWO_SUM_FORMS = ("fast", "int")
_TWO_PROD_FORMS = ("fma", "split")


@dataclass(frozen=True)
class Arithmetic:
    """One variant of the float-float library: a TwoSum and a TwoProduct form.

    Attributes
    ----------
    two_sum : str
        ``"fast"`` or ``"int"``.
    two_prod : str
        ``"fma"`` or ``"split"``.
    """

    two_sum: str
    two_prod: str

    @property
    def needs_fused_fma(self) -> bool:
        """True when the TwoProduct is exact only on a device that fuses fma.

        WGSL lets ``fma`` round twice (section 15.7.4.1), and the ``"fma"``
        TwoProduct then returns no error term.
        :func:`hifuku.wgsl.device.fused_fma` checks the device.
        """
        return self.two_prod == "fma"

    @property
    def needs_runtime(self) -> bool:
        """True when the library reads the runtime zero of bind group 1."""
        return self.two_sum == "fast"

    def __str__(self) -> str:
        return f"{self.two_sum}-{self.two_prod}"


#: The variants a host tries, fastest first.
ARITHMETICS: tuple = (Arithmetic("fast", "fma"), Arithmetic("fast", "split"),
                      Arithmetic("int", "split"))


def _read(name: str) -> str:
    return (files("hifuku.wgsl") / name).read_text(encoding="utf-8")


def wgsl_source(arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the float-float library for one variant.

    A kernel puts its own code after this source and calls ``ff_prelude()``
    first in its entry point.

    Raises
    ------
    ValueError
        If either form of ``arithmetic`` is not one this library holds.
    """
    if arithmetic.two_sum not in _TWO_SUM_FORMS:
        raise ValueError(f"{arithmetic.two_sum!r} is not a TwoSum form.  The forms are "
                         f"{', '.join(_TWO_SUM_FORMS)}.")
    if arithmetic.two_prod not in _TWO_PROD_FORMS:
        raise ValueError(f"{arithmetic.two_prod!r} is not a TwoProduct form.  The forms "
                         f"are {', '.join(_TWO_PROD_FORMS)}.")
    parts = ["runtime.wgsl" if arithmetic.needs_runtime else "no_runtime.wgsl",
             f"two_sum_{arithmetic.two_sum}.wgsl",
             f"two_prod_{arithmetic.two_prod}.wgsl",
             "ff.wgsl"]
    return "\n".join(_read(part) for part in parts)
