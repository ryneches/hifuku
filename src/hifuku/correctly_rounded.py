"""Correctly rounded elementary functions of binary64 numbers.

A correctly rounded result is the exact value rounded once to the nearest
binary64 number, ties to even.  It is unique, so every correct
implementation gives the same bits, on any platform and in any language.
``math.log`` does not promise it: glibc's log and Apple's differ in the
last bit for some arguments, and so do JavaScript engines.  Hifuku needs
the same bits from Python and from the browser where a result fixes a
tree, as the distance corrections of neighbor joining do.

The method is Ziv's: approximate the result with a proven error bound, and
raise the precision until the bound no longer straddles a point where the
rounding changes.  The approximation is integer fixed-point arithmetic, so
its error bound counts truncations rather than floating-point roundings.
The derivation is in docs/theory/algebra/ziv1991fast-correctly-rounded-log.py.

Ref: ziv1991fast (Section 2, the staged algorithm and its rounding test).
"""

from __future__ import annotations

import math
from functools import lru_cache

#: The fractional bits of each stage.  The last stage keeps P + 11 <= 1024,
#: so that the browser can convert its result exactly (the derivation, item 9).
_STAGES = (128, 256, 512, 1000)

_TWO_52 = 1 << 52
_TWO_53 = 1 << 53


def _atanh_sum(numerator: int, denominator: int, p: int) -> tuple:
    """2^P atanh(a) for a = numerator/denominator in [0, 1/3], as an integer
    short of the exact value by at most 3 n + 2, and the count n of terms.

    Every division is a floor, so the sum is never above the exact value
    (the derivation, items 4 to 7).
    """
    a = (numerator << p) // denominator
    a2 = (a * a) >> p
    term = a
    total = 0
    n = 0
    while term:
        total += term // (2 * n + 1)
        term = (term * a2) >> p
        n += 1
    return total, n


@lru_cache(maxsize=None)
def _ln2_sum(p: int) -> tuple:
    """_atanh_sum of 1/3 at P bits: 2^P ln(2)/2, and its term count."""
    return _atanh_sum(1, 3, p)


def _reduce(x: float) -> tuple:
    """(M - D, M + D, k) with x = (M/D) 2^k exactly and M/D in [1/sqrt 2, sqrt 2).

    ``math.frexp`` gives x = m 2^e with m in [1/2, 1), exactly, subnormal
    numbers included, so M = m 2^53 is an integer in [2^52, 2^53).
    """
    m, e = math.frexp(x)
    big_m = int(m * _TWO_53)
    if big_m * big_m > 2 * _TWO_52 * _TWO_52:   # M/2^52 > sqrt 2
        return big_m - _TWO_53, big_m + _TWO_53, e
    return big_m - _TWO_52, big_m + _TWO_52, e - 1


@lru_cache(maxsize=1 << 16)
def log(x: float) -> float:
    """The natural logarithm of x, correctly rounded to nearest, ties to even.

    Returns -inf for 0, inf for inf, and nan for a negative number or nan, as
    ``math.log`` would raise for the first and the third.

    Raises
    ------
    ArithmeticError
        If the last stage cannot decide the rounding.  Ziv's strategy ends at
        some stage for every argument; this signals the argument that needs
        more than 1000 bits, which no binary64 argument is known to need.
    """
    x = float(x)
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    if math.isinf(x):
        return math.inf
    if x == 1.0:
        return 0.0
    num, den, k = _reduce(x)
    for p in _STAGES:
        s_f, n_f = _atanh_sum(abs(num), den, p)
        s_2, n_2 = _ln2_sum(p)
        v = 2 * ((s_f if num >= 0 else -s_f) + k * s_2)
        bound = 2 * (3 * n_f + 2) + 2 * abs(k) * (3 * n_2 + 2)
        low = (v - bound) / (1 << p)
        high = (v + bound) / (1 << p)
        if low == high:
            return low
    raise ArithmeticError(f"log({x!r}) needs more than {_STAGES[-1]} bits to round")
