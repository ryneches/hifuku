"""Mathematical constants of hifuku's tree metrics.

Each value follows from a derivation in docs/theory/algebra, and the module
computes it in float64 at import.  No value is a measurement or a tuning
choice.
"""
from __future__ import annotations

from decimal import Decimal, localcontext

#: The working precision of the computations here, in decimal digits.  It is
#: more than twice the 17 digits that identify a float64, so the final
#: rounding to float64 is correct.
_DIGITS = 40


def _quartet_x_star() -> float:
    """Return x*, the positive root of ``h(x) = (x - 2) e^x + 4/3``, in float64.

    The method is Newton's iteration from x = 2 in decimal arithmetic at
    ``_DIGITS`` digits, until a step is below 10^-35, then one rounding to the
    nearest float64.  On (1, oo) h is increasing and convex, and the root lies
    in (1, 2), so the iteration from 2 decreases monotonically to the root.
    """
    with localcontext() as context:
        context.prec = _DIGITS
        x = Decimal(2)
        four_thirds = Decimal(4) / 3
        tolerance = Decimal(10) ** -35
        while True:
            e = x.exp()
            step = ((x - 2) * e + four_thirds) / ((x - 1) * e)
            x -= step
            if abs(step) < tolerance:
                return float(x)


#: The scaled length x* where the Fisher information of the quartet
#: distribution with respect to ln x has its maximum, so where a relative change
#: of length moves the distribution most.  It is the positive root of
#: (x - 2) e^x + 4/3 = 0, which is 2 + W_0(-4 / (3 e^2)).  The tree-scaled
#: length is x = k_F c / s, with s the mean total quartet length of the tree and
#: k_F = x* r_F a constant of each framework.  r_F is the geometric mean of
#: s_A / cbar_A over the anchor trees, computed from the anchors and not stored
#: here.  So a quartet of an anchor at its mean central length cbar_A gets x
#: near x*.  Derived in docs/theory/algebra/
#: endres2003metric-tavare1986-quartet-scale-and-rate.py, section 1.
QUARTET_X_STAR: float = _quartet_x_star()
