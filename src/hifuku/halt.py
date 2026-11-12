"""The QD-score halt rule.

The QD-score of an archive (Pugh et al. 2016) is the sum over its filled
niches of each elite's log-likelihood above an offset.  Here the offset is
the lowest elite the survey has held, so the whole archive counts.  The
driver records, at every checkpoint, the sum ``S`` and the count ``N`` of
the elite log-likelihoods and the running minimum ``m``, so the QD-score of
any checkpoint under any later offset is ``S - N * m`` exactly.

The growth exponent at a checkpoint at ``v`` variations, against the half
checkpoint ``h``, is ``beta = log2(Q_v / Q_h) / log2(v / v_h)``: a doubling
of effort multiplies the QD-score by ``2**beta``.  A survey halts when
``beta <= tau``, counting only checkpoints at least
``HALT_QD_GUARD_DOUBLINGS`` doublings past its first.

When a budget ends before the halt, three accumulation functions (Soberon
and Llorente 1993) are fitted to the survey's QD-score history and each
gives the variations at which its growth exponent reaches ``tau``.  The
forms are derived in
``docs/theory/algebra/soberon1993accumulation-growth-exponent.py``.  The
three disagree when extrapolated, so the message reports them as a range.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, curve_fit

from hifuku.constants import HALT_QD_GUARD_DOUBLINGS


def qd_scores(sums, counts, offset: float) -> np.ndarray:
    """The QD-score of each checkpoint, read with one offset."""
    return np.asarray(sums, float) - np.asarray(counts, float) * float(offset)


def _half(variations: np.ndarray, i: int) -> int | None:
    """The strictly earlier checkpoint whose variation count is nearest half
    of checkpoint ``i``'s, or None when there is none."""
    if i <= 0:
        return None
    return int(np.argmin(np.abs(variations[:i] - variations[i] / 2.0)))


def growth_exponent(variations, qd, i: int) -> float | None:
    """The growth exponent at checkpoint ``i``, or None when undecided.

    Undecided when there is no earlier checkpoint, when the half checkpoint
    has no variations, or when either QD-score is not positive.
    """
    variations = np.asarray(variations, float)
    qd = np.asarray(qd, float)
    h = _half(variations, i)
    if h is None or variations[h] <= 0.0 or qd[h] <= 0.0 or qd[i] <= 0.0:
        return None
    return math.log2(qd[i] / qd[h]) / math.log2(variations[i] / variations[h])


def past_guard(variations, i: int) -> bool:
    """True when checkpoint ``i`` is at least ``HALT_QD_GUARD_DOUBLINGS``
    doublings past the first checkpoint with positive variations."""
    variations = np.asarray(variations, float)
    positive = variations[variations > 0.0]
    return bool(positive.size and variations[i] >= positive[0] * 2.0 ** (
        HALT_QD_GUARD_DOUBLINGS))


def qd_halts(variations, sums, counts, minima, i: int, tau: float) -> bool:
    """True when the survey halts at checkpoint ``i`` under the QD-score rule.

    The offset is the running minimum at ``i``.  A checkpoint before the
    guard, or with an undecided growth exponent, does not halt.
    """
    variations = np.asarray(variations, float)
    if not past_guard(variations, i):
        return False
    qd = qd_scores(sums, counts, float(np.asarray(minima)[i]))
    beta = growth_exponent(variations, qd, i)
    return beta is not None and beta <= tau


def _exponential(v, a, b):
    return a * (1.0 - np.exp(-b * v))


def _clench(v, a, b):
    return a * v / (1.0 + b * v)


def _logarithmic(v, a, z):
    return np.log1p(z * a * v) / z


#: The three accumulation functions, by name.  Each takes ``(v, p0, p1)``.
MODELS = {"negative exponential": _exponential,
          "Clench (Michaelis-Menten)": _clench,
          "logarithmic": _logarithmic}


def _start(name, v, q):
    """A starting point for the fit, from the first and last points."""
    if name == "negative exponential":
        return 2.0 * q[-1], 1.0 / v[-1]
    if name == "Clench (Michaelis-Menten)":
        return 2.0 * q[0] / v[0], 1.0 / v[-1]
    return 2.0 * q[0] / v[0], 1.0 / q[-1]


def fit_models(variations, qd) -> dict:
    """Fit each accumulation function by least squares on ``log Q``.

    Only checkpoints with positive variations and positive QD-score are
    used.  A model whose fit fails, or that has fewer than three points to
    fit, is left out of the result.
    """
    v = np.asarray(variations, float)
    q = np.asarray(qd, float)
    keep = (v > 0.0) & (q > 0.0)
    v, q = v[keep], q[keep]
    out = {}
    if v.size < 3:
        return out
    for name, f in MODELS.items():
        try:
            with np.errstate(invalid="ignore", divide="ignore",
                             over="ignore"):
                p, _ = curve_fit(lambda x, a, b: np.log(f(x, a, b)), v,
                                 np.log(q), p0=_start(name, v, q),
                                 maxfev=20000)
            if np.all(np.isfinite(p)) and np.all(p > 0.0):
                out[name] = (float(p[0]), float(p[1]))
        except (RuntimeError, ValueError, FloatingPointError):
            continue
    return out


def variations_to_tau(model: str, params, tau: float) -> float | None:
    """Variations at which a fitted model's growth exponent reaches ``tau``."""
    a, b = params
    if model == "Clench (Michaelis-Menten)":
        return (1.0 / tau - 1.0) / b
    if model == "negative exponential":
        # math.expm1 overflows above about 709; s/expm1(s) is far below any
        # tau by 700, so the bracket holds the root.
        x = brentq(lambda s: s / math.expm1(s) - tau, 1e-12, 700.0)
        return x / b
    if model == "logarithmic":
        # Solve in w = ln(u): the root spans many orders of magnitude.  At
        # w = 690 the growth exponent is far below any tau in (0, 1).
        w = brentq(lambda w: math.exp(w) / ((1.0 + math.exp(w))
                                            * math.log1p(math.exp(w))) - tau,
                   -27.0, 690.0)
        return math.exp(w) / (b * a)
    return None


def _count(n: float) -> str:
    """A variation count to two significant figures, in words for millions."""
    if n >= 1e6:
        return f"{float(f'{n / 1e6:.2g}'):g} million"
    return f"{float(f'{n:.2g}'):,.0f}"


def budget_message(variations, qd, beta, tau: float) -> str:
    """The warning for a survey whose budget ended before the halt."""
    spent = _count(float(np.asarray(variations)[-1]))
    if beta is None:
        head = (f"The growth of the QD-score has not been measured past the "
                f"guard after {spent} variations, so the survey could not "
                f"halt.")
    else:
        head = (f"The QD-score is still growing (beta = {beta:.2f} per "
                f"doubling at {spent} variations); the landscape has not "
                f"settled to tau = {tau:g}.")
    fits = fit_models(variations, qd)
    projected = []
    for name, params in fits.items():
        try:
            target = variations_to_tau(name, params, tau)
        except (ValueError, ZeroDivisionError, OverflowError, RuntimeError):
            continue
        if target is not None and math.isfinite(target):
            projected.append(f"about {_count(target)} ({name})")
    if not projected:
        return head + " No growth model could be fitted to project the cost."
    return (head + " Projected total variations to reach it: "
            + ", ".join(projected) + ". The models disagree by design; "
            "read them as a range, not an estimate.")
