"""The tolerances that only the tests use.

A tolerance that follows from a precision comes from a function of
:mod:`hifuku.precision`.  This module holds the rest: the values that a test
chooses, each with its reason, and the rule by which a test widens a bound
of :mod:`hifuku.precision` to compare two computed values.
"""

#: The fixed log-likelihood gate, in nats, that the survey used before the gate
#: scaled with the alignment.  The default coefficient
#: (hifuku.constants.ARCHIVE_LOGL_MARGIN_COEFF) is chosen to give this margin
#: at 400 sites, and a test checks that it does.
ARCHIVE_LOGL_MARGIN: float = 100.0


def two_readings(bound):
    """Return the largest difference of two readings that each lie within
    ``bound`` of the exact value.

    A function of :mod:`hifuku.precision` bounds the distance of one computed
    value from the exact value.  A test that compares the value it computes
    with a value pinned on another machine, or computed by another engine,
    compares two such readings.  Neither reading is exact, so by the triangle
    inequality they differ by at most twice the bound.  ``bound`` can be a
    float or a numpy array.
    """
    return 2 * bound
