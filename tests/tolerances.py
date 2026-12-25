"""Judgment values that only the tests use.

A tolerance that follows from a precision comes from a function of
:mod:`hifuku.precision`.  The values here are not derived: each is a choice
that a test makes, with its reason.
"""

#: The fixed log-likelihood gate, in nats, that the survey used before the gate
#: scaled with the alignment.  The default coefficient
#: (hifuku.constants.ARCHIVE_LOGL_MARGIN_COEFF) is chosen to give this margin
#: at 400 sites, and a test checks that it does.
ARCHIVE_LOGL_MARGIN: float = 100.0
