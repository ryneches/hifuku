"""hifuku.correctly_rounded.log is ln x correctly rounded to nearest.

The reference values are the conformance fixture of @hifuku/exact, which
scripts/exact_conformance.py computes with mpmath at 1200 bits and checks
for an unambiguous rounding.  The browser's log is tested against the same
values, so the two agree bit for bit.
"""
import json
import math
from pathlib import Path

from hifuku.correctly_rounded import log

ROOT = Path(__file__).resolve().parents[1]
_CASES = json.loads((ROOT / "packages" / "exact" / "conformance" / "log.json").read_text())["log"]


def test_log_is_correctly_rounded():
    wrong = [(c["x"], c["log"], log(c["x"])) for c in _CASES if log(c["x"]) != c["log"]]
    assert wrong[:5] == []
    assert len(_CASES) > 4000


def test_log_of_the_special_values():
    assert log(1.0) == 0.0
    assert log(0.0) == -math.inf
    assert log(-0.0) == -math.inf
    assert log(math.inf) == math.inf
    assert math.isnan(log(-1.0))
    assert math.isnan(log(math.nan))


def test_log_reads_integers_and_numpy_floats_as_floats():
    import numpy as np
    assert log(2) == log(2.0) == log(np.float64(2.0))
