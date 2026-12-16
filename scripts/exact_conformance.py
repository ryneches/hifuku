"""Write the conformance fixtures of the JavaScript package @hifuku/exact.

``make fixtures`` runs this script and ``scripts/phylo_conformance.py``.  No
other target runs it: the fixtures
are committed, and ``tests/test_exact_conformance.py`` fails while they
differ from what this script writes.

Each fixture holds inputs and the outputs of the Python or numpy function
that a module of the package matches, with the versions of Python, numpy and
mpmath that computed them.  The fixtures are in ``packages/exact/conformance/``
and are part of the package, so its tests need nothing else of Hifuku.  A test
makes sure that the files are current.

The test writes the fixtures again on its own machine and compares, so every
machine must write the same inputs.  They are therefore made from integers
alone: the random generator draws integers, and each float is built from
them by exact operations (``math.ldexp``, an integer divided by a power of
two) or by Python's arithmetic, one rounded operation at a time.  numpy's
normal and uniform draws, its powers and its other functions that call the
platform's math library give different last bits on different platforms,
and a compiler may fuse a multiplication and an addition inside numpy, so
none of them makes an input.

    python scripts/exact_conformance.py
"""
from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "packages" / "exact" / "conformance"


def _reference() -> dict:
    import mpmath
    return {"python": platform.python_version(), "numpy": np.__version__,
            "mpmath": mpmath.__version__}


def _fractions(rng, size: int) -> list:
    """size numbers k / 2^53 in [0, 1), each exact, from integer draws."""
    return [int(k) / 2 ** 53 for k in rng.integers(0, 2 ** 53, size=size, dtype=np.int64)]


def _uniform(rng, low: float, high: float, size: int) -> list:
    """size numbers in [low, high), each low + (high - low) u in Python."""
    return [low + (high - low) * u for u in _fractions(rng, size)]


def _magnitudes(rng, low_exp: int, high_exp: int, size: int, signed: bool = False) -> list:
    """size numbers m 2^e, m in [1, 2) with 52 drawn bits and e drawn from
    [low_exp, high_exp), each exact; with a drawn sign when signed."""
    out = []
    for k, e, s in zip(rng.integers(0, 2 ** 52, size=size, dtype=np.int64),
                       rng.integers(low_exp, high_exp, size=size),
                       rng.integers(0, 2, size=size)):
        value = math.ldexp(1.0 + int(k) / 2 ** 52, int(e))
        out.append(-value if signed and s else value)
    return out


def _rng_state(generator) -> dict:
    s = generator.bit_generator.state
    return {"state": str(s["state"]["state"]), "inc": str(s["state"]["inc"]),
            "has_uint32": int(s["has_uint32"]), "uinteger": int(s["uinteger"])}


def sum_fixture() -> dict:
    """math.fsum of values over about 40 decades, with near cancellations."""
    rng = np.random.default_rng(1234)
    cases = []
    for _ in range(200):
        n = int(rng.integers(0, 51))
        values = _magnitudes(rng, -66, 67, n, signed=True)
        values += [-v * (1 + 1e-15) for v in values[: n // 3]]
        cases.append({"values": values, "sum": math.fsum(values)})
    return {"fsum": cases}


def stats_fixture() -> dict:
    """np.quantile with the linear method, at 21 levels."""
    rng = np.random.default_rng(1235)
    levels = np.array([k / 20 for k in range(21)])
    cases = []
    for _ in range(100):
        x = np.sort(np.array(_uniform(rng, -1600.0, -1400.0, int(rng.integers(1, 61)))))
        cases.append({"sorted": x.tolist(), "levels": levels.tolist(),
                      "result": np.quantile(x, levels).tolist()})
    return {"quantile": cases}


def format_fixture() -> dict:
    """format(x, ".17g") and float.hex, of values that include ties of the
    17th digit, float32 values, zeros, subnormal values and extremes."""
    rng = np.random.default_rng(1236)
    values = [0.0, -0.0, 1.0, -1.0, 1e-5, 123456789.0, 1e17, 0.1, 2.5e-7, 1e-4,
              9.999999e16, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308]
    values += [float(np.float32(v)) for v in _magnitudes(rng, -40, 20, 150)]
    values += _magnitudes(rng, -40, 20, 150)
    values += [-v for v in _magnitudes(rng, -1000, 1000, 50)]
    # repr changes notation at 1e-4 and 1e16, so values near both edges.
    edges = [1e-4, 9.999999999999999e-05, 0.00012, 1e16, 9999999999999998.0, 1.0000000000000002e16,
             123456789012345.6, 1234567890123456.0, 0.5, 5.0, 100.0, 1e22, 2.5e-5]
    return {"g17": [{"value": v, "text": format(v, ".17g")} for v in values],
            "hex": [{"value": v, "text": v.hex()} for v in values],
            "repr": [{"value": v, "text": repr(v)} for v in values + edges + [-v for v in edges]]}


def round_fixture() -> dict:
    """Python's round of halves, near halves and ordinary values."""
    rng = np.random.default_rng(1237)
    values = [k / 2 for k in range(-21, 22)]
    values += [math.nextafter(k + 0.5, math.inf) for k in range(-5, 5)]
    values += [math.nextafter(k + 0.5, -math.inf) for k in range(-5, 5)]
    values += _uniform(rng, -1e6, 1e6, 100)
    values += [float(2 ** 52 + 1), float(2 ** 53), 4503599627370495.5]
    return {"round": [{"value": v, "result": round(v)} for v in values]}


def pcg64_fixture() -> dict:
    """numpy's PCG64 states and Generator.integers(0, n), for bounds up to
    a prime near 10^6."""
    cases = []
    for seed in (0, 1, 12345):
        g = np.random.default_rng(seed)
        case = {"initial": _rng_state(g), "blocks": []}
        for n in (1, 2, 3, 7, 100, 4097, 999983):
            case["blocks"].append({"n": n, "draws": g.integers(0, n, size=40).tolist()})
        case["final"] = _rng_state(g)
        cases.append(case)
    return {"cases": cases}


def seedsequence_fixture() -> dict:
    """SeedSequence(seed).generate_state(8) and the state of
    np.random.default_rng(seed), for seeds of one to five 32-bit words."""
    seeds = [0, 1, 2, 12345, 2**32 - 1, 2**32, 2**32 + 7, 2**63 - 1, 2**64 - 1,
             2**64 + 5, 2**96 + 3, 2**127 + 11, 2**128 + 2**64 + 1, 3**80]
    cases = []
    for seed in seeds:
        state = np.random.default_rng(seed).bit_generator.state["state"]
        cases.append({"seed": str(seed),
                      "words": np.random.SeedSequence(seed).generate_state(8).tolist(),
                      "state": str(state["state"]), "inc": str(state["inc"])})
    return {"cases": cases}


def splitmix64_fixture() -> dict:
    """SplitMix64 of small integers, of large ones, and of the 64-bit wrap,
    as tree_io.leaf_value; the 64-bit values are decimal strings."""
    from hifuku.tree_io import leaf_value
    rng = np.random.default_rng(1238)
    seeds = list(range(64)) + [2 ** 63, 2 ** 64 - 1, 2 ** 64 - 0x9E3779B97F4A7C15]
    seeds += [int(v) for v in rng.integers(0, 2 ** 63, size=50, dtype=np.int64)]
    return {"splitmix64": [{"seed": str(s), "value": str(leaf_value(s))} for s in seeds]}


def xoroshiro_fixture() -> dict:
    """xoroshiro128+ words and jumps from SplitMix64 seeds, as
    wgsl.xoroshiro.next_word and jump; the 64-bit values are decimal strings."""
    from hifuku.wgsl import xoroshiro
    cases = []
    for seed in (0, 1, 12345, 2 ** 64 - 1):
        z = xoroshiro._splitmix64(seed)
        state = [z, z]
        start = [str(w) for w in state]
        words = [str(xoroshiro.next_word(state)) for _ in range(40)]
        after_words = [str(w) for w in state]
        xoroshiro.jump(state)
        cases.append({"state": start, "words": words, "after_words": after_words,
                      "after_jump": [str(w) for w in state]})
    return {"cases": cases}


def linalg_fixture() -> dict:
    """substitution.jacobi_eigh of random symmetric matrices of the sizes of
    nucleotide and amino-acid models and of a diagonal matrix with a repeated
    eigenvalue; and anchor_triangle._inverse_2x2."""
    from hifuku.anchor_triangle import _inverse_2x2
    from hifuku.constants import JACOBI_MAX_SWEEPS
    from hifuku.substitution import jacobi_eigh
    rng = np.random.default_rng(1239)
    eigh = []
    for n in (1, 2, 3, 4, 4, 5, 8, 20, 20):
        a = np.array(_uniform(rng, -2.0, 2.0, n * n)).reshape(n, n)
        S = (a + a.T) / 2
        eigvals, U = jacobi_eigh(S.tolist())
        eigh.append({"S": S.tolist(), "eigvals": list(eigvals), "U": [list(r) for r in U]})
    S = np.diag([1.0, 2.0, 1.0, 3.0]).tolist()
    eigvals, U = jacobi_eigh(S)
    eigh.append({"S": S, "eigvals": list(eigvals), "U": [list(r) for r in U]})
    inverse = []
    for _ in range(50):
        m = _magnitudes(rng, -16, 17, 4, signed=True)
        inverse.append({"m": m, "inverse": [float(v) for v in _inverse_2x2(*m)]})
    return {"jacobi_max_sweeps": JACOBI_MAX_SWEEPS, "eigh": eigh, "inverse2x2": inverse}


def _log_reference(x: float) -> float:
    """ln x correctly rounded, from mpmath at 1200 bits.  The value is within
    2^-1100 of ln x, and both ends of that interval round to the same binary64
    number, so that number is the correctly rounded result."""
    import mpmath
    with mpmath.workprec(1200):
        y = mpmath.log(mpmath.mpf(x))
        eps = mpmath.mpf(2) ** -1100
        low, high = float(y - eps), float(y + eps)
    assert low == high, x
    return low


def log_fixture() -> dict:
    """ln x correctly rounded for the extremes of binary64, arguments next to
    1, powers of 2, the arguments of the distance corrections of neighbor
    joining (1 - 4p/3 and 1 - p - p^2/5 for p = i/n), and random bit patterns
    and fractions."""
    rng = np.random.default_rng(1240)
    values = [5e-324, 1e-320, 2.2250738585072014e-308, 1.7976931348623157e308,
              0.5, 2.0, 3.0, 10.0, math.e, math.pi, 0.1, 1e-300, 1e300]
    values += [1.0 + math.ldexp(k, -52) for k in range(1, 40)]
    values += [1.0 - math.ldexp(k, -53) for k in range(1, 40)]
    values += [math.ldexp(1.0, k) for k in range(-1074, 1024, 37) if k]
    for n in range(1, 400, 37):
        for i in range(n):
            p = i / n
            if p < 0.75:
                values.append(1.0 - (4.0 / 3.0) * p)
            arg = 1.0 - p - 0.2 * p * p
            if arg > 0.0:
                values.append(arg)
    bits = rng.integers(1, 0x7FF0000000000000, size=800, dtype=np.int64)
    values += [float(v) for v in bits.view(np.float64)]
    values += _fractions(rng, 800)
    values = sorted({v for v in values if v > 0.0 and v != 1.0 and math.isfinite(v)})
    return {"log": [{"x": v, "log": _log_reference(v)} for v in values]}


FIXTURES = {
    "sum.json": sum_fixture,
    "stats.json": stats_fixture,
    "format.json": format_fixture,
    "round.json": round_fixture,
    "pcg64.json": pcg64_fixture,
    "seedsequence.json": seedsequence_fixture,
    "splitmix64.json": splitmix64_fixture,
    "xoroshiro.json": xoroshiro_fixture,
    "linalg.json": linalg_fixture,
    "log.json": log_fixture,
}


def text_of(name: str) -> str:
    """The text of the fixture ``name``, with the reference's versions."""
    value = {"reference": _reference(), **FIXTURES[name]()}
    return json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in FIXTURES:
        (TARGET / name).write_text(text_of(name))
    print(f"wrote {len(FIXTURES)} fixtures to {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
