"""What a WebGPU device does where WGSL leaves it a choice, and how it meets
the accuracy rules that WGSL does fix.

Each probe is one WGSL expression evaluated over the inputs ``x[i]``,
``y[i]`` and ``z[i]``, and it is data: its source, its inputs, and what it
allows.  There are two kinds.

- A *rule* probe checks an accuracy rule of the specification (section
  15.7.4.1).  For each input it holds the exact result, as float64, and the
  interval of results the rule allows.  A result outside its interval is a
  violation, and ``worst`` is the largest error as a fraction of the
  half-width of the interval: at most 1 on a device within the rule.
- A *behavior* probe records a choice that the specification leaves to the
  device (section 15.7.2 and 15.7.5): the rounding mode, whether ``fma`` is
  fused, whether subnormal values are flushed, whether signed zero is kept,
  whether the compiler reassociates.  It holds the output words of each
  named outcome, and a result that matches none is ``"other"``.

:func:`profile` runs every probe on this process's device, with the adapter's
information, features and limits, and the support of each float-float
variant.  The tests check the rule probes; ``scripts/bench.py`` records the
profile with every run; ``scripts/web_export.py`` writes the same probes for
the browser, which runs them on its own device.

Ref: w3c2026wgsl (sections 15.7.2 to 15.7.6).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: The kernel of every probe.  ``PRELUDE`` holds any function the expression
#: calls, ``OUT`` the type of the result.
KERNEL = """PRELUDE
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> z: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<OUT>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&x)) {
        _ = y[i];
        _ = z[i];
        out[i] = EXPRESSION;
    }
}
"""

#: The number of inputs of each rule probe.
RULE_INPUTS = 2048


@dataclass(frozen=True, eq=False)
class Probe:
    """One expression, its inputs, and what it allows.

    A rule probe has ``exact``, ``lo`` and ``hi``; a behavior probe has
    ``outcomes``, which maps each name to the output words it gives.
    """

    name: str
    expression: str
    x: np.ndarray
    y: np.ndarray | None = None
    z: np.ndarray | None = None
    out: str = "f32"
    prelude: str = ""
    rule: str = ""
    exact: np.ndarray | None = None
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    outcomes: dict = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return "rule" if self.exact is not None else "behavior"

    @property
    def source(self) -> str:
        return (KERNEL.replace("PRELUDE", self.prelude).replace("OUT", self.out)
                .replace("EXPRESSION", self.expression))

    def inputs(self) -> list:
        x = np.ascontiguousarray(self.x, dtype=np.float32)
        zero = np.zeros_like(x)
        return [x] + [zero if v is None else np.ascontiguousarray(v, dtype=np.float32)
                      for v in (self.y, self.z)]

    def with_expression(self, expression: str) -> Probe:
        """The same probe with another expression, for a test that breaks it."""
        return Probe(**{**self.__dict__, "expression": expression})


# -- rounding on the host ------------------------------------------------------

def ulp(exact) -> np.ndarray:
    """ULP of each float64 value in f32, as section 15.7.4 defines it.

    The smallest gap between two f32 values that bracket x: 2^(k-23) for x
    in (2^k, 2^(k+1)), and 2^(k-24) when |x| is exactly 2^k, where the gap
    below is the smaller one.  For normal values only.
    """
    exact = np.abs(np.asarray(exact, dtype=np.float64))
    mantissa, exponent = np.frexp(exact)
    k = exponent - 1
    return np.where(mantissa == 0.5, np.exp2(k - 24.0), np.exp2(k - 23.0))


def neighbors(exact) -> tuple[np.ndarray, np.ndarray]:
    """The f32 values just below and just above each float64 value.

    Both are the value itself when f32 holds it.  These are the correctly
    rounded results of section 15.7.4.
    """
    exact = np.asarray(exact, dtype=np.float64)
    nearest = exact.astype(np.float32)
    up = np.where(nearest.astype(np.float64) < exact,
                  np.nextafter(nearest, np.float32(np.inf)), nearest)
    down = np.where(nearest.astype(np.float64) > exact,
                    np.nextafter(nearest, np.float32(-np.inf)), nearest)
    return np.minimum(down, up).astype(np.float64), np.maximum(down, up).astype(np.float64)


def rounded(exact: float, mode: str) -> np.float32:
    """``exact`` rounded to f32 in one rounding mode.

    The modes are ``nearest-even``, ``nearest-away``, ``toward-zero``,
    ``upward`` and ``downward``.
    """
    down, up = (float(v[()]) for v in neighbors(exact))
    if down == up:
        return np.float32(down)
    if mode == "upward":
        return np.float32(up)
    if mode == "downward":
        return np.float32(down)
    if mode == "toward-zero":
        return np.float32(down if exact > 0 else up)
    if exact - down != up - exact:
        return np.float32(down if exact - down < up - exact else up)
    if mode == "nearest-away":
        return np.float32(up if exact > 0 else down)
    even = down if (np.float32(down).view(np.uint32) & 1) == 0 else up
    return np.float32(even)


def _words(values, out: str = "f32") -> list:
    dtype = np.float32 if out == "f32" else np.int32
    return [int(w) for w in np.asarray(values, dtype=dtype).view(np.uint32)]


# -- the rule probes -----------------------------------------------------------

def _floats(rng, n, low, high, signed=True):
    """Random f32 values (1 + f) 2^e, e uniform in [low, high]."""
    values = (1.0 + rng.random(n)) * np.exp2(rng.integers(low, high + 1, n))
    if signed:
        values *= rng.choice([-1.0, 1.0], n)
    return values.astype(np.float32)


def _rule(name, expression, rule, x, exact, lo, hi, y=None, z=None, out="f32"):
    return Probe(name, expression, x, y, z, out=out, rule=rule,
                 exact=np.asarray(exact, np.float64), lo=np.asarray(lo, np.float64),
                 hi=np.asarray(hi, np.float64))


def _correctly_rounded(name, expression, rule, x, exact, y=None, z=None):
    lo, hi = neighbors(exact)
    return _rule(name, expression, rule, x, exact, lo, hi, y, z)


def _within(name, expression, rule, x, exact, half_width, y=None):
    return _rule(name, expression, rule, x, exact, exact - half_width, exact + half_width, y)


def rule_probes(n: int = RULE_INPUTS) -> list:
    """The probes of the accuracy rules the kernels rely on, ``n`` inputs each.

    The references are float64.  For ``+``, ``-`` and ``*`` the operands
    have exponents in [-14, 14], so that float64 holds the exact result; for
    the other functions the float64 error is below 2^-52 relative, far
    inside the f32 bounds.
    """
    probes = []
    rng = np.random.default_rng(1)
    a, b = _floats(rng, n, -14, 14), _floats(rng, n, -14, 14)
    b[: n // 4] = (-a[: n // 4].astype(np.float64)
                   * (1 + rng.normal(0, 1e-5, n // 4))).astype(np.float32)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    for name, op, exact in (("add", "+", a64 + b64), ("subtract", "-", a64 - b64),
                            ("multiply", "*", a64 * b64)):
        probes.append(_correctly_rounded(name, f"x[i] {op} y[i]",
                                         f"x {op} y: Correctly rounded", a, exact, b))

    rng = np.random.default_rng(2)
    a, b = _floats(rng, n, -40, 40), _floats(rng, n, -40, 40)
    q = a.astype(np.float64) / b.astype(np.float64)
    probes.append(_within("divide", "x[i] / y[i]",
                          "x / y: 2.5 ULP for |y| in the range [2^-126, 2^126]",
                          a, q, 2.5 * ulp(q), b))

    rng = np.random.default_rng(3)
    a = rng.uniform(-80.0, 80.0, n).astype(np.float32)     # exp(x) stays normal
    e = np.exp(a.astype(np.float64))
    probes.append(_within("exp", "exp(x[i])", "exp(x): 3 + 2 * |x| ULP", a, e,
                          (3.0 + 2.0 * np.abs(a.astype(np.float64))) * ulp(e)))

    rng = np.random.default_rng(4)
    inside = rng.uniform(0.5, 2.0, n // 2).astype(np.float32)
    outside = _floats(rng, n, -100, 100, signed=False)
    outside = outside[(outside < 0.5) | (outside > 2.0)][: n - len(inside)]
    a = np.concatenate([inside, outside])
    g = np.log(a.astype(np.float64))
    near = (a >= 0.5) & (a <= 2.0)
    probes.append(_within("log", "log(x[i])",
                          "log(x): Absolute error at most 2^-21 when x is in the interval "
                          "[0.5, 2.0].  3 ULP when x is outside the interval [0.5, 2.0].",
                          a, g, np.where(near, 2.0 ** -21, 3.0 * ulp(g))))

    rng = np.random.default_rng(5)
    a = rng.uniform(-math.pi, math.pi, n).astype(np.float32)
    a = np.clip(a, np.float32(-3.1415925), np.float32(3.1415925))
    probes.append(_within("cos", "cos(x[i])", "cos(x): Absolute error at most 2^-11 when "
                          "x is in the interval [-pi, pi]", a,
                          np.cos(a.astype(np.float64)), np.full(len(a), 2.0 ** -11)))

    rng = np.random.default_rng(6)
    a = _floats(rng, n, -100, 100, signed=False)
    r = 1.0 / np.sqrt(a.astype(np.float64))
    probes.append(_within("inverse_sqrt", "inverseSqrt(x[i])", "inverseSqrt(x): 2 ULP",
                          a, r, 2.0 * ulp(r)))
    s = np.sqrt(a.astype(np.float64))
    # inverseSqrt is within 2 ULP, at most 2^-22 relative, and the division
    # adds 2.5 ULP of its result, at most 2.5 2^-23 relative.
    probes.append(_within("sqrt", "sqrt(x[i])", "sqrt(x): Inherited from 1.0 / inverseSqrt(x)",
                          a, s, 4.5 * 2.0 ** -23 * (1 + 2.0 ** -21) * s))

    # Functions whose exact result is an f32 value: the correctly rounded
    # result is that value.
    rng = np.random.default_rng(8)
    a = _floats(rng, n, -20, 20)
    a[: n // 8] = np.round(a[: n // 8]) + 0.5      # halfway cases for round
    b, c = _floats(rng, n, -20, 20), _floats(rng, n, -20, 20)
    k = rng.integers(-60, 61, n).astype(np.float32)
    a64, b64, c64 = (v.astype(np.float64) for v in (a, b, c))
    for name, expression, rule, ref, second in (
            ("abs", "abs(x[i])", "abs(x): Correctly rounded", np.abs(a64), None),
            ("floor", "floor(x[i])", "floor(x): Correctly rounded", np.floor(a64), None),
            ("round", "round(x[i])", "round(x): Correctly rounded (halfway to even)",
             np.round(a64), None),
            ("min", "min(x[i], y[i])", "min(x, y): Correctly rounded",
             np.minimum(a64, b64), b),
            ("max", "max(x[i], y[i])", "max(x, y): Correctly rounded",
             np.maximum(a64, b64), b),
            ("ldexp", "ldexp(x[i], i32(y[i]))", "ldexp(x, y): Correctly rounded",
             np.ldexp(a64, k.astype(np.int64)), k),
            ("frexp_fract", "frexp(x[i]).fract",
             "frexp(x): Correctly rounded, when x is zero or normal", np.frexp(a64)[0], None),
            ("frexp_exp", "f32(frexp(x[i]).exp)",
             "frexp(x): Correctly rounded, when x is zero or normal",
             np.frexp(a64)[1].astype(np.float64), None)):
        probes.append(_rule(name, expression, rule, a, ref, ref, ref, second))
    probes.append(_rule("clamp", "clamp(x[i], min(y[i], z[i]), max(y[i], z[i]))",
                        "clamp(x, low, high): Correctly rounded", a,
                        np.clip(a64, np.minimum(b64, c64), np.maximum(b64, c64)),
                        np.clip(a64, np.minimum(b64, c64), np.maximum(b64, c64)),
                        np.clip(a64, np.minimum(b64, c64), np.maximum(b64, c64)), b, c))

    # fma inherits from x * y + z, and section 15.7.5 lets an implementation
    # fuse; the result is a correct rounding of x y + z, or of p + z for a
    # correct rounding p of x y.  The interval is the hull of those values.
    rng = np.random.default_rng(9)
    a, b = _floats(rng, n, -7, 7), _floats(rng, n, -7, 7)
    c = (-(a.astype(np.float64) * b.astype(np.float64))
         * (1 + rng.normal(0, 1e-6, n))).astype(np.float32)
    product = a.astype(np.float64) * b.astype(np.float64)
    exact = product + c.astype(np.float64)
    ends = [*neighbors(exact)]
    for p in neighbors(product):
        ends.extend(neighbors(p + c.astype(np.float64)))
    probes.append(_rule("fma", "fma(x[i], y[i], z[i])", "fma(x, y, z): Inherited from "
                        "x * y + z, or fused (section 15.7.5)", a, exact,
                        np.minimum.reduce(ends), np.maximum.reduce(ends), b, c))

    # Section 15.7.6: "the value in T closest to truncate(X) and also exactly
    # representable in the original floating point type".
    rng = np.random.default_rng(10)
    edges = np.array([0.5, -0.5, 0.999999, -0.999999, 3e9, -3e9, 2.0 ** 31,
                      -(2.0 ** 31), 2.0 ** 31 - 128], dtype=np.float32)
    a = np.concatenate([_floats(rng, n - len(edges), -10, 29), edges])
    t = np.clip(np.trunc(a.astype(np.float64)), -(2.0 ** 31), 2.0 ** 31 - 128)
    probes.append(_rule("to_i32", "i32(x[i])", "i32(x): truncate, then clamp to the "
                        "nearest value f32 holds (section 15.7.6)", a, t, t, t, out="i32"))
    return probes


# -- the behavior probes -------------------------------------------------------

_MODES = ("nearest-even", "nearest-away", "toward-zero", "upward", "downward")


def _rounding(name, op, x, y):
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    exact = {"+": x.astype(np.float64) + y.astype(np.float64),
             "*": x.astype(np.float64) * y.astype(np.float64)}[op]
    outcomes = {}
    for mode in _MODES:
        outcomes.setdefault(tuple(_words([rounded(float(e), mode) for e in exact])), mode)
    return Probe(name, f"x[i] {op} y[i]", x, y,
                 outcomes={mode: list(words) for words, mode in outcomes.items()})


def _either(name, expression, x, kept, other_name, other, y=None, z=None, prelude="",
            out="f32", kept_name="kept"):
    return Probe(name, expression, np.asarray(x, np.float32),
                 None if y is None else np.asarray(y, np.float32),
                 None if z is None else np.asarray(z, np.float32), out=out, prelude=prelude,
                 outcomes={kept_name: _words(kept, out), other_name: _words(other, out)})


def behavior_probes() -> list:
    """The probes of what WGSL leaves to the device."""
    u = 2.0 ** -23
    a = 1.0 + 2.0 ** -12
    # Exact products with a quarter and three quarters of a unit in the last
    # place, so that the rounded product is the same under every rounding to
    # nearest, and the fused residual is 2^-25 or -2^-25.
    fx = [a, a]
    fy = [1.0 + 2.0 ** -13, 1.0 + 3 * 2.0 ** -13]
    p = [float(np.float32(rounded(fx[k] * fy[k], "nearest-even"))) for k in range(2)]
    residual = [fx[k] * fy[k] - p[k] for k in range(2)]
    tiny = 2.0 ** -140
    return [
        # Each rounding mode gives its own words on these sums: quarters and
        # three quarters of a unit in the last place, and two halfway cases.
        _rounding("rounding_add", "+", [1, 1, -1, -1, 1, 1 + u],
                  [0.75 * u, 0.25 * u, -0.75 * u, -0.25 * u, 0.5 * u, 0.5 * u]),
        _rounding("rounding_multiply", "*", [a, a, a, -a, -a],
                  [a, 1 + 2.0 ** -13, 1 + 3 * 2.0 ** -13, a, 1 + 3 * 2.0 ** -13]),
        # fma in three settings: written out, inside a function as the "fma"
        # TwoProduct has it, and with the product's rounding read from memory,
        # where the compiler cannot cancel it.  A compiler may fuse in one
        # and not in another (section 15.7.4.1: "Inherited from x * y + z").
        _either("fma_expression", "fma(x[i], y[i], -(x[i] * y[i]))", fx, residual,
                "unfused", [0, 0], fy, kept_name="fused"),
        _either("fma_function", "fma_residual(x[i], y[i])", fx, residual, "unfused",
                [0, 0], fy, prelude="fn fma_residual(a: f32, b: f32) -> f32 {\n"
                "    let p = a * b;\n    return fma(a, b, -p);\n}\n", kept_name="fused"),
        _either("fma_from_memory", "fma(x[i], y[i], z[i])", fx, residual, "unfused",
                [0, 0], fy, [-v for v in p], kept_name="fused"),
        # Subnormal values, which section 15.7.2 lets a device flush to zero.
        _either("subnormal_load", "x[i]", [tiny], [tiny], "flushed", [0.0]),
        _either("subnormal_add", "x[i] + y[i]", [tiny], [1.5 * tiny], "flushed", [0.0],
                [tiny / 2]),
        _either("subnormal_multiply", "x[i] * y[i]", [2.0 ** -70], [tiny], "flushed",
                [0.0], [2.0 ** -70]),
        _either("subnormal_ldexp", "ldexp(x[i], i32(y[i]))", [1.0], [tiny], "flushed",
                [0.0], [-140.0]),
        # frexp of a subnormal value, which the accuracy table does not cover.
        _either("frexp_subnormal", "f32(frexp(x[i]).exp)", [tiny], [-139.0], "flushed",
                [0.0], kept_name="exact"),
        # Section 15.7.2: "Implementations may ignore the sign field of a
        # floating point zero value."
        _either("signed_zero", "x[i] * y[i]", [-0.0, -1e-30], [-0.0, -0.0], "lost",
                [0.0, 0.0], [1.0, 1e-30]),
        # FastTwoSum's error term without the opaque zero of the float-float
        # library.  A compiler that regroups (x + y) - x as y (section 15.7.5)
        # returns zero.
        _either("reassociation", "y[i] - ((x[i] + y[i]) - x[i])", [1.0], [2.0 ** -30],
                "reassociated", [0.0], [2.0 ** -30], kept_name="not observed"),
    ]


# -- running them --------------------------------------------------------------

def check(probe: Probe, raw: bytes) -> dict:
    """What the output words ``raw`` of ``probe`` show.

    A rule probe gives ``violations``, the count of results outside their
    interval, ``worst``, the largest error as a fraction of the half-width of
    its interval (inf for a wrong exact result), and ``example``, the input
    and result of the worst violation, if any.  A behavior probe gives
    ``outcome``.
    """
    words = np.frombuffer(raw, dtype=np.uint32)
    if probe.kind == "behavior":
        listed = [int(w) for w in words]
        return {"outcome": next((name for name, want in probe.outcomes.items()
                                 if want == listed), "other"),
                "words": listed}
    exact, lo, hi = probe.exact, probe.lo, probe.hi
    assert exact is not None and lo is not None and hi is not None
    got = words.view(np.float32 if probe.out == "f32" else np.int32).astype(np.float64)
    outside = (got < lo) | (got > hi)
    half = np.maximum(exact - lo, hi - exact)
    error = np.abs(got - exact)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(half > 0, error / half, np.where(error == 0, 0.0, np.inf))
    worst = int(np.argmax(ratio))
    result = {"violations": int(outside.sum()), "worst": float(ratio[worst])}
    if outside.any():
        k = int(np.flatnonzero(outside)[np.argmax(ratio[outside])])
        result["example"] = {"inputs": [float(v[k]) for v in probe.inputs()],
                             "result": float(got[k]), "exact": float(exact[k])}
    return result


def run(probe: Probe) -> dict:
    """Run ``probe`` on this process's device, and :func:`check` its output."""
    from hifuku.wgsl.device import run_kernel
    inputs = probe.inputs()
    n = len(inputs[0])
    raw = run_kernel(probe.source, inputs, 4 * n, -(-n // 64), name=f"probe {probe.name}")
    return check(probe, raw)


def fma_summary(behavior: dict) -> str:
    """``fused``, ``unfused`` or ``mixed``, over the three fma probes."""
    seen = {behavior[name] for name in ("fma_expression", "fma_function", "fma_from_memory")
            if name in behavior}
    return seen.pop() if len(seen) == 1 else "mixed"


def subnormal_summary(behavior: dict) -> str:
    """``kept``, ``flushed`` or ``mixed``, over the subnormal probes."""
    seen = {v for k, v in behavior.items() if k.startswith("subnormal_")}
    return seen.pop() if len(seen) == 1 else "mixed"


def _json(value):
    """``value`` with every number and container as JSON holds it."""
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_json(v) for v in value]
        return sorted(items) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def adapter_description() -> dict:
    """The adapter's information, features and limits, as wgpu gives them."""
    from hifuku.wgsl.device import default_device
    device = default_device()
    return {"info": _json(dict(device.adapter.info)),
            "features": _json(set(device.adapter.features)),
            "limits": _json(dict(device.limits))}


def profile() -> dict:
    """The profile of this process's device: the adapter, the behavior and
    rule probes, and the support of each float-float variant.

    Raises whatever :func:`hifuku.wgsl.device.default_device` raises when
    there is no device.
    """
    from hifuku.wgsl.likelihood import variant_support
    behavior = {p.name: run(p)["outcome"] for p in behavior_probes()}
    rules = {}
    for p in rule_probes():
        result = run(p)
        rules[p.name] = {k: v for k, v in result.items() if k != "example"}
    support = variant_support()
    return {"schema": 1, **adapter_description(),
            "runtime": "wgpu-native", "behavior": behavior,
            "summary": {"rounding": behavior["rounding_add"],
                        "fma": fma_summary(behavior),
                        "subnormals": subnormal_summary(behavior),
                        "rules_met": all(r["violations"] == 0 for r in rules.values())},
            "rules": rules,
            "variants": support,
            "chosen": next((name for name, s in support.items() if s == "supported"), None)}


def report_lines(p: dict) -> list:
    """A profile in a few lines, for a log or the pytest header."""
    info = p["info"]
    s, b = p["summary"], p["behavior"]
    broken = [f"{name} ({r['violations']})" for name, r in p["rules"].items()
              if r["violations"]]
    fma = ", ".join(f"{k.removeprefix('fma_')} {b[k]}" for k in
                    ("fma_expression", "fma_function", "fma_from_memory"))
    lines = [f"{info.get('device') or info.get('vendor')} "
             f"({info.get('backend_type')}, {info.get('adapter_type')}; "
             f"{info.get('description') or 'no driver description'})",
             f"rounding: add {b['rounding_add']}, multiply {b['rounding_multiply']}; "
             f"fma: {s['fma']} ({fma}); subnormals: {s['subnormals']}; "
             f"signed zero: {b['signed_zero']}; reassociation: {b['reassociation']}",
             "accuracy rules: " + ("all met" if not broken
                                   else "outside the specification: " + ", ".join(broken))]
    lines += [f"{name}: {state}" for name, state in p["variants"].items()]
    return lines
