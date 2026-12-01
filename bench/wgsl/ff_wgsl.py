"""DRAFT: WGSL helpers for float-float (double-single) arithmetic.

helpers(mode) returns WGSL source for the error-free transformations, float-float
add, multiply and divide, a float-float log and a float32 log.  mode selects how
TwoSum obtains its error term:

- "barrier": the float form of Knuth's TwoSum, with each intermediate passed
  through op(), a bitcast and an OR with a zero read at run time, so that the
  compiler cannot simplify across it.  A defense, not a guarantee.
- "int": the error term computed in integers.  a, b and s = a + b are decoded
  into sign, exponent and significand, aligned to the smallest exponent, and
  a + b - s is formed modulo 2^32.  The true error is below 2^31 units of the
  smallest exponent, so the residue is exact and converts to f32 exactly.
  Integer arithmetic in WGSL is exact, so the result does not depend on how
  the compiler treats floating-point expressions.

TwoProduct uses fma in both modes.
"""
import math

import numpy as np


def lit(x):
    return f"{np.float32(x)!r}f".replace("np.float32(", "").replace(")", "")


def ff_const(x):
    hi = np.float32(x)
    lo = np.float32(x - np.float64(hi))
    return f"vec2<f32>({lit(hi)}, {lit(lo)})"


K_FF = 9
K_32 = 5

BARRIER_SUM = """
@group(0) @binding(7) var<storage, read> opq: array<u32, 1>;
fn op(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | opq[0]); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = op(a + b); let bb = op(s - a);
    return vec2<f32>(s, (a - op(s - bb)) + (b - bb));
}
"""

INT_SUM = """
// Significand and exponent of x, as x = M 2^E with M an integer below 2^24.
// Zero gets E = 1000, so that it never sets the smallest exponent.
fn decode(x: f32) -> vec3<i32> {
    let bits = bitcast<u32>(x);
    let ef = i32((bits >> 23u) & 0xffu);
    let frac = i32(bits & 0x7fffffu);
    var m = frac; var e = -149;
    if (ef != 0) { m = frac | 0x800000; e = ef - 150; }
    if (m == 0) { e = 1000; }
    return vec3<i32>(select(1, -1, (bits >> 31u) == 1u), m, e);
}
// M 2^shift modulo 2^32, with the sign applied, as wrapping u32.
fn aligned(d: vec3<i32>, emin: i32) -> u32 {
    if (d.y == 0) { return 0u; }
    let sh = d.z - emin;
    var v = 0u;
    if (sh < 32) { v = u32(d.y) << u32(sh); }
    if (d.x < 0) { v = 0u - v; }
    return v;
}
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let da = decode(a); let db = decode(b);
    if (da.y == 0) { return vec2<f32>(b, 0.0); }
    if (db.y == 0) { return vec2<f32>(a, 0.0); }
    // Far apart: the sum is the larger operand and the error the smaller.
    if (da.z - db.z > 26) { return vec2<f32>(a, b); }
    if (db.z - da.z > 26) { return vec2<f32>(b, a); }
    let ds = decode(s);
    let emin = min(min(da.z, db.z), ds.z);
    let r = bitcast<i32>(aligned(da, emin) + aligned(db, emin) - aligned(ds, emin));
    return vec2<f32>(s, ldexp(f32(r), emin));
}
"""


FMA_PROD = """
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b; return vec2<f32>(p, fma(a, b, -p));
}
"""

# Dekker's TwoProduct with the split done by masking bits: the high part keeps
# the top 12 bits of the significand and the low part is the exact remainder,
# so each of the four partial products has at most 24 bits and is exact.  The
# error term is accumulated with two_sum, so it does not rely on fma or on
# the compiler keeping the order of floating-point operations.
SPLIT_PROD = """
fn split(a: f32) -> vec2<f32> {
    let hi = bitcast<f32>(bitcast<u32>(a) & 0xfffff000u);
    return vec2<f32>(hi, a - hi);
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let x = split(a); let y = split(b);
    var e = two_sum(x.x * y.x, -p);
    let t1 = two_sum(e.x, x.x * y.y); e = vec2<f32>(t1.x, e.y + t1.y);
    let t2 = two_sum(e.x, x.y * y.x); e = vec2<f32>(t2.x, e.y + t2.y);
    return vec2<f32>(p, (e.x + e.y) + x.y * y.y);
}
"""


def helpers(mode, prod="fma"):
    coef_ff = ", ".join(ff_const(1.0 / (2 * k + 1)) for k in range(K_FF + 1))
    coef_32 = ", ".join(lit(1.0 / (2 * k + 1)) for k in range(K_32 + 1))
    return ((BARRIER_SUM if mode == "barrier" else INT_SUM)
            + (FMA_PROD if prod == "fma" else SPLIT_PROD) + f"""
const LN2 = {ff_const(math.log(2.0))};
const CFF = array<vec2<f32>, {K_FF + 1}>({coef_ff});
const C32 = array<f32, {K_32 + 1}>({coef_32});

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {{ return two_sum(a, b); }}
fn ff_add(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {{
    let s = two_sum(x.x, y.x); let t = two_sum(x.y, y.y);
    let u = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(u.x, u.y + t.y);
}}
fn ff_mul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {{
    let p = two_prod(x.x, y.x);
    return quick_two_sum(p.x, p.y + (x.x * y.y + x.y * y.x));
}}
fn ff_mul_f(x: vec2<f32>, b: f32) -> vec2<f32> {{
    let p = two_prod(x.x, b); return quick_two_sum(p.x, p.y + x.y * b);
}}
fn ff_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{
    let q1 = a.x / b.x;
    let r = ff_add(a, -ff_mul_f(b, q1));
    let q2 = r.x / b.x;
    let r2 = ff_add(r, -ff_mul_f(b, q2));
    return ff_add(quick_two_sum(q1, q2), vec2<f32>(r2.x / b.x, 0.0));
}}
fn log_ff(x: vec2<f32>) -> vec2<f32> {{
    let fr = frexp(x.x);
    var e = fr.exp;
    var m = vec2<f32>(ldexp(x.x, -e), ldexp(x.y, -e));
    if (m.x < 0.70710678) {{ m = m * 2.0; e = e - 1; }}
    let t = ff_div(ff_add(m, vec2<f32>(-1.0, 0.0)), ff_add(m, vec2<f32>(1.0, 0.0)));
    let t2 = ff_mul(t, t);
    var p = CFF[{K_FF}];
    for (var k: i32 = {K_FF - 1}; k >= 0; k = k - 1) {{ p = ff_add(ff_mul(p, t2), CFF[k]); }}
    return ff_add(ff_mul(t, p) * 2.0, ff_mul_f(LN2, f32(e)));
}}
fn log_32(x: f32) -> f32 {{
    let fr = frexp(x);
    var e = fr.exp; var m = fr.fract;
    if (m < 0.70710678) {{ m = m * 2.0; e = e - 1; }}
    let t = (m - 1.0) / (m + 1.0); let t2 = t * t;
    var p = C32[{K_32}];
    for (var k: i32 = {K_32 - 1}; k >= 0; k = k - 1) {{ p = p * t2 + C32[k]; }}
    return 2.0 * t * p + LN2.x * f32(e) + LN2.y * f32(e);
}}
// A product as a mantissa in [0.5, 1), its low part, and an exponent in z.
fn renorm(m: vec2<f32>, e: f32) -> vec4<f32> {{
    let fr = frexp(m.x);
    return vec4<f32>(fr.fract, ldexp(m.y, -fr.exp), e + f32(fr.exp), 0.0);
}}
""")


def touch(mode):
    """A statement that keeps the barrier binding in the automatic layout."""
    return "_ = opq[0];" if mode == "barrier" else ""
