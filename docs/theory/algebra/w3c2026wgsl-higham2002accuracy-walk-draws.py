"""Derive how far the WGSL walk's normal draw and scale factor can lie from the
CUDA walk's, for the same uniform draws.

The draws
---------
Both engines draw float32 uniforms u = j 2^-24, j an integer in [0, 2^24),
bit for bit alike.

Normal (branch slide).  CUDA: with u1 floored at F = fl32(1e-20),
    z_c = fl32( fl32(sqrt(-2 ln u1)) fl32(cos(2 pi u2)) ),
the log, the square root and the cosine in float64.  WGSL, in float32:
    L = log(u1),  q = max(0, -2 L),  r = sqrt(q),
    theta = clamp(fl32(TWO_PI v), -P, P),  v = u2 - 1/2 (exact),
    c = -cos(theta),  z_w = fl32(r c),
with TWO_PI = fl32(2 pi) and P the largest float32 not above pi, because
cos(2 pi u2) = -cos(2 pi (u2 - 1/2)) and the specification states the accuracy
of cos only on [-pi, pi].

Scale factor (branch scale).  CUDA: c_c = fl32(exp(fl64((u - 1/2) w))).  WGSL:
the float32 rounding of the float-float value 1 + ff_expm1(ff_mul_f(W, u - 1/2)),
W the float64 w split into two float32 parts, for w <= 1.

Result
------
Normal: |z_w - z_c| <= |c_w| D_r + r_c D_c + u (|z_w| + |z_c|) with
    D_r = min(D_q / r_c, sqrt(D_q)) + s r_w + u r_c,
    D_q = 2 D_L + 2 v (-2 ln u1),
    D_L = 2^-21 for u1 in [1/2, 1), and 3 * 2^-23 |ln u1| below 1/2,
    D_c = 2^-11 + pi (2u + u^2) + 2^-22 + u + 4v,
where s = (1 + 2 * 2^-23)(1 + 5/2 * 2^-23) - 1 is the relative error of sqrt as
1 / inverseSqrt, u = 2^-24 and v = 2^-53.  The bound is a function of u1 alone.

Scale factor: the two engines' unrounded values lie within
    e_c = (v + 2v) c + |U| v c  (CUDA: the product, exp within one unit),
    e_w = rho_x |c - 1| + (delta_c + eps_m) |U| c + eps_a c  (WGSL)
of the exact exp(U), U = (u - 1/2) w.  Their float32 roundings to nearest
are equal unless the exact value lies within e_c + e_w of a float32 rounding
boundary (a midpoint of two float32 values).

The argument
------------
1. The reduction of the angle: cos(2 pi u2) = -cos(2 pi (u2 - 1/2)), and
   u2 - 1/2 is exact in float32 for u2 = j 2^-24.  fl32(TWO_PI v) lies within
   pi (2u + u^2) of 2 pi v for |v| <= 1/2; the clamp at P moves theta by at
   most one unit of pi, 2^-22; cos is 1-Lipschitz.  WGSL's cos adds 2^-11 on
   [-pi, pi] (w3c2026wgsl, section 15.7.4.1); CUDA's float64 angle and cos add
   at most 4v, and its rounding to float32 u.  So |c_w - c_c| <= D_c.
2. The radius: WGSL's log (section 15.7.4.1) errs by at most D_L; -2 L is
   exact; CUDA's float64 log, product and square root add at most 2v of q.
   For a, b >= 0, |sqrt(a) - sqrt(b)| <= |a - b| / sqrt(b) and
   <= sqrt(|a - b|), checked below.  WGSL's sqrt errs by s relative
   (inverseSqrt 2 ULP, division 2.5 ULP), CUDA's rounding to float32 by u.
3. The product: z_w - z_c = (r_w - r_c) c_w + r_c (c_w - c_c), checked
   below, and each engine rounds its product once, u relative.
4. The scale factor: exp(U(1 + d)) = exp(U) exp(U d), so a relative error d of
   U moves the factor by about |U| |d| c; the rest follows from the bounds
   of ff_expm1 (rho_x), ff_mul_f and ff_add, and of float64 exp.  Two values
   within e_c and e_w of one exact value round alike unless a rounding
   boundary lies between them.

No measured number enters; 2^-21, 3 ULP, 2 ULP, 2.5 ULP and 2^-11 are the
accuracies the specification states.

Ref: w3c2026wgsl (section 15.7.4.1); higham2002accuracy (Theorem 2.2,
model (2.4)); joldes2017tight; muller2022formalization.
Implemented in hifuku.precision.normal_draw_error and scale_factor_band, and
hifuku/wgsl/draws.wgsl.
"""
import sympy as sp

# 1. The reduction of the angle.
u2 = sp.Symbol("u2", real=True)
assert sp.simplify(sp.cos(2 * sp.pi * u2) + sp.cos(2 * sp.pi * (u2 - sp.Rational(1, 2)))) == 0
P = sp.Float(3.1415925025939941, 30)            # the largest float32 below pi
assert P < sp.pi and sp.pi - P < sp.Rational(1, 2**21)
print("1. cos(2 pi u2) = -cos(2 pi (u2 - 1/2)); P < pi within 2^-21")

# 2. The square root, as a Lipschitz bound in two forms.
a, b = sp.symbols("a b", positive=True)
lhs = (sp.sqrt(a) - sp.sqrt(b)) ** 2
assert sp.simplify((a - b) ** 2 / (sp.sqrt(a) + sp.sqrt(b)) ** 2 - lhs) == 0
# (a - b)^2 / (sqrt a + sqrt b)^2 <= (a - b)^2 / b and <= |a - b|, the second
# because (sqrt a - sqrt b)^2 <= |sqrt a - sqrt b| (sqrt a + sqrt b) = |a - b|.
assert sp.expand((sp.sqrt(a) - sp.sqrt(b)) * (sp.sqrt(a) + sp.sqrt(b)) - (a - b)) == 0
print("2. |sqrt a - sqrt b| <= min(|a - b| / sqrt b, sqrt |a - b|)")

# 3. The product.
r_w, r_c, c_w, c_c = sp.symbols("r_w r_c c_w c_c", real=True)
assert sp.expand(r_w * c_w - r_c * c_c - ((r_w - r_c) * c_w + r_c * (c_w - c_c))) == 0
print("3. r_w c_w - r_c c_c = (r_w - r_c) c_w + r_c (c_w - c_c)")

# 4. The scale factor: a relative change d of U changes exp(U) by the factor
#    exp(U d), within |U d| exp(|U d|) of 1.
U, d = sp.symbols("U d", real=True)
assert sp.simplify(sp.exp(U * (1 + d)) - sp.exp(U) * sp.exp(U * d)) == 0
w = sp.Symbol("w", positive=True)
# u - 1/2 lies in [-1/2, 1/2), so |U| <= w / 2, inside the domain of ff_expm1
# (x <= 1/2) for w <= 1.
assert (w / 2).subs(w, 1) <= sp.Rational(1, 2)
print("4. exp(U (1 + d)) = exp(U) exp(U d); |U| <= w / 2 <= 1/2 for w <= 1")
