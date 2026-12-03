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
with J the smallest integer >= 0 such that 2^J >= w, the float32 rounding of
the float-float value b^(2^J), b = 1 + ff_expm1(ff_mul_f(W, u - 1/2)), formed
by J squarings, W the float64 value w 2^-J split into two float32 parts.

Result
------
Normal: |z_w - z_c| <= |c_w| D_r + r_c D_c + u (|z_w| + |z_c|) with
    D_r = min(D_q / r_c, sqrt(D_q)) + s r_w + (u + v) r_c,
    D_q = 2 D_L + 2 v (-2 ln u1),
    D_L = 2^-21 for u1 in [1/2, 1), and 3 * 2^-23 |ln u1| below 1/2,
    D_c = 2^-11 + pi (2u + u^2) + 2^-22 + u + (4 pi + 3) v,
where s = (1 + 5/2 * 2^-23) / (1 - 2 * 2^-23) - 1 is the relative error of
sqrt as 1 / inverseSqrt, u = 2^-24 and v = 2^-53.  The bound is a function of
u1 alone.

Scale factor: the two engines' unrounded values lie within
    e_c = (v + 2v) c + |U| v c  (CUDA: the product, exp within one unit),
    e_w = ((1 + r_b)^(2^J) (1 + eps_m)^(2^J - 1) - 1) c  (WGSL), with
    r_b = (rho_x |b - 1| + A_x + (delta_c + eps_m) |U 2^-J| b) / b + eps_a,
of the exact exp(U), U = (u - 1/2) w, b = exp(U 2^-J).  Their float32 roundings to nearest
are equal unless the exact value lies within e_c + e_w of a float32 rounding
boundary (a midpoint of two float32 values).

The argument
------------
1. The reduction of the angle: cos(2 pi u2) = -cos(2 pi (u2 - 1/2)), and
   u2 - 1/2 is exact in float32 for u2 = j 2^-24.  fl32(TWO_PI v) lies within
   pi (2u + u^2) of 2 pi v for |v| <= 1/2; the clamp at P moves theta by at
   most one unit of pi, 2^-22; cos is 1-Lipschitz.  WGSL's cos adds 2^-11 on
   [-pi, pi] (w3c2026wgsl, section 15.7.4.1).  CUDA forms the angle as
   fl64(fl64(2 pi) u2): the float64 value of pi is within v pi of pi, and
   the product rounds once, so the angle is within 2 pi (2v + v^2) of
   2 pi u2; its cos, within one unit in the last place, adds 2v, and
   (4 pi + 3) v covers the two; its rounding to float32 adds u.  So
   |c_w - c_c| <= D_c.
2. The radius: WGSL's log (section 15.7.4.1) errs by at most D_L; -2 L is
   exact; CUDA's float64 log, within one unit, adds at most 2v of q, and its
   square root rounds once, v of r_c.  For a, b >= 0,
   |sqrt(a) - sqrt(b)| <= |a - b| / sqrt(b) and <= sqrt(|a - b|), checked
   below.  WGSL's sqrt is 1 / inverseSqrt: inverseSqrt within 2 ULP, a
   relative e1 <= 2 * 2^-23, makes the reciprocal off by a factor of at most
   1 / (1 - e1), and the division adds 2.5 ULP, so s = (1 + e2) / (1 - e1) - 1
   with e2 = 5/2 * 2^-23.  CUDA's rounding of r to float32 adds u r_c.
3. The product: z_w - z_c = (r_w - r_c) c_w + r_c (c_w - c_c), checked
   below, and each engine rounds its product once, u relative.
4. The scale factor: exp(U(1 + d)) = exp(U) exp(U d), so a relative error d of
   U moves the factor by about |U| |d| c.  With 2^J >= w, the argument
   U 2^-J lies in [-1/2, 1/2], inside the domain of ff_expm1, and W = w 2^-J
   is exact before its split.  The base b carries the relative error r_b from
   the bounds of ff_expm1 (rho_x, A_x), ff_mul_f and ff_add; exp(U) =
   b^(2^J), and each of the J squarings doubles the exponent of (1 + r_b) and
   adds one factor (1 + eps_m), 2^J - 1 of them in all.  Two values within e_c
   and e_w of one exact value round alike unless a rounding boundary lies
   between them.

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
# CUDA's angle: (2 pi (1 + d1)) u2 (1 + d2) with |d1|, |d2| <= v differs from
# 2 pi u2 by 2 pi u2 ((1 + d1)(1 + d2) - 1), at most 2 pi (2v + v^2) for u2 < 1.
v_s, d1, d2 = sp.symbols("v d1 d2", real=True)
angle_error = 2 * sp.pi * u2 * ((1 + d1) * (1 + d2) - 1)
worst = angle_error.subs({d1: v_s, d2: v_s, u2: 1})
assert sp.expand(worst - 2 * sp.pi * (2 * v_s + v_s ** 2)) == 0
v53 = sp.Rational(1, 2**53)
assert (2 * sp.pi * (2 * v_s + v_s ** 2) + 2 * v_s).subs(v_s, v53) <= ((4 * sp.pi + 3) * v_s).subs(v_s, v53)
print("   CUDA's angle is within 2 pi (2v + v^2) of 2 pi u2; with the cos, (4 pi + 3) v "
      "covers both")

# WGSL's sqrt as 1 / inverseSqrt: a relative error d of the reciprocal root
# (|d| <= e1) and e of the division (|e| <= e2) give the factor
# (1 + e) / (1 + d), largest at e = e2, d = -e1.
e1, e2, dd, ee = sp.symbols("e1 e2 dd ee", real=True)
factor = (1 + ee) / (1 + dd)
assert sp.diff(factor, ee).subs({dd: 0}) > 0 and sp.simplify(sp.diff(factor, dd) + factor / (1 + dd)) == 0
s_rel = (1 + e2) / (1 - e1) - 1
print("   WGSL's sqrt: relative error at most", s_rel)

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
J = sp.Symbol("J", integer=True, nonnegative=True)
assert sp.simplify(sp.exp(U * 2**-J) ** (2**J) - sp.exp(U)) == 0
# u - 1/2 lies in [-1/2, 1/2), so |U 2^-J| <= w 2^-J / 2 <= 1/2 when 2^J >= w.
for w_value in (sp.Rational(1, 5), 1, sp.Rational(3, 2), 3, 64):
    J_value = max(0, int(sp.ceiling(sp.log(w_value, 2))))
    assert 2**J_value >= w_value and w_value * sp.Rational(1, 2**J_value) / 2 <= sp.Rational(1, 2)
# Squaring: a value (1 + r) b squared and rounded once is (1 + r)^2 (1 + e) b^2,
# so J squarings give (1 + r)^(2^J) and 2^J - 1 product factors.
r, e_sq, b_s = sp.symbols("r e_sq b", positive=True)
assert sp.expand(((1 + r) * b_s) ** 2 * (1 + e_sq) - (1 + r) ** 2 * (1 + e_sq) * b_s ** 2) == 0
exponents = [(1, 0)]
for _ in range(3):
    power, products = exponents[-1]
    exponents.append((2 * power, 2 * products + 1))
assert all(products == power - 1 for power, products in exponents)
print("4. exp(U) = exp(U 2^-J)^(2^J), |U 2^-J| <= 1/2 for 2^J >= w; J squarings: "
      "(1 + r_b)^(2^J) (1 + eps_m)^(2^J - 1)")
