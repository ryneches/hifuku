"""The smoothed likelihood surface: Shepard's normalized average with
Wendland's compactly supported C2 function as the weight.

Wendland (1995), Table 1, gives for space dimension d <= 3 the function

    phi(r) = (1 - r)_+^4 (4 r + 1),

positive definite on R^3 (so on the plane), with 2k = 2 continuous
derivatives at zero and k + l - 1 = 3 at r = 1 (Lemma 2.4, l = 3, k = 1).
With support h, the surface at a point x of the plane is

    f(x) = sum_i phi(|x - x_i| / h) v_i / sum_i phi(|x - x_i| / h),

over the elites x_i with values v_i, Shepard's normalized average
(shepard1968) with phi in place of his weight.  The script checks:

1. phi(0) = 1, phi(1) = 0, and phi'(1) = phi''(1) = phi'''(1) = 0: the
   weight falls to zero at the support with three continuous derivatives.
2. phi'(0) = 0: phi has no odd term of degree one, so the weight of a
   point is smooth (C2) at the point itself (Lemma 2.4).
3. phi >= 0 and phi is decreasing on [0, 1]: a nearer elite never weighs
   less.
4. f reproduces a constant, and f is a convex combination of the values,
   so min v <= f <= max v: the surface adds no peak or pit that the
   elites do not hold.
5. phi(0) is finite, so f(x_j) is not v_j once another elite lies within
   h of x_j: the surface smooths, where Shepard's own weight, 1/d near a
   point, interpolates.
6. The sum of weights is zero exactly where no elite lies within h, so the
   mask of the surface is the set of points with no elite within h.

The support h is a free symbol: the theory does not fix it.  No measured
number enters.
"""
import sympy as sp

r = sp.symbols("r", nonnegative=True)
h = sp.symbols("h", positive=True)
phi = (1 - r) ** 4 * (4 * r + 1)          # on [0, 1]; zero beyond

# 1. Values and derivatives at the ends of the support.
assert phi.subs(r, 0) == 1
assert phi.subs(r, 1) == 0
for n in (1, 2, 3):
    assert sp.simplify(sp.diff(phi, r, n).subs(r, 1)) == 0
assert sp.simplify(sp.diff(phi, r, 4).subs(r, 1)) != 0
print("1. phi(0) = 1; phi and its first three derivatives vanish at r = 1   ok")

# 2. No term of degree one, so phi'(0) = 0.
poly = sp.Poly(sp.expand(phi), r)
assert poly.coeff_monomial(r) == 0
assert sp.diff(phi, r).subs(r, 0) == 0
print("2. phi has no linear term: phi'(0) = 0, smooth at the point   ok")

# 3. phi >= 0 and decreasing on [0, 1]: phi'(r) = -20 r (1 - r)^3.
dphi = sp.factor(sp.diff(phi, r))
assert sp.simplify(dphi - (-20 * r * (1 - r) ** 3)) == 0
t = sp.symbols("t", positive=True)     # r = t / (1 + t) covers (0, 1)
assert sp.simplify(dphi.subs(r, t / (1 + t)) * (1 + t) ** 4 + 20 * t) == 0
assert sp.simplify(phi.subs(r, t / (1 + t)) * (1 + t) ** 5 - (5 * t + 1)) == 0
print("3. phi' = -20 r (1 - r)^3 <= 0 and phi >= 0 on [0, 1]   ok")

# 4. Normalized weights: a constant is reproduced, and f is a convex
#    combination of the values, so it lies between their least and greatest.
w1, w2, w3 = sp.symbols("w1 w2 w3", positive=True)
v1, v2, v3, c = sp.symbols("v1 v2 v3 c", real=True)
weights = (w1, w2, w3)
f = sum(w * v for w, v in zip(weights, (v1, v2, v3))) / sum(weights)
assert sp.simplify(f.subs({v1: c, v2: c, v3: c}) - c) == 0
coefficients = [sp.simplify(sp.diff(f, v)) for v in (v1, v2, v3)]
assert sp.simplify(sum(coefficients) - 1) == 0
assert all(sp.simplify(k - w / sum(weights)) == 0 for k, w in zip(coefficients, weights))
print("4. f reproduces a constant and is a convex combination of the values   ok")

# 5. Not an interpolant: at x_1, with a second elite at distance d < h.
d = sp.symbols("d", positive=True)
w_at = phi.subs(r, d / h)
f_at_1 = (1 * v1 + w_at * v2) / (1 + w_at)
assert sp.simplify(f_at_1 - v1 - w_at * (v2 - v1) / (1 + w_at)) == 0
assert sp.simplify(w_at.subs(d, h / 2) - sp.Rational(3, 16)) == 0
print("5. f(x_1) = v_1 + phi(d/h)(v_2 - v_1)/(1 + phi(d/h)): smoothing, not interpolation   ok")

# 6. The mask: phi > 0 on [0, 1) and phi = 0 at 1 and beyond, so the sum of
#    weights at x is zero exactly when every elite is at distance h or more.
assert sp.simplify(phi.subs(r, t / (1 + t))) != 0
print("6. the sum of weights vanishes exactly where no elite lies within h   ok")
