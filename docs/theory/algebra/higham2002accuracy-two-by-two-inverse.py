"""Derive the rounding error of the closed-form inverse of a 2 x 2 matrix
whose entries are differences of floating-point numbers, as the chart's
trilateration constants compute it.

The computation
---------------
The chart's vertices P1, P2, P3 are pairs of binary64 numbers, read as
exact reals.  The two matrices are

    A = 2 [P2 - P1; P3 - P1]   (rows),       M = [P1 - P3, P2 - P3]   (columns),

and each entry is one rounded subtraction, times 2 for A, which is exact.
For M = [[a, b], [c, d]] in binary64, in this order:

    det~ = fl(fl(a d) - fl(b c)),
    inverse~ = [[fl(d / det~), fl(-b / det~)], [fl(-c / det~), fl(a / det~)]],

the negations exact.  Python and JavaScript perform these operations alike,
so they give the same bits.

Result
------
With u the unit roundoff, gamma_k = k u / (1 - k u), and the cancellation
ratio kappa = (|a d| + |b c|) / |a d - b c| of the exact entries:

    det~ = det (1 + eps),  |eps| <= gamma_4 kappa,

and if gamma_4 kappa < 1, each computed entry of the inverse is within a
relative error

    e_inv = ((1 + u)^2 - 1 + gamma_4 kappa) / (1 - gamma_4 kappa)

of the exact entry of the inverse of the exact matrix.  The code bounds
kappa from computed values (item 4): with S~ = fl(|fl(a d)| + |fl(b c)|),

    kappa <= S_up / (|det~| - gamma_4 S_up),   S_up = S~ / ((1 - gamma_3)(1 - u)),

when the denominator is positive.  u, kappa, S~ and det~ are free symbols.

Ref: higham2002accuracy (eq. (2.4), the standard model; Lemma 3.1 and
Lemma 3.3, gamma_k + gamma_j + gamma_k gamma_j <= gamma_(k+j)).
Implemented in hifuku.anchor_triangle.trilateration_arrays and
docs/app/chart.js.
"""
import sympy as sp

a, b, c, d = sp.symbols("a b c d", real=True)
da, db, dc, dd, d1, d2, d3, dq = sp.symbols("delta_a delta_b delta_c delta_d "
                                            "delta_1 delta_2 delta_3 delta_q", real=True)
u, kappa = sp.symbols("u kappa", positive=True)


def gamma(k):
    return k * u / (1 - k * u)


# 1. The adjugate form is the inverse.
Mx = sp.Matrix([[a, b], [c, d]])
det = a * d - b * c
adj_inv = sp.Matrix([[d, -b], [-c, a]]) / det
assert (Mx * adj_inv).applyfunc(sp.simplify) == sp.eye(2)
print("1. [[d, -b], [-c, a]] / (a d - b c) is the inverse")

# 2. The determinant.  Each entry carries one rounding, (1 + delta), and each
#    product one more, so fl(a d) = a d (1 + theta_3) and fl(b c) =
#    b c (1 + theta_3').  With the subtraction,
#    det~ - det = (a d theta_3 - b c theta_3') + delta_3 (det + a d theta_3 - b c theta_3'),
#    so |det~ - det| <= gamma_3 (|a d| + |b c|) + u (|det| + gamma_3 (|a d| + |b c|))
#                    <= (u + gamma_3 + u gamma_3)(|a d| + |b c|)
#                    <= gamma_4 (|a d| + |b c|),
#    using |det| <= |a d| + |b c| and Lemma 3.3 with gamma_1 >= u.
t3, t3p = sp.symbols("theta_3 theta_3p", real=True)
det_tilde = (a * d * (1 + t3) - b * c * (1 + t3p)) * (1 + d3)
assert sp.expand(det_tilde - det - ((a * d * t3 - b * c * t3p)
                                   + d3 * (det + a * d * t3 - b * c * t3p))) == 0
# u <= gamma_1, and gamma_1 + gamma_3 + gamma_1 gamma_3 <= gamma_4 (Lemma 3.3):
# 1 + gamma_k = 1 / (1 - k u), so the left side is
# 1 / ((1 - u)(1 - 3u)) - 1, and (1 - u)(1 - 3u) - (1 - 4u) = 3 u^2 >= 0.
assert sp.simplify(gamma(1) - u - u**2 / (1 - u)) == 0
for k in (1, 3, 4):
    assert sp.simplify(1 + gamma(k) - 1 / (1 - k * u)) == 0
assert sp.simplify(gamma(1) + gamma(3) + gamma(1) * gamma(3)
                   - (1 / ((1 - u) * (1 - 3 * u)) - 1)) == 0
assert sp.expand((1 - u) * (1 - 3 * u) - (1 - 4 * u)) == 3 * u**2
print("2. det~ = det (1 + eps), |eps| <= gamma_4 kappa")

# 3. One entry of the inverse.  The numerator y is an entry, carrying
#    (1 + delta_y); the division carries (1 + delta_q):
#    x~ = y (1 + delta_y)(1 + delta_q) / (det (1 + eps)), and the exact entry
#    is y / det, so x~ / x - 1 = ((1 + delta_y)(1 + delta_q) - (1 + eps)) / (1 + eps),
#    whose modulus is at most ((1 + u)^2 - 1 + |eps|) / (1 - |eps|).
y, dy, eps = sp.symbols("y delta_y eps", real=True)
x_tilde = y * (1 + dy) * (1 + dq) / (det * (1 + eps))
rel = sp.simplify(x_tilde / (y / det) - 1)
assert sp.simplify(rel - ((1 + dy) * (1 + dq) - (1 + eps)) / (1 + eps)) == 0
e_inv = ((1 + u)**2 - 1 + gamma(4) * kappa) / (1 - gamma(4) * kappa)
print("3. e_inv =", e_inv)

# 4. kappa from computed values.  fl(a d) = a d (1 + theta_3), so
#    |a d| <= |fl(a d)| / (1 - gamma_3), and likewise |b c|; their sum S
#    computed with one more rounding is S~ = (|fl(a d)| + |fl(b c)|)(1 + delta),
#    so S <= S~ / ((1 - gamma_3)(1 - u)) = S_up.  By item 2,
#    |det| >= |det~| - gamma_4 S >= |det~| - gamma_4 S_up, and kappa = S / |det|
#    is at most S_up / (|det~| - gamma_4 S_up) when that denominator is positive.
#    Each step uses |1 + theta_k| >= 1 - gamma_k.
S_t, det_t = sp.symbols("S_tilde det_tilde", positive=True)
S_up = S_t / ((1 - gamma(3)) * (1 - u))
kappa_up = S_up / (det_t - gamma(4) * S_up)
# The bound grows with S_up and falls with |det~|, so a larger S_up or a
# smaller |det~| never gives a smaller bound.
assert sp.simplify(sp.diff(kappa_up, S_t) - det_t / ((1 - gamma(3)) * (1 - u))
                   / (det_t - gamma(4) * S_up)**2) == 0
assert sp.simplify(sp.diff(kappa_up, det_t) + S_up / (det_t - gamma(4) * S_up)**2) == 0
print("4. kappa <=", sp.simplify(kappa_up))
