"""Bound the float64 readings of a record measure, a spanning tree and the
tree-space conformance fixture on the host.

Hifuku pins values that it computes on the host from stored data: the record
measure of hifuku.fidelity.measure_record, the extension factor of
SurveyView.show_mst, and the tree-space fixture of the JavaScript package.
Two platforms compute each value with the same formula, but numpy, BLAS and
the C library can add in other orders and round library functions in other
ways.  Each bound below is on one reading against the exact value of the
same formula.  Two readings thus differ by at most the sum of their bounds.

The steps, each in hifuku/precision/bounds.py:

1.  Lemma 3.3 in the form (1 + gamma_k)(1 + u) <= 1 + gamma_{k+1}.
2.  split_coordinate_error.  ordination.split_coordinates forms each
    coordinate as (L / sqrt(sum l^2)) l, with L = sqrt((1 - w) / 2).  L is the
    same float64 number on every platform, so the exact value uses it.  The
    squares round once each, the Python sum is within sigma of the exact sum
    of its terms, and the root, the division and the product round once
    each.  The computed coordinate is the exact one times a factor F,
    monotone in each rounding factor, so its extremes lie at the corners.
3.  coordinate_distance_error.  A direct distance sqrt(sum (a_i - b_i)^2)
    of W differences: the readings move each row by at most its error, so
    by the triangle inequality the distance of the readings is within the
    sum of the two row errors of the exact distance.  The computation rounds
    each difference and each square once, and the sum of W nonnegative terms
    is within gamma_{W-1} (4.4), so the squared distance is within
    gamma_{W+2}.  The root then gives a relative error of gamma_{W+3} at
    most.  A computed row norm is within gamma_{W+1} of the exact one.
4.  gram_squared_distance_error.  fidelity._squared_distances centers the
    rows and forms |a|^2 + |b|^2 - 2 a.b.  The centering moves both rows by
    the same vector, which leaves the exact distance unchanged, and rounds
    each centered coordinate once.  The error of the form expands into terms
    that (3.5) and Lemma 3.1 bound by g (|a|^2 + |b|^2), with
    g = gamma_{W+2} + u + (1 + u) gamma_W, because 2 |a.b| <= |a|^2 + |b|^2.
    A change D of the difference vector changes the squared distance by
    |D| (2 d + |D|) at most.
5.  spread_error.  The centroid identity
    sum (a - m')^2 = sum (a - m)^2 + n (m - m')^2, with m the exact mean, so
    a computed mean adds a nonnegative term.  The centering projection does
    not increase the Frobenius norm, so the square root of the spread moves by
    at most the Frobenius norm of the change of the readings.
6.  root_error.  sqrt(x') - sqrt(x) = (x' - x) / (sqrt(x') + sqrt(x)).
7.  order_statistic_error.  If each reading is within e of its exact value,
    then the k-th smallest reading is within e of the k-th smallest exact
    value: at least k readings are at most x_(k) + e, and at least n - k + 1
    readings are at least x_(k) - e.  The interpolation a + t (b - a), or
    b - (1 - t)(b - a) for t >= 1/2, is a convex combination, so it moves by
    e at most.  1 - t is exact for t in [1/2, 1] (Sterbenz), and the three
    roundings add gamma_3 (|b - a| + |result|).  The median of two values is
    (a + b) / 2, with one rounding.
8.  ratio_error.  a/b - A/B = a (B - b) / (b B) + (a - A) / B.
9.  tree_length_error.  Each spanning-tree length changes by at most the sum
    of the changes of its n - 1 edge lengths.  A minimum spanning tree length
    is the minimum over trees of such lengths, so it also changes by
    (n - 1) e at most for edge changes of e at most.  Suppose a second
    reading picks another tree T2, minimal for distances within e of the
    exact ones.  Then L(T2) <= L(T1) + 2 (n - 1) e in exact distances.
    If the exact gap of every edge swap is above 2 e, every reading picks
    the exact tree (the cycle property).
10. addition_error, from (2.5): |fl(a' + b') - (a' + b')| <= u |fl(a' + b')|.
    The tree-space map adds 0.01 sin(3 i) or 0.01 cos(5 i) to a coordinate.
    The library sine and cosine have a relative error lambda.  lambda has no
    derivation: it is a free symbol here, and HOST_TRIG_ERROR in
    hifuku/precision/assumptions.py sets its value as a stated assumption.
    product_reading_error: two readings fl(k1 q) and fl(k2 q) of one quotient
    q, with k1 and k2 within F relative, differ by
    (1 + F)(1 + u) / (1 - u) - 1 relative at most.
11. neighborhood_measure_error.  T = 1 - c n P / m, with
    c = 2 / (n k (2 n - 3 k - 1)) (Venna and Kaski, equations 1 and 2) and
    an integer penalty sum P.  The code rounds c, c n, P / m, the product
    and 1 - x once each.  The sum of integer penalties below 2^53 is exact.
    If two exactly tied distances change order, one penalty changes by at
    most the change of one rank, because r -> max(r - k, 0) is 1-Lipschitz.
12. Every bound vanishes when u, the coordinate error and lambda vanish.

u is a free symbol for the float64 unit roundoff, sigma for the relative error
of the Python sum, lambda for the relative error of the library sine and
cosine.  Term counts, norms and distances are free symbols.  No measured
number enters.

Ref: higham2002accuracy (model (2.4) and (2.5); Lemma 3.1; Lemma 3.3; (3.5);
(4.4); (4.10)).
Ref: venna2001neighborhood (equations 1 and 2).
Ref: smith2022robust (the minimum spanning tree extension factor).
Implements hifuku/precision/bounds.py.
"""
import sympy as sp


def check_zero(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


def check_nonnegative(name, expr):
    together = sp.factor(sp.together(sp.simplify(expr)))
    assert together.is_nonnegative, f"{name}: not shown nonnegative: {together}"
    print(f"  PASS  {name}")


def gamma(k, unit):
    """gamma_k = k u / (1 - k u), from Lemma 3.1."""
    return k * unit / (1 - k * unit)


u = sp.symbols("u", positive=True)

# ---------------------------------------------------------------------------
print("1. (1 + gamma_k)(1 + u) <= 1 + gamma_{k+1}")
# Write k u = p / (1 + p + q) and u = q / (1 + p + q) with p, q > 0, which is
# every case with (k + 1) u < 1.
p, q = sp.symbols("p q", positive=True)
ku, uu = p / (1 + p + q), q / (1 + p + q)
check_nonnegative("1 + gamma_{k+1} - (1 + gamma_k)(1 + u)",
                  (1 + (ku + uu) / (1 - ku - uu)) - (1 + ku / (1 - ku)) * (1 + uu))

# ---------------------------------------------------------------------------
print("2. A split coordinate is the exact one times a monotone factor")
S, l, L = sp.symbols("S l L", positive=True)      # sum of l^2, one length, scale
a, e1, e2, e3 = sp.symbols("a e1 e2 e3", positive=True)
# a: factor of the computed sum of squares, in [(1 - u)(1 - sigma),
# (1 + u)(1 + sigma)] (each square and the sum); e1, e2, e3: 1 + delta of the
# root, the division and the product.
exact = L / sp.sqrt(S) * l
computed = (L / (sp.sqrt(S * a) * e1)) * e2 * l * e3
F = e2 * e3 / (sp.sqrt(a) * e1)
check_zero("computed coordinate = exact coordinate * F", computed - exact * F)
for name, sym, power in (("a", a, sp.Rational(-1, 2)), ("e1", e1, -1),
                         ("e2", e2, 1), ("e3", e3, 1)):
    check_zero(f"dF/d{name} = ({power}) F / {name}", sp.diff(F, sym) - power * F / sym)
sigma = sp.symbols("sigma", positive=True)
high = (1 + u) ** 2 / ((1 - u) * sp.sqrt((1 - u) * (1 - sigma))) - 1
h = sp.symbols("h", positive=True)
first = sp.series(high.subs({u: h * u, sigma: h * sigma}), h, 0, 2).removeO()
check_zero("the upper corner is 7u/2 + sigma/2 to first order",
           sp.expand(first / h) - (sp.Rational(7, 2) * u + sigma / 2))

# ---------------------------------------------------------------------------
print("3. The root of a squared distance within gamma_k is within gamma_{k+1}")
g = sp.symbols("g", positive=True)              # gamma_{W+2}, below 1
check_nonnegative("(1 + g) - sqrt(1 + g) >= 0, so sqrt(1 + g)(1 + u) <= (1 + g)(1 + u)",
                  (1 + g) ** 2 - (1 + g))
z = sp.symbols("z", positive=True)
t = 1 / (1 + z)                                 # t = sqrt(1 - g), every t in (0, 1)
check_nonnegative("(g + u) - (1 - sqrt(1 - g)(1 - u)) >= 0, with g = 1 - t^2",
                  (1 - t ** 2) + u - (1 - t * (1 - u)))
# And g + u <= gamma_{W+3} by step 1, since (1 + g)(1 + u) - 1 >= g + u.

# ---------------------------------------------------------------------------
print("4. The Gram form: its error expands into bounded terms")
ni, nj, dot, th1, th2, d1, d2, e = sp.symbols("n_i n_j dot theta1 theta2 d1 d2 e",
                                               real=True)
computed_sq = ((ni * (1 + th1) + nj * (1 + th2)) * (1 + d1) - 2 * dot - 2 * e) * (1 + d2)
exact_sq = ni + nj - 2 * dot
expansion = (ni * ((1 + th1) * (1 + d1) * (1 + d2) - 1)
             + nj * ((1 + th2) * (1 + d1) * (1 + d2) - 1)
             - 2 * dot * d2 - 2 * e * (1 + d2))
check_zero("computed - exact = the four terms", computed_sq - exact_sq - expansion)
# Each bracket is a product of W + 2 factors, so within gamma_{W+2} (Lemma 3.1);
# |2 dot d2| <= u (n_i + n_j) and |2 e (1 + u)| <= (1 + u) gamma_W (n_i + n_j)
# by (3.5) with sum |a_i b_i| <= (n_i + n_j) / 2.
x, y = sp.symbols("x y", real=True)
check_nonnegative("x^2 + y^2 - 2 |x y| >= 0", (sp.Abs(x) - sp.Abs(y)) ** 2)
dd, D = sp.symbols("d Delta", positive=True)
check_zero("(d + D)^2 - d^2 = D (2 d + D)", (dd + D) ** 2 - dd ** 2 - D * (2 * dd + D))

# ---------------------------------------------------------------------------
print("5. The centroid identity and the projection")
n_rows = 4
vals = sp.symbols(f"a0:{n_rows}", real=True)
shift = sp.symbols("h", real=True)
mean = sum(vals) / n_rows
check_zero("sum (a - m - h)^2 = sum (a - m)^2 + n h^2",
           sum((v - mean - shift) ** 2 for v in vals)
           - sum((v - mean) ** 2 for v in vals) - n_rows * shift ** 2)
J = sp.ones(n_rows, n_rows) / n_rows
Pc = sp.eye(n_rows) - J
check_zero("the centering matrix is symmetric", sp.Matrix(Pc - Pc.T).norm())
check_zero("the centering matrix is idempotent", sp.Matrix(Pc * Pc - Pc).norm())
# A symmetric idempotent matrix is an orthogonal projection, so |P E|_F <= |E|_F.

# ---------------------------------------------------------------------------
print("6. The root of a reading")
xr, xe = sp.symbols("x_r x_e", positive=True)
check_zero("sqrt(x') - sqrt(x) = (x' - x) / (sqrt(x') + sqrt(x))",
           sp.sqrt(xr) - sp.sqrt(xe) - (xr - xe) / (sp.sqrt(xr) + sp.sqrt(xe)))

# ---------------------------------------------------------------------------
print("7. The interpolation of two order statistics")
A, B, w, f1, f2, f3 = sp.symbols("A B w f1 f2 f3", real=True)
lerp = A + w * (B - A)
lerp_hi = B - (1 - w) * (B - A)
check_zero("the two forms are one function", lerp - lerp_hi)
computed_lerp = (A + (B - A) * (1 + f1) * w * (1 + f2)) * (1 + f3)
check_zero("computed - exact = rounding terms",
           computed_lerp - lerp
           - (lerp * f3 + (B - A) * w * ((1 + f1) * (1 + f2) - 1) * (1 + f3)))
# |lerp f3| <= u |result| and the second term is within gamma_2 (1 + u)
# |B - A| <= gamma_3 |B - A|; both are at most gamma_3 (|B - A| + |result|).

# ---------------------------------------------------------------------------
print("8. A ratio of two readings")
ar, br, Ae, Be = sp.symbols("a_r b_r A_e B_e", positive=True)
check_zero("a/b - A/B = a (B - b) / (b B) + (a - A) / B",
           ar / br - Ae / Be - (ar * (Be - br) / (br * Be) + (ar - Ae) / Be))

# ---------------------------------------------------------------------------
print("9. Spanning-tree lengths under changed distances")
n_e, err = sp.symbols("n_e e", positive=True)
lengths = sp.symbols("x0:3", positive=True)      # exact edge lengths of a tree
moves = sp.symbols("m0:3", real=True)            # their changes, each |m| <= e
check_zero("a tree length changes by the sum of its edge changes",
           sum(x + m for x, m in zip(lengths, moves)) - sum(lengths) - sum(moves))
# |sum m| <= n_e e.  T2 is minimal for the second distances, T1 for the exact
# ones: L(T2) <= L2(T2) + n_e e <= L2(T1) + n_e e <= L(T1) + 2 n_e e.

# ---------------------------------------------------------------------------
print("10. The tree-space map coordinate, with a free library error lambda")
lam, v, s, ev, c = sp.symbols("lambda v s e_v c", positive=True)
# s = sin(3 i) or cos(5 i) with |s| <= 1; c = fl(0.01); v a coordinate within
# e_v of its exact value.  Library value s (1 + l1), |l1| <= lambda; product
# and sum round once each.
l1, r1, r2 = sp.symbols("l1 r1 r2", real=True)
offset = s * (1 + l1) * c * (1 + r1)
check_zero("the offset error is s c ((1 + l1)(1 + r1) - 1)",
           offset - s * c - s * c * ((1 + l1) * (1 + r1) - 1))
# |(1 + l1)(1 + r1) - 1| <= lambda + u + lambda u.  addition_error then adds
# e_v, this term and u |sum|.

# product_reading_error: two readings x1 = fl(k1 q), x2 = fl(k2 q) of one q,
# with k2 = k1 (1 + f), |f| <= F.
k1, qq, ff, s1, s2 = sp.symbols("k1 q f s1 s2", real=True)
x1 = k1 * qq * (1 + s1)
x2 = k1 * (1 + ff) * qq * (1 + s2)
check_zero("x2 / x1 = (1 + f)(1 + s2) / (1 + s1)",
           sp.simplify(x2 / x1 - (1 + ff) * (1 + s2) / (1 + s1)))
FF = sp.symbols("F", positive=True)
small = z / (1 + z)                              # every u in (0, 1)
check_nonnegative("(1 + F)(1 + u)/(1 - u) - 1 >= 1 - (1 - F)(1 - u)/(1 + u)",
                  ((1 + FF) * (1 + small) / (1 - small) - 1)
                  - (1 - (1 - FF) * (1 - small) / (1 + small)))

# ---------------------------------------------------------------------------
print("11. The neighborhood measure")
Q, th4, d5 = sp.symbols("Q theta4 d5", real=True)       # Q = c n P / m exact
T_exact = 1 - Q
T_read = (1 - Q * (1 + th4)) * (1 + d5)
check_zero("T' - T = -Q theta4 (1 + d5) + T d5",
           T_read - T_exact - (-Q * th4 * (1 + d5) + T_exact * d5))
# |T' - T| <= gamma_4 (1 + u) |1 - T| + u |T|.  With |1 - T| <= |1 - T'| + b and
# |T| <= |T'| + b, b (1 - gamma_4 (1 + u) - u) <= gamma_4 (1 + u) |1 - T'| + u |T'|,
# and gamma_4 (1 + u) + u <= gamma_5 by step 1.
nn, kk = sp.symbols("n k", positive=True, integer=True)
cc = 2 / (nn * kk * (2 * nn - 3 * kk - 1))
P = sp.symbols("P", nonnegative=True, integer=True)
check_zero("(1 - T) / c = P", sp.simplify((1 - (1 - cc * P)) / cc - P))
rr = sp.symbols("r", real=True)
fpen = sp.Max(rr - kk, 0)
for lo_r, hi_r in ((kk - 3, kk - 1), (kk - 1, kk + 1), (kk + 1, kk + 4)):
    # On each side of k the penalty is linear with slope 0 or 1.
    slope = sp.simplify((fpen.subs(rr, hi_r) - fpen.subs(rr, lo_r)) / (hi_r - lo_r))
    assert slope in (0, sp.Rational(1, 2), 1), slope
print("  PASS  r -> max(r - k, 0) has slopes in [0, 1]")

# ---------------------------------------------------------------------------
print("12. The bounds vanish without rounding")
W_, n_ = sp.symbols("W n", positive=True)
eps = sp.symbols("epsilon", positive=True)
R_, C_ = sp.symbols("R C", positive=True)
gram = ((2 * eps * R_ + 2 * u * C_) * (4 * R_ + 2 * eps * R_ + 2 * u * C_)
        + 2 * (gamma(W_ + 2, u) + u + (1 + u) * gamma(W_, u)) * (C_ * (1 + u)) ** 2)
check_zero("the Gram bound at u = 0, epsilon = 0", gram.subs({u: 0, eps: 0}))
check_zero("the split coordinate bound at u = 0, sigma = 0", high.subs({u: 0, sigma: 0}))
check_zero("the order statistic bound at u = 0, e = 0",
           (err + 3 * gamma(3, u) * (R_ + err)).subs({u: 0, err: 0}))
check_zero("the measure bound at u = 0",
           ((gamma(4, u) * (1 + u) * R_ + u * C_) / (1 - gamma(5, u))).subs(u, 0))
check_zero("the map offset bound at u = 0, lambda = 0", (lam + u + lam * u).subs({u: 0, lam: 0}))
print("All steps verified.")
