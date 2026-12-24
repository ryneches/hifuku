"""Two readings of the triangle quality Q and of the chart misfit, by enclosure.

hifuku.precision.chart_quality_error and quartet_misfit_error come from this
script.

A reading is one evaluation of a quantity by one program in float64: Python is
one reading, and a port to another language that repeats the operations in
the same order is the other.  The two readings of Q, or of the misfit of a gene
on a chart, start from anchor distances that differ by at most known bounds
(hifuku.precision.quartet_distance_error).  The bound of this script is the
width of an enclosure: an interval that holds every value that a reading can
give at every input within the bounds.

The computation
---------------
hifuku.anchor_triangle and hifuku.charts._chart_misfit compute, from the
anchor distances d12, d13, d23 and the distances s1, s2, s3 of a gene:

  - the vertices P1 = (0, 0), P2 = (d12, 0), P3 = (x3, y3), with
    x3 = (d12^2 + d13^2 - d23^2) / (2 d12) and y3 = sqrt(d13^2 - x3^2);
    no triangle when d13^2 - x3^2 < 0 (embed_anchor_triangle);
  - the covariance S of the three vertices, and its eigenvalues from one
    Jacobi rotation (triangle_quality, substitution.jacobi_eigh); Q is
    lambda_min / lambda_max;
  - the place of the gene from the constants of trilateration_arrays and the
    closed form of barycentric_from_squared, with z = sqrt(max(-c, 0)); a
    squared distance of zero puts the gene at the vertex with z = 0;
  - the misfit hypot(|z|, sqrt(lambda_max) - sqrt(lambda_min)).

Every step is +, -, *, /, sqrt, abs, max with 0, or hypot, in a fixed order,
with comparisons that select a branch.

Result
------
An enclosure [lo, hi] of each intermediate holds every float64 value of that
intermediate at every input within the bounds.  The enclosure of an operation
comes from the enclosures of its operands (section 1).  A branch is followed
when the enclosure decides its comparison one way; otherwise the function
refuses, or takes the hull of both branches where both are followed
(sections 2 and 4).  The bound on two readings is the larger distance from
the first reading's value to an end of the final enclosure, because the first
reading's value is in the enclosure and so is the second's.

Free symbols (underived here): u, the unit roundoff of float64, and h_u, the
relative error of the host hypot (hifuku.constants.HOST_HYPOT_ERROR, an
assumption).  Also free: the distances and their bounds.

Assumptions
-----------
- Model (2.4) of higham2002accuracy for +, -, *, / and sqrt, with no
  underflow: every nonzero intermediate is a normal number.
- The host hypot is within h_u of the exact hypot.  This is an assumption,
  not a sourced value.
- Both readings follow the operations of the package in the same order.

Ref: higham2002accuracy (Theorem 2.2; model (2.4)).
Ref: rutishauser1966jacobi (the rotation of the procedure jacobi).
"""
import sympy as sp

u, hu = sp.symbols("u h_u", positive=True)

# ---------------------------------------------------------------------------
# 1. The enclosure of one operation.
#
# (a) Cited (model (2.4)): fl(x op y) = (x op y)(1 + d), |d| <= u.  Let the
#     exact results of the operation over the operand enclosures lie in
#     [e_lo, e_hi].  Checked: a rounded result v(1 + d) of an exact v >= e_lo
#     is at least e_lo - u |e_lo|, in each case of the signs.
for v_sign, e_sign in ((1, 1), (-1, -1), (1, -1)):
    # v >= e_lo with the signs of the case; the worst d is -u for v > 0 and
    # +u for v < 0, and the result is then v (1 - u sign(v)).
    vv, ee = sp.symbols("vv ee", positive=True)
    value = v_sign * vv
    low = e_sign * ee
    rounded = value * (1 - u * v_sign)
    floor = low - u * sp.Abs(low)
    # With value >= low, rounded - floor = (value - low)(1 - u v_sign) +
    # u (|low| - v_sign low) >= 0, because each factor is nonnegative.
    rest = sp.simplify(rounded - floor - (value - low) * (1 - u * v_sign))
    assert sp.simplify(rest - u * (sp.Abs(low) - v_sign * low)) == 0
# (b) Checked: the computed endpoint r = fl(e) has |r - e| <= u |e|, so
#     |e| <= |r| / (1 - u), and e - u |e| >= r - 2 u |r| / (1 - u).
r_, e_ = sp.symbols("r e", positive=True)
lhs = (r_ - u * r_ / (1 - u)) - u * (r_ / (1 - u))
assert sp.simplify(lhs - (r_ - 2 * u * r_ / (1 - u))) == 0
# (c) Argued: f(r) = r - c |r| increases with r for 0 <= c < 1 (its slope is
#     1 - c or 1 + c), so the least of several rounded endpoints gives the
#     least widened lower end.  The exact extremes of x y and x / y over a box
#     whose divisor excludes zero are at its corners, because each is
#     monotone in each operand when the other is fixed.  x^2 of one value
#     has its extremes at the ends, or 0 inside.  sqrt, max(x, 0) and
#     hypot(|x|, |y|) increase with each argument.
x, y = sp.symbols("x y", positive=True)
assert sp.diff(x * y, x) == y and sp.diff(x / y, x) == 1 / y
assert sp.simplify(sp.diff(sp.sqrt(x ** 2 + y ** 2), x) - x / sp.sqrt(x ** 2 + y ** 2)) == 0
# (d) Argued: the widening r - c |r| is itself rounded, by at most half a
#     unit in the last place, and two steps of nextafter move it by more.  A
#     library function within h of the exact value gives the same steps with
#     h in place of u.
print("1. checked: a rounded result stays above e_lo - u |e_lo|; the computed "
      "endpoint widened by 2u|r|/(1-u); argued: corners, monotone functions "
      "and the rounding of the widening  [OK]")

# ---------------------------------------------------------------------------
# 2. The rotation of the 2x2 Jacobi step.
#
# (a) Checked: for x in [2^k, 2^(k+1)), one unit in the last place is
#     2^(k-52), and 2^-53 x < 2^(k-52) <= 2^-52 x.  So the float64 test
#     |h| + g == |h| fails when g > 2^-52 |h|, because the exact sum is more
#     than one unit above |h|, and holds when g < 2^-54 |h|, because g is then
#     below half a unit.  Between the two the enclosure does not decide it.
k = sp.Symbol("k", integer=True)
ulp = 2 ** (k - 52)
assert sp.simplify(ulp / 2 ** k - sp.Rational(1, 2 ** 52)) == 0
assert sp.simplify(ulp / 2 ** (k + 1) - sp.Rational(1, 2 ** 53)) == 0
# (b) Checked: at theta = 0 (h = 0, so s_xx = s_yy), the rotation with t = 1
#     and the rotation with t = -1 give the same pair of eigenvalues, so the
#     hull of the two branches for an enclosure of theta that holds 0 holds
#     the sorted eigenvalues of either.
sxx, sxy = sp.symbols("s_xx s_xy", real=True)
plus = {sxx - 1 * sxy, sxx + 1 * sxy}
minus = {sxx - (-1) * sxy, sxx + (-1) * sxy}
assert plus == minus
# (c) Checked: the eigenvalues of the rotation, d0 = s_xx - t s_xy and
#     d1 = s_yy + t s_xy, are the eigenvalues of S when t is the root of
#     t^2 + 2 theta t - 1 = 0 of least size, theta = (s_yy - s_xx) / (2 s_xy).
syy, t = sp.symbols("s_yy t", real=True)
theta = (syy - sxx) / (2 * sxy)
d0 = sxx - t * sxy
d1 = syy + t * sxy
quadratic = sp.expand((t ** 2 + 2 * theta * t - 1) * sxy ** 2)
assert sp.simplify(sp.expand(d0 + d1) - (sxx + syy)) == 0
assert sp.simplify(sp.expand(d0 * d1 - (sxx * syy - sxy ** 2)) + quadratic) == 0
print("2. checked: the units in the last place that decide |h| + g == |h|; "
      "the two rotations at theta = 0; the rotation gives the eigenvalues  [OK]")

# ---------------------------------------------------------------------------
# 3. Q.
#
#    Argued: Q = lambda_min / lambda_max follows from the steps of sections 1
#    and 2, with the sorted eigenvalues enclosed by the least and the largest
#    ends of the two rotated diagonals: min(a, b) and max(a, b) increase with
#    each argument.  The embedding refuses the triangle when the enclosure of
#    d13^2 - x3^2 lies below 0, follows it when the enclosure lies at or above
#    0, and refuses to decide otherwise.  When no reading embeds the triangle,
#    both readings give NaN, and the bound is 0.
print("3. argued: Q from the enclosed eigenvalues; the branch of the "
      "embedding  [OK]")

# ---------------------------------------------------------------------------
# 4. The misfit.
#
# (a) Cited (barycentric_from_squared): a squared distance of zero places the
#     gene at its vertex with z = 0, which is the case of a gene that is an
#     anchor of the chart.  Every reading computes the distance of a tree to
#     itself as zero exactly, because each divergence of two equal
#     distributions is a log(2a / (a + a)) = a log 1 = 0 and the rate term is
#     (ln s - ln s)^2 = 0.  A distance that is not zero and whose enclosure
#     holds zero gives the hull of the two branches.
aa, ss = sp.symbols("a s", positive=True)
assert sp.simplify(aa * sp.log(2 * aa / (aa + aa))) == 0
assert sp.simplify((sp.log(ss) - sp.log(ss)) ** 2) == 0
# (b) Checked: the closed form gives z^2 = s1^2 - |X - P1|^2 at the point X
#     whose squared distances to the vertices differ as the s_i^2 do, which
#     is the height of the fourth point above the plane of the vertices.
d12, x3, y3 = sp.symbols("d_12 x_3 y_3", positive=True)
X1, X2, Z = sp.symbols("X_1 X_2 Z", real=True)
s1q = X1 ** 2 + X2 ** 2 + Z ** 2
s2q = (X1 - d12) ** 2 + X2 ** 2 + Z ** 2
s3q = (X1 - x3) ** 2 + (X2 - y3) ** 2 + Z ** 2
M = sp.Matrix([[2 * d12, 0], [2 * x3, 2 * y3]])
rhs = sp.Matrix([d12 ** 2 - (s2q - s1q), x3 ** 2 + y3 ** 2 - (s3q - s1q)])
Xs = M.inv() * rhs
assert sp.simplify(Xs[0] - X1) == 0 and sp.simplify(Xs[1] - X2) == 0
assert sp.simplify(s1q - (Xs[0] ** 2 + Xs[1] ** 2) - Z ** 2) == 0
# (c) Argued: max(-c, 0) is exact and increases with -c, so the enclosure of
#     z is the square root of the clamped enclosure of -c.  The anisotropy
#     sqrt(lambda_max) - sqrt(lambda_min) is the difference of two enclosed
#     values.  hypot increases with |z| and with the anisotropy, and the
#     host hypot adds h_u, so the misfit enclosure is
#     [hypot(lo) - 2 h_u |.| / (1 - h_u), hypot(hi) + 2 h_u |.| / (1 - h_u)],
#     widened as in section 1d.
print("4. checked: the distance of a tree to itself is zero; the closed form "
      "gives the height above the plane; argued: the clamp, the anisotropy "
      "and the hypot  [OK]")
