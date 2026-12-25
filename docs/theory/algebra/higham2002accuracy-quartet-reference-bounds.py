"""First-order float64 bounds of the quartet reference against closed forms and kernels.

The pure Python reference of the quartet distance
(hifuku.metric.quartet_reference) is checked against closed forms evaluated in
float64 and against the compiled kernels (hifuku.metric.quartet).  This script
derives the bounds of those comparisons that the derivations of the reference
forms and of the mean-length sensitivity do not already give.  The functions
of hifuku.precision.bounds that return them name the section here.

  1. Path sums.  A float64 sum of at most m - 1 nonnegative edge lengths, for
     a tree of m nodes, is within gamma_(m-2) of the exact sum S.  Two such
     sums a and b differ by at most 2 g / (1 - g) max(a, b), g = gamma_(m-2).
     A length on a restriction of the tree and the same length on the tree
     differ by at most 2 gamma_m times the length on the tree, when
     m (m - 2) u <= 2 and 2 m u < 1.
  2. A rescaled tree.  When each edge length is multiplied by a constant and
     rounded, the scaled length x = k c / s has, to first order, 2u more
     relative error.  Two computed values x (1 + d1) and x (1 + d2) with
     |d_i| <= delta_i and delta_1 <= delta_2 differ by at most
     (delta_1 + delta_2) min(x1, x2) / (1 - delta_2).
  3. A distribution against its closed forms.  The float64 value of
     f = 1 - (2/3) e^-x has relative error at most 5u + 2 u_f, for f >= 1/3.
     The entry of the type of the tree has relative error at most
     eta = 3u + 2 u_f, and the other entries u_f + u.  The sum of the three
     entries is within eta + 2 (u_f + u)/3 + gamma_2 of 1.
  4. Two distributions from the same columns whose sums for s differ in
     order.  The entries differ by at most
     2 g / (1 - g) * 2 / (3e) + 4 (u_f + u), g = gamma_(N-1).
  5. The entropy form of the divergence, H((p + q)/2) - (H(p) + H(q))/2 with
     H(v) = -sum_k v_k log2 v_k over three types, evaluated in float64, has
     error at most (2 u_f + 9u) log2 3 + u / ln 2.
  6. kappa = (1/2) log2 3 - 1/3, the divergence of a fully resolved quartet
     from the uniform distribution.  Its float64 value has error at most
     (1/2) log2 3 u_f + u/3 + u/2.  The rounding of the uniform entries 1/3
     changes the divergence by at most u.
  7. The rate term against two other forms.  The float64 value of
     1 - 2 sqrt(s1 s2)/(s1 + s2) is within 3.5u + u H^2 of H^2.  The float64
     value of 1 - 1/cosh(ln(r)/2), r = s1/s2, is within
     (u + u_f |ln r|)/4 + u_f + 2u of H^2.
  8. A distance with a zero shape term.  Two values a and b of rho H^2 differ
     by at most dd2 = rho (2 (2u + 5u H^2) + 2u H^2).  With
     e = fl(sqrt(b)), m = dd2 (1 + u) / e, the float64 square roots differ by
     at most m + u (2 e / (1 - u) + m).
  9. The scale constant.  A ratio s_A / cbar_A of one anchor has relative
     error at most 2 gamma_(N-1) + 2 gamma_(k-1) + 4u.  exp(fsum(ln r_i)/n)
     has relative error at most (u_f + 2u) mean |ln r_i| + u_f.  A relative
     change e of one of n ratios changes their geometric mean by e / n, and
     relative changes up to e of all of them change it by at most e.
 10. The unrelated baseline E0 from the compiled kernels (numpy.exp) and the
     reference (math.exp).  With exp errors e_c and e_r, an entry of a
     distribution has relative error eta_i = 3u + 2 e_i, and the two values
     of E0 differ by at most
     2 error + 2 (eta_c + eta_r) + 2 (gamma_(N^2-1) + 4u) E0.
 11. The quality floor from the Gram path of the compiled kernels,
     T = sum((Delta' M1 Delta) * M2) with M = 2 H'H, and from the reference,
     T = 4 sum G^2 with G = H1 Delta H2'.  The rounding of the histogram
     terms, of the sums of H and of each matrix product is in proportion to
     sum K^2, K = A1 |Delta| A2', with A the sums of the absolute values of
     the terms of H.

Underived, carried as free symbols: u_f, the relative error of the library
functions exp, log, log2 and cosh in float64, and in sections 10 and 11 e_c
and e_r, the relative errors of e^-x from numpy.exp and from math.exp, which
need not agree.  The basic operations +, -, *,
/ and sqrt are correctly rounded, with relative error at most u
(higham2002accuracy, section 2.2, eq. (2.4)), and math.fsum is correctly
rounded.  Products of error terms are dropped, except where a section says
that it keeps the exact form.

Ref: higham2002accuracy (section 2.2, the standard model; Lemma 3.1,
     gamma_n; Lemma 3.3, products of (1 + theta) factors; eq. (3.5), the
     error of an inner product, which bounds each entry of a matrix product;
     section 4.2, the backward form of the summation error).
"""
import sympy as sp

u, uf = sp.symbols("u u_f", positive=True)
eps = sp.Symbol("epsilon")
LN2 = sp.log(2)
L3 = sp.log(3) / LN2                       # log2 3


def gamma(k):
    return k * u / (1 - k * u)


def first_order(expr, deltas):
    """The coefficient of each delta in the first-order expansion of expr."""
    zero = {d: 0 for d in deltas}
    return [sp.simplify(sp.diff(expr, d).subs(zero)) for d in deltas]


def nonnegative_on(expr, var, lower):
    """expr is linear in var, and nonnegative at var = lower with a
    nonnegative slope, so it is nonnegative for var >= lower."""
    expr = sp.expand(expr)
    assert sp.diff(expr, var, 2) == 0
    slope = sp.simplify(sp.diff(expr, var))
    at = sp.simplify(expr.subs(var, lower))
    return (sp.simplify(slope - sp.Abs(slope)) == 0 or slope.is_nonnegative) and \
        (at == 0 or at.is_nonnegative)


# ---------------------------------------------------------------------------
# 1. Path sums.
#
# (a) Cited: a sum of nonnegative terms in any order is the exact sum of the
#     terms x_i (1 + e_i), |e_i| <= gamma_(n-1), so its relative error is at
#     most gamma_(n-1) (higham2002accuracy, section 4.2).  A central or
#     pendant length adds at most m - 1 edges of a tree of m nodes.  gamma_k
#     increases with k, so gamma_(m-2) bounds every such length.
k, m = sp.symbols("k m", positive=True)
assert sp.simplify(sp.diff(gamma(k), k) - u / (1 - k * u) ** 2) == 0

# (b) Two sums a, b of the same terms.  a = S (1 + ta), b = S (1 + tb), with
#     |ta|, |tb| <= g.  |a - b| <= 2 g S, and a >= S (1 - g), so
#     S <= a / (1 - g).  The difference of the bound and 2 g S is
#     2 g / (1 - g) (a - S (1 - g)) >= 0.
g, S, a = sp.symbols("g S a", positive=True)
assert sp.simplify(2 * g / (1 - g) * a - 2 * g * S
                   - 2 * g / (1 - g) * (a - S * (1 - g))) == 0
print("1a-b. a sum of at most m - 1 nonnegative edges is within gamma_(m-2) "
      "of S; two sums differ by at most 2 g/(1 - g) max(a, b)  [OK]")

# (c) A restriction merges each chain of k_i edges into one edge, with
#     k_i - 1 roundings, and a length on the restricted tree adds p merged
#     edges, with p - 1 roundings.  An edge of chain i takes part in at most
#     (k_i - 1) + (p - 1) roundings.  The other p - 1 chains hold at least
#     one edge each, so this is at most sum_j k_j - 1 <= m - 2.  Both lengths
#     are then within gamma_(m-2) of the exact S, and by (b) they differ by
#     at most 2 g / (1 - g) times the length on the tree.  That is at most
#     2 gamma_m: the difference below is u (2 - m (m - 2) u) over
#     (1 - m u)(1 - 2 (m - 2) u), which is nonnegative when m (m - 2) u <= 2
#     and 2 m u < 1.
ki, p, rest = sp.symbols("k_i p r", positive=True)   # rest = sum_{j != i} k_j
assert sp.expand((ki + rest - 1) - ((ki - 1) + (p - 1)) - (rest - (p - 1))) == 0
g_m2 = gamma(m - 2)
diff_c = gamma(m) - g_m2 / (1 - g_m2)
den_expected = (1 - m * u) * (1 - 2 * (m - 2) * u)
assert sp.simplify(diff_c - u * (2 - m * (m - 2) * u) / den_expected) == 0
print("1c. a length on a restriction differs from the length on the tree by "
      "at most 2 gamma_m of it, when m (m - 2) u <= 2 and 2 m u < 1  [OK]")

# ---------------------------------------------------------------------------
# 2. A rescaled tree.
#
#     Each edge of the rescaled tree is rounded once, so c and s each get a
#     relative error al and be with |al|, |be| <= u (a sum of nonnegative
#     terms, each with relative error at most u).  x = k c / s gets the
#     factor (1 + al)/(1 + be): al - be to first order, at most 2u.
al, be, kk, c, s = sp.symbols("alpha beta k c s", real=True)
x_r = kk * c * (1 + eps * al) / (s * (1 + eps * be))
assert sp.simplify(sp.diff(x_r, eps).subs(eps, 0) - kk * c / s * (al - be)) == 0

#     Two values x1 = x (1 + d1), x2 = x (1 + d2): |x1 - x2| = x |d1 - d2|
#     <= (delta_1 + delta_2) x, and x_i >= x (1 - delta_i) >= x (1 - delta_2).
xx, dd1, dd2_, D1, D2 = sp.symbols("x d1 d2 delta_1 delta_2", positive=True)
assert sp.simplify(xx * (1 + dd1) - xx * (1 + dd2_) - xx * (dd1 - dd2_)) == 0
lower = sp.Symbol("x_min", positive=True)           # min(x1, x2) >= x (1 - delta_2)
assert sp.simplify((D1 + D2) * lower / (1 - D2) - (D1 + D2) * xx
                   - (D1 + D2) * (lower - xx * (1 - D2)) / (1 - D2)) == 0
print("2. a rescaled tree adds 2u to the relative error of x; |x1 - x2| <= "
      "(delta_1 + delta_2) min(x1, x2)/(1 - delta_2)  [OK]")

# ---------------------------------------------------------------------------
# 3. A distribution against its closed forms.
#
# (a) f = fl(1 - fl(fl(2/3) fl(exp(-x)))).  With e = e^-x and 1 - f = (2/3) e:
#     the rounding of 2/3, the exp, the product and the subtraction.
E, F = sp.symbols("e f", positive=True)
r1, rf, r2, r3 = sp.symbols("r1 r_f r2 r3", real=True)
f_hat = (1 - sp.Rational(2, 3) * (1 + r1) * E * (1 + rf) * (1 + r2)) * (1 + r3)
co = first_order(f_hat, [r1, rf, r2, r3])
f_exact = 1 - sp.Rational(2, 3) * E
assert [sp.simplify(ci) for ci in co[:3]] == [-sp.Rational(2, 3) * E] * 3
assert sp.simplify(co[3] - f_exact) == 0
#     |error| <= (1 - f)(2u + u_f) + u f, and f >= 1/3 gives (5u + 2 u_f) f.
err_f = (1 - F) * (2 * u + uf) + u * F
assert nonnegative_on((5 * u + 2 * uf) * F - err_f, F, sp.Rational(1, 3))

# (b) The reference: o = fl(fl(exp(-x)) / 3) and the type of the tree
#     fl(1 - 2 o), 2 o exact.  o has relative error u_f + u.  The type entry
#     has error (1 - f)(u_f + u) + u f <= eta f, eta = 3u + 2 u_f, for
#     f >= 1/3 (the forms script, section 3d).
r4, r5 = sp.symbols("r4 r5", real=True)
o_hat = E * (1 + rf) * (1 + r4) / 3
t_hat = (1 - 2 * o_hat) * (1 + r5)
co = first_order(t_hat, [rf, r4, r5])
assert sp.simplify(co[0] + 2 * E / 3) == 0 and sp.simplify(co[1] + 2 * E / 3) == 0
assert sp.simplify(co[2] - f_exact) == 0
eta = 3 * u + 2 * uf
err_t = (1 - F) * (uf + u) + u * F
assert nonnegative_on(eta * F - err_t, F, sp.Rational(1, 3))
#     So |entry - fl(f)| <= (eta + 5u + 2 u_f) f.  The test's e^-x / 3 and the
#     reference's o each have u_f + u, so they differ by at most 2 (u_f + u).

# (c) The sum.  The type entry is f (1 + th_t), |th_t| <= eta, f <= 1; each
#     other entry is o (1 + th_o), |th_o| <= u_f + u, o <= 1/3.  The sum of
#     three values, starting from 0, has two roundings: gamma_2 times the sum,
#     which is 1 to first order.
O = sp.Symbol("o", positive=True)
tt, to1, to2, s1_, s2_ = sp.symbols("theta_t theta_o1 theta_o2 s1 s2", real=True)
total = ((F * (1 + tt) + O * (1 + to1)) * (1 + s1_) + O * (1 + to2)) * (1 + s2_)
co = first_order(total, [tt, to1, to2, s1_, s2_])
assert co == [F, O, O, F + O, F + 2 * O]
bound_sum = eta * F + (uf + u) * 2 * O + u * (F + O) + u * (F + 2 * O)
#     With f + 2 o = 1, f <= 1 and o <= 1/3, this is at most
#     eta + 2 (u_f + u)/3 + 2u, and gamma_2 >= 2u.
at_max = sp.simplify(bound_sum.subs(F, 1 - 2 * O))
claim = eta + 2 * (uf + u) / 3 + 2 * u
#     claim - at_max is linear in o, so it is nonnegative on [0, 1/3] when it
#     is nonnegative at both ends.
assert sp.diff(sp.expand(claim - at_max), O, 2) == 0
assert sp.simplify(sp.expand(claim - at_max).subs(O, 0)).is_nonnegative
assert sp.simplify(sp.expand(claim - at_max).subs(O, sp.Rational(1, 3))).is_nonnegative
assert sp.simplify(gamma(2) - 2 * u - 4 * u ** 2 / (1 - 2 * u)) == 0
print("3. f = 1 - (2/3) e^-x in float64 has relative error <= 5u + 2 u_f; the "
      "entries differ from the closed forms by (eta + 5u + 2 u_f) f and "
      "2 (u_f + u) e^-x/3; the sum is within eta + 2 (u_f + u)/3 + gamma_2 "
      "of 1  [OK]")

# ---------------------------------------------------------------------------
# 4. Two distributions from the same columns.
#
#     Each implementation computes x = k c / s with s within gamma_(N-1) + 2u
#     of the exact mean (the sum of the N values c + p, one rounding of each
#     c + p and the division by N), and the division by s and the product
#     with k add u each: x has relative error at most
#     gamma_(N-1) + 4u =: g + 4u, and two values differ by at most
#     2 (g + 4u) x to first order.  An entry has slope at most (2/3) e^-x in
#     x, and (2/3) x e^-x has its maximum 2/(3e) at x = 1.
X = sp.Symbol("x", positive=True)
h = sp.Rational(2, 3) * X * sp.exp(-X)
assert sp.solve(sp.diff(h, X), X) == [1]
assert sp.simplify(h.subs(X, 1) - 2 / (3 * sp.E)) == 0
assert sp.simplify(sp.diff(h, X, 2).subs(X, 1)) < 0
assert sp.simplify(sp.diff(1 - sp.Rational(2, 3) * sp.exp(-X), X)
                   - sp.Rational(2, 3) * sp.exp(-X)) == 0
assert sp.simplify(sp.Abs(sp.diff(sp.exp(-X) / 3, X)) - sp.exp(-X) / 3) == 0
#     The evaluation of each distribution, with its own exp: by section 3,
#     the type entry has absolute error (1 - f)(u_f + u) + u f, at most
#     u + (2/3) u_f on f in [1/3, 1], and the other entries (u_f + u)/3.  So
#     the two evaluations add at most 2u + (4/3) u_f.
assert sp.simplify(err_t.subs(F, sp.Rational(1, 3)) - (u + sp.Rational(2, 3) * uf)) == 0
assert sp.simplify(err_t.subs(F, 1) - u) == 0
need = 2 / (3 * sp.E) * (2 * g + 8 * u) + 2 * u + sp.Rational(4, 3) * uf
have = 2 * g / (1 - g) * 2 / (3 * sp.E) + 4 * (uf + u)
slack = sp.simplify(have - need)
#     The slack is 2/(3e) * 2 g^2/(1 - g) + (2 - 16/(3e)) u + (8/3) u_f, and
#     16 < 6e because e > 8/3.
assert sp.simplify(slack - (2 / (3 * sp.E) * 2 * g ** 2 / (1 - g)
                            + (2 - 16 / (3 * sp.E)) * u + sp.Rational(8, 3) * uf)) == 0
assert sp.E > sp.Rational(8, 3)
print("4. two distributions from the same columns differ by at most "
      "2 g/(1 - g) * 2/(3e) + 4 (u_f + u), g = gamma_(N-1)  [OK]")

# ---------------------------------------------------------------------------
# 5. The entropy form.
#
# (a) H(v) = -sum_k v_k log2 v_k over three types with sum_k v_k = 1.  It has
#     a stationary point at the uniform distribution, where it is log2 3, and
#     it is concave (Hessian diagonal -1/(v_k ln 2)), so H <= log2 3.
v1, v2 = sp.symbols("v1 v2", positive=True)
H3 = -(v1 * sp.log(v1) + v2 * sp.log(v2) + (1 - v1 - v2) * sp.log(1 - v1 - v2)) / LN2
third = {v1: sp.Rational(1, 3), v2: sp.Rational(1, 3)}
assert sp.simplify(sp.diff(H3, v1).subs(third)) == 0
assert sp.simplify(sp.diff(H3, v2).subs(third)) == 0
assert sp.simplify(H3.subs(third) - L3) == 0
hess = sp.hessian(H3, (v1, v2)).subs(third)
assert sp.simplify(hess[0, 0]) < 0 and sp.simplify(hess.det()) > 0
w = sp.Symbol("w", positive=True)
assert sp.simplify(sp.diff(-w * sp.log(w) / LN2, w, 2) + 1 / (w * LN2)) == 0

# (b) One H: each term t_k = fl(v_k fl(log2 v_k)) has relative error
#     u_f + u.  The sum 0 + t_1 + t_2 + t_3 has two roundings, at most 2u
#     times sum |t_k|.  Every t_k has the same sign, so sum |t_k| = H.  In all
#     (u_f + 3u) H <= (u_f + 3u) log2 3.
T1, T2, T3 = sp.symbols("t1 t2 t3", positive=True)    # |t_k|
fk = sp.symbols("f1:4", real=True)
mk = sp.symbols("m1:4", real=True)
b1, b2 = sp.symbols("b1 b2", real=True)
tk = [T * (1 + fi) * (1 + mi) for T, fi, mi in zip((T1, T2, T3), fk, mk)]
H_hat = ((tk[0] + tk[1]) * (1 + b1) + tk[2]) * (1 + b2)
co = first_order(H_hat, list(fk) + list(mk) + [b1, b2])
Hs = T1 + T2 + T3
bound_H = (uf * (T1 + T2 + T3) + u * (T1 + T2 + T3)
           + u * sp.Abs(co[6]) + u * sp.Abs(co[7]))
assert co[:6] == [T1, T2, T3, T1, T2, T3]
assert sp.simplify(co[6] - (T1 + T2)) == 0 and sp.simplify(co[7] - Hs) == 0
assert sp.simplify((uf + 3 * u) * Hs - bound_H - u * T3) == 0  # bound_H <= (u_f + 3u) H

# (c) The rounding of m_k = fl(p_k + q_k) / 2 (the halving is exact) is a
#     relative d_k, |d_k| <= u.  dH/dm_k = -(log2 m_k + 1/ln 2), so H(m)
#     changes by at most u sum_k m_k |log2 m_k + 1/ln 2|
#     <= u (H(m) + 1/ln 2) <= u (log2 3 + 1/ln 2), since sum_k m_k = 1.
assert sp.simplify(sp.diff(-w * sp.log(w) / LN2, w) + (sp.log(w) / LN2 + 1 / LN2)) == 0

# (d) The whole form: fl(H(m) - fl(H(p) + H(q)) / 2), with the halving
#     exact.  H(m) has (b) and (c); H(p) and H(q) have (b) each, halved; the
#     sum H(p) + H(q) adds u (H(p) + H(q)) <= 2u log2 3, halved; and the final
#     subtraction adds u times a value of at most 1 <= log2 3.
evaluation = (uf + 3 * u) * L3
total_entropy = (evaluation + u * (L3 + 1 / LN2)
                 + 2 * evaluation / 2 + 2 * u * L3 / 2 + u * L3)
assert sp.simplify(total_entropy - ((2 * uf + 9 * u) * L3 + u / LN2)) == 0
assert sp.simplify(L3 - 1) > 0
print("5. the entropy form in float64 has error <= (2 u_f + 9u) log2 3 + "
      "u/ln 2  [OK]")

# ---------------------------------------------------------------------------
# 6. kappa.
#
#     fl(fl(0.5 fl(log2 3)) - fl(1/3)): the halving is exact.  log2 3 has
#     relative error u_f, 1/3 relative error u, and the subtraction u on
#     kappa, which is below 1/2 because log2 3 < 5/3, that is, 3^3 < 2^5.
q1, q2, q3 = sp.symbols("q1 q2 q3", real=True)
kap_hat = (sp.Rational(1, 2) * L3 * (1 + q1) - sp.Rational(1, 3) * (1 + q2)) * (1 + q3)
co = first_order(kap_hat, [q1, q2, q3])
kappa = L3 / 2 - sp.Rational(1, 3)
assert sp.simplify(co[0] - L3 / 2) == 0 and co[1] == -sp.Rational(1, 3)
assert sp.simplify(co[2] - kappa) == 0
assert 3 ** 3 < 2 ** 5
assert sp.simplify(sp.Rational(1, 2) - kappa - (sp.Rational(5, 3) - L3) / 2) == 0
assert sp.simplify((sp.Rational(5, 3) - L3)
                   - (sp.log(sp.Integer(2) ** 5) - sp.log(sp.Integer(3) ** 3)) / (3 * LN2)) == 0
assert sp.log(sp.Integer(32)) - sp.log(sp.Integer(27)) > 0
#     The uniform entries fl(1/3) = (1/3)(1 + d) share one relative change d,
#     |d| <= u, of every entry of one distribution, which changes the
#     divergence by at most |d| (the forms script, section 3d).
print("6. kappa in float64 has error <= (1/2) log2 3 u_f + u/3 + u/2; the "
      "uniform entries add u  [OK]")

# ---------------------------------------------------------------------------
# 7. The rate term against two other forms.
#
# (a) fl(1 - fl(fl(2 fl(sqrt(fl(s1 s2)))) / fl(s1 + s2))): the doubling is
#     exact.  The ratio R = 2 sqrt(s1 s2)/(s1 + s2) is in [0, 1].  It gets
#     d1/2 from the product, d2 from the sqrt, d3 from the sum and d4 from the
#     division: 3.5u relative, so 3.5u absolute.  The subtraction adds u H^2.
S1, S2 = sp.symbols("s1 s2", positive=True)
d1_, d2_, d3_, d4_, d5_ = sp.symbols("d1:6", real=True)
R_hat = (2 * sp.sqrt(S1 * S2 * (1 + d1_)) * (1 + d2_)
         / ((S1 + S2) * (1 + d3_)) * (1 + d4_))
h_hat = (1 - R_hat) * (1 + d5_)
co = first_order(h_hat, [d1_, d2_, d3_, d4_, d5_])
R = 2 * sp.sqrt(S1 * S2) / (S1 + S2)
assert [sp.simplify(ci + R * w_) for ci, w_ in
        zip(co[:4], [sp.Rational(1, 2), 1, -1, 1])] == [0, 0, 0, 0]
assert sp.simplify(co[4] - (1 - R)) == 0
assert sp.simplify(1 - R - (sp.sqrt(S1) - sp.sqrt(S2)) ** 2 / (S1 + S2)) == 0
#     R <= 1 because (sqrt(s1) - sqrt(s2))^2 >= 0.

# (b) r = fl(s1/s2), l = fl(log(r)), c = fl(cosh(l/2)), the halving exact,
#     sech = fl(1/c), H = fl(1 - sech).  l = ln r + d1 + f1 ln r to first
#     order.  H^2 = 1 - sech(l/2) has |dH^2/dl| <= 1/4 (the forms script,
#     section 3e), so l adds (u + u_f |ln r|)/4.  c and the division give
#     sech the relative error u_f + u, and sech <= 1.  The subtraction adds
#     u H^2 <= u.
lr = sp.Symbol("lambda", real=True)                  # ln r
e1, f1 = sp.symbols("e1 f1", real=True)
l_hat = sp.log(sp.exp(lr) * (1 + e1)) * (1 + f1)
co = first_order(l_hat, [e1, f1])
assert sp.simplify(co[0] - 1) == 0 and sp.simplify(co[1] - lr) == 0
f2, e2, e3 = sp.symbols("f2 e2 e3", real=True)
H_sech = (1 - (1 + e2) / (sp.cosh(lr / 2) * (1 + f2))) * (1 + e3)
co = first_order(H_sech, [f2, e2, e3])
assert sp.simplify((co[0] - 1 / sp.cosh(lr / 2)).rewrite(sp.exp)) == 0
assert sp.simplify((co[1] + 1 / sp.cosh(lr / 2)).rewrite(sp.exp)) == 0
assert sp.simplify((co[2] - (1 - 1 / sp.cosh(lr / 2))).rewrite(sp.exp)) == 0
assert sp.simplify(sp.diff(1 - sp.sech(lr / 2), lr)
                   - sp.sech(lr / 2) * sp.tanh(lr / 2) / 2) == 0
sech_part = (u + uf * sp.Abs(lr)) / 4 + (uf + u) + u
assert sp.simplify(sech_part - ((u + uf * sp.Abs(lr)) / 4 + uf + 2 * u)) == 0
print("7. the definition form is within 3.5u + u H^2 of H^2, and the sech "
      "form within (u + u_f |ln r|)/4 + u_f + 2u  [OK]")

# ---------------------------------------------------------------------------
# 8. A distance with a zero shape term.
#
#     (1 - rho) * 0 is 0 exactly, so each side is fl(rho fl(H^2)).  Each
#     fl(H^2) is within 2u + 5u H^2 of H^2 (the forms script, section 3e) and
#     the product adds u rho H^2: |a - b| <= dd2 to first order.
rho, H2 = sp.symbols("rho H2", positive=True)
ea, eb, pa, pb = sp.symbols("e_a e_b p_a p_b", real=True)
a_side = rho * (H2 + ea) * (1 + pa)
b_side = rho * (H2 + eb) * (1 + pb)
co = first_order(a_side - b_side, [ea, eb, pa, pb])
assert co == [rho, -rho, rho * H2, -rho * H2]
dd2 = rho * (2 * (2 * u + 5 * u * H2) + 2 * u * H2)
assert sp.simplify(rho * 2 * (2 * u + 5 * u * H2) + u * rho * H2 * 2 - dd2) == 0
#     Exact for a, b > 0: |sqrt(a) - sqrt(b)| = |a - b|/(sqrt(a) + sqrt(b))
#     <= |a - b| / sqrt(b).  e = sqrt(b)(1 + d), |d| <= u, so
#     1/sqrt(b) <= (1 + u)/e and sqrt(b) <= e/(1 - u).  The two square roots
#     add u sqrt(a) + u sqrt(b), with sqrt(a) <= sqrt(b) + m.
A_, B_ = sp.symbols("a b", positive=True)
assert sp.simplify((sp.sqrt(A_) - sp.sqrt(B_)) * (sp.sqrt(A_) + sp.sqrt(B_)) - (A_ - B_)) == 0
Ev, dv, mm = sp.symbols("E d m", positive=True)
sb = Ev / (1 + dv)                                  # sqrt(b) from e = sqrt(b)(1 + d)
assert sp.simplify(1 / sb - (1 + dv) / Ev) == 0
total_mix = mm + u * ((Ev / (1 - u) + mm) + Ev / (1 - u))
assert sp.simplify(total_mix - (mm + u * (2 * Ev / (1 - u) + mm))) == 0
print("8. two values of rho H^2 differ by dd2 = rho (2 (2u + 5u H^2) + 2u H^2); "
      "the square roots differ by m + u (2 e/(1 - u) + m)  [OK]")

# ---------------------------------------------------------------------------
# 9. The scale constant.
#
# (a) s_A = fl(fl(sum_q fl(c_q + p_q)) / N) and cbar_A = fl(fl(sum_q c_q)/N),
#     with c_q and p_q within gamma_(k-1) (section 1) and the sums over N
#     terms within gamma_(N-1).  One value per factor, to first order: the
#     ratio gets the factors of s_A over those of cbar_A, and the division.
ac, ap, tcp, sN, dN, sC, dC, dR = sp.symbols("a_c a_p t sigma_N d_N sigma_C d_C d_R",
                                             real=True)
Cq, Pq = sp.symbols("C P", positive=True)
s_hat = (Cq * (1 + ac) + Pq * (1 + ap)) * (1 + tcp) * (1 + sN) * (1 + dN)
c_hat = Cq * (1 + ac) * (1 + sC) * (1 + dC)
ratio_hat = s_hat / c_hat * (1 + dR)
co = first_order(ratio_hat / ((Cq + Pq) / Cq), [ac, ap, tcp, sN, dN, sC, dC, dR])
assert sp.simplify(co[0] - (Cq / (Cq + Pq) - 1)) == 0
assert sp.simplify(co[1] - Pq / (Cq + Pq)) == 0
assert co[2:] == [1, 1, 1, -1, -1, 1]
#     |a_c| P/(C + P) + |a_p| P/(C + P) <= 2 gamma_(k-1); the sums give
#     2 gamma_(N-1), and t, d_N, d_C, d_R give 4u.  The bound exceeds the
#     assembled sum by 2 gamma_(k-1) C/(C + P) >= 0.
Nq = sp.Symbol("N", positive=True)
ratio_bound = 2 * gamma(Nq - 1) + 2 * gamma(k - 1) + 4 * u
assembled = (2 * Pq / (Cq + Pq) * gamma(k - 1) + 2 * gamma(Nq - 1) + 4 * u)
assert sp.simplify(ratio_bound - assembled - 2 * gamma(k - 1) * Cq / (Cq + Pq)) == 0

# (b) The geometric mean exp(fl(fl(fsum(fl(ln r_i))) / n)) (1 + f_e): each
#     log has the absolute error u_f |ln r_i|; fsum and the division add a
#     relative u each to a value of at most mean |ln r_i|; exp turns an
#     absolute error of its argument into the same relative error and adds
#     u_f.
lam = sp.symbols("lambda1:4", real=True)
fl_ = sp.symbols("g1:4", real=True)
fs, fd, fe = sp.symbols("f_s f_d f_e", real=True)
arg = (sum(li * (1 + gi) for li, gi in zip(lam, fl_)) * (1 + fs) / 3) * (1 + fd)
G_hat = sp.exp(arg) * (1 + fe)
G = sp.exp(sum(lam) / 3)
co = first_order(G_hat / G, list(fl_) + [fs, fd, fe])
assert [sp.simplify(ci - li / 3) for ci, li in zip(co[:3], lam)] == [0, 0, 0]
assert sp.simplify(co[3] - sum(lam) / 3) == 0 and sp.simplify(co[4] - sum(lam) / 3) == 0
assert co[5] == 1
#     sum_i u_f |ln r_i| / n + 2u |mean ln r_i| + u_f
#     <= (u_f + 2u) mean |ln r_i| + u_f, because |mean ln r_i| <=
#     mean |ln r_i|.  With A = mean |ln r_i| and M = |mean ln r_i| <= A:
Am, Mm = sp.symbols("A M", nonnegative=True)
assembled_gm = uf * Am + 2 * u * Mm + uf
assert sp.simplify((uf + 2 * u) * Am + uf - assembled_gm - 2 * u * (Am - Mm)) == 0

# (c) A relative change e of one of n ratios changes the geometric mean by
#     e / n to first order, and relative changes e_i of all of them by the
#     mean of the e_i.
rr = sp.symbols("rr1:4", positive=True)
ee = sp.symbols("ee1:4", real=True)
G3 = (rr[0] * rr[1] * rr[2]) ** sp.Rational(1, 3)
G3e = ((rr[0] * (1 + ee[0])) * (rr[1] * (1 + ee[1])) * (rr[2] * (1 + ee[2]))) ** sp.Rational(1, 3)
co = first_order(G3e / G3, list(ee))
assert [sp.simplify(ci - sp.Rational(1, 3)) for ci in co] == [0, 0, 0]

# (d) The compositions.  One anchor whose sums are exact: each side divides
#     the sums and multiplies by x*, u each, and the reference adds the
#     geometric mean: gm + 4u.  Exact columns: the reference has
#     ratio_bound with k = 1 (gamma_0 = 0), the geometric mean and u for x*;
#     the test rounds the exact ratio and multiplies by x*: 2u.  One anchor of
#     n rescaled: two evaluations of its ratio and the 2u of section 2,
#     divided by n by (c), and each evaluation of the mean adds gm + u.  Two
#     implementations: each within ratio_bound + gm + u of the exact value,
#     by (c), so twice that.
assert gamma(0) == 0
print("9. a ratio s_A / cbar_A has relative error <= 2 gamma_(N-1) + "
      "2 gamma_(k-1) + 4u; the geometric mean adds (u_f + 2u) mean |ln r| + "
      "u_f; one of n ratios moves it by e/n  [OK]")

# ---------------------------------------------------------------------------
# 10. The unrelated baseline E0 from two implementations, each with its own
#     exp.
#
#     The compiled kernels compute e^-x with numpy.exp, and the reference with
#     math.exp.  Each has its own relative error, e_c and e_r, both free.
#     E0 = (1/N^2) sum_q sum_q' B(x1_q, x2_q'), B = (J_same + 2 J_diff) / 3.
#
# (a) An entry of a distribution.  o = fl(fl(e^-x) / 3) and the type entry
#     fl(1 - 2 o), as in section 3b, with the exp error e_i in place of u_f.
#     The other entries have relative error e_i + u, and the type entry, with
#     f >= 1/3, eta_i = 3u + 2 e_i.  e_i + u <= eta_i.  For x = 0 both
#     implementations use the entries fl(1/3), with no exp.
e_c, e_r = sp.symbols("e_c e_r", positive=True)


def entry_error(e_i):
    return 3 * u + 2 * e_i


for e_i in (e_c, e_r):
    err_t_i = (1 - F) * (e_i + u) + u * F
    assert nonnegative_on(entry_error(e_i) * F - err_t_i, F, sp.Rational(1, 3))
    assert sp.simplify(entry_error(e_i) - (e_i + u)).is_positive

# (b) A divergence.  A relative change eta of every entry of one distribution
#     changes the divergence in bits by at most eta (the forms script,
#     endres2003metric-hellinger1909begrundung-quartet-reference-forms.py,
#     section 3d), so the rounding of both distributions changes it by at
#     most 2 eta_i.  The evaluation adds e(J) of section 3c of that script,
#     the bound of quartet_jsd_error.  So each computed J of implementation i
#     is within 2 eta_i + e(J) of the divergence of the exact distributions.
#
# (c) B is linear in the two divergences, with coefficients 1/3 and 2/3, so a
#     change of at most d in each changes B by at most d.  E0 is a weighted
#     mean of B, so it changes by at most 2 eta_i plus the mean of
#     (e(J_same) + 2 e(J_diff)) / 3, which the test calls error.
ds, dd = sp.symbols("d_s d_d", real=True)
Js, Jd = sp.symbols("J_s J_d", nonnegative=True)
B_hat = ((Js + ds) + 2 * (Jd + dd)) / 3
assert first_order(B_hat, [ds, dd]) == [sp.Rational(1, 3), sp.Rational(2, 3)]
assert sum(first_order(B_hat, [ds, dd])) == 1

# (d) The rounding.  Every term of the sum is nonnegative, so the rounding is
#     relative to E0 (higham2002accuracy, section 4.2).  The reference adds
#     N^2 terms, each with two roundings in B, and divides by N^2: N^2 + 2
#     roundings.  The kernel adds K2 terms with three roundings in each, the
#     weight of the row, K1 rows and one division: K1 + K2 + 3 roundings, and
#     K1, K2 <= N, so K1 + K2 <= N^2 for N >= 2.  Both are at most N^2 + 3,
#     which is gamma_(N^2 - 1) + 4u to first order.
Nq = sp.Symbol("N", positive=True)
assert sp.simplify(sp.series(gamma(Nq ** 2 - 1) + 4 * u - gamma(Nq ** 2 + 3), u, 0, 2)
                   .removeO()) == 0

# (e) The two implementations differ by at most the sum of their distances
#     from the E0 of the exact distributions and exact arithmetic:
#     2 error + 2 (eta_c + eta_r) + 2 (gamma_(N^2 - 1) + 4u) max(E0_c, E0_r).
#     With e_c = e_r this is 2 (eta_c + eta_r) = 4 (3u + 2 e_c) larger than a
#     bound that takes the two exps to agree.
E0s, err_s = sp.symbols("E0 error", nonnegative=True)
baseline_bound = (2 * err_s + 2 * (entry_error(e_c) + entry_error(e_r))
                  + 2 * (gamma(Nq ** 2 - 1) + 4 * u) * E0s)
same_exp = 2 * err_s + 2 * (gamma(Nq ** 2 - 1) + 4 * u) * E0s
assert sp.simplify((baseline_bound - same_exp).subs(e_r, e_c) - 4 * (3 * u + 2 * e_c)) == 0
print("10. two implementations of E0, each with its own exp, differ by at most "
      "2 error + 2 (eta_c + eta_r) + 2 (gamma_(N^2-1) + 4u) E0, "
      "eta_i = 3u + 2 e_i  [OK]")

# ---------------------------------------------------------------------------
# 11. The quality floor from two implementations: the Gram path of the
#     compiled kernels and the reference.
#
#     Both put each distinct resolved x in its own group.  H1 (P x F1) and
#     H2 (P x F2) hold, for each pair of taxa and each group, the sum of the
#     terms s p over the resolved quartets of the group that hold the pair,
#     with s = 1/N for the first tree and C(m, 2) / (6 N) for the second, and
#     p = 2/3 when the tree puts the two taxa together and -1/3 when it does
#     not.  Delta (F1 x F2) holds J_diff - J_same for each pair of groups.
#     V_pair = c T with c = (9/8) / (m (m - 3)).  The kernels compute
#     T = sum((Delta' M1 Delta) * M2), M = 2 H' H.  The reference computes
#     G = H1 Delta H2' and T = 4 sum G^2.  A1 and A2 are the sums of |s p|
#     over the same terms, a and b their row sums, and K = A1 |Delta| A2'.
#
# (a) The two forms of T agree: tr(Delta' M1 Delta M2) = 4 ||H1 Delta H2'||^2.
#     The same identity with A1, |Delta| and A2 gives
#     tr(|Delta|' (2 A1'A1) |Delta| (2 A2'A2)) = 4 sum K^2.
P_, F1_, F2_ = 3, 2, 2
H1s = sp.Matrix(P_, F1_, lambda i, j: sp.Symbol(f"h1_{i}{j}", real=True))
H2s = sp.Matrix(P_, F2_, lambda i, j: sp.Symbol(f"h2_{i}{j}", real=True))
Ds = sp.Matrix(F1_, F2_, lambda i, j: sp.Symbol(f"D_{i}{j}", real=True))
M1s, M2s = 2 * H1s.T * H1s, 2 * H2s.T * H2s
Gs = H1s * Ds * H2s.T
T_gram = (Ds.T * M1s * Ds * M2s).trace()
T_ref = 4 * sum(g ** 2 for g in Gs)
assert sp.expand(T_gram - T_ref) == 0
assert sp.expand(sum(((Ds.T * M1s * Ds).multiply_elementwise(M2s))) - T_gram) == 0

# (b) A histogram term.  s has one rounding (1.0 / N, or the correctly
#     rounded integer division C(m, 2) / (6 N)).  p = 1 - fl(1/3) or
#     -fl(1/3): two roundings in 1 - fl(1/3), with relative weights 1/2 and
#     1, and one in -fl(1/3).  The product adds one rounding.  So a term has
#     relative error at most 3.5u.
rs, r13, rsub, rprod = sp.symbols("r_s r_13 r_sub r_prod", real=True)
S_ = sp.Symbol("s", positive=True)
together = S_ * (1 + rs) * (1 - (1 + r13) / 3) * (1 + rsub) * (1 + rprod)
apart = S_ * (1 + rs) * (-(1 + r13) / 3) * (1 + rprod)
co_t = first_order(together / (S_ * sp.Rational(2, 3)), [rs, r13, rsub, rprod])
co_a = first_order(apart / (-S_ / 3), [rs, r13, rprod])
assert sum(sp.Abs(ci) for ci in co_t) == sp.Rational(7, 2)
assert sum(sp.Abs(ci) for ci in co_a) == 3
#     An entry of H is the sum of k <= N such terms, of both signs.  The
#     kernels add them in any order: |H_hat - H| <= (gamma_(N-1) + 3.5u) A.
#     The reference adds them with math.fsum, which is correctly rounded:
#     |H_hat - H| <= 3.5u A + u |H| <= 4.5u A.
eta_hc = gamma(Nq - 1) + sp.Rational(7, 2) * u
eta_hr = sp.Rational(9, 2) * u

# (c) An entry of Delta.  Each divergence of implementation i is within
#     e_J + 2 eta_i of the divergence of the exact distributions (section
#     10b), with e_J = e(1) because each J <= 1 and e(J) increases with J.
#     The subtraction adds u |Delta| <= u.
eJ = sp.Symbol("e_J", positive=True)
e_delta_c = 2 * (eJ + 2 * entry_error(e_c)) + u
e_delta_r = 2 * (eJ + 2 * entry_error(e_r)) + u

# (d) The inputs.  To first order T changes by 8 sum G dG, with
#     dG = dH1 Delta H2' + H1 dDelta H2' + H1 Delta dH2'.
t = sp.Symbol("t", real=True)
dH1 = sp.Matrix(P_, F1_, lambda i, j: sp.Symbol(f"dh1_{i}{j}", real=True))
dH2 = sp.Matrix(P_, F2_, lambda i, j: sp.Symbol(f"dh2_{i}{j}", real=True))
dD = sp.Matrix(F1_, F2_, lambda i, j: sp.Symbol(f"dD_{i}{j}", real=True))
Gt = (H1s + t * dH1) * (Ds + t * dD) * (H2s + t * dH2).T
dT = sp.diff(4 * sum(g ** 2 for g in Gt), t).subs(t, 0)
dG = dH1 * Ds * H2s.T + H1s * dD * H2s.T + H1s * Ds * dH2.T
assert sp.expand(dT - 8 * sum(g * dg for g, dg in zip(Gs, dG))) == 0
#     With |dH1| <= eta_h A1, |dH2| <= eta_h A2, |dDelta| <= e_Delta and
#     |G| <= K: |dG| <= 2 eta_h K + e_Delta a b', so
#     |dT| <= 16 eta_h sum K^2 + 8 e_Delta a' K b for one implementation.
#
# (e) The rounding of the evaluation.  A float64 matrix product with inner
#     dimension n is within gamma_n |A| |B| of the exact product, because
#     each entry is an inner product (higham2002accuracy, eq. (3.5)), and
#     two products in sequence are within gamma_(n1 + n2) to first order
#     (Lemma 3.3).  The kernels: each M within
#     gamma_P 2 A'A, Delta' M1 Delta within gamma_(2 F1) of its magnitude, and
#     the elementwise product and its sum of F2^2 terms within gamma_(F2^2).
#     Each magnitude is at most 4 sum K^2 by (a), so the kernels add
#     4 (2 gamma_P + gamma_(2 F1) + gamma_(F2^2)) sum K^2.  The reference: G
#     within gamma_(F1 + F2) K, which adds 8 gamma_(F1 + F2) sum K^2, and
#     4 sum G^2 within gamma_(P^2) 4 sum G^2 <= 4 gamma_(P^2) sum K^2.
Pn, F1n, F2n = sp.symbols("P F1 F2", positive=True)
assert sp.simplify(sp.series((1 + gamma(F1n)) * (1 + gamma(F2n)) - 1 - gamma(F1n + F2n),
                             u, 0, 2).removeO()) == 0
#     The scale c and its product add two roundings in each implementation:
#     4u V_pair.
#
# (f) The bound on the two values of V_pair:
#     c (8 (e_Delta_c + e_Delta_r) a' K b + 4 W sum K^2) + 4u V_pair, with
#     W = 4 eta_hc + 2 gamma_P + gamma_(2 F1) + gamma_(F2^2)
#         + 4 eta_hr + 2 gamma_(F1 + F2) + gamma_(P^2).
Ks, cross_s, c_s, Vp = sp.symbols("SK2 aKb c V_pair", nonnegative=True)
kernel_part = (16 * eta_hc * Ks + 8 * e_delta_c * cross_s
               + 4 * (2 * gamma(Pn) + gamma(2 * F1n) + gamma(F2n ** 2)) * Ks)
reference_part = (16 * eta_hr * Ks + 8 * e_delta_r * cross_s
                  + 8 * gamma(F1n + F2n) * Ks + 4 * gamma(Pn ** 2) * Ks)
W = (4 * eta_hc + 2 * gamma(Pn) + gamma(2 * F1n) + gamma(F2n ** 2)
     + 4 * eta_hr + 2 * gamma(F1n + F2n) + gamma(Pn ** 2))
d_pair = c_s * (8 * (e_delta_c + e_delta_r) * cross_s + 4 * W * Ks) + 4 * u * Vp
assert sp.simplify(c_s * (kernel_part + reference_part) + 4 * u * Vp - d_pair) == 0

# (g) V_quartet = (1/N^2) sum_q w_q v_q, v = s2 - s1^2, with s1 the mean of
#     B and s2 the mean of (J_same^2 + 2 J_diff^2) / 3 over the second tree.
#     A change of at most d in each J changes v by at most 4 d to first
#     order, because J <= 1 and s1 <= 1.
s1m, s2m = sp.symbols("s1 s2", nonnegative=True)
d1, d2 = sp.symbols("d1 d2", real=True)
second_hat = ((Js + ds) ** 2 + 2 * (Jd + dd) ** 2) / 3
co_2 = first_order(second_hat, [ds, dd])
assert co_2 == [2 * Js / 3, 4 * Jd / 3]
assert sum(c.subs({Js: 1, Jd: 1}) for c in co_2) == 2
co_v = first_order((s2m + d2) - (s1m + d1) ** 2, [d1, d2])
assert co_v == [-2 * s1m, 1]
#     So |dv| <= 2 d + 2 s1 d <= 4 d.  The rounding: s1 has at most N + 3
#     roundings in each term (three in the term, K - 1 <= N - 1 in the sum,
#     one in the division by N), s2 at most N + 4, the product s1 s1 and the
#     subtraction one each.  With s1, s2 <= 1, this is
#     (N + 4) + 2 (N + 3) + 2 = 3 (N + 4) units of u: 3 gamma_(N+4) to first
#     order.  sum_q w_q = N, so the mean over q divides each change by N.
#     The weights, the sum and the division by N^2 add gamma_(N+1)
#     relative.  Both implementations take the larger value of the two
#     orders of the trees, and max changes by at most the larger change.
assert sp.expand((Nq + 4) + 2 * (Nq + 3) + 2 - 3 * (Nq + 4)) == 0
Vq = sp.Symbol("V_quartet", nonnegative=True)
d_quartet = ((4 * (eJ + 2 * entry_error(e_c)) + 4 * (eJ + 2 * entry_error(e_r))
              + 6 * gamma(Nq + 4)) / Nq + 2 * gamma(Nq + 1) * Vq)

# (h) The floor k sqrt(V) / E0, k = sqrt((1 - delta) / delta), which both
#     implementations compute with the same operations on the same delta.
#     Relative to the floor: dV / (2 V) + dE0 / E0, and four roundings in
#     each implementation (V_pair + V_quartet, sqrt, the product with k and
#     the division).
k_, V_, E_ = sp.symbols("k V E", positive=True)
dv_, de_ = sp.symbols("dv de", real=True)
rr4 = sp.symbols("q1:5", real=True)
floor_hat = (k_ * sp.sqrt(V_ * (1 + dv_) * (1 + rr4[0])) * (1 + rr4[1]) * (1 + rr4[2])
             / (E_ * (1 + de_)) * (1 + rr4[3]))
co = first_order(floor_hat / (k_ * sp.sqrt(V_) / E_), [dv_, de_] + list(rr4))
assert co == [sp.Rational(1, 2), -1, sp.Rational(1, 2), 1, 1, 1]
#     The square root halves the rounding of the sum, and 3.5u <= 4u.  Two
#     implementations: 8u.  With the bound of section 10 on E0:
#     relative = (d_pair + d_quartet) / (2 V) + e0_bound / E0 + 8u.
print("11. the floor of the Gram path and of the reference differ by at most "
      "(d_pair + d_quartet) / (2 V) + e0_bound / E0 + 8u, relative; d_pair "
      "grows with sum K^2, K = A1 |Delta| A2'  [OK]")
