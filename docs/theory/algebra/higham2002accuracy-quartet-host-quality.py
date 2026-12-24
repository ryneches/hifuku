"""The difference of two readings of k_F, the quality and the floor.

hifuku.precision.quartet_scale_constant_error, quartet_mean_total_length_error,
quartet_mean_central_length_error, quartet_quality_error and
quartet_floor_error come from this script.

A reading is one evaluation of a quantity by one program on the same float64
edge lengths: Python is one reading, and a port to another language is the
other.  The two readings can add in different orders, and their library
functions exp, log and log1p can differ in the last bits.  Each section bounds
the distance of one reading from one reference value.  The difference of two
readings is then at most the sum of their two bounds, by the triangle
inequality.  The parameters of the arithmetic are free symbols, as in
higham2002accuracy-endres2003metric-quartet-rounding.py (below, "the rounding
script"), whose rounding model this script uses without change.

The computation
---------------
hifuku.metric.quartet computes, for one pair of trees on a sample of N
quartets:

  - k_F = x* exp((1/n) sum_A ln(s_A / cbar_A)) over the n anchors of the
    framework.  s_A is the mean total quartet length and cbar_A the mean
    central length of anchor A on its own sample of N_A quartets
    (scale_constant).
  - x_q = k (c_q / s), the scaled lengths of each tree.
  - S = d_shape^2, the mean divergence, and E0, the plug-in baseline
    (1/N^2) sum_q sum_q' B(x1_q, x2_q'), with B = (J_same + 2 J_diff) / 3
    (unrelated_baseline).
  - the quality q = min(1, max(0, 1 - S / E0)) (QuartetMetric).
  - V_pair = (9/8) sum((Delta' M1 Delta) o M2) / (m (m - 3)), with
    M = 2 H'H from the pair sums H of each tree and Delta = J_diff - J_same at
    the group lengths; V_quartet = the larger over the two orders of the trees
    of (1/N^2) sum_i w_i max(0, second_i - first_i^2); and the floor
    f = c sqrt(V_pair + V_quartet) / E0 with c = sqrt((1 - delta) / delta)
    (floor_variances, quality_floor).

Result
------
With gamma_n = n u / (1 - n u), A(d1, d2) the absolute error of one divergence
and c_n its relative error (the rounding script, sections 2 and 4 to 6):

  sigma_s = (1 + gamma_(k_e + N))(1 + u_d) - 1           mean total length
  sigma_c = (1 + gamma_(k_e + N - 1))(1 + u_d) - 1       mean central length
  two readings of s or cbar: 2 sigma / (1 - sigma), relative to one reading
  k_F: rho = (1 + u)^2 (1 + e0 + e1 (M + eps_m)) exp(eps_m) - 1, with
      eps_m = (1 + u_d)(ebar + gamma_(n-1) (M + ebar)) + u_d M and
      ebar = a_l + r_l M + (1 + r_l) mean_A lambda_A,
      lambda_A = -ln(1 - sigma_s) - ln(1 - u_d) - ln(1 - sigma_c);
      two readings: 2 rho / (1 - rho)
  scaled lengths of the second reading: delta' = (1 + delta)(1 + kappa) - 1
  S:  |Delta S|  <= alpha_S S + A,     alpha_S = gamma_(N-1) + u_d + c_n
  E0: |Delta E0| <= alpha_E E0 + A,    alpha_E = c_n + 2u + 2u_d + gamma_(2N)
  the quality and the floor: section 4 and section 6.

delta is the scale error of the rounding script, section 1, and kappa the
bound on the relative difference of the two readings' k_F.  M is an upper
bound on ln(k_F / x*).

The groups
----------
The floor groups the scaled lengths of each tree before it forms H and Delta.
A rounding difference can move a quartet across a group boundary, and a moved
quartet changes a group mean by a step that no value bound covers.  The bound
of section 5 therefore holds under one condition: both readings put every
quartet in the same group (hifuku.metric.quartet.length_groups gives the
labels).  This covers the case of one group for each distinct length and the
case of groups by quantiles.  The condition is checked by a comparison of the
labels of the two readings, not derived here.

Free symbols (underived here; hifuku.constants.ARITHMETIC_ERROR gives their
values and sources): u, u_d, u_s, e0, e1, a_l, r_l, as in the rounding script.
Also free: N, n, k_e, the counts of the groups, and the trees.

Assumptions
-----------
- The assumptions of the rounding script: model (2.4) of higham2002accuracy,
  and every nonzero edge length a normal number.
- numpy's exp is within the figure (e0, e1) of the library exp.  This is an
  assumption, not a sourced value.
- Sections 3 and 5 add relative errors where a rigorous bound would
  compound them, so the terms that are products of two rounding errors are
  dropped there, as in the rounding script.  These parts, alpha_S and
  alpha_E included, are first order.  Sections 1, 2, 4 and 6 compound
  their factors.

Ref: higham2002accuracy (model (2.4); Lemma 3.1; Lemma 3.3; eqs. (3.4), (3.5)
     and (4.4)).
Ref: lin1991divergence (Eq. 4.1: the Jensen-Shannon divergence in bits is at
     most 1).
"""
import sympy as sp

u, ud, us, e0, e1, al, rl = sp.symbols("u u_d u_s e_0 e_1 a_l r_l", positive=True)
N, n, ke, s_, t_ = sp.symbols("N n k_e s t", positive=True)


def gamma(k):
    return k * u / (1 - k * u)


# ---------------------------------------------------------------------------
# 1. k_F, a geometric mean of ratios of sums.
#
# (a) Cited (rounding script, section 1a): s_A, with each total c + p a sum
#     of at most k_e + 1 roundings and a reduction of N terms in any order,
#     then a division by N, has relative error at most sigma_s.  cbar_A sums
#     N central lengths of at most k_e terms each: k_e - 1 + N - 1 + 1
#     additions at most reach one term, so gamma_(k_e + N - 1), then the
#     division.  gamma increases with its index, so sigma_c <= sigma_s.
sigma_s = (1 + gamma(ke + N)) * (1 + ud) - 1
sigma_c = (1 + gamma(ke + N - 1)) * (1 + ud) - 1
k_ = sp.Symbol("k", positive=True)
assert sp.simplify(sp.diff(gamma(k_), k_) - u / (1 - k_ * u) ** 2) == 0
assert sp.simplify((sigma_s - sigma_c)
                   - (1 + ud) * (gamma(ke + N) - gamma(ke + N - 1))) == 0
#
# (b) Checked: two readings of s, each within sigma s of the exact s, differ
#     by at most 2 sigma s, and s <= s_1 / (1 - sigma) for the computed s_1.
#     So the difference is at most 2 sigma / (1 - sigma) times s_1.
sg = sp.Symbol("sigma", positive=True)
s1 = sp.Symbol("s_1", positive=True)
assert sp.simplify(2 * sg * (s1 / (1 - sg)) - 2 * sg / (1 - sg) * s1) == 0
print("1a-b. cited (rounding script 1a), checked: sigma_c <= sigma_s; two "
      "readings of s or cbar differ by at most 2 sigma/(1 - sigma) of one  [OK]")
#
# (c) Checked: the ratio y^ = (s^ / cbar^)(1 + d) has
#     ln y^ - ln y = ln(1 + th_s) + ln(1 + d) - ln(1 + th_c).  For
#     |th| <= sig < 1, |ln(1 + th)| <= -ln(1 - sig), because
#     ln(1 + sig) <= -ln(1 - sig), which is (1 + sig)(1 - sig) <= 1.  So
#     |ln y^ - ln y| <= lambda_A.
assert sp.expand((1 + sg) * (1 - sg) - (1 - sg ** 2)) == 0
lam = -sp.log(1 - sigma_s) - sp.log(1 - ud) - sp.log(1 - sigma_c)
#
# (d) Checked: the library log adds at most a_l + r_l |ln y^|, and
#     |ln y^| <= l_A + lambda_A with l_A = ln(s_A / cbar_A) >= 0 exact,
#     because s_A >= cbar_A (each pendant length is nonnegative).  So each
#     computed log is within e_A = lambda_A + a_l + r_l (l_A + lambda_A).
lA, lamA = sp.symbols("l_A lambda_A", positive=True)
e_A = lamA + al + rl * (lA + lamA)
assert sp.simplify(e_A - ((1 + rl) * lamA + al + rl * lA)) == 0
#
# (e) Cited (Algorithm 4.1 and eq. (4.4) in backward form): a sum of n terms
#     in any order is within gamma_(n-1) sum |terms| of the exact sum.  The
#     correctly rounded sum of math.fsum is within u |sum| <= u sum |terms|,
#     and u <= gamma_1 <= gamma_(n-1) for n >= 2, with gamma_1 - u =
#     u^2 / (1 - u).  At n = 1 both are exact.  sum |l^_A| <= n (M + ebar),
#     with M >= (1/n) sum l_A.  The division by n adds u_d |L^ / n|.  So the
#     computed mean is within
#         eps_m = (1 + u_d)(ebar + gamma_(n-1)(M + ebar)) + u_d M
#     of the exact mean m = (1/n) sum l_A = ln(k_F / x*).
assert sp.simplify(gamma(1) - u - u ** 2 / (1 - u)) == 0
M, ebar, lbar = sp.symbols("M ebar lambdabar", positive=True)
eps_m = (1 + ud) * (ebar + gamma(n - 1) * (M + ebar)) + ud * M
mean_e = sp.expand(e_A.subs({lA: M, lamA: lbar}))
assert sp.simplify(mean_e - (al + rl * M + (1 + rl) * lbar)) == 0
#
# (f) Checked: k^ = x*^ exp^(m^)(1 + d) with x* held (1 + u), the product
#     (1 + u) and the library exp (1 + e0 + e1 |m^|).  So
#         k^ / k = (1 + th_x)(1 + d) exp(m^ - m)(1 + th_e),
#     and the upper corner gives rho.  The lower corner is no farther from 1:
#     exp(-eps) >= 1 - (exp(eps) - 1), because the gap is
#     2 (cosh eps - 1) >= 0, and then section 1b of the rounding script for a
#     product of factors.
eps = sp.Symbol("epsilon", positive=True)
gap = sp.exp(-eps) - (1 - (sp.exp(eps) - 1))
assert sp.simplify(gap - 2 * (sp.cosh(eps) - 1)) == 0
rho = (1 + u) ** 2 * (1 + e0 + e1 * (M + eps_m)) * sp.exp(eps_m) - 1
#
# (g) Argued: M is a bound on the exact m read from the computed k^.  With
#     M = max(ln(k^ / x*), 0) + 1, m <= ln(k^ / x*) - ln(1 - rho(M)) <= M
#     when -ln(1 - rho(M)) <= 1, which the function checks.  rho increases
#     with M, because eps_m is linear in M with a positive slope, and ebar
#     increases with M.  So a larger exact m would need a larger rho, and
#     m - ln(k^ / x*) + ln(1 - rho(m)) increases with m while the slope of
#     rho is below 1 - rho.  The slope is
#         d rho / dm = (1 + u)^2 exp(eps_m) (e1 (1 + eps_m') +
#                      (1 + e0 + e1 (m + eps_m)) eps_m'),
#         eps_m' = (1 + u_d)(r_l + gamma_(n-1)(1 + r_l)) + u_d,
#     which increases with m.  Every exact s_A is at most the largest finite
#     number Omega and every exact cbar_A is at least mu / N_A, with mu the
#     smallest normal number, so m <= m_max = ln(Omega N / mu).  The
#     condition is then slope(m_max) < 1 - rho(m_max), which the function
#     checks.  It holds at both precisions while n u is small: the slope is
#     a few multiples of (n + 10) u, and m_max eps_m' stays far below 1
#     (m_max is about 1.4e3 at float64 and 1.8e2 at float32).
#     Two readings then differ by at most
#     2 rho / (1 - rho) of one reading, as in (b).
assert sp.simplify(sp.diff(eps_m, M) - ((1 + ud) * gamma(n - 1) + ud)) == 0
assert sp.simplify(sp.diff(mean_e, M) - rl) == 0
eps_m_slope = (1 + ud) * (rl + gamma(n - 1) * (1 + rl)) + ud
assert sp.simplify(sp.diff(eps_m.subs(ebar, mean_e), M) - eps_m_slope) == 0
rho_m = rho.subs(ebar, mean_e)
slope = ((1 + u) ** 2 * sp.exp(eps_m.subs(ebar, mean_e))
         * (e1 * (1 + eps_m_slope)
            + (1 + e0 + e1 * (M + eps_m.subs(ebar, mean_e))) * eps_m_slope))
assert sp.simplify(sp.diff(rho_m, M) - slope) == 0
print("1c-g. checked: |ln(1+th)| <= -ln(1-sig); the log, the sum and the "
      "division give eps_m; exp(-eps) >= 2 - exp(eps); k_F has relative error "
      "rho, two readings 2 rho/(1 - rho)  [OK]")

# ---------------------------------------------------------------------------
# 2. The scaled lengths of two readings.
#
#    Checked: the reference x is x_q = k_1 (c_q / s) with the exact columns
#    and k_1 the first reading's k_F.  The first reading has relative error
#    at most delta (rounding script, section 1).  The second reading uses
#    k_2 = k_1 (1 + th_k) with |th_k| <= kappa, so its x has relative error at
#    most delta' = (1 + delta)(1 + kappa) - 1.  The lower corner:
#    (1 - delta)(1 - kappa) >= 1 - delta', with gap 2 delta kappa.
dl, kp = sp.symbols("delta kappa", positive=True)
dl2 = (1 + dl) * (1 + kp) - 1
assert sp.expand((1 - dl) * (1 - kp) - (1 - dl2) - 2 * dl * kp) == 0
print("2. checked: the second reading's scaled lengths are within "
      "delta' = (1 + delta)(1 + kappa) - 1 of the reference  [OK]")

# ---------------------------------------------------------------------------
# 3. d_shape^2 and the baseline E0, first order.
#
# (a) Cited (rounding script, section 8 at rho = 0): S is within
#     alpha_S S + A, alpha_S = gamma_D + u_d + c_n, with D = N - 1 for any
#     order of the reduction, and A = E_J + eps_pi,1 + eps_pi,2 + tau +
#     G_max (delta_1/(1 - delta_1) + delta_2/(1 - delta_2)).
#
# (b) Checked: J_same and J_diff are divergences of two distributions of the
#     same form as those of one quartet, so each is within A + c_n J (the
#     rounding script, sections 2 and 4 to 6).  The terms are added in a
#     different order, which the bound gamma_2 of section 5c covers.
#     B = (J_same + 2 J_diff) / 3: 2 J_diff is exact, the sum adds u (3B) and
#     the division u_d B.  So B is within A + (c_n + u + u_d) B.
Aq, cn, Js, Jd = sp.symbols("A c_n J_s J_d", positive=True)
B = (Js + 2 * Jd) / 3
err_B = ((Aq + cn * Js) + 2 * (Aq + cn * Jd) + u * 3 * B) / 3 + ud * B
assert sp.simplify(err_B - (Aq + (cn + u + ud) * B)) == 0
#
# (c) Cited (eq. (3.5), nonnegative terms): E0 is a sum of nonnegative
#     terms w1_i w2_j B_ij.  Each passes through two products and at most
#     (D1 - 1) + (D2 - 1) additions, with D1, D2 <= N the numbers of distinct
#     lengths, so through at most 2N roundings: gamma_(2N).  The product
#     N1 N2 adds u and the division u_d.  So
#         |Delta E0| <= alpha_E E0 + A,
#         alpha_E = c_n + 2u + 2u_d + gamma_(2N).
#     The sum over pairs of values equals the sum over pairs of quartets, so
#     the bound does not depend on which lengths tie.
E0 = sp.Symbol("E0", positive=True)
alpha_E = cn + 2 * u + 2 * ud + gamma(2 * N)
assert sp.simplify(((cn + u + ud) + gamma(2 * N) + ud + u) - alpha_E) == 0
print("3. cited (rounding script 8, eq. (3.5)), checked: B is within "
      "A + (c_n + u + u_d) B; E0 within alpha_E E0 + A, alpha_E = c_n + 2u + "
      "2u_d + gamma_(2N)  [OK]")

# ---------------------------------------------------------------------------
# 4. The quality.
#
# (a) Checked: with S' = S + a and E' = E + b,
#         S'/E' - S/E = (a E - b S) / (E E'),
#     so |S'/E' - S/E| <= |a| / E' + |b| S / (E E').  With E >= E_lo,
#     E' >= E_lo - |b| and S <= S_hi this is at most
#         eps_S / (E_lo - eps_E) + eps_E S_hi / (E_lo (E_lo - eps_E)).
a_, b_, S, E = sp.symbols("a b S E", positive=True)
lhs = (S + a_) / (E + b_) - S / E
assert sp.simplify(lhs - (a_ * E - b_ * S) / (E * (E + b_))) == 0
#
# (b) Argued: the division adds u_d S'/E'.  t = 1 - y has t <= 1 for y >= 0.
#     The clamp to [0, 1] is 1-Lipschitz, so the rounding of 1 - y moves q by
#     at most u |t| when |t| <= 1, and by nothing when t < -1, because both
#     the computed and the exact t clamp to 0.  So it adds at most u.
#     q is 1 in both readings when E0 = 0, which holds in both readings
#     exactly when every scaled length is zero.
print("4. checked: S'/E' - S/E = (aE - bS)/(E E'); argued: the division adds "
      "u_d S'/E', the subtraction and the clamp at most u  [OK]")

# ---------------------------------------------------------------------------
# 5. The variances of the floor, under the condition that both readings make
#    the same groups.
#
# (a) Argued: a group length is a distinct value x (each x within delta of
#     its reference) or the mean of the c lengths of a group.  A mean of
#     positive terms, each within a factor 1 +- delta, then summed in any
#     order and divided by the count c, is within
#         delta_g = (1 + delta)(1 + gamma_(c-1))(1 + u_d) - 1.
#     The reference group length is the same mean of the reference lengths
#     of the same quartets, which the condition makes well defined.
cg = sp.Symbol("c", positive=True)
delta_g = (1 + dl) * (1 + gamma(cg - 1)) * (1 + ud) - 1
assert sp.simplify(delta_g.subs({ud: 0, cg: 1}) - dl) == 0
#
# (b) Cited (lin1991divergence, Eq. 4.1): a divergence in bits is at most 1.
#     So each J of Delta is within A_g + c_n, A_g = A at delta_g, and
#     Delta = J_diff - J_same is within E_C = 2 (A_g + c_n) + u |Delta|.  The
#     clamps max(0, J) are 1-Lipschitz.
#
# (c) Checked: H[pair, g] = scale sum_q p_q.  p = 1 - fl(1/3) or -fl(1/3)
#     carries at most two factors (1 + d): fl(1/3) is within u/3 of 1/3,
#     which is u/2 of 2/3 and u of 1/3, and the subtraction adds one.  The
#     scale adds one division and the product one rounding.  A sum of at most
#     K terms adds K - 1 roundings in any order.  So |Delta H| <= eta_H |H|,
#     with |H| the same sum of |scale p_q|, and
#         eta_H = (1 + gamma_(K+2))(1 + u_d) - 1.
#     Cited (eq. (3.5)): M = 2 H'H, inner products of length at most P, the
#     number of pairs, so |Delta M| <= eta_M |M|, |M| = 2 |H|'|H|,
#         eta_M = (1 + eta_H)^2 (1 + gamma_P) - 1.
third = sp.Rational(1, 3)
assert sp.simplify((u / 3) / (2 * third) - u / 2) == 0
assert sp.simplify((u / 3) / third - u) == 0
#
# (d) Checked: the telescoping identity of a triple product,
#         C^' M^ C^ - C' M C = dC' M^ C^ + C' dM C^ + C' M dC,
#     and Y^ o M2^ - Y o M2 = dY o M2^ + Y o dM2.  With entrywise bounds
#     |C|, |C^| <= C_b, |M1|, |M1^| <= M1_b and |M2|, |M2^| <= M2_b, the
#     change of T = sum(Y o M2) from the inputs is at most
#         sum(Y_err o M2_b) + eta_M sum(Y_b o M2_b),
#         Y_err = E_C' M1_b C_b + eta_M C_b' M1_b C_b + C_b' M1_b E_C,
#         Y_b = C_b' M1_b C_b.
#     Cited (eq. (3.5) and Lemma 3.3): the evaluation of T from its inputs
#     adds at most gamma_(2 G1 + G2^2) sum(Y_b o M2_b): two products of inner
#     length G1, one product, and a sum of G2^2 terms.
# The left factor Ct stands for C' and dCt for dC'; the symbols do not commute.
Ct, dCt, Cm, Mm, dC, dM = sp.symbols("Ct dCt C M dC dM", commutative=False)
lhs3 = sp.expand((Ct + dCt) * (Mm + dM) * (Cm + dC) - Ct * Mm * Cm)
rhs3 = sp.expand(dCt * (Mm + dM) * (Cm + dC) + Ct * dM * (Cm + dC) + Ct * Mm * dC)
assert sp.expand(lhs3 - rhs3) == 0
y_, m2, dy, dm2 = sp.symbols("y m_2 dy dm_2")
assert sp.expand((y_ + dy) * (m2 + dm2) - y_ * m2
                 - (dy * (m2 + dm2) + y_ * dm2)) == 0
#     V_pair = (9/8) T / (m (m - 3)): the product and the division add
#     (u + u_d) |V_pair|.
#
# (e) Checked, first order: V_quartet.  For a row i, first f and second s
#     are weighted means of B and of (J_same^2 + 2 J_diff^2)/3 over D2
#     distinct values.  With J within e_J = A + c_n:
#         B within e_B = e_J + u + u_d,
#         (J^2) within 2 J e_J + e_J^2 <= 2 e_J + e_J^2, plus 3u + u_d for
#         the squares, the sum and the division:
#         e_S = 2 e_J + e_J^2 + 3u + u_d,
#         f within e_f = e_B + (gamma_D2 + u_d) f,
#         s within e_S + (gamma_D2 + u_d) s.
#     v = s - f^2 moves by at most e_s + (2f + e_f) e_f + u (f^2 + s), from
#     the identity below and the square and the subtraction.  The clamp at 0
#     is 1-Lipschitz.  (1/N^2) sum_i w_i v_i adds (gamma_D1 + u_d) times
#     its value.  The larger of the two orders moves by at most the larger of
#     their two bounds, because |max(a, b) - max(a', b')| <=
#     max(|a - a'|, |b - b'|).
f_, sv, df, ds = sp.symbols("f s df ds")
v_change = (sv + ds) - (f_ + df) ** 2 - (sv - f_ ** 2)
assert sp.expand(v_change - (ds - (2 * f_ + df) * df)) == 0
J_, eJ = sp.symbols("J e_J")
assert sp.expand((J_ + eJ) ** 2 - J_ ** 2 - (2 * J_ * eJ + eJ ** 2)) == 0
print("5. checked: the group mean is within delta_g; fl(1/3) gives p two "
      "factors; the triple-product telescoping; the change of s - f^2; "
      "cited and argued: the bounds on H, M, Delta, T and V_quartet  [OK]")

# ---------------------------------------------------------------------------
# 6. The Cantelli step.
#
#    Checked: f = c sqrt(V) / E with c = sqrt((1 - delta)/delta), and
#        sqrt(V')/E' - sqrt(V)/E = (sqrt(V') - sqrt(V)) / E'
#                                  + sqrt(V) (E - E') / (E E').
#    |sqrt(V') - sqrt(V)| = |V' - V| / (sqrt(V') + sqrt(V)), and it is at most
#    sqrt(|V' - V|) (rounding script, section 10).  So with V within eps_V
#    of a reading, V' within eps_V' of V and E' within eps_E of E,
#        |f' - f| <= c (m' / E'_lo + sqrt(V_hi) eps_E / (E_lo E'_lo)),
#        m' = min(eps_V' / (sqrt(V_lo) + sqrt(V'_lo)), sqrt(eps_V')).
#    Argued: c^ carries the rounding of 1 - delta, of the division and of
#    the square root, and the floor the square root of V, the product and
#    the division by E.  The sum V_pair + V_quartet adds u V.  Each factor
#    is within (1 + u)^2 (1 + u_d)^2 (1 + u_s)^2 of 1, which bounds the square
#    root of the first two as well, because sqrt(1 + x) <= 1 + x for x >= 0.
V, Vp, Ep = sp.symbols("V V' E'", positive=True)
lhs6 = sp.sqrt(Vp) / Ep - sp.sqrt(V) / E
rhs6 = (sp.sqrt(Vp) - sp.sqrt(V)) / Ep + sp.sqrt(V) * (E - Ep) / (E * Ep)
assert sp.simplify(lhs6 - rhs6) == 0
xx = sp.Symbol("x", positive=True)
assert sp.simplify((1 + xx) ** 2 - (1 + xx) - xx * (1 + xx)) == 0
print("6. checked: the split of sqrt(V')/E' - sqrt(V)/E and sqrt(1 + x) <= "
      "1 + x; argued: the floor of a reading is within c (m'/E'_lo + "
      "sqrt(V_hi) eps_E/(E_lo E'_lo)) plus its final rounding  [OK]")
