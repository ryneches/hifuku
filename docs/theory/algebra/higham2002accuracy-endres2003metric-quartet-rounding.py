"""The rounding error of the quartet distance, for a general unit roundoff.

The bound in hifuku.precision.quartet_squared_distance_error and
quartet_distance_error comes from this script.  The script gives one formula.
The parameters of the arithmetic are free symbols, so the same formula gives
the float64 bound of the host and the float32 bound of a device.

The computation
---------------
The distance between two trees T1 and T2 on a sample of N quartets has these
steps (hifuku.metric.quartet_reference):

  - c_q and p_q: sums of the lengths of at most k_e edges, each length held at
    the working precision.  A float32 device rounds each float64 length once.
    A device can also take c_q and s from a float64 host, each rounded once
    (section 1d).
  - s = (1/N) sum_q (c_q + p_q), a reduction in which no term passes through
    more than D additions, then one division.
  - x_q = k (c_q / s), with k held at the working precision.  The order
    x_q = (k / s) c_q, which the WGSL engine uses, has the same factors
    (section 1a).
  - off = exp(-x_q) / 3 for the two types that are not the type of the tree,
    and 1 - 2 off for the type of the tree.  An unresolved quartet gets 1/3,
    rounded once, for each type.
  - JSD_q = sum_k L(P_k, Q_k) / (2 ln 2), with each term a ln(2a / (a + b))
    computed as a log1p(e), e = (a - b)/(a + b) (the host form), or as
    a log(2a / (a + b)) (the device form, because WGSL has no log1p).  The
    float32 figures have no source for a log1p, so a device that uses log1p
    needs its own sourced value of r_l.  A device term is exactly 0 at
    a = 0 or a = b, where the exact term is 0, so that rule adds no error.
  - d_s^2 = (1/N) sum_q JSD_q, a reduction of depth at most D.
  - H^2 = (sqrt(s1) - sqrt(s2))^2 / (s1 + s2).
  - d^2 = (1 - rho) d_s^2 + rho H^2, and d = sqrt(d^2).

Result
------
With gamma_n = n u / (1 - n u) (higham2002accuracy, Lemma 3.1):

  delta = (1 + gamma_ke)(1 + u_d)(1 + u)^2 / ((1 - gamma_(ke+1+D))(1 - u_d)) - 1,
  sigma = (1 + gamma_(ke+1+D))(1 + u_d) - 1,
  eps_pi = D_max (e0 + u_d) + e1 G_max + u,
  E_J = (2u + u_d + a_l) / ln 2 + 2 r_l + 8u,      c_n = r_l + u_d + u,
  tau = 8 phi(4 mu) / ln 2,                        phi(r) = r (1 + ln(1/r)),
  A = E_J + eps_pi,1 + eps_pi,2 + G_max (delta_1/(1 - delta_1) + delta_2/(1 - delta_2)) + tau,
  B = (-ln(1 - sigma_1) - ln(1 - sigma_2)) / 4 + 2 u_s,
  alpha = gamma_D + 2 u_d + c_n + 7u,
  beta = (1 - rho) A + rho (B + u),

  |Delta d^2| <= (alpha v + beta) / (1 - alpha),
  |Delta d|   <= m + u_s (d_g / (1 - u_s) + m),
     m = min(Delta (1 + u_s) / d_g, sqrt(Delta)),  Delta = the bound on |Delta d^2|
     at v = (d_g / (1 - u_s))^2.

v is the exact d^2, a value of d^2 computed at the same precision, or an upper
bound on the exact d^2.  d_g is the exact d or a value of d computed at the
same precision.  D_max = (2/3) log2 3 and G_max is the maximum of
G(x) = (x/3) e^-x (2 log2 3 + x / ln 2)
(lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py,
section 4).

The scale error delta, the reductions, the rate-term error sigma and the step
from d^2 to d are rigorous.  The evaluation of the distributions, of one
divergence and of H^2 is first order in the rounding errors: products of two
rounding errors are dropped there, as in section 3 of
endres2003metric-hellinger1909begrundung-quartet-reference-forms.py.

Free symbols (underived here; hifuku.precision.ARITHMETIC_ERROR gives their
values and sources: glibc_manual for the float64 host, whose table lists known
maximum errors and not guarantees; w3c2026wgsl for a float32 device; and
cuda_math_accuracy, whose measured tables put the CUDA float32 functions
within the WGSL figures):
  u     the unit roundoff of +, -, * at the working precision;
  u_d   the relative error of a division;
  u_s   the relative error of a square root;
  e0, e1  the computed exp(-x) has relative error at most e0 + e1 x;
  a_l, r_l  the computed log(y) has error at most a_l + r_l |log(y)|, and, in
        the host form, the computed log1p(e) has relative error at most r_l;
  mu    the smallest normal number at the working precision.
Also free: N, D, k_e, rho, and the trees.

Assumptions
-----------
- Model (2.4) of higham2002accuracy for +, -, *: rounding to nearest.  A WGSL
  device must pass hifuku.wgsl.device.rounds_to_nearest.
- Every nonzero edge length is a normal number at the working precision, so
  the sums and the topologies have no underflow.
- The constants 1/3 and 1/(2 ln 2) are rounded once, or ln 2 comes from the
  library log and the division is a division.

Ref: higham2002accuracy (model (2.4); Lemma 3.1; Lemma 3.3; eqs. (3.4) and
     (3.5)).
Ref: endres2003metric (Definition 1, the function L).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence).
"""
import sympy as sp

u, ud, us, e0, e1, al, rl, mu = sp.symbols("u u_d u_s e_0 e_1 a_l r_l mu",
                                          positive=True)
x, xi = sp.symbols("x xi", positive=True)
LN2 = sp.log(2)


def gamma(n):
    return n * u / (1 - n * u)


# ---------------------------------------------------------------------------
# 1. The scale error.
#
# (a) Cited: Lemma 3.1 and Lemma 3.3 of higham2002accuracy.  c_q is a sum of
#     at most k_e terms, each a held length (one rounding at float32, none at
#     float64) that passes through at most k_e - 1 additions.  Each term then
#     carries at most k_e factors (1 + delta), so c_q^ = c_q (1 + theta_ke)
#     with |theta_ke| <= gamma_ke, because a sum of nonnegative terms, each
#     off by a factor in [1 - g, 1 + g], is off by such a factor too.  The
#     same holds for p_q.  t_q = c_q + p_q adds one rounding: theta_(ke+1).
#     The reduction of the N totals adds at most D factors to each term
#     (eq. (3.4) for any order of evaluation), so the sum is off by
#     theta_(ke+1+D), and the division by N adds (1 + d1), |d1| <= u_d.
#     x^ = k^ (c^ / s^) (1 + d4) with k^ = k (1 + d5) and the division
#     (1 + d3), so
#         x^ / x = (1 + theta_ke)(1 + d3)(1 + d4)(1 + d5)
#                  / ((1 + theta_(ke+1+D))(1 + d1)).
#     The order (k / s) c has the same factors.
#
# (b) Checked: the largest relative deviation is at the upper corner.  For
#     a product of factors 1 + e_i, the deviation above 1 at the upper
#     corner is at least the deviation below 1 at the lower corner, because
#     prod (1 + e_i) + prod (1 - e_i) has only even terms, all positive.
#     For a ratio, (1 + A)/(1 - B) - 1 >= 1 - (1 - A)/(1 + B).
ee = sp.symbols("e0:4", positive=True)
up = sp.Mul(*[1 + e for e in ee])
down = sp.Mul(*[1 - e for e in ee])
poly = sp.Poly(sp.expand(up + down - 2), *ee)
assert all(c > 0 and sum(m) % 2 == 0 for m, c in poly.terms())
A_, B_ = sp.symbols("A B", positive=True)
gap = ((1 + A_) / (1 - B_) - 1) - (1 - (1 - A_) / (1 + B_))
assert sp.simplify(gap - 2 * B_ * (A_ + B_) / ((1 - B_) * (1 + B_))) == 0
ke, D, N = sp.symbols("k_e D N", positive=True)
delta = ((1 + gamma(ke)) * (1 + ud) * (1 + u) ** 2
         / ((1 - gamma(ke + 1 + D)) * (1 - ud)) - 1)
sigma = (1 + gamma(ke + 1 + D)) * (1 + ud) - 1
first_delta = sp.series(delta.subs(ud, 0), u, 0, 2).removeO()
assert sp.simplify(first_delta - (2 * ke + D + 3) * u) == 0
print("1. cited (Lemmas 3.1, 3.3, eq. (3.4)) and checked at the corners: "
      "|x^/x - 1| <= delta = (1 + gamma_ke)(1 + u_d)(1 + u)^2 / "
      "((1 - gamma_(ke+1+D))(1 - u_d)) - 1; s has sigma = "
      "(1 + gamma_(ke+1+D))(1 + u_d) - 1  [OK]")

# (c) Checked: the depth D of a reduction in which each of T threads first
#     adds its terms i = t, t + T, ... in a chain, and a tree of log2 T levels
#     then adds the T partial sums.  A term passes through at most
#     ceil(N/T) - 1 chain additions and log2 T tree additions.  The count is
#     done here on small integer cases, with T a power of two.  Argued: for
#     other T the tree has ceil(log2 T) levels, and hifuku.precision uses
#     that count.  When T > N some partial sums are zero, and an addition of
#     zero is exact, so the count is still a bound.


def depth_of_chain_then_tree(n, threads):
    counts = [0] * n
    members = []
    for t in range(threads):
        chain = list(range(t, n, threads))
        for j, i in enumerate(chain):
            counts[i] += max(len(chain) - max(j, 1), 0)
        members.append(chain)
    groups = [m for m in members]
    while len(groups) > 1:
        merged = []
        for a in range(0, len(groups), 2):
            pair = groups[a] + (groups[a + 1] if a + 1 < len(groups) else [])
            if a + 1 < len(groups) and groups[a] and groups[a + 1]:
                for i in pair:
                    counts[i] += 1
            merged.append(pair)
        groups = merged
    return max(counts)


for n_terms, threads in ((64, 8), (100, 16), (1024, 32), (37, 4)):
    expected = -(-n_terms // threads) - 1 + (threads.bit_length() - 1)
    assert depth_of_chain_then_tree(n_terms, threads) == expected
print("1c. a chain per thread then a tree of T partial sums: D = ceil(N/T) - 1 "
      "+ log2 T, counted on small cases  [OK]")

# (d) Checked: columns from a host, held at the working precision.  A host
#     with unit roundoff w and division error w_d computes c_q and s, and the
#     device rounds each once (factor 1 + e, |e| <= u) and forms x = (k / s) c
#     as in (a).  The host c_q is off by a factor in [1 - g_c, 1 + g_c], with
#     g_c = gamma_w(k_e), and the host s by a factor in [1 - g_s, 1 + g_s],
#     with 1 + g_s = (1 + gamma_w(k_e + N))(1 + w_d): k_e + 1 + (N - 1)
#     additions at most, then the division by N.  Hypotheses: k_e >= 2,
#     g_c <= u and g_s <= u.  Then each held value is off by a factor within
#     those of (a), for any D >= 0:
#         (1 + g_c)(1 + u) <= (1 + u)^2 <= 1 + gamma_u(k_e),
#         (1 - g_c)(1 - u) >= (1 - u)^2 >= 1 - gamma_u(k_e),
#         (1 + g_s)(1 + u) <= (1 + u)^2 <= 1 + gamma_u(k_e + 1 + D),
#         (1 - g_s)(1 - u) >= (1 - u)^2 >= 1 - gamma_u(k_e + 1 + D),
#     where 1 - g_s <= (1 - gamma_w(k_e + N))(1 - w_d) because
#     (1 + a)(1 + b) + (1 - a)(1 - b) = 2 + 2ab >= 2.  The other factors of
#     x^ / x are those of (a).  So delta of (a) bounds the scaled lengths of
#     held columns, and the float32 bound covers a device that reads them.
#     gamma_u(n) increases with n, so the checks at k_e = 2 and
#     k_e + 1 + D = 3 hold for all larger values.  Each gap below is a
#     closed form that is positive for 0 < u < 1/3, where gamma_u(3) is
#     defined.
upper_2 = (1 + gamma(2)) - (1 + u) ** 2
lower_2 = (1 - u) ** 2 - (1 - gamma(2))
upper_3 = (1 + gamma(3)) - (1 + u) ** 2
lower_3 = (1 - u) ** 2 - (1 - gamma(3))
assert sp.simplify(upper_2 - u ** 2 * (3 + 2 * u) / (1 - 2 * u)) == 0
assert sp.simplify(lower_2 - u ** 2 * (5 - 2 * u) / (1 - 2 * u)) == 0
assert sp.simplify(upper_3 - u * (1 + 5 * u + 3 * u ** 2) / (1 - 3 * u)) == 0
assert sp.simplify(lower_3 - u * (1 + 7 * u - 3 * u ** 2) / (1 - 3 * u)) == 0
# 1 + 7u - 3u^2 > 0 on (0, 1/3): it is 1 at u = 0, and its derivative
# 7 - 6u is decreasing, so the derivative is smallest at u = 1/3.  A
# positive derivative there makes it positive on the whole interval, so the
# polynomial increases from 1.
assert sp.diff(1 + 7 * u - 3 * u ** 2, u).subs(u, sp.Rational(1, 3)) > 0
assert sp.diff(1 + 7 * u - 3 * u ** 2, u, 2) < 0
a_, b_ = sp.symbols("a b", positive=True)
assert sp.expand((1 + a_) * (1 + b_) + (1 - a_) * (1 - b_) - 2 - 2 * a_ * b_) == 0
n_ = sp.Symbol("n", positive=True)
assert sp.simplify(sp.diff(gamma(n_), n_) - u / (1 - n_ * u) ** 2) == 0
#
#     The hypotheses follow from one condition on the sizes.  Let
#     m = k_e + N and t = m w.  If 2 (t + w_d) <= u, with u <= 1, then
#     2t <= 1, and:
#         gamma_w(m) = t / (1 - t) <= 2t, because the gap is
#             t (1 - 2t) / (1 - t) >= 0;
#         g_s = gamma_w(m) + w_d (1 + gamma_w(m)) <= 2t + w_d (1 + 2t)
#             <= 2t + 2 w_d <= u, because the gap of the last step is
#             w_d (1 - 2t) >= 0;
#         g_c = gamma_w(k_e) <= gamma_w(m) <= g_s <= u.
#     When w_d = w, the condition is 2 (k_e + N + 1) w <= u, so
#     k_e + N + 1 <= u / (2 w).  hifuku.precision states it for the float64
#     host and a float32 device.
w_, wd_, t_ = sp.symbols("w w_d t", positive=True)
gamma_w = t_ / (1 - t_)
assert sp.simplify(2 * t_ - gamma_w - t_ * (1 - 2 * t_) / (1 - t_)) == 0
g_s = (1 + gamma_w) * (1 + wd_) - 1
assert sp.simplify(g_s - (gamma_w + wd_ * (1 + gamma_w))) == 0
assert sp.expand((2 * t_ + 2 * wd_) - (2 * t_ + wd_ * (1 + 2 * t_))
                 - wd_ * (1 - 2 * t_)) == 0
# With t = (k_e + N) w and w_d = w, the condition 2 (t + w_d) <= u is
# 2 w (k_e + N + 1) <= u.  2 w > 0, so it is k_e + N + 1 <= u / (2 w).
condition = 2 * ((ke + N) * w_ + w_)
assert sp.expand(condition - 2 * w_ * (ke + N + 1)) == 0
assert sp.simplify(condition / (2 * w_) - (ke + N + 1)) == 0
print("1d. columns rounded once from a host, when 2 (k_e + N) w + 2 w_d <= u: "
      "gamma_w(k_e) <= u and g_s <= u, and each held c and s is within the "
      "factors of (a) for k_e >= 2, so delta holds  [OK]")

# ---------------------------------------------------------------------------
# 2. From the scale error to the divergence.
#
#    Cited: |x dJ/dx| <= G(x) for any distribution of the other tree (mean-
#    length script, section 4).  Checked: by the mean value theorem,
#    J(x^) - J(x) = (x^ - x) J'(xi) with xi between x and x^ = x (1 + theta),
#    |theta| <= delta.  Then xi >= x (1 - delta), so |x^ - x| |J'(xi)| <=
#    delta x |J'(xi)| <= delta xi |J'(xi)| / (1 - delta) <= G_max delta /
#    (1 - delta).  J is symmetric in the two trees, so each tree adds its own
#    term.
dl = sp.Symbol("delta", positive=True)
assert sp.simplify(dl * (xi / (1 - dl)) - dl * xi / (1 - dl)) == 0
lower_xi = x * (1 - dl)
assert sp.simplify(lower_xi / (1 - dl) - x) == 0
print("2. cited (mean-length script, section 4), the algebra checked: a "
      "relative error delta of the scaled lengths of one tree moves each J_q "
      "by at most G_max delta / (1 - delta)  [OK]")

# ---------------------------------------------------------------------------
# 3. The largest slope of J in x.
#
#    Cited: |dJ/dx| <= g(x) = (1/3) e^-x (2 log2 3 + x / ln 2) (mean-length
#    script, section 4(b)).  Checked: g decreases on x >= 0, so its largest
#    value is D_max = g(0) = (2/3) log2 3.  An absolute change a of x then
#    moves J by at most a D_max, by the mean value theorem.
g = sp.exp(-x) / 3 * (2 * sp.log(3) / LN2 + x / LN2)
dg = sp.simplify(sp.diff(g, x) * 3 * sp.exp(x) * LN2)
assert sp.simplify(dg - (1 - 2 * sp.log(3) - x)) == 0
assert (1 - 2 * sp.log(3)).is_negative
D_MAX = sp.simplify(g.subs(x, 0))
assert sp.simplify(D_MAX - sp.Rational(2, 3) * sp.log(3) / LN2) == 0
print(f"3. D_max = sup |dJ/dx| <= (2/3) log2 3 = {float(D_MAX):.6f}  [OK]")

# ---------------------------------------------------------------------------
# 4. The distributions, first order.
#
# (a) Checked: off^ = exp(-x^)(1 + theta_e)(1 + d_3) / 3 is the exact off of
#     the shifted length x' = x^ - ln((1 + theta_e)(1 + d_3)), with
#     |theta_e| <= e0 + e1 x^ and |d_3| <= u_d.  The entry of the type of the
#     tree is 1 - 2 off^.  2 off^ is exact, so only the subtraction rounds.
#     To first order the shift is at most (e0 + u_d) + e1 x^.  By sections 2
#     and 3 it moves J by at most (e0 + u_d) D_max + e1 G_max.
th = sp.Symbol("theta", real=True)
x_shift = x - sp.log(1 + th)
assert sp.simplify(sp.exp(-x) * (1 + th) / 3 - sp.exp(-x_shift) / 3) == 0
#
# (b) Checked: the subtraction 1 - 2 off^ gives the entry a relative error
#     at most u.  dL/dp = ln(2p/(p + q)) (forms script, section 3d), so a
#     relative change eps of p changes L by eps p ln(2p/(p + q)) = eps t,
#     and |t| <= T_MAX m with T_MAX = 2 ln 2 (forms script, section 3b).
#     With m <= 1 and the division by 2 ln 2, J moves by at most eps = u.
#     An unresolved quartet has every entry equal to the rounded 1/3, a
#     common relative change of at most u, which moves J by at most
#     u sum_k |t_k| / (2 ln 2) <= u.
p, q = sp.symbols("p q", positive=True)
L = p * sp.log(2 * p / (p + q)) + q * sp.log(2 * q / (p + q))
assert sp.simplify(sp.expand_log(sp.diff(L, p) - sp.log(2 * p / (p + q)),
                                 force=True)) == 0
T_MAX = 2 * LN2
assert sp.simplify(T_MAX / (2 * LN2) - 1) == 0
Gm = sp.Symbol("G_max", positive=True)
eps_pi = D_MAX * (e0 + ud) + e1 * Gm + u
print("4. checked: the computed off is the exact off of a shifted length, and "
      "dL/dp = ln(2p/(p + q)); cited (forms script, sections 3b and 3d) and "
      "argued to first order: each distribution moves J by at most eps_pi = "
      "D_max (e0 + u_d) + e1 G_max + u  [OK]")

# ---------------------------------------------------------------------------
# 5. One divergence for given distributions, first order.
#
# (a) Cited (forms script, section 3a): in the host form, the error of e
#     moves t = a log1p(e) by m e theta, with |theta| <= 2u + u_d (the
#     subtraction, the sum and the division), so by at most (2u + u_d) m.
#     When e rounds to -1, t = a ln(2a/(a + b)) with a <= m, and the sum and
#     the division move t by at most (u + u_d) a <= (2u + u_d) m.
#
# (b) Checked: in the device form, y = 2a/(a + b); 2a is exact, and the sum
#     (1 + d1) and the division (1 + d2) give ln y^ - ln y = ln(1 + d2) -
#     ln(1 + d1), first order d2 - d1, so t moves by at most (u + u_d) a.
#     The two terms of one type have a = p and a = q, with p + q = 2m, so
#     both forms move the pair by at most 2m (2u + u_d).
d1, d2 = sp.symbols("d1 d2", real=True)
y = sp.Symbol("y", positive=True)
shift_log = sp.expand_log(sp.log(y * (1 + d2) / (1 + d1)) - sp.log(y), force=True)
assert sp.simplify(shift_log - (sp.log(1 + d2) - sp.log(1 + d1))) == 0
lin = sp.series(shift_log.subs({d1: th * sp.Symbol("a1"), d2: th * sp.Symbol("a2")}),
                th, 0, 2).removeO()
assert sp.simplify(lin - th * (sp.Symbol("a2") - sp.Symbol("a1"))) == 0
#
# (c) Checked: the library function adds r_l |t| (log1p), or
#     a (a_l + r_l |ln y|) = a a_l + r_l |t| (log).  The product adds u |t|,
#     the sum of the two terms of one type u (|t_p| + |t_q|), and the sum over
#     the three types gamma_2 sum_k |L_k|, about 2u sum_k (|t_p| + |t_q|).
#     With |t| <= T_MAX m and sum_k m_k = 1, then the division by 2 ln 2:
#         E_J = (2u + u_d + a_l) / ln 2 + 2 r_l + 8u.
#     The factor 1/(2 ln 2) adds c_n J: r_l + u_d (library ln 2, then a
#     division) or 2u (a constant rounded once, then a product), both at most
#     c_n = r_l + u_d + u.
m_ = sp.Symbol("m", positive=True)
per_type = 2 * m_ * (2 * u + ud + al) + (rl + 2 * u) * 2 * T_MAX * m_
three = per_type.subs(m_, 1) + 2 * u * 2 * T_MAX
E_J = sp.expand(three / (2 * LN2))
assert sp.simplify(E_J - ((2 * u + ud + al) / LN2 + 2 * rl + 8 * u)) == 0
c_n = rl + ud + u
# The host values u_d = u and a_l = 0, r_l = u_f give the forms script's
# (3/ln 2 + 8) u + 2 u_f.
uf = sp.Symbol("u_f", positive=True)
assert sp.simplify(E_J.subs({ud: u, al: 0, rl: uf})
                   - ((3 / LN2 + 8) * u + 2 * uf)) == 0
print("5. first order, cited (forms script, section 3a) and checked: |Delta "
      "JSD_q| <= E_J + c_n JSD_q, E_J = (2u + u_d + a_l)/ln 2 + 2 r_l + 8u, "
      "c_n = r_l + u_d + u; the host values give the forms script's bound  [OK]")

# ---------------------------------------------------------------------------
# 6. Entries below the normal range.
#
#    An entry exp(-x)/3 below 4 mu can be subnormal or flushed to zero, and
#    the relative model of the library functions does not hold there.
#    Checked: for p <= 1/2 and 0 <= q <= 1,
#        |L(p, q) - L(0, q)| <= phi(p) = p (1 + ln(1/p)),
#    from q ln(1 + p/q) <= p and p |ln(2p/(p + q))| <= p ln(1/p), and phi
#    increases on (0, 1).  So moving such an entry anywhere in [0, 4 mu]
#    moves L by at most 2 phi(4 mu).  Argued: an entry whose exact value is
#    at least 4 mu has a computed value that is normal, so the relative model
#    holds for it.  There are at most four such entries per quartet (two per
#    distribution), and the computed term of each is bounded in the same way
#    as the exact term.  So tau = 4 * 2 * 2 phi(4 mu) / (2 ln 2)
#    = 8 phi(4 mu) / ln 2.
z = sp.Symbol("z", positive=True)
assert sp.simplify(sp.diff(z - sp.log(1 + z), z) - z / (1 + z)) == 0
r = sp.Symbol("r", positive=True)
phi = r * (1 + sp.log(1 / r))
assert sp.simplify(sp.diff(phi, r) - sp.log(1 / r)) == 0
# (p + q)/(2p) <= 1/p is p + q <= 2.
assert sp.simplify(1 / p - (p + q) / (2 * p) - (2 - p - q) / (2 * p)) == 0
L0 = q * LN2
split = p * sp.log(2 * p / (p + q)) + q * sp.log(q / (p + q))
assert sp.simplify(sp.expand_log(L - L0 - split, force=True)) == 0
tau = 8 * phi.subs(r, 4 * mu) / LN2
print("6. checked in parts (the split of L(p, q) - L(0, q), ln(1 + z) <= z, "
      "phi' = ln(1/r) > 0) and argued: |L(p, q) - L(0, q)| <= phi(p) = "
      "p (1 + ln(1/p)); tau = 8 phi(4 mu) / ln 2 covers the entries below "
      "4 mu  [OK]")

# ---------------------------------------------------------------------------
# 7. The rate term.
#
# (a) Cited (forms script, section 3e): H^2 = 1 - sech(r/2), r = ln(s1/s2),
#     and |dH^2/dr| <= 1/4.  Cited (pruning script, item 5): a relative
#     error theta of s with |theta| <= sigma < 1 moves ln s by at most
#     -ln(1 - sigma).  So the errors of s1 and s2 move H^2 by at most
#     (-ln(1 - sigma_1) - ln(1 - sigma_2)) / 4.
#
# (b) Checked, first order: the evaluation.  Each sqrt has relative error
#     u_s, so D = sqrt(s1) - sqrt(s2) has error u_s (sqrt(s1) + sqrt(s2))
#     + u |D|.  The square adds 2 |D| times that and u D^2.  |D| (sqrt(s1) +
#     sqrt(s2)) = |s1 - s2| <= s1 + s2.  The sum s1 + s2 (u) and the division
#     (u_d) then give 2 u_s + (4u + u_d) H^2.
s1, s2 = sp.symbols("s1 s2", positive=True)
Dd = sp.sqrt(s1) - sp.sqrt(s2)
assert sp.simplify(Dd * (sp.sqrt(s1) + sp.sqrt(s2)) - (s1 - s2)) == 0
H2 = sp.Symbol("H2", positive=True)
square_err = 2 * us * (s1 + s2) + 2 * u * H2 * (s1 + s2) + u * H2 * (s1 + s2)
rate_eval = sp.expand(square_err / (s1 + s2) + (u + ud) * H2)
assert sp.simplify(rate_eval - (2 * us + (4 * u + ud) * H2)) == 0
sg1, sg2 = sp.symbols("sigma_1 sigma_2", positive=True)
B = (-sp.log(1 - sg1) - sp.log(1 - sg2)) / 4 + 2 * us
print("7. cited (forms script 3e, pruning script 5) and checked to first "
      "order: |Delta H^2| <= (-ln(1 - sigma_1) - ln(1 - sigma_2))/4 + 2 u_s "
      "+ (4u + u_d) H^2  [OK]")

# ---------------------------------------------------------------------------
# 8. The mean and the mixture.
#
#    Cited (eq. (3.5)): the reduction of the N computed divergences, each
#    passing through at most D additions, has error at most gamma_D sum_q
#    JSD_q^.  The division by N adds u_d.  So d_s^2 has error
#    (gamma_D + u_d + c_n) d_s^2 + A to first order, with A the sum of the
#    per-quartet absolute terms of sections 2, 4, 5 and 6.
#    Checked: d^2 = (1 - rho^) d_s^2 + rho^ H^2 with rho^ the held rho
#    (relative error u).  1 - rho^, the two products and the sum add 3u d^2.
#    The change rho^ - rho moves d^2 by |rho^ - rho| |H^2 - d_s^2| <= u rho.
#    (1 - rho) d_s^2 <= d^2 and rho H^2 <= d^2.
gD, ds2, dd2, rho = sp.symbols("gamma_D d_s2 d2 rho", positive=True)
dl1, dl2, ep1, ep2, tau_s = sp.symbols("delta_1 delta_2 eps_1 eps_2 tau",
                                       positive=True)
A = E_J + ep1 + ep2 + Gm * (dl1 / (1 - dl1) + dl2 / (1 - dl2)) + tau_s
shape_err = (gD + ud + c_n) * ds2 + A
rate_err = B + (4 * u + ud) * H2
total = ((1 - rho) * shape_err.subs(ds2, dd2 / (1 - rho))
         + rho * rate_err.subs(H2, dd2 / rho) + 3 * u * dd2 + u * rho)
alpha = gD + 2 * ud + c_n + 7 * u
beta = (1 - rho) * A + rho * (B + u)
assert sp.simplify(sp.expand(total - (alpha * dd2 + beta))) == 0
print("8. cited (eq. (3.5)); checked: the composition algebra only.  Its "
      "inputs from sections 4, 5 and 7 are first order, so |Delta d^2| <= "
      "alpha d^2 + beta is first order, alpha = gamma_D + 2 u_d + c_n + 7u, "
      "beta = (1 - rho) A + rho (B + u)  [OK]")

# ---------------------------------------------------------------------------
# 9. The value at which the bound is read.
#
#    Checked: let v be the computed d^2, so d^2 <= v + |Delta|.  Then
#    |Delta| <= alpha (v + |Delta|) + beta, and for alpha < 1,
#    |Delta| <= (alpha v + beta) / (1 - alpha).  The same holds when v is
#    the exact d^2 or an upper bound on it, because alpha d^2 + beta <=
#    alpha v + beta <= (alpha v + beta) / (1 - alpha).
al_, be_, v_, Dl = sp.symbols("alpha beta v Delta", positive=True)
solved = sp.solve(sp.Eq(Dl, al_ * (v_ + Dl) + be_), Dl)
assert len(solved) == 1 and sp.simplify(solved[0] - (al_ * v_ + be_) / (1 - al_)) == 0
assert sp.simplify((al_ * v_ + be_) / (1 - al_) - (al_ * v_ + be_)
                   - al_ * (al_ * v_ + be_) / (1 - al_)) == 0
print("9. checked: |Delta d^2| <= (alpha v + beta) / (1 - alpha) for v the "
      "computed d^2, the exact d^2 or an upper bound on it  [OK]")

# ---------------------------------------------------------------------------
# 10. From d^2 to d.
#
#    Checked: for a, b >= 0, |sqrt(a) - sqrt(b)| = |a - b| / (sqrt(a) +
#    sqrt(b)), so it is at most |a - b| / sqrt(a) and at most |a - b| /
#    sqrt(b); and (sqrt(a) - sqrt(b))^2 <= |sqrt(a) - sqrt(b)| (sqrt(a) +
#    sqrt(b)) = |a - b|, so it is at most sqrt(|a - b|).  The bound
#    min(Delta / d, sqrt(Delta)) needs no case at d = 0.
#    Argued: the computed d is sqrt(d^2^)(1 + theta), |theta| <= u_s.  If d_g
#    is that computed d, then d^2^ <= (d_g / (1 - u_s))^2 and sqrt(d^2^) >=
#    d_g / (1 + u_s).  If d_g is the exact d, the same two inequalities hold
#    with d_g in place of the computed d.  So with v = (d_g / (1 - u_s))^2
#    in section 9 and m = min(Delta (1 + u_s) / d_g, sqrt(Delta)),
#        |d^ - d| <= m + u_s sqrt(d^2^) <= m + u_s (d_g / (1 - u_s) + m).
a, b = sp.symbols("a b", positive=True)
assert sp.simplify((sp.sqrt(a) - sp.sqrt(b)) * (sp.sqrt(a) + sp.sqrt(b)) - (a - b)) == 0
assert sp.simplify(((sp.sqrt(a) - sp.sqrt(b)) ** 2
                    + 2 * sp.sqrt(b) * (sp.sqrt(a) - sp.sqrt(b))) - (a - b)) == 0
print("10. checked: |sqrt(a) - sqrt(b)| <= min(|a - b| / sqrt(b), "
      "sqrt(|a - b|)); argued: |Delta d| <= m + u_s (d_g/(1 - u_s) + m), "
      "m = min(Delta (1 + u_s) / d_g, sqrt(Delta))  [OK]")
