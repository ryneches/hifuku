"""Verify that the log-likelihood gate should scale with the square root of the sites.

The elite archive keeps a tree when its log-likelihood is within a margin of the
best found.  A fixed margin in nats is the wrong shape: a log-likelihood is a
sum over sites, so the same number of nats is a loose gate on a short alignment
and a tight one on a long alignment.

Kishino and Hasegawa give the scale the margin should follow.  Their equation 12
estimates the variance of the difference of log likelihoods between two
topologies as

    Vhat = n/(n-1) * sum_k { d_k - mean(d) }^2,
    d_k  = log f_(2)(X_k | theta_2) - log f_(1)(X_k | theta_1)

which is n times the sample variance of the per-site log-likelihood ratio, and
their equation 13 builds a 95% interval from +/- 1.96 sqrt(Vhat).  Sites are
treated as independent units of sampling, so the script derives two results.

1. The variance of a sum of n independent, identically distributed per-site
   terms is n times the single-site variance, so the standard error grows as
   sqrt(n) and not as n.
2. A margin c * sqrt(n) equals the 95% half-width of equation 13 for a
   per-site standard deviation of c / 1.96, at every n.

No measured number enters.  The per-site standard deviation s and the
coefficient c are free symbols: the theory fixes neither.  The comparison of
c with the standard errors in their Table 1 is in the comment on
ARCHIVE_LOGL_MARGIN_COEFF in constants.py.

Ref: kishino1989logl (equations 12 and 13).  See also shimodaira1999logl for
the multiple-comparison form.  The constant this supports is
ARCHIVE_LOGL_MARGIN_COEFF in constants.py, applied in driver._floor.
"""
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The variance of a sum of n independent per-site terms is n times one.

n = sp.symbols("n", positive=True, integer=True)
s2 = sp.symbols("sigma^2", positive=True)          # per-site variance of d_k

# Kishino and Hasegawa treat homologous sites as independent units of sampling,
# so the total difference is a sum of n such terms.  The variance of a sum is
# the sum of every pairwise covariance.  Independence makes the covariance of
# two different sites zero, and each site has variance sigma^2, so
# Cov(d_i, d_j) = sigma^2 * delta_ij.
i, j = sp.symbols("i j", integer=True, positive=True)
var_total = sp.Sum(sp.Sum(s2 * sp.KroneckerDelta(i, j), (j, 1, n)),
                   (i, 1, n)).doit()
# The inner sum keeps the condition i <= n, which the outer range 1..n makes
# true for every term, so the true branch is taken.
var_total = var_total.replace(sp.Piecewise, lambda *pieces: pieces[0][0]).doit()
assert sp.simplify(var_total - n * s2) == 0
se_total = sp.sqrt(var_total)
assert sp.simplify(se_total - sp.sqrt(n) * sp.sqrt(s2)) == 0
print("1. Var[sum of n independent terms] = n s^2, so SE = sqrt(n) s   ok")

# A margin proportional to the standard error is therefore proportional to
# sqrt(n).  A margin proportional to n would grow faster than the quantity it
# is meant to bound, by a factor of sqrt(n).
ratio = sp.simplify((n * sp.sqrt(s2)) / se_total)
assert sp.simplify(ratio - sp.sqrt(n)) == 0
print("2. a margin proportional to n overshoots the SE by sqrt(n)      ok")

# ---------------------------------------------------------------------------
# 3. What a coefficient c means.
#
# ARCHIVE_LOGL_MARGIN_COEFF is c in margin = c * sqrt(n).  The 95% half-width
# of equation 13 is 1.96 * sqrt(Vhat) = 1.96 * s * sqrt(n).  The two are equal
# when s = c / 1.96.

c, s = sp.symbols("c s", positive=True)
z95 = sp.Rational(196, 100)
margin = c * sp.sqrt(n)
half_width = z95 * s * sp.sqrt(n)

assert sp.solve(sp.Eq(margin, half_width), s) == [c / z95]
print("3. c * sqrt(n) = 1.96 * s * sqrt(n)  when  s = c / 1.96          ok")

# The ratio of the margin to the half-width does not depend on n, so a gate
# that is a fixed multiple of the 95% half-width at one alignment length is
# the same multiple at every length.  The script fixes the shape of the
# margin, sqrt(n), and not its width, which is c.
assert sp.diff(sp.simplify(margin / half_width), n) == 0
print("4. margin / half-width does not depend on n                      ok")
