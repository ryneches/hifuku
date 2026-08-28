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
treated as independent units of sampling, so this script checks two things.

1. Symbolically: the variance of a sum of n independent, identically
   distributed per-site terms is n times the single-site variance, so the
   standard error grows as sqrt(n) and not as n.
2. Against their Table 1: the standard errors they report across seven data
   sets, spanning 232 to 5198 sites, are far more nearly constant after
   division by sqrt(n) than after division by n.

Ref: kishino1989logl (equations 12 and 13, Table 1).  See also
shimodaira1999logl for the multiple-comparison form.  The constant this
supports is ARCHIVE_LOGL_MARGIN_COEFF in constants.py, applied in
driver._floor.
"""
import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The variance of a sum of n independent per-site terms is n times one.

n = sp.symbols("n", positive=True, integer=True)
s2 = sp.symbols("sigma^2", positive=True)          # per-site variance of d_k

# Kishino and Hasegawa treat homologous sites as independent units of sampling,
# so the total difference is a sum of n such terms.
var_total = n * s2
se_total = sp.sqrt(var_total)

assert sp.simplify(se_total - sp.sqrt(n) * sp.sqrt(s2)) == 0
print("1. SE[sum of n per-site terms] = sqrt(n) * s                    ok")

# A margin proportional to the standard error is therefore proportional to
# sqrt(n).  A margin proportional to n would grow faster than the quantity it
# is meant to bound, by a factor of sqrt(n).
ratio = sp.simplify((n * sp.sqrt(s2)) / se_total)
assert sp.simplify(ratio - sp.sqrt(n)) == 0
print("2. a margin proportional to n overshoots the SE by sqrt(n)      ok")

# ---------------------------------------------------------------------------
# 3. Their Table 1, against both candidate scalings.
#
# Columns are the data set, the number of sites n, and the standard error of
# the log-likelihood difference between tree 1 and tree 4.  Tree 4 is
# Schwartz's topology, which the data reject, so the column compares topologies
# that genuinely differ rather than two that the data cannot separate.

table_1 = [
    ("mtDNA class 1",     232,   5.92),
    ("mtDNA class 2",     662,  14.30),
    ("mtDNA total",       894,  15.48),
    ("nuclear psi-eta",  2062,  10.61),
    ("nuclear spacer",   2242,  12.69),
    ("nuclear total",    4304,  16.54),
    ("all data",         5198,  22.66),
]

sites = np.array([r[1] for r in table_1], dtype=float)
se = np.array([r[2] for r in table_1], dtype=float)

per_sqrt = se / np.sqrt(sites)
per_site = se / sites

print()
print("3. Table 1, standard error of the tree 1 to tree 4 difference")
print("   %-16s %6s %8s %10s %12s" % ("data set", "sites", "SE", "SE/sqrt(n)", "SE/n"))
for (name, nn, ss), a, b in zip(table_1, per_sqrt, per_site):
    print("   %-16s %6d %8.2f %10.4f %12.6f" % (name, nn, ss, a, b))


def spread(x):
    """Ratio of largest to smallest, a scale-free measure of constancy."""
    return float(x.max() / x.min())


print()
print("   spread of SE/sqrt(n) : %.2fx" % spread(per_sqrt))
print("   spread of SE/n       : %.2fx" % spread(per_site))
print("   sites span           : %.1fx" % spread(sites))

# Over a 22-fold range of n, the sqrt-scaled coefficient is the more nearly
# constant of the two by a clear margin.  That is the empirical content of the
# claim: the standard error tracks sqrt(n), so a margin should too.
assert spread(per_sqrt) < spread(per_site), \
    "sqrt(n) must explain the reported errors better than n does"
print("   sqrt(n) is the better description                            ok")

# ---------------------------------------------------------------------------
# 4. What the chosen coefficient means.
#
# ARCHIVE_LOGL_MARGIN_COEFF is c in margin = c * sqrt(n).  Writing the 95%
# half-width of equation 13 as 1.96 * s * sqrt(n), a gate of c * sqrt(n)
# corresponds to a per-site standard deviation of c / 1.96.

COEFF = 5.0
implied_s = COEFF / 1.96
observed_s = per_sqrt

print()
print("4. the coefficient in the units of their table")
print("   ARCHIVE_LOGL_MARGIN_COEFF = %.1f" % COEFF)
print("   implies a per-site sd of  %.2f  (c / 1.96)" % implied_s)
print("   they report               %.2f to %.2f" % (observed_s.min(), observed_s.max()))
print("   so the gate is about %.0f times the 95%% half-width of equation 13."
      % (implied_s / observed_s.mean()))
print()
print("   The gate is an exploration bound and not a significance threshold:")
print("   it is deliberately wider than a confidence set, so the survey can")
print("   cross the region between competing topologies rather than stopping")
print("   at the edge of the set it would report.  What this script fixes is")
print("   the shape of the margin, sqrt(n), not its width.")
assert implied_s > observed_s.max(), "the gate is meant to be wider than a 95% set"
print("   wider than the reported errors                                ok")
