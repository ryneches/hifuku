"""Three identities that let the fidelity of a chart be measured without the
full distance matrix.

Ref: gower1966pcoa (a Euclidean distance as the distance between coordinate
vectors).
Ref: venna2001neighborhood (equations 1 and 2, trustworthiness and continuity).
Ref: endres2003metric (the square root of the Jensen-Shannon divergence is a
metric that embeds in a Hilbert space).

1. The squared distance over all pairs is a spread about the centroid.  For
   points v_1 .. v_N in a Euclidean space, with centroid vbar,

       sum_{i<j} |v_i - v_j|^2 = N sum_i |v_i - vbar|^2.

   On one taxon set the chart metric is the Euclidean distance between the
   split coordinates of two trees (theory overview, Section 3), and the chart
   plane is Euclidean.  So the fraction of squared distance that the chart
   keeps, sum_{i<j} |x_i - x_j|^2 / sum_{i<j} d_ij^2, is the ratio of the two
   spreads about the centroids, and it costs one pass over the points.

2. Trustworthiness and continuity are means over points, so a sample of points
   estimates them without bias.  Each measure has the form

       M = 1 - c sum_i p_i,    c = 2 / (N k (2N - 3k - 1)),

   where p_i is the penalty of point i alone: its sum of (r - k) over the
   points that entered (trustworthiness) or left (continuity) its
   neighborhood.  Finding p_i needs the ranks from point i to every other
   point, so the cost of p_i is linear in N, and the cost of M is quadratic.

   Take a simple random sample of m of the N points, without replacement, and
   let pbar_s be its mean penalty.  Then

       Mhat = 1 - c N pbar_s

   has expectation M, and variance

       Var(Mhat) = (c N)^2 (1 - m/N) S^2 / m,

   where S^2 = sum_i (p_i - pbar)^2 / (N - 1) is the variance of the
   penalties over all N points.  The sample variance s^2, with divisor m - 1,
   estimates S^2 without bias, so the standard error of Mhat is
   c N sqrt((1 - m/N) s^2 / m).  At m = N the variance is zero and Mhat = M.

3. For a metric with no explicit coordinates (the quartet metric), the
   squared distance over all pairs comes from the distances.  With
   R_i = sum_j d_ij^2, the row sum of point i,

       sum_{i<j} d_ij^2 = (1/2) sum_i R_i,

   a sum over points.  So a simple random sample of m points estimates it
   by (N / 2) mean_s R, without bias, as in 2.  Where the distance is
   Euclidean, identity 1 then makes this N times the spread of the trees.
   The quartet distance is Euclidean in this sense for every rho: the square
   root of the divergence embeds in a Hilbert space (endres2003metric), so
   does the square root of the rate term, and the mixed distance embeds in
   the direct sum of the two
   (endres2003metric-tavare1986-quartet-scale-and-rate.py, section 3).

The script checks identity 1 for several point counts and dimensions, with
every coordinate a free symbol, and checks the expectation and the variance in
2 by enumerating every sample of m points, with every penalty a free symbol.
It checks 3 in the same way, with every distance a free symbol.  The
penalties, the distances, N, m and k are not fixed by the theory, so they
stay symbols or range over several values.
"""
import itertools

import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
print("1. The squared distance over all pairs is N times the spread")
for n_points, dim in ((2, 1), (3, 2), (4, 3), (5, 2)):
    V = sp.Matrix(n_points, dim,
                  lambda i, j: sp.Symbol(f"v_{i}_{j}", real=True))
    centroid = [sum(V[i, j] for i in range(n_points)) / n_points
                for j in range(dim)]
    pairs = sum((V[i, d] - V[j, d]) ** 2
                for i in range(n_points) for j in range(i + 1, n_points)
                for d in range(dim))
    spread = sum((V[i, d] - centroid[d]) ** 2
                 for i in range(n_points) for d in range(dim))
    _check(f"N = {n_points}, {dim} dimension(s)",
           sp.expand(pairs - n_points * spread))
print("  So the fraction kept by a map is the ratio of the spreads about the "
      "two centroids.")

# ---------------------------------------------------------------------------
print("2. A sample of points estimates a mean-penalty measure without bias")
c = sp.Symbol("c", positive=True)
for n_points, m in ((4, 2), (5, 2), (5, 3), (6, 4)):
    p = sp.symbols(f"p0:{n_points}", real=True)
    measure = 1 - c * sum(p)
    pbar = sum(p) / n_points
    S2 = sum((pi - pbar) ** 2 for pi in p) / (n_points - 1)
    samples = list(itertools.combinations(range(n_points), m))
    estimates = [1 - c * n_points * sum(p[i] for i in s) / m for s in samples]
    expectation = sum(estimates) / len(samples)
    variance = sum((e - expectation) ** 2 for e in estimates) / len(samples)
    _check(f"N = {n_points}, m = {m}: E[Mhat] = M",
           sp.expand(expectation - measure))
    _check(f"N = {n_points}, m = {m}: Var[Mhat] = (cN)^2 (1 - m/N) S^2 / m",
           sp.expand(variance - (c * n_points) ** 2
                     * (1 - sp.Rational(m, n_points)) * S2 / m))
    # The sample variance, divisor m - 1, has expectation S^2.
    s2 = [sum((p[i] - sum(p[j] for j in s) / m) ** 2 for i in s) / (m - 1)
          for s in samples]
    _check(f"N = {n_points}, m = {m}: E[s^2] = S^2",
           sp.expand(sum(s2) / len(samples) - S2))

# At m = N the one sample is the whole set, so the estimate is exact.
n_points = 4
p = sp.symbols(f"p0:{n_points}", real=True)
_check("m = N gives Mhat = M",
       sp.expand((1 - c * n_points * sum(p) / n_points) - (1 - c * sum(p))))

# ---------------------------------------------------------------------------
print("3. A sample of points estimates the squared distance over all pairs")
# For a metric with no explicit coordinates, the squared distance over all
# pairs comes from the distances themselves.  With R_i = sum_j d_ij^2, the
# sum over pairs is (1/2) sum_i R_i, a sum over points, so the sampled
# estimate (N / 2) mean_s R has expectation sum_{i<j} d_ij^2.  The distances
# are free symbols, symmetric, with a zero diagonal.
for n_points, m in ((4, 2), (5, 2), (5, 3)):
    d = {}
    for i in range(n_points):
        for j in range(i + 1, n_points):
            d[(i, j)] = d[(j, i)] = sp.Symbol(f"d_{i}_{j}", positive=True)
    R = [sum(d[(i, j)] ** 2 for j in range(n_points) if j != i)
         for i in range(n_points)]
    pairs = sum(d[(i, j)] ** 2 for i in range(n_points)
                for j in range(i + 1, n_points))
    _check(f"N = {n_points}: sum_(i<j) d^2 = (1/2) sum_i R_i",
           sp.expand(pairs - sum(R) / 2))
    samples = list(itertools.combinations(range(n_points), m))
    estimates = [sp.Rational(n_points, 2) * sum(R[i] for i in s) / m
                 for s in samples]
    _check(f"N = {n_points}, m = {m}: E[(N/2) mean_s R] = sum_(i<j) d^2",
           sp.expand(sum(estimates) / len(samples) - pairs))
