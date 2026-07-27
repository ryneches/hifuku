"""Verify the variance decomposition used by z_fidelity_map.

z_fidelity_map splits the variance of the residual z within a chart cell into a
within-walker part and a between-walker part. This script confirms two facts for a
weighted, unequal-group case:

1. within_var + between_var == total_var (the law of total variance for the
   empirical, population-variance form).
2. between_var equals both the (mu_g - mu)^2 form and the sum(n_g mu_g^2)/N - mu^2
   form used in the bincount implementation.

Run: python docs/theory/algebra/zfidelity-variance-decomposition.py
"""
import sympy as sp

# Two walkers with unequal sample counts (2 and 3) and symbolic z values.
a1, a2, b1, b2, b3 = sp.symbols("a1 a2 b1 b2 b3", real=True)
groups = [[a1, a2], [b1, b2, b3]]
allvals = [x for g in groups for x in g]
N = len(allvals)


def mean(xs):
    return sp.Add(*xs) / len(xs)


def pop_var(xs):
    m = mean(xs)
    return sp.Add(*[(x - m) ** 2 for x in xs]) / len(xs)


mu = mean(allvals)
total_var = pop_var(allvals)

within_var = sp.Add(*[len(g) * pop_var(g) for g in groups]) / N
between_var = sp.Add(*[len(g) * (mean(g) - mu) ** 2 for g in groups]) / N
between_bincount = sp.Add(*[len(g) * mean(g) ** 2 for g in groups]) / N - mu**2

assert sp.simplify(within_var + between_var - total_var) == 0
assert sp.simplify(between_var - between_bincount) == 0

print("OK: within + between = total, and the bincount between-var form matches.")
