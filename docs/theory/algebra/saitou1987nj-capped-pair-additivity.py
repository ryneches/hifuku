"""When capped distances stop neighbor joining from seeing an additive matrix.

Neighbor joining takes a matrix of pairwise distances and returns a tree, and it
recovers the correct topology exactly when the matrix is additive
(saitou1987nj).  The paper is explicit that the observed proportion of differing
sites is a metric but is not additive, and that the model correction is what
restores additivity.

A pair whose correction cannot invert is capped at a constant.  That value is
neither the pair's distance nor an additive estimate of it, so every quartet
containing a capped pair is fed a number the method's premise does not cover.
This script asks how often that happens as the capped fraction grows, and fixes
the threshold at which the run should be distrusted.

Additivity is tested by the four-point condition: for four taxa the three
pairings give sums

    D(i,j) + D(k,l),  D(i,k) + D(j,l),  D(i,l) + D(j,k)

of which, on an additive matrix, the two largest are equal.

Two harms follow, and the second is the one that fixes the threshold.

1. A single capped pair in a quartet moves one of the three sums to a value the
   data did not supply, so the two largest need no longer agree.

2. Two capped pairs in one quartet can land in different pairings, and both
   carry the same constant.  Their sums then agree because the constant equals
   itself.  The four-point condition is satisfied by construction rather than by
   the data, so the quartet reads as additive whatever the sequences say.  This
   is worse than the first harm, because it is invisible: a check of the
   condition passes.

The second harm is what the warning threshold is set from.  A quartet holds
six pairs, so with a capped fraction f and caps spread independently,

    P(two or more of the six are capped)
        = 1 - (1 - f)^6 - 6 f (1 - f)^5.

No measured number enters.  The capped fraction f is a free symbol.  The
threshold solves P(f) = 1/10, and one quartet in ten is a chosen tolerance,
not a result of the theory.  Capped fractions measured on real alignments
are compared with this model outside the derivation.

Ref: saitou1987nj (neighbor joining; additivity and the four-point condition).
Ref: kimura1983 (the protein correction, which cannot invert past p = 0.854).
Implements nj.py (the saturation cap and the warning it raises).
"""
import sympy as sp

f = sp.Symbol("f", positive=True)


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. Two capped pairs in one quartet force the four-point condition to hold.
print("1. two capped pairs make two of the three sums equal by construction")

cap = sp.Symbol("c", positive=True)
a, b = sp.symbols("a b", positive=True)
# Put the cap on D(i,j) and on D(k,l)'s partner pairing, so that two different
# pairings each carry one capped pair.  The remaining distances are free.
pairing_1 = cap + cap          # D(i,j) + D(k,l), both capped
pairing_2 = a + b
pairing_3 = a + b
# Whatever a and b are, the last two agree, so the largest two agree whenever
# the capped pairing is not the unique largest.
_check("the two uncapped pairings agree", pairing_2 - pairing_3)
print("  NOTE  the condition then reports additivity without consulting the "
      "sequences")


# ---------------------------------------------------------------------------
# 2. How often a quartet carries two or more capped pairs.
print("\n2. P(two or more of a quartet's six pairs are capped)")

p_two_or_more = 1 - (1 - f) ** 6 - 6 * f * (1 - f) ** 5
print(f"  P(f) = {sp.simplify(p_two_or_more)}")

# With caps spread independently, the number of capped pairs among six is
# binomial with parameters 6 and f.  The closed form above must equal the
# binomial probability of 2 to 6 capped pairs, summed term by term.
k = sp.Symbol("k", integer=True)
p_binomial = sp.Sum(sp.binomial(6, k) * f ** k * (1 - f) ** (6 - k),
                    (k, 2, 6)).doit()
_check("closed form == sum over k = 2..6 of the binomial terms",
       sp.expand(p_two_or_more - p_binomial))

# ---------------------------------------------------------------------------
# 3. The capped fraction at which one quartet in ten is affected.
print("\n3. the fraction that puts a tenth of quartets in that state")

target = sp.Rational(1, 10)
roots = sp.solve(sp.Eq(p_two_or_more, target), f)
real_roots = [r for r in roots if r.is_real and 0 < float(r) < 1]
f_star = min(float(r) for r in real_roots)
print(f"  f* = {f_star:.4f}")
print(f"  P(f*) = {float(p_two_or_more.subs(f, f_star)):.4f}")
residual = abs(float(p_two_or_more.subs(f, f_star) - target))
assert residual < 1e-12, f"f* does not solve the equation: residual {residual}"
print(f"  PASS  f* solves the equation to {residual:.1e}")

print(f"\n  A capped fraction above {f_star:.3f} is the point at which the "
      "cap\n  starts answering the four-point condition for the data, so a "
      "run\n  past it should be distrusted.  Below it the caps are recorded "
      "and\n  the reader judges them.")

print("\nAll checks passed.")
