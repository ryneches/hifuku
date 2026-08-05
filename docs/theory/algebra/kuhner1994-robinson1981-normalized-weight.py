"""Verify the normalized branch-score metric: d^2 = (1-w) CBS^2/C_ref + w RF/R_ref.

The generalized metric d^2 = CBS^2 + alpha^2 RF (kuhner1994 + robinson1981) makes
alpha an open-ended per-flip cost that inflates the absolute scale.  The
normalized form replaces it with a bounded weight w in [0, 1] and two
normalizers C_ref, R_ref (means over an anchor set), so w reads as a
topology/length fraction that means the same across datasets.

This script confirms, with SymPy:

1. Still Euclidean.  d^2 = (1-w)/C_ref * sum (b_e - b'_e)^2 + w/R_ref * sum
   (x_e - x'_e)^2 is the squared L2 distance of the concatenated weighted vector,
   for w in [0, 1] and C_ref, R_ref > 0.  So the chart embedding still works.
2. Limits.  w = 0 gives CBS^2/C_ref (pure branch score); w = 1 gives RF/R_ref
   (pure topology).
3. Portability.  Scaling every branch length by k scales CBS^2 by k^2, and C_ref
   (a mean of CBS^2 values) by k^2, so CBS^2/C_ref is unchanged; RF and R_ref are
   topological.  The normalized distance is invariant to a uniform rescale.
4. Chart equivalence.  For the scale-invariant barycentric chart, the normalized
   form equals the generalized form with alpha^2 = (w/(1-w)) * (C_ref/R_ref), up
   to a uniform factor.  So w only reparameterizes and rescales; it does not
   change chart positions for the equivalent setting.

Ref: kuhner1994 (branch score), robinson1981 (bipartition topology).  Implements
metric/branch_score.py.
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    ok = simplified == 0
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. Still Euclidean: weighted L2 of the concatenated vector.
print("1. Normalized distance is a weighted L2 distance")
w, Cref, Rref = sp.symbols("w C_ref R_ref", positive=True)
n = 3
b = sp.Matrix(sp.symbols(f"b0:{n}", real=True))     # branch lengths, tree T
bp = sp.Matrix(sp.symbols(f"bp0:{n}", real=True))    # branch lengths, tree T'
x = sp.Matrix(sp.symbols(f"x0:{n}", real=True))     # split indicators, T
xp = sp.Matrix(sp.symbols(f"xp0:{n}", real=True))    # split indicators, T'

# Per-split contribution to the concatenated vector: length part scaled by
# sqrt((1-w)/C_ref), topology part by sqrt(w/R_ref).
d2_vec = sum(((1 - w) / Cref) * (b[e] - bp[e]) ** 2
             + (w / Rref) * (x[e] - xp[e]) ** 2 for e in range(n))
cbs_sq = sum((b[e] - bp[e]) ** 2 for e in range(n))
rf = sum((x[e] - xp[e]) ** 2 for e in range(n))
_check("d^2 == (1-w)/C_ref * CBS^2 + w/R_ref * RF",
       d2_vec - ((1 - w) / Cref * cbs_sq + w / Rref * rf))
# Each weight (1-w)/C_ref and w/R_ref is >= 0 for w in [0,1], C_ref,R_ref > 0, so
# the concatenated sqrt-weighted vector is real and d is its Euclidean norm.

# ---------------------------------------------------------------------------
# 2. Limits.
print("2. Limits w = 0 and w = 1")
d2 = (1 - w) / Cref * cbs_sq + w / Rref * rf
_check("w = 0 gives CBS^2 / C_ref", d2.subs(w, 0) - cbs_sq / Cref)
_check("w = 1 gives RF / R_ref", d2.subs(w, 1) - rf / Rref)

# ---------------------------------------------------------------------------
# 3. Portability under a uniform branch-length rescale b -> k b.
print("3. Portable under a uniform branch-length rescale")
k = sp.symbols("k", positive=True)
# CBS^2 scales by k^2; C_ref, a mean of CBS^2 values over anchor pairs, also
# scales by k^2.  Model C_ref = k^2 * Cref0 and CBS^2 = k^2 * cbs0.
cbs0, Cref0 = sp.symbols("cbs0 C_ref0", positive=True)
d2_scaled = (1 - w) / (k ** 2 * Cref0) * (k ** 2 * cbs0) + w / Rref * rf
d2_base = (1 - w) / Cref0 * cbs0 + w / Rref * rf
_check("normalized d^2 is invariant to b -> k b", d2_scaled - d2_base)

# ---------------------------------------------------------------------------
# 4. Chart equivalence: normalized w equals generalized alpha up to a scale.
print("4. Barycentric-chart equivalence with the generalized form")
alpha = sp.symbols("alpha", nonnegative=True)
# Generalized: d_gen^2 = CBS^2 + alpha^2 RF.  Factor the normalized form:
#   d^2 = (1-w)/C_ref * (CBS^2 + [w C_ref / ((1-w) R_ref)] RF).
# The bracket is alpha^2, and (1-w)/C_ref is a uniform factor (a no-op for
# scale-invariant barycentric coordinates).
alpha_sq = (w / (1 - w)) * (Cref / Rref)
uniform = (1 - w) / Cref
_check("(1-w)/C_ref * (CBS^2 + alpha^2 RF) == normalized d^2",
       uniform * (cbs_sq + alpha_sq * rf) - d2)

print("\nAll derivations verified.")
