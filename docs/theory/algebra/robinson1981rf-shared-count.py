"""Verify the shared-split form of Robinson-Foulds used by the GPU metric.

The GPU walk computes the topology term of the normalized distance from a count
of shared splits, not from an explicit symmetric difference.  This script
confirms, with SymPy and finite sets:

1. Symmetric-difference identity.  For split sets S1, S2,
   |S1 triangle S2| = |S1| + |S2| - 2 |S1 intersect S2|.  The GPU keeps
   shared = |S1 intersect S2| and forms RF = |S1| + |S2| - 2 shared.
2. Split count of a binary unrooted tree.  A binary unrooted tree on n leaves
   has 2n - 3 splits: n trivial (one per leaf) and n - 3 nontrivial.  The rooted
   device representation has 2n - 1 nodes, so 2n - 2 non-root edges; the two
   root-child edges are the two halves of one split and share a key, so the
   distinct-split count is (2n - 2) - 1 = 2n - 3.  This is the root-pair dedup.
3. Terminal splits cancel.  Trivial (leaf) splits are shared by any two trees on
   the same taxa, so they add nothing to RF; RF counts only nontrivial
   disagreements.
4. Normalized distance with the RF term.  With S1 = S2 = 2n - 3,
   RF = 2 (2n - 3) - 2 shared, and
   s^2 = (1 - w) CBS^2 / C_ref + w RF / R_ref
   reduces to CBS^2 / C_ref at w = 0 (the current default and the length-only
   metric) and to RF / R_ref at w = 1.

Ref: robinson1981rf (RF distance), kuhner1994branch (branch score).  Implements
metric/device.py (ref_contains_device) and gpu_walk.py (_shared_counts_device).
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    assert simplified == 0, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. Symmetric-difference identity on concrete finite sets.
print("1. |S1 triangle S2| = |S1| + |S2| - 2 |S1 intersect S2|")
S1 = sp.FiniteSet(1, 2, 3, 4, 7)      # some split keys of tree 1
S2 = sp.FiniteSet(3, 4, 5, 6, 7, 8)   # some split keys of tree 2
sym_diff = S1.symmetric_difference(S2)
shared = S1.intersect(S2)
rf_from_shared = len(S1) + len(S2) - 2 * len(shared)
_check("symmetric-difference count", len(sym_diff) - rf_from_shared)

# The same identity symbolically in the cardinalities.
a, b, s = sp.symbols("a b s", nonnegative=True)   # |S1|, |S2|, |shared|
# |S1 triangle S2| = (a - s) + (b - s) = a + b - 2 s
_check("cardinality identity", (a - s) + (b - s) - (a + b - 2 * s))

# ---------------------------------------------------------------------------
# 2. Split count of a binary unrooted tree, with root-pair dedup.
print("2. Distinct-split count = 2n - 3")
n = sp.symbols("n", positive=True, integer=True)
n_nodes = 2 * n - 1                # rooted binary representation
non_root_edges = n_nodes - 1       # every node but the root has one parent edge
distinct_after_dedup = non_root_edges - 1   # the two root-child edges share a key
_check("distinct splits after dedup", distinct_after_dedup - (2 * n - 3))
# trivial (leaf) splits + nontrivial splits = n + (n - 3) = 2n - 3
_check("trivial plus nontrivial", (n + (n - 3)) - (2 * n - 3))

# ---------------------------------------------------------------------------
# 3. Terminal splits cancel out of RF.
print("3. Terminal (leaf) splits cancel")
# n trivial splits are shared by construction; write shared = n + shared_int,
# where shared_int is the count of shared nontrivial splits.  RF then depends
# only on the nontrivial disagreement.
shared_int = sp.symbols("shared_int", nonnegative=True, integer=True)
S = 2 * n - 3
shared_total = n + shared_int
rf = S + S - 2 * shared_total
# nontrivial splits per tree = n - 3; RF = 2((n - 3) - shared_int)
_check("RF from nontrivial only", rf - 2 * ((n - 3) - shared_int))

# ---------------------------------------------------------------------------
# 4. Normalized distance with the RF term; limits at w = 0 and w = 1.
print("4. Normalized s^2 and its w-limits")
w, Cref, Rref, cbs_sq = sp.symbols("w C_ref R_ref cbs_sq", nonnegative=True)
shared_sym = sp.symbols("shared", nonnegative=True, integer=True)
RF = 2 * (2 * n - 3) - 2 * shared_sym
s_sq = (1 - w) * cbs_sq / Cref + w * RF / Rref
_check("w = 0 gives CBS^2 / C_ref", s_sq.subs(w, 0) - cbs_sq / Cref)
_check("w = 1 gives RF / R_ref", s_sq.subs(w, 1) - RF / Rref)

print("\nAll derivations verified.")
