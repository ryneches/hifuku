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
4. The topology term from the shared count.  With S1 = S2 = 2n - 3,
   RF = 2 (2n - 3) - 2 shared, and the metric's topology term is
   t = RF / (2n - 6).  It is 0 when every split is shared and 1 when only the
   n leaf splits are, so it lies in [0, 1].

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
# 4. The topology term from the shared count, and its range.
print("4. The topology term t = RF / (2n - 6) lies in [0, 1]")
shared_sym = sp.symbols("shared", nonnegative=True, integer=True)
RF = 2 * (2 * n - 3) - 2 * shared_sym
t = RF / (2 * n - 6)
_check("every split shared (shared = 2n - 3) gives t = 0",
       t.subs(shared_sym, 2 * n - 3))
_check("only the n leaf splits shared gives t = 1",
       t.subs(shared_sym, n) - 1)

print("\nAll derivations verified.")
