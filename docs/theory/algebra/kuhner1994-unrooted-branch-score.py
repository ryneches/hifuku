"""Verify the unrooted branch score: bipartition keys and the root-edge merge.

The rooted binary rep places an arbitrary virtual root on an edge, which makes a
clade-keyed branch score depend on the root.  The unrooted score keys each edge
by its bipartition and merges the two root-child edges into one split.  This
script checks the three facts the implementation relies on, with SymPy.

1. Root-edge merge.  The two root-child edges (lengths a, b) are the two halves of
   one unrooted edge of length a + b.  In the sum of squared split lengths this
   contributes (a + b)^2, not a^2 + b^2, so:
       A_unrooted = A_rooted + 2 a b.
2. Bipartition key from an XOR hash.  A split key is min(clade_xor, full ^ clade_xor).
   A clade and its complement (the other side of the same split) get the same key,
   so the key does not depend on which side the root put "below".
3. Root invariance.  Two rootings of one unrooted tree differ only in which edge
   the root halves.  After the merge, both give the same split-length vector, so
   the branch score between them is 0.

The branch score over the merged split-length vectors is the L2 distance:
   d^2 = sum_K (l1[K] - l2[K])^2 = A - 2B + C, with A, C the squared-length sums
   and B the shared-split cross term.

Ref: kuhner1994 (branch score), robinson1981 (bipartition topology).  Implements
the fix in metric/splits.py and metric/branch_score.py (PLAN_UNROOTED.md).
"""
import sympy as sp


def _check(name, expr):
    simplified = sp.simplify(expr)
    ok = simplified == 0
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


# ---------------------------------------------------------------------------
# 1. Root-edge merge: A_unrooted = A_rooted + 2 a b.
print("1. Root-edge merge")
a, b = sp.symbols("a b", nonnegative=True)
_check("(a+b)^2 - (a^2 + b^2) == 2 a b", (a + b) ** 2 - (a ** 2 + b ** 2) - 2 * a * b)
# So merging the two root-child edges into one split adds exactly 2 a b to the
# sum of squared split lengths.  Every other split maps to one edge, unchanged.

# ---------------------------------------------------------------------------
# 2. Bipartition key: a clade and its complement key identically.
print("2. XOR bipartition key is side-independent")
# key(c) = min(c, full ^ c).  The complement is c' = full ^ c, and
# key(c') = min(full ^ c, full ^ (full ^ c)) = min(full ^ c, c) = key(c).
ok_all = True
for full in (0x0, 0xA5, 0xFFFF, 0x1234_5678_9ABC_DEF0):
    for c in (0x0, 0x1, 0x55, full, full ^ 0x1, 0xDEAD_BEEF):
        comp = full ^ c
        key_c = min(c, full ^ c)
        key_comp = min(comp, full ^ comp)
        ok_all = ok_all and (key_c == key_comp)
assert ok_all
print("  PASS  min(c, full^c) == min(full^c, c)  for every tested (full, c)")

# ---------------------------------------------------------------------------
# 3. Root invariance: two rootings of one unrooted tree merge to one vector.
print("3. Two rootings of one unrooted tree give distance 0")
# Unrooted 4-taxon tree ((A,B),(C,D)): pendant edges lA,lB,lC,lD and internal
# edge lI (the split {A,B}|{C,D}).  Split labels: pA,pB,pC,pD are the pendants,
# and I is the internal split.
lA, lB, lC, lD, lI = sp.symbols("lA lB lC lD lI", nonnegative=True)
p, q, r, t = sp.symbols("p q r t", nonnegative=True)   # root-edge halves


def merge(edges):
    """Sum edge lengths by split label (the root-child collapse)."""
    d = {}
    for label, length in edges:
        d[label] = d.get(label, 0) + length
    return d


# Rooting 1: root halves the internal edge, lI = p + q.  Clades {A,B} and {C,D}
# both carry the internal split I.
root1 = merge([("pA", lA), ("pB", lB), ("pC", lC), ("pD", lD), ("I", p), ("I", q)])
# Rooting 2: root halves pendant A, lA = r + t.  Clade {A} and clade {B,C,D} both
# carry the pendant-A split pA.
root2 = merge([("pA", r), ("pA", t), ("pB", lB), ("pC", lC), ("pD", lD), ("I", lI)])

constraints = {p + q: lI, r + t: lA}   # each rooting halves one edge
# The branch score between the two rootings, over the union of split labels.
labels = set(root1) | set(root2)
d2 = sum((root1.get(k, 0) - root2.get(k, 0)) ** 2 for k in labels)
d2 = d2.subs({p: lI - q, r: lA - t})   # apply the halving constraints
_check("d^2(rooting1, rooting2) == 0", d2)

print("\nAll derivations verified.")
