"""Verify the unrooted branch score: bipartition keys and the root-edge merge.

The rooted binary rep places an arbitrary virtual root on an edge, which makes a
clade-keyed branch score depend on the root.  The unrooted score keys each edge
by its bipartition and merges the two root-child edges into one split.  This
script checks the three facts the implementation relies on, with SymPy.

1. Root-edge merge.  The two root-child edges (lengths a, b) are the two halves of
   one unrooted edge of length a + b.  In the sum of squared split lengths this
   contributes (a + b)^2, not a^2 + b^2, so:
       A_unrooted = A_rooted + 2 a b.
2. Bipartition key from an additive hash.  A clade's value is the sum of its leaf
   values modulo 2^64, the other side of its split has value full - c, and the
   split key is min(c, full - c).  A clade and its complement get the same key,
   so the key does not depend on which side the root put "below".
3. Root invariance.  Two rootings of one unrooted tree differ only in which edge
   the root halves.  After the merge, both give the same split-length vector, so
   the branch score between them is 0.

The branch score over the merged split-length vectors is the L2 distance:
   d^2 = sum_K (l1[K] - l2[K])^2 = A - 2B + C, with A, C the squared-length sums
   and B the shared-split cross term.

No measured number enters.  Every length and hash value is a free symbol.

Ref: kuhner1994branch (branch score), robinson1981rf (bipartition topology),
clarke2003incremental (the additive multiset hash).  The key is
tree_io.complement_value and tree_io.combine_leaf_values; the merge is in
metric/splits.py and metric/branch_score.py.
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
print("2. The additive bipartition key is side-independent")
# A clade's value is the sum of its leaf values modulo N = 2^64, and the value
# of the other side is full - c modulo N.  The key is min(c, full - c).
N = sp.Integer(2) ** 64
full, c = sp.symbols("full c", integer=True, nonnegative=True)


def other_side(v):
    return sp.Mod(full - v, N)


# The other side of the other side is the clade itself, so the pair of values
# {c, full - c} is the same set from either side.
_check("other_side(other_side(c)) == c (mod 2^64)",
       sp.Mod(other_side(other_side(c)) - c, N))
# min is symmetric in its two arguments, so a function of that set is the same
# from either side: key(c) == key(full - c).
x, y = sp.symbols("x y", real=True)
_check("min(x, y) == min(y, x)", sp.Min(x, y) - sp.Min(y, x))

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
