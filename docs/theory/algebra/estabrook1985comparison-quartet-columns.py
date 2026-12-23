"""The quartet tree of four leaves, read from bit masks in one postorder pass.

estabrook1985comparison defines the undirected subtree that a group of four
evolutionary units inherits: the tree that remains when every branch that holds
only units outside the group is removed (p. 196).  The inherited subtree is of
type ab|cd, ac|bd or ad|bc, or it is unresolved.  With branch lengths kept, it
also has a central path and four pendant paths.

A quartet column reads that subtree from a rooted binary tree without building
it.  Leaf a gets bit 1, b bit 2, c bit 4, d bit 8, and every other leaf 0.  Each
node holds the OR of the bits below it, and the bit count below an edge
classifies the edge:

    2 bits     the edge is on the central path; the pair below names the type
    1 or 3     the edge is on a pendant path
    0 or 4     the edge is not in the inherited subtree

The storage root is binary, so it splits one unrooted edge into two rooted
edges.  Both are classified, so a path through the root keeps its full length.

This script checks three results with symbolic edge lengths:

  1. For every position of the root, the classification gives the type ab|cd,
     a central length equal to the central path, and a pendant length equal to
     the sum of the pendant paths.  Edges outside the subtree add nothing.
  2. The same quantities follow from the leaf-to-leaf path lengths by the
     four-point condition.  This is the independent method the tests use.
  3. With unit edge lengths, the four-point sums give the type also when the
     central path has zero length.  The column gives the same type, from the
     structure of the binary tree alone.

Ref: estabrook1985comparison (inherited subtree; four branching types, p. 196).
"""
import itertools

import sympy as sp

# ---------------------------------------------------------------------------
# The test tree.
#
# The inherited subtree ab|cd has five paths: four pendant paths to a, b, c, d
# and the central path.  In the full tree each path is a chain of edges, because
# other subtrees join it at nodes along the way.  Here each path is two edges.
# Two further subtrees join the chains: leaf z on the central path and leaf y on
# the pendant path of a.  They are outside the group of four.
#
# Nodes: leaves a, b, c, d, y, z; chain nodes ma, mb, mc, md, mz; ends u (joins
# a, b) and v (joins c, d).  Each edge has a symbolic length.

edges = {
    ("a", "ma"): "a1", ("ma", "u"): "a2",
    ("b", "mb"): "b1", ("mb", "u"): "b2",
    ("c", "mc"): "c1", ("mc", "v"): "c2",
    ("d", "md"): "d1", ("md", "v"): "d2",
    ("u", "mz"): "m1", ("mz", "v"): "m2",
    ("mz", "z"): "z1",
    ("ma", "y"): "y1",
}
length = {e: sp.Symbol(name, nonnegative=True) for e, name in edges.items()}
pendant_true = sum(length[e] for e in edges
                   if edges[e][0] in "abcd")
central_true = length[("u", "mz")] + length[("mz", "v")]
QUARTET_BIT = {"a": 1, "b": 2, "c": 4, "d": 8}
PAIR_TYPE = {frozenset("ab"): 0, frozenset("cd"): 0,
             frozenset("ac"): 1, frozenset("bd"): 1,
             frozenset("ad"): 2, frozenset("bc"): 2}

neighbors = {}
for (p, q) in edges:
    neighbors.setdefault(p, []).append(q)
    neighbors.setdefault(q, []).append(p)


def edge_length(p, q):
    return length[(p, q)] if (p, q) in length else length[(q, p)]


def rooted_masks(root_edge, x):
    """Root the tree inside ``root_edge``, at distance x from its first node.

    Return (mask below, rooted edge length) for every rooted edge.  The two
    halves of the root edge are separate rooted edges.
    """
    p, q = root_edge
    full = edge_length(p, q)
    out = []

    def descend(node, parent, up_length):
        mask = QUARTET_BIT.get(node, 0)
        for child in neighbors[node]:
            if child != parent:
                mask |= descend(child, node, edge_length(node, child))
        out.append((mask, up_length))
        return mask

    descend(p, q, x)
    descend(q, p, full - x)
    return out


def classify(rooted):
    central, pendant, types = 0, 0, set()
    for mask, ell in rooted:
        bits = bin(mask).count("1")
        if bits == 2:
            central += ell
            names = frozenset(k for k, b in QUARTET_BIT.items() if mask & b)
            types.add(PAIR_TYPE[names])
        elif bits in (1, 3):
            pendant += ell
    return sp.simplify(central), sp.simplify(pendant), types


# ---------------------------------------------------------------------------
# 1. Every root position gives the inherited subtree.

x = sp.Symbol("x", nonnegative=True)
for root_edge in edges:
    central, pendant, types = classify(rooted_masks(root_edge, x))
    assert sp.simplify(central - central_true) == 0, (root_edge, central)
    assert sp.simplify(pendant - pendant_true) == 0, (root_edge, pendant)
    assert types == {0}, (root_edge, types)
print(f"1. all {len(edges)} root edges, root at any point x on the edge: type "
      "ab|cd, central and pendant lengths exact; outside edges add 0  [OK]")

# ---------------------------------------------------------------------------
# 2. The four-point condition gives the same quantities.
#
# Path length between two leaves is the sum along the unique path.

def path_length(s, t):
    def walk(node, parent, acc):
        if node == t:
            return acc
        for nxt in neighbors[node]:
            if nxt != parent:
                r = walk(nxt, node, acc + edge_length(node, nxt))
                if r is not None:
                    return r
        return None
    return sp.expand(walk(s, None, 0))


D = {frozenset(p): path_length(*p) for p in itertools.combinations("abcd", 2)}
S_true = D[frozenset("ab")] + D[frozenset("cd")]
S_ac = D[frozenset("ac")] + D[frozenset("bd")]
S_ad = D[frozenset("ad")] + D[frozenset("bc")]
assert sp.simplify(S_ac - S_ad) == 0
assert sp.simplify(S_ac - S_true - 2 * central_true) == 0
assert sp.simplify((S_true + S_ac) / 2 - (central_true + pendant_true)) == 0
print("2. four-point: the two other pair sums are equal and exceed the true "
      "one by 2 * central; (S_true + S_other)/2 is the Steiner length  [OK]")

# ---------------------------------------------------------------------------
# 3. Zero central length: unit lengths still give the type.
#
# Set the central edges to zero.  The pair sums tie, so path lengths cannot
# name the type.  With every edge length 1, the true pair sum is smaller by
# twice the number of central edges, which is at least 1 in a binary tree.

zero_central = {length[("u", "mz")]: 0, length[("mz", "v")]: 0}
assert sp.simplify((S_ac - S_true).subs(zero_central)) == 0
unit = {s: 1 for s in length.values()}
gap = (S_ac - S_true).subs(unit)
assert gap == 2 * 2 and gap > 0
central, _, types = classify(rooted_masks(("u", "mz"), x))
assert sp.simplify(central.subs(zero_central)) == 0 and types == {0}
print("3. zero central length: weighted pair sums tie, unit pair sums still "
      "name ab|cd, and the column gives ab|cd with central length 0  [OK]")
