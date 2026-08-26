"""Verify the neighbor-joining identities used by ``hifuku.nj``.

Ref: saitou1987nj (neighbor joining).

The review in ``docs/theory/literature/saitou1987nj.md`` states the reduction as
the distance from the *combined unit*:

    D_(ij),k = (D_ik + D_jk) / 2

``hifuku.nj`` stores the distance from the *new internal node* u instead:

    D_uk = (D_ik + D_jk - D_ij) / 2

The two differ by the constant D_ij / 2.  The node form is the one that is
self-consistent with the selection criterion, because the row sums of the reduced
matrix must be distances from the node that the next step joins.  Part 3 below
proves that the node form is exact on an additive tree.

Four things are checked.

1. Minimizing the total tree length S_ij is the same as minimizing
   Q_ij = (N - 2) D_ij - r_i - r_j.
2. The branch-length formula for a joined pair is exact on an additive tree.
3. The reduction formula gives the true node-to-leaf distance on an additive
   tree.
4. The final three units get their exact branch lengths.
"""
import itertools

import sympy as sp


def _attach(k, n_leaves):
    """The internal node that leaf ``k`` hangs from on the caterpillar.

    An unrooted binary tree on ``n`` leaves has ``n - 2`` internal nodes.  Put
    them in a path i_0 .. i_{n-3}.  Leaves 0 and 1 hang from i_0, leaves n-2 and
    n-1 hang from i_{n-3}, and each leaf between them hangs from its own node.
    Leaves 0 and 1 are then a true neighbor pair, which the branch-length
    formula needs.
    """
    if k <= 1:
        return 0
    if k >= n_leaves - 2:
        return n_leaves - 3
    return k - 1


def _edge_symbols(n_leaves):
    """Leaf edges a0.. and internal path edges b0.. of the caterpillar."""
    edge = {("l", k): sp.Symbol(f"a{k}", positive=True) for k in range(n_leaves)}
    edge.update({("i", k): sp.Symbol(f"b{k}", positive=True)
                 for k in range(n_leaves - 3)})
    return edge


def _additive_matrix(n_leaves, edge):
    """Pairwise distances on the caterpillar, summing edges along each path."""
    def path_internal(a, b):
        lo, hi = sorted((a, b))
        return [edge[("i", k)] for k in range(lo, hi)]

    D = sp.zeros(n_leaves, n_leaves)
    for a, b in itertools.combinations(range(n_leaves), 2):
        d = (edge[("l", a)] + edge[("l", b)]
             + sum(path_internal(_attach(a, n_leaves), _attach(b, n_leaves))))
        D[a, b] = D[b, a] = sp.expand(d)
    return D


def check_selection_criterion(n):
    """Part 1: S_ij and Q_ij order the candidate pairs the same way.

    Saitou and Nei select the pair whose join gives the smallest total tree
    length S_ij.  Show that S_ij is an affine function of Q_ij whose positive
    scale and whose intercept do not depend on the pair.  The two criteria then
    pick the same pair.
    """
    D = sp.Matrix(n, n, lambda a, b: 0 if a == b
                  else sp.Symbol(f"d{min(a, b)}{max(a, b)}", positive=True))
    r = [sum(D[a, k] for k in range(n)) for a in range(n)]
    total = sum(D[a, b] for a, b in itertools.combinations(range(n), 2))

    intercepts = set()
    for i, j in itertools.combinations(range(n), 2):
        rest = [k for k in range(n) if k not in (i, j)]
        # Total branch length of the tree that joins i and j: the two pair
        # branches, the branches of every other unit, and the internal branch.
        S = (sp.Rational(1, 2 * (n - 2)) * sum(D[i, k] + D[j, k] for k in rest)
             + D[i, j] / 2
             + sp.Rational(1, n - 2) * sum(D[k, l] for k, l
                                           in itertools.combinations(rest, 2)))
        Q = (n - 2) * D[i, j] - r[i] - r[j]
        # S_ij = Q_ij / (2(n-2)) + C.  The scale is positive and C must not
        # depend on the pair, so the smallest S and the smallest Q agree.
        intercepts.add(sp.simplify(sp.expand(S - Q / (2 * (n - 2)))))

    assert len(intercepts) == 1, f"intercept depends on the pair: {intercepts}"
    intercept = intercepts.pop()
    assert sp.simplify(intercept - total / (n - 2)) == 0
    print(f"  n={n}: S_ij = Q_ij/(2(n-2)) + T/(n-2), scale > 0, "
          f"intercept independent of the pair")


def check_pair_branch_lengths(n):
    """Part 2: the pair branch lengths are exact on an additive tree."""
    edge = _edge_symbols(n)
    D = _additive_matrix(n, edge)
    r = [sum(D[a, k] for k in range(n)) for a in range(n)]

    # Leaves 0 and 1 are neighbors on the caterpillar: both attach to internal
    # node 0.
    i, j = 0, 1
    L_iu = D[i, j] / 2 + (r[i] - r[j]) / (2 * (n - 2))
    L_ju = D[i, j] - L_iu
    assert sp.simplify(L_iu - edge[("l", i)]) == 0
    assert sp.simplify(L_ju - edge[("l", j)]) == 0
    print(f"  n={n}: L_iu = a{i}, L_ju = a{j}  exact")


def check_reduction(n):
    """Part 3: the reduction gives the true node-to-leaf distance."""
    edge = _edge_symbols(n)
    D = _additive_matrix(n, edge)

    i, j = 0, 1
    for k in range(2, n):
        D_uk = (D[i, k] + D[j, k] - D[i, j]) / 2
        # The true distance from internal node 0 to leaf k.
        true = D[i, k] - edge[("l", i)]
        assert sp.simplify(D_uk - true) == 0, f"k={k}"
    # The unit form of the review differs by exactly D_ij / 2.
    unit = (D[i, 2] + D[j, 2]) / 2
    node = (D[i, 2] + D[j, 2] - D[i, j]) / 2
    assert sp.simplify(unit - node - D[i, j] / 2) == 0
    print(f"  n={n}: D_uk exact for every k; unit form = node form + D_ij/2")


def check_final_three():
    """Part 4: the last three units get their exact branch lengths."""
    a, b, c = sp.symbols("a b c", positive=True)
    D_ab, D_ac, D_bc = a + b, a + c, b + c
    L_a = (D_ab + D_ac - D_bc) / 2
    L_b = (D_ab + D_bc - D_ac) / 2
    L_c = (D_ac + D_bc - D_ab) / 2
    assert sp.simplify(L_a - a) == 0
    assert sp.simplify(L_b - b) == 0
    assert sp.simplify(L_c - c) == 0
    print("  final three: L_a, L_b, L_c exact")


if __name__ == "__main__":
    print("1. selection criterion S_ij <-> Q_ij")
    for n in (4, 5, 6):
        check_selection_criterion(n)
    print("2. pair branch lengths on an additive tree")
    for n in (4, 5, 6):
        check_pair_branch_lengths(n)
    print("3. reduction to the new internal node")
    for n in (4, 5, 6):
        check_reduction(n)
    print("4. final three units")
    check_final_three()
    print("\nAll neighbor-joining identities verified.")
