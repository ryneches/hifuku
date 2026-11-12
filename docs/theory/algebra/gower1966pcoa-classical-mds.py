"""Verify the classical multidimensional scaling construction used by hifuku.ordination.

Ref: gower1966pcoa (principal coordinates analysis).

Gower's section 3 gives the chain that takes a distance matrix to coordinates.
Each link is checked below.

    1.  Equation 4.  For points whose coordinates are the rows of a matrix X,
        the squared distance is a_ii + a_jj - 2 a_ij, where A = X X'.
    2.  The choice a_ij = -(1/2) d_ij^2 with a_ii = 0 makes that squared
        distance equal to d_ij^2.  Gower calls this "a direct method of finding
        the co-ordinates of a set of points given their inter-distances".
    3.  Equation 8.  Double centering by equation 7 leaves the distances alone,
        so the construction may be centered without loss.
    4.  The centered matrix has a zero row sum, hence a zero latent root, which
        is why n points always fit in n - 1 dimensions.

The condition for a real configuration is that the centered matrix is positive
semi-definite.  ``hifuku.metric`` is squared Euclidean on any set of trees over
one taxon set, proved in ``kuhner1994-robinson1981-shared-taxa-metric.py``, so
for such a set the condition holds and a measured negative eigenvalue mass of
zero confirms the implementation rather than the data.  Trees on different taxon
sets, each pair compared on the taxa it shares, are not covered and can carry
negative mass (``kuhner1994-robinson1981-leaf-set-restriction.py``, result 3).
"""
import itertools

import sympy as sp

N = 4          # points
K = 3          # coordinate dimensions


def check_distance_from_gram():
    """Part 1, equation 4: with A = X X', d_ij^2 = a_ii + a_jj - 2 a_ij.

    This is the step that lets a Gram matrix stand in for a configuration.  It
    needs no assumption about X beyond its being real.
    """
    X = sp.Matrix(N, K, lambda i, r: sp.Symbol(f"x{i}{r}"))
    A = X * X.T
    for i, j in itertools.combinations(range(N), 2):
        squared = sum((X[i, r] - X[j, r]) ** 2 for r in range(K))
        assert sp.simplify(squared - (A[i, i] + A[j, j] - 2 * A[i, j])) == 0
    print("  1. equation 4: d_ij^2 = a_ii + a_jj - 2 a_ij for A = X X'")


def check_minus_half_squared():
    """Part 2: a_ij = -(1/2) d_ij^2 and a_ii = 0 recover d_ij^2 exactly."""
    d = sp.Matrix(N, N, lambda i, j: 0 if i == j
                  else sp.Symbol(f"d{min(i, j)}{max(i, j)}", positive=True))
    A = sp.Matrix(N, N, lambda i, j: 0 if i == j else -sp.Rational(1, 2) * d[i, j] ** 2)
    for i, j in itertools.combinations(range(N), 2):
        assert sp.simplify(A[i, i] + A[j, j] - 2 * A[i, j] - d[i, j] ** 2) == 0
    print("  2. a_ij = -d_ij^2/2 with a_ii = 0 gives back d_ij^2")


def _double_center(A):
    """Equation 7: alpha_ij = a_ij - row_mean_i - col_mean_j + grand_mean."""
    n = A.rows
    row = [sum(A[i, k] for k in range(n)) / n for i in range(n)]
    col = [sum(A[k, j] for k in range(n)) / n for j in range(n)]
    grand = sum(A[i, j] for i in range(n) for j in range(n)) / (n * n)
    return sp.Matrix(n, n, lambda i, j: A[i, j] - row[i] - col[j] + grand)


def check_centering_preserves_distance():
    """Part 3, equation 8: centering leaves a_ii + a_jj - 2 a_ij unchanged."""
    A = sp.Matrix(N, N, lambda i, j: sp.Symbol(f"a{min(i, j)}{max(i, j)}"))
    alpha = _double_center(A)
    for i, j in itertools.combinations(range(N), 2):
        lhs = alpha[i, i] + alpha[j, j] - 2 * alpha[i, j]
        rhs = A[i, i] + A[j, j] - 2 * A[i, j]
        assert sp.simplify(lhs - rhs) == 0
    print("  3. equation 8: double centering preserves every squared distance")


def check_centered_matrix_has_a_zero_root():
    """Part 4: every row of the centered matrix sums to zero.

    The all-ones vector is therefore a latent vector with root zero, so n points
    always fit in n - 1 dimensions and the smallest root carries no information.
    """
    A = sp.Matrix(N, N, lambda i, j: sp.Symbol(f"a{min(i, j)}{max(i, j)}"))
    alpha = _double_center(A)
    for i in range(N):
        assert sp.simplify(sum(alpha[i, k] for k in range(N))) == 0
    ones = sp.ones(N, 1)
    assert sp.simplify((alpha * ones).norm()) == 0
    print("  4. the centered matrix has a zero row sum, hence a zero root")


def check_scaled_eigenvectors_rebuild_the_gram():
    """The scaling of step (iii): a vector scaled so its sum of squares is its root.

    Gower normalizes each latent vector so that the sum of squares of its
    elements equals its latent root, and then equation 3 gives
    A = c_1 c_1' + ... + c_n c_n'.  For a unit vector v with root L that scaling
    is c = sqrt(L) v, which is what the implementation applies.
    """
    L0, L1 = sp.symbols("L0 L1", nonnegative=True)
    v0 = sp.Matrix([1, 1, -1, -1]) / 2                      # unit, orthogonal
    v1 = sp.Matrix([1, -1, 1, -1]) / 2
    assert sp.simplify(v0.dot(v0) - 1) == 0
    assert sp.simplify(v1.dot(v1) - 1) == 0
    assert sp.simplify(v0.dot(v1)) == 0

    c0, c1 = sp.sqrt(L0) * v0, sp.sqrt(L1) * v1
    assert sp.simplify(sum(x ** 2 for x in c0) - L0) == 0    # sum of squares = root
    alpha = L0 * v0 * v0.T + L1 * v1 * v1.T
    assert sp.simplify((c0 * c0.T + c1 * c1.T - alpha).norm()) == 0

    X = c0.row_join(c1)                                      # the coordinates
    for i, j in itertools.combinations(range(4), 2):
        squared = sum((X[i, r] - X[j, r]) ** 2 for r in range(2))
        want = alpha[i, i] + alpha[j, j] - 2 * alpha[i, j]
        assert sp.simplify(squared - want) == 0
    print("  5. c = sqrt(root) * unit vector rebuilds the matrix and its distances")


if __name__ == "__main__":
    print("Gower 1966, section 3: distances to coordinates")
    check_distance_from_gram()
    check_minus_half_squared()
    check_centering_preserves_distance()
    check_centered_matrix_has_a_zero_root()
    check_scaled_eigenvectors_rebuild_the_gram()
    print("\nAll classical multidimensional scaling identities verified.")
