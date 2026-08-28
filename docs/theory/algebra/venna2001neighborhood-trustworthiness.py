"""Verify the scaling of the trustworthiness and continuity measures.

Ref: venna2001neighborhood.

Venna and Kaski measure two kinds of projection error over a neighborhood of the
k nearest points.  Equation 1 penalizes a point that entered the neighborhood in
the projection, by its rank in the original space.  Equation 2 penalizes a point
that left, by its rank in the projection.

    M1(k) = 1 - 2 / (N k (2N - 3k - 1)) * sum_i sum_{j in U_k(i)} (r(i,j) - k)
    M2(k) = 1 - 2 / (N k (2N - 3k - 1)) * sum_i sum_{j in V_k(i)} (rhat(i,j) - k)

The paper states only that "the term before the summation scales the values of
the measure between zero and one", and a footnote adds that the scaling is given
for neighborhoods of size k < N/2.  This script derives the constant, so that an
implementation can be checked against it rather than copied.

The worst case for one point: every one of the k neighbors the projection gives
it is an intruder, and each is as far away as possible in the original space.
The k largest ranks are N-1, N-2, ..., N-k.  Summing the penalties over those,
and then over all N points, gives the largest total the measure can take.  The
constant is its reciprocal, so the worst projection scores 0 and a perfect one
scores 1.
"""
import sympy as sp

N, k, m = sp.symbols("N k m", positive=True, integer=True)


def worst_case_penalty_for_one_point():
    """Sum of (r - k) over the k worst possible ranks, r = N-1 .. N-k."""
    # m runs 0 .. k-1, so the rank is N - 1 - m.
    return sp.summation((N - 1 - m) - k, (m, 0, k - 1))


def check_constant_is_the_reciprocal_of_the_worst_case():
    per_point = sp.simplify(worst_case_penalty_for_one_point())
    total = sp.simplify(N * per_point)
    want = sp.Rational(1, 2) * N * k * (2 * N - 3 * k - 1)
    assert sp.simplify(total - want) == 0, sp.simplify(total - want)
    print(f"  worst-case penalty for one point: {sp.factor(per_point)}")
    print(f"  summed over N points:             {sp.factor(total)}")
    print("  which is N k (2N - 3k - 1) / 2, so the constant 2/(N k (2N-3k-1))")
    print("  is its reciprocal and the measure lands in [0, 1]")


def check_the_measure_is_one_for_a_perfect_projection():
    """No point enters and none leaves, so the sum is empty and M = 1."""
    scale = 2 / (N * k * (2 * N - 3 * k - 1))
    assert sp.simplify(1 - scale * 0 - 1) == 0
    print("  a projection that moves nothing scores exactly 1")


def check_the_measure_is_zero_for_the_worst_projection():
    scale = 2 / (N * k * (2 * N - 3 * k - 1))
    worst = N * worst_case_penalty_for_one_point()
    assert sp.simplify(1 - scale * worst) == 0
    print("  the worst projection scores exactly 0")


def check_the_scaling_needs_k_below_half_of_n():
    """Footnote 1: the scaling is stated for k < N/2.

    The constant has 2N - 3k - 1 in its denominator.  That is positive when
    k < (2N - 1) / 3, so the bound k < N/2 keeps it away from zero for any N
    above 1.  At k = N/2 the denominator is N/2 - 1, still positive, but the
    worst-case argument above assumes the k intruders can all have ranks above
    k, which needs enough points outside the neighborhood.
    """
    denom = 2 * N - 3 * k - 1
    at_half = denom.subs(k, N / 2)
    assert sp.simplify(at_half - (N / 2 - 1)) == 0
    # Positive for every N > 2, and the ranks above k exist only while k < N/2.
    assert sp.simplify(denom.subs({N: 100, k: 49})) > 0
    assert sp.simplify(denom.subs({N: 100, k: 67})) < 0
    print("  2N - 3k - 1 stays positive below k = 2(N-1)/3; k < N/2 is the")
    print("  bound the paper states, and an implementation must enforce it")


def check_the_ideal_mean_rank():
    """The plan reports the mean true rank of a point's map neighbors.

    A faithful map surrounds a point with exactly its k true nearest neighbors,
    whose ranks are 1 .. k, so the mean rank is (k + 1) / 2.
    """
    mean_rank = sp.summation(m, (m, 1, k)) / k
    assert sp.simplify(mean_rank - (k + 1) / 2) == 0
    print("  a faithful map gives a mean true rank of (k + 1) / 2")


if __name__ == "__main__":
    print("Venna and Kaski 2001: the scaling of M1 and M2")
    check_constant_is_the_reciprocal_of_the_worst_case()
    check_the_measure_is_one_for_a_perfect_projection()
    check_the_measure_is_zero_for_the_worst_projection()
    check_the_scaling_needs_k_below_half_of_n()
    check_the_ideal_mean_rank()
    print("\nTrustworthiness and continuity scaling verified.")
