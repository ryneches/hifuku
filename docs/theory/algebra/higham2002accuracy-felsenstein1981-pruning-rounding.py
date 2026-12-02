"""Rounding error of Felsenstein pruning with float32 partials, per site pattern.

Result
------
Let one engine compute the partial likelihoods at unit roundoff u, from fixed
float32 transition matrices and tip partials, on a rooted binary tree with
n_leaves leaves, N = n_leaves - 1 internal nodes (the root included) and S
states.  Let the logs and the log-scale sums be float64, at unit roundoff v.
Then the computed site log-likelihood l^ and the exact value l, for the same
matrices and tips and the model's float64 state frequencies, satisfy

    |l^ - l| <= -log(1 - gamma_K(u)) + gamma_(N+2)(v) (M + 1),
    K = N (2S + 3) + S + 1,

where gamma_k(u) = k u / (1 - k u) and M bounds |l^|.  M is a property of
the data, not of the arithmetic, and is not derived here.

The count covers three ways to rescale a node and two precisions of the
state frequencies, so that one bound holds for each of Hifuku's engines:

- the WGSL engine scales by a power of two, which is exact, and holds the
  frequencies in float32;
- the CPU engine divides by the largest element, one rounding, and holds the
  frequencies in float32;
- the CUDA engine multiplies by a float32 reciprocal of the largest element,
  two roundings, and holds the frequencies in float64.

Assumptions
-----------
- Model (2.4) of floating-point arithmetic, fl(x op y) = (x op y)(1 + delta),
  |delta| <= u, which holds for rounding to nearest with no underflow.  A
  WGSL device need not round to nearest; hifuku.wgsl.device.rounds_to_nearest
  checks it.  A float64 operation has v < u, so a count of u-roundings also
  covers it.
- No partial element is subnormal.  This is assumed, not derived.
- The log-scale of every engine is the log of the factor it removed, so the
  rescale adds no error beyond the rounding of the scaled values.

Ref: higham2002accuracy (eq. (2.4); eqs. (3.2) and (3.4); Lemma 3.1, p. 63;
Lemma 3.3, p. 67).
Ref: felsenstein1981pruning (the pruning recursion).
"""
import sympy as sp

u, v, g, M, S, a, b = sp.symbols("u v g M S a b", positive=True)


def gamma(k, unit):
    return k * unit / (1 - k * unit)


# 1. Lemma 3.3: (1 + theta_k)(1 + theta_j) = 1 + theta_(k+j).  The bound
#    composes because gamma_k + gamma_j + gamma_k gamma_j <= gamma_(k+j).
k, j = sp.symbols("k j", positive=True)
gap = gamma(k + j, u) - (gamma(k, u) + gamma(j, u) + gamma(k, u) * gamma(j, u))
closed = j * k * u**2 / ((1 - k * u) * (1 - j * u) * (1 - (j + k) * u))
assert sp.simplify(gap - closed) == 0
print("1. gamma_(k+j) - (gamma_k + gamma_j + gamma_k gamma_j) =", closed)
print("   which is positive when (j + k) u < 1, so the bound composes")


# 2. An inner product of S terms by recursive summation, eq. (3.2): term i
#    carries one factor for its product and one for each addition at or after
#    the step that adds it.  The count is at most S on every term, and (3.4)
#    extends it to any order of evaluation.
def factors_per_term(n):
    counts = []
    for i in range(1, n + 1):
        additions = n - max(i, 2) + 1
        counts.append(1 + additions)
    return counts


for n in range(1, 9):
    assert max(factors_per_term(n)) == n
    if n >= 2:
        assert factors_per_term(n)[:2] == [n, n]
print("2. inner product of S terms: at most S factors (1 + delta) on each term")

# 3. The count recurrence.  An element of P x for the edge above a child
#    carries the child's count plus S.  The node multiplies two such elements
#    (one rounding) and rescales them (at most two roundings: a reciprocal
#    and a product; one for a division; none for a power of two).  So
#    c <= c_l + c_r + 2S + 3, and by induction c <= (2S + 3) (internal nodes
#    of the subtree).
c = ((2 * S + 3) * a) + ((2 * S + 3) * b) + 2 * S + 3
assert sp.expand(c - (2 * S + 3) * (a + b + 1)) == 0
print("3. count recurrence: c <= (2S + 3) * (internal nodes in the subtree)")

# 4. The site likelihood sum_s pi_s root_s.  The root's children give two
#    elements of count at most c + S each and their product one more, which
#    the root's share of (2S + 3) covers.  The inner product with pi adds S,
#    and a float32 copy of the frequencies adds one rounding per term
#    relative to the float64 model frequencies.  Every term is nonnegative,
#    so the factors bound the relative error of the sum:
#    L^ = L (1 + theta_K) with K = N (2S + 3) + S + 1.
N = sp.symbols("N", positive=True)
K = N * (2 * S + 3) + S + 1
assert sp.expand(K.subs(N, 1).subs(S, 4)) == 16
print("4. K = N (2S + 3) + S + 1; for one internal node and four states, K = 16")

# 5. For |theta| <= g < 1, |log(1 + theta)| <= -log(1 - g): log(1 + theta) is
#    increasing, so it lies in [log(1 - g), log(1 + g)], and
#    log(1 + g) <= -log(1 - g) because (1 + g)(1 - g) = 1 - g^2 <= 1.
assert sp.expand((1 + g) * (1 - g)) == 1 - g**2
# -log(1 - g) - log(1 + g) = -log(1 - g^2), which is at least zero for 0 < g < 1.
margin = sp.logcombine(-sp.log(1 - g) - sp.log(1 + g), force=True)
assert sp.simplify(sp.exp(-margin) - (1 - g**2)) == 0
print("5. |log(1 + theta)| <= -log(1 - g) for |theta| <= g < 1")

# 6. The float64 part.  The engine adds at most N + 2 float64 logs (one per
#    rescaled node, the log of the site likelihood and the exponent term).
#    Each log is at most a few unit roundoffs above zero, because every
#    partial element is at most 1 up to rounding, so the sum of their absolute
#    values is at most |l^| + 1 <= M + 1.  By (3.5) with the logs as terms,
#    the float64 error is at most gamma_(N+2)(v) (M + 1).
bound = -sp.log(1 - gamma(K, u)) + gamma(N + 2, v) * (M + 1)
print("6. |l^ - l| <=", bound)

# 7. First-order size, for reading the bound: about K u + (N + 2) v (M + 1).
first_order = sp.series(bound.subs(v, 0), u, 0, 2).removeO()
assert sp.simplify(first_order - K * u) == 0
print("7. to first order in u, the float32 part is K u =", sp.expand(K * u))
