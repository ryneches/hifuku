"""The expected quartet distance between two trees of unrelated topology.

The quality score of the quartet metric compares the squared distance d^2 of
two trees with its expected value when their topologies are unrelated.  This
script derives that expectation as far as the theory fixes it, and names the
part it does not fix.

Notation as in endres2003metric-lin1991divergence-quartet-jsd.py.  Tree i gives
quartet q the distribution pi(x, tau): f(x) on its type tau and (1 - f(x))/2
on each other type, f(x) = 1 - (2/3) exp(-x), with the tree-scaled length

    x_q = k c_q / s,   s = (1/N) sum_{q in Q} (c_q + p_q),

with c_q the central length, p_q the pendant length and k the scale constant
of the framework (endres2003metric-tavare1986-quartet-scale-and-rate.py),
on a fixed sample Q of N quartets.  J(P, P') is the Jensen-Shannon divergence
in bits (lin1991divergence Eq. 4.1 with weights 1/2; logarithm base 2
throughout that paper).  d^2 = (1/N) sum_q J_q.

"Unrelated topologies" is modeled as a uniform random relabeling sigma of the
taxa of the second tree.  This is the label-permuted null of the study.

This script derives:

  1. Under a uniform relabeling, the type that the second tree gives quartet q,
     read in the labels of q, is uniform on the three types and independent of
     the central length that the second tree gives q.  The relabeled quartet
     sigma(q) is uniform over all C(m, 4) quartets of the taxa.
  2. The per-quartet baseline.  For fixed scaled lengths x1, x2 of the two
     trees, the expected J_q over the type is
         B(x1, x2) = (J_same + 2 J_diff) / 3,
     an elementary function of exp(-x1) and exp(-x2).  B(0, 0) = 0,
     B(x, 0) = J(pi(x), uniform), and B -> 2/3 when both lengths grow.
  3. B is non-decreasing in each argument.  The proof uses two facts: a
     distribution of a shorter quartet is a mixture of the distributions of a
     longer quartet over the three types, and J is jointly convex.  So
     0 <= B <= 2/3 for all lengths.
  4. The expected d^2 under the null is the mean of B over the pairs of scaled
     lengths that the relabeling produces, and lies in [0, 2/3].  Each tree's
     scaled lengths have mean k cbar / s over the sample, with cbar the mean
     central length, a value that depends on the tree.  Even a fixed mean mu
     does not fix the baseline: it goes to 0 for a length law that puts
     almost every quartet at zero length, and it is B(mu, mu) when every
     central length is equal.  It depends on the shape of the two length
     distributions, and the theory does not fix it.

What is not closed form, and is therefore declared:

  - The expected d^2 depends on the distributions of central lengths of the
    two trees.  No closed form exists for a general pair of distributions.
  - The exact null couples the quartets of the sample, because the relabeled
    tree's s is a mean over the relabeled sample.  The plug-in form below
    replaces that s by the mean total quartet length over all quartets of
    the second tree, and replaces the distribution over all quartets by the
    distribution over the sample.  Both replacements are exact when the
    sample is every quartet, and approximations otherwise.  The first enters
    at first order in the deviation of the sample mean
    (lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py
    section 5).  Their sizes for a proper sample are not derived here.
  - The rate term (1 - rho) d^2 + rho H^2 has no topology baseline.  A
    relabeling does not change the expected mean quartet length of a tree, so
    the label-permuted null does not move H^2.  Whether the quality score uses
    the shape term only is a choice, not a result.

In the plug-in form the baseline is a double mean of the closed-form kernel B
over the two trees' scaled lengths on the sample:

    E0 = (1/N^2) sum_{q in Q} sum_{q' in Q} B(x1_q, x2_q').

This needs no permutation runs.  Whether it agrees with a label-permuted null
on study data is a measurement, not part of this derivation.

Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence; Eq. 3.13 and
     3.14, L <= 2 and L = 2 H((p1 + p2)/2) - H(p1) - H(p2), so the divergence
     with weights 1/2 is at most 1 bit).
Ref: endres2003metric (Eq. 1, D^2 = 2 JSD; Eq. 7, the chi-square limit).
Ref: estabrook1985comparison (the three branching types of a quartet, p. 196).
"""
import itertools
from math import comb

import mpmath as mp
import sympy as sp

LN2 = sp.log(2)
X_STAR = sp.Float("1.7737363239205020", 30)


def f(v):
    return 1 - sp.Rational(2, 3) * sp.exp(-v)


def dist(v, tau):
    """The distribution of one quartet: f on type tau, the rest split evenly."""
    return [f(v) if k == tau else (1 - f(v)) / 2 for k in range(3)]


def h_bits(p):
    """Shannon entropy in bits, for entries known to be positive."""
    return -sum(pk * sp.log(pk) for pk in p) / LN2


def jsd(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return h_bits(m) - (h_bits(p) + h_bits(q)) / 2


UNIFORM = [sp.Rational(1, 3)] * 3

# ---------------------------------------------------------------------------
# 1. A uniform relabeling gives a uniform type.
#
# Quartet q = {a, b, c, d}.  The second tree restricted to the image set
# sigma(q) asserts one of the three pairings of the image labels.  Read back in
# the labels of q through sigma^-1, it is a pairing of {a, b, c, d}.  For a
# uniform sigma, the bijection from q onto its image is uniform over all 24,
# whatever the image set is.  The 24 bijections map a fixed pairing onto each of
# the three pairings 8 times.

LABELS = "abcd"


def pairing_of(pair):
    """The pairing of {a, b, c, d} that puts ``pair`` together."""
    rest = frozenset(LABELS) - frozenset(pair)
    return frozenset((frozenset(pair), rest))


PAIRINGS = [pairing_of("ab"), pairing_of("ac"), pairing_of("ad")]
counts = {p: 0 for p in PAIRINGS}
for perm in itertools.permutations(LABELS):
    sigma_inv = dict(zip(LABELS, perm))
    image = frozenset(frozenset(sigma_inv[t] for t in side)
                      for side in PAIRINGS[0])
    counts[image] += 1
assert all(v == 8 for v in counts.values())

# On m = 6 taxa, enumerate every relabeling.  For any assignment of a pairing
# to each 4-subset (the second tree), each image set is hit 4! 2! = 48 times,
# and each read-back type 16 times.  The image set fixes the central length,
# so the type is independent of it.
m6 = 6
q0 = (0, 1, 2, 3)
subsets = list(itertools.combinations(range(m6), 4))
tree2 = {s: k % 3 for k, s in enumerate(subsets)}       # an arbitrary second tree
hits = {}
for perm in itertools.permutations(range(m6)):
    image = tuple(sorted(perm[i] for i in q0))
    # The tree pairs image[0] with image[1 + k].  Pull both sides of the
    # pairing back to positions of q0, and read the type as the partner of
    # position 0, minus one.
    k_img = tree2[image]
    pre = {perm[i]: i for i in q0}
    side = {pre[image[0]], pre[image[1 + k_img]]}
    if 0 not in side:
        side = set(q0) - side
    read_type = (side - {0}).pop() - 1
    hits[(image, read_type)] = hits.get((image, read_type), 0) + 1
assert len(hits) == len(subsets) * 3
assert all(v == 16 for v in hits.values())
assert sum(hits.values()) == sp.factorial(m6)
assert all(sum(hits[(s, t)] for t in range(3)) == 48 for s in subsets)
assert comb(m6, 4) * 48 == sp.factorial(m6)
print("1. a uniform relabeling: the image quartet is uniform over all C(m,4) "
      "quartets, and the read-back type is uniform on 3 types for every image "
      "(8 of 24 bijections each; 16 of 720 relabelings each at m = 6)  [OK]")

# ---------------------------------------------------------------------------
# 2. The per-quartet baseline.

x1, x2 = sp.symbols("x1 x2", nonnegative=True)
J_same = jsd(dist(x1, 0), dist(x2, 0))
J_diff = jsd(dist(x1, 0), dist(x2, 1))
J_third = jsd(dist(x1, 0), dist(x2, 2))
# Types 1 and 2 are exchanged by the swap of components 1 and 2, which fixes
# pi(x1, 0).
assert sp.simplify(sp.expand_log(J_diff - J_third, force=True)) == 0
B = (J_same + 2 * J_diff) / 3


def B_num(v1, v2):
    """B in bits at mpmath precision, from the definition."""
    def d(v, tau):
        e = mp.e ** (-v)
        return [1 - 2 * e / 3 if k == tau else e / 3 for k in range(3)]

    def h(p):
        return -sum(t * mp.log(t, 2) for t in p if t > 0)

    def j(p, q):
        return h([(a + b) / 2 for a, b in zip(p, q)]) - (h(p) + h(q)) / 2

    p = d(v1, 0)
    return (j(p, d(v2, 0)) + j(p, d(v2, 1)) + j(p, d(v2, 2))) / 3


mp.mp.dps = 40
assert sp.simplify(B.subs({x1: 0, x2: 0})) == 0
assert sp.simplify(sp.expand_log(B.subs(x2, 0) - jsd(dist(x1, 0), UNIFORM),
                                 force=True)) == 0
# B is symmetric: the mean over t of J(pi(x1,0), pi(x2,t)) equals the mean
# over t of J(pi(x2,0), pi(x1,t)), because J is symmetric and a common
# permutation of the types leaves it unchanged.  A check at mpmath precision:
for a, b in ((0.3, 2.0), (1.0, 5.0), (0.01, 0.7)):
    assert abs(B_num(mp.mpf(a), mp.mpf(b)) - B_num(mp.mpf(b), mp.mpf(a))) < mp.mpf(10) ** -30
big = sp.Symbol("big", positive=True)
B_diag_inf = sp.limit(B.subs({x1: big, x2: big}), big, sp.oo)
assert sp.simplify(B_diag_inf - sp.Rational(2, 3)) == 0
kappa = sp.log(3) / (2 * LN2) - sp.Rational(1, 3)
B_edge_inf = sp.limit(B.subs(x1, 0).subs(x2, big), big, sp.oo)
assert sp.simplify(B_edge_inf - kappa) == 0
# A check of the symbolic B against the definition at mpmath precision.
for a, b in ((0.25, 3.0), (2.0, 2.0), (7.0, 0.1), (0.0, 1.5)):
    sym = B.subs({x1: sp.Float(str(a), 40), x2: sp.Float(str(b), 40)}).evalf(35)
    assert abs(mp.mpf(str(sym)) - B_num(mp.mpf(str(a)), mp.mpf(str(b)))) < mp.mpf(10) ** -30
print("2. B(x1, x2) = (J_same + 2 J_diff)/3; B(0,0) = 0; B(x,0) = J(pi(x), "
      f"uniform); B(0, oo) = kappa = {float(kappa):.6f}; B(oo, oo) = 2/3  [OK]")

# Near the star, endres2003metric Eq. 7 gives J ~ chi^2 / (8 ln 2).  Averaged
# over the type, (x1 - x2)^2 for the same type and x1^2 + x2^2 + x1 x2 for each
# other type (endres2003metric-lin1991divergence-quartet-jsd.py section 4)
# average to x1^2 + x2^2.  So B is convex near (0, 0).
p1s, p2s = sp.symbols("p1 p2", positive=True)
near = (sp.Rational(1, 3) * (p1s - p2s) ** 2
        + sp.Rational(2, 3) * (p1s ** 2 + p2s ** 2 + p1s * p2s))
assert sp.expand(near - (p1s ** 2 + p2s ** 2)) == 0
for a, b in ((1, 2), (3, 1), (2, 2)):
    val = B_num(mp.mpf(a) / 10 ** 4, mp.mpf(b) / 10 ** 4)
    lead = (mp.mpf(a) ** 2 + b ** 2) / 10 ** 8 / (4 * mp.log(2))
    assert abs(val / lead - 1) < mp.mpf(10) ** -3
print("   near the star B ~ (x1^2 + x2^2) / (4 ln 2): convex there, and bounded "
      "by 2/3 far out, so B is neither convex nor concave  [OK]")

# ---------------------------------------------------------------------------
# 3. B is non-decreasing in each argument.
#
# (a) Mixture.  For 0 <= x' <= x, with alpha = (1 - e^-x') / (1 - e^-x) in
#     [0, 1],
#         pi(x', tau) = alpha pi(x, tau) + (1 - alpha) uniform,
#     and the uniform distribution is the mean of pi(x, s) over the types s.

xs, xl = sp.symbols("x_s x_l", positive=True)      # x_s <= x_l
alpha = (1 - sp.exp(-xs)) / (1 - sp.exp(-xl))
for tau in range(3):
    mix = [alpha * a + (1 - alpha) * u for a, u in zip(dist(xl, tau), UNIFORM)]
    assert all(sp.simplify(a - b) == 0 for a, b in zip(mix, dist(xs, tau)))
mean_over_types = [sum(dist(xl, s)[k] for s in range(3)) / 3 for k in range(3)]
assert all(sp.simplify(a - b) == 0 for a, b in zip(mean_over_types, UNIFORM))
# alpha lies in [0, 1] when x_s <= x_l, because 1 - e^-x is increasing.
assert sp.diff(1 - sp.exp(-xs), xs) == sp.exp(-xs)
print("3a. pi(x', tau) = alpha pi(x, tau) + (1 - alpha) mean_s pi(x, s), "
      "alpha = (1 - e^-x')/(1 - e^-x) in [0, 1] for x' <= x  [OK]")

# (b) Joint convexity.  In nats, J = sum_k l(p_k, q_k) with
#     l(p, q) = (p ln p + q ln q)/2 - m ln m,  m = (p + q)/2.
#     Its Hessian has non-negative diagonal and zero determinant, so it is
#     positive semi-definite on p, q > 0.  A sum of jointly convex terms is
#     jointly convex, and so is its restriction to the probability simplex.

p, q = sp.symbols("p q", positive=True)
mm = (p + q) / 2
ell = (p * sp.log(p) + q * sp.log(q)) / 2 - mm * sp.log(mm)
Hm = sp.hessian(ell, (p, q))
assert sp.simplify(Hm[0, 0] - q / (2 * p * (p + q))) == 0
assert sp.simplify(Hm[1, 1] - p / (2 * q * (p + q))) == 0
assert sp.simplify(Hm.det()) == 0
print("3b. l(p, q) has Hessian diag (q/(2p(p+q)), p/(2q(p+q))), determinant 0: "
      "J is jointly convex  [OK]")

# (c) The step.  Write J_t = J(pi(x1, 0), pi(x2, t)).  By (a) and convexity in
#     the second argument, for x2' <= x2,
#         J(pi(x1,0), pi(x2',t)) <= alpha J_t + (1 - alpha) (1/3) sum_s J_s.
#     The mean over t of the right side is B(x1, x2).

Js = sp.symbols("J0:3", nonnegative=True)
al = sp.Symbol("alpha", nonnegative=True)
Bsym = sum(Js) / 3
rhs = sum(al * Js[t] + (1 - al) * Bsym for t in range(3)) / 3
assert sp.simplify(rhs - Bsym) == 0
# A transcription check: B on a grid of exact arguments rises in each one.
grid = [mp.mpf(k) / 4 for k in range(0, 25)]
for a in grid[::4]:
    row = [B_num(a, b) for b in grid]
    assert all(r1 <= r2 + mp.mpf(10) ** -35 for r1, r2 in zip(row, row[1:]))
print("3c. B(x1, x2') <= alpha B(x1, x2) + (1 - alpha) B(x1, x2) = B(x1, x2): "
      "B is non-decreasing in each argument, so 0 <= B <= 2/3  [OK]")

# ---------------------------------------------------------------------------
# 4. The expected d^2 under the null.
#
# By 1, E[J_q] = E[B(x1_q, x2_sigma(q))] with sigma(q) uniform over all
# quartets, so E[d^2] = (1/N) sum_q E[B(x1_q, x2_sigma(q))].  Every term lies
# in [0, 2/3] by 3, so 0 <= E[d^2] <= 2/3 holds exactly, before any
# approximation.  In the long-length limit with both trees resolved, d^2 is the
# share of quartets of different type (jsd script section 2), and its expected
# value under the null is 2/3, which is B(oo, oo).
#
# The mean of the scaled lengths over the sample is k cbar / s, for every tree
# with s > 0, which depends on the tree through cbar / s.
cq = sp.symbols("c0:5", positive=True)
pq = sp.symbols("p0:5", positive=True)
k_sym = sp.Symbol("k", positive=True)
cb = sum(cq) / len(cq)
s_mean = sum(c + p for c, p in zip(cq, pq)) / len(cq)
assert sp.simplify(sum(k_sym * c / s_mean for c in cq) / len(cq)
                   - k_sym * cb / s_mean) == 0
print("4. 0 <= E[d^2] <= 2/3 exactly; the scaled lengths of each tree have "
      "sample mean k cbar / s  [OK]")

# A fixed mean mu does not fix the baseline.  A tree whose sample has a share
# 1 - e of quartets at x = 0 and a share e at mu/e has mean mu.  Two such trees
# have, in the plug-in form,
#     E0 = 2 e (1 - e) B(0, mu/e) + e^2 B(mu/e, mu/e) <= 2 e kappa + e^2 (2/3),
# which goes to 0 with e.  Trees with every central length equal have E0 =
# B(mu, mu).  So a mean constraint does not fix the baseline.  The check
# below takes mu = x* as an example value.
e_ = sp.Symbol("e", positive=True)
bound = 2 * e_ * kappa + e_ ** 2 * sp.Rational(2, 3)
assert sp.limit(bound, e_, 0) == 0
kappa_mp = mp.log(3, 2) / 2 - mp.mpf(1) / 3
for ev in (mp.mpf(1) / 10, mp.mpf(1) / 100):
    xe = mp.mpf(str(X_STAR)) / ev
    e0 = 2 * ev * (1 - ev) * B_num(0, xe) + ev ** 2 * B_num(xe, xe)
    # At e = 1/100, B(0, mu/e) equals kappa to working precision.
    assert e0 <= 2 * ev * kappa_mp + ev ** 2 * 2 / 3 + mp.mpf(10) ** -35
B_star = B_num(mp.mpf(str(X_STAR)), mp.mpf(str(X_STAR)))
assert 0 < B_star < mp.mpf(2) / 3
print(f"   the two-point length law with share e gives E0 <= 2 e kappa + "
      f"(2/3) e^2 -> 0; equal lengths give B(mu, mu) = {float(B_star):.6f} "
      f"at mu = x*; "
      "the baseline is not fixed by the mean  [OK]")

# The plug-in form.  With the relabeled tree's s replaced by its mean over
# all quartets, and the distribution of the second tree's lengths over all
# quartets replaced by their distribution over the sample, E[B(x1_q, x2_sigma(q))]
# becomes the mean of B(x1_q, x2_q') over q' in Q.
#
# When the sample is every quartet, both replacements are exact: a relabeling
# maps the set of all quartets onto itself, so the relabeled tree's s is
# unchanged, and by 1 each sigma(q) is uniform over that set.  A check on
# m = 6 taxa, with arbitrary scaled lengths for the second tree, against the
# mean over all 720 relabelings:
x1_by_q = {s: mp.mpf(1 + (3 * k) % 7) / 3 for k, s in enumerate(subsets)}
x2_by_q = {s: mp.mpf(1 + (5 * k) % 11) / 4 for k, s in enumerate(subsets)}
Bcache = {(s, t): B_num(x1_by_q[s], x2_by_q[t]) for s in subsets for t in subsets}
double_mean = sum(Bcache.values()) / len(subsets) ** 2
relabel_mean = mp.mpf(0)
for perm in itertools.permutations(range(m6)):
    relabel_mean += sum(Bcache[(s, tuple(sorted(perm[i] for i in s)))]
                        for s in subsets) / len(subsets)
relabel_mean /= sp.factorial(m6)
assert abs(double_mean - relabel_mean) < mp.mpf(10) ** -30
print("   plug-in form: E0 = (1/N^2) sum_q sum_q' B(x1_q, x2_q'); exact when "
      "the sample is every quartet (checked against all 720 relabelings at "
      "m = 6)  [OK]")
