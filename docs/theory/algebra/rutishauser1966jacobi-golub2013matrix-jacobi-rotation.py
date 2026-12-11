"""Verify the Jacobi rotation of the shared eigensolver of the substitution
model.

The rotation
------------
For a symmetric A and a pivot (p, q) with a_pq != 0, the rotation
J(p, q, theta) holds J_pp = J_qq = c, J_pq = s, J_qp = -s, and B = J^T A J.
The parameters are

    tau = (a_qq - a_pp) / (2 a_pq),
    t = sign(tau) / (|tau| + sqrt(1 + tau^2)),   (sign(0) = +1)
    c = 1 / sqrt(1 + t^2),  s = t c,  tau_R = s / (1 + c),

and the updates are

    b_pp = a_pp - t a_pq,  b_qq = a_qq + t a_pq,  b_pq = b_qp = 0,
    b_pj = a_pj - s (a_qj + tau_R a_pj),  b_qj = a_qj + s (a_pj - tau_R a_qj)

for j other than p and q, and the same two forms for the columns p and q of
the eigenvector matrix.  This is Rutishauser's procedure (p. 4; p. 6) and
Golub and Van Loan's Algorithm 8.5.1 (p. 478).

Result
------
1. t is the root of smaller modulus of t^2 + 2 tau t - 1 = 0, and |t| <= 1,
   so the rotation angle satisfies |theta| <= pi/4.
2. Rutishauser's form of t equals Golub and Van Loan's two-branch form, and
   in IEEE arithmetic the two compute the same bits, because the branch
   tau < 0 differs only by an exact negation.
3. c^2 + s^2 = 1, and the rotation annihilates b_pq.
4. The forms of b_pp and b_qq equal the direct forms of J^T A J.
5. The tau_R forms of the other entries equal the direct forms
   c a_pj - s a_qj and s a_pj + c a_qj.
6. off(B)^2 = off(A)^2 - 2 a_pq^2 (Golub and Van Loan (8.5.2)), so every
   rotation with a_pq != 0 reduces the off-diagonal norm.

Every operation of the rotation is an addition, subtraction, multiplication,
division, absolute value or square root, which IEEE 754 and ECMA-262 fix to
round to nearest, ties to even.  The script holds no measured number.

Ref: rutishauser1966jacobi (pp. 4-6); golub2013matrix (Section 8.5.1,
eq. (8.5.2); Section 8.5.2, Algorithm 8.5.1); ecma2026 (Sections 6.1.6.1 and
21.3.2.33).
Implemented in hifuku.substitution (the shared eigensolver) and
docs/app/model.js.
"""
import sympy as sp

tau = sp.symbols("tau", real=True)
a_pp, a_pq = sp.symbols("a_pp a_pq", real=True, nonzero=True)
root = sp.sqrt(1 + tau**2)

# 1. The smaller root.  For tau >= 0, t = 1/(tau + root); for tau < 0,
#    t = -1/(-tau + root).  Both solve t^2 + 2 tau t - 1 = 0.  The product of
#    the two roots is -1, so the root of smaller modulus has |t| <= 1.
t_pos = 1 / (tau + root)
t_neg = -1 / (-tau + root)
for t in (t_pos, t_neg):
    assert sp.simplify(t**2 + 2 * tau * t - 1) == 0
other_pos = -tau - root           # the second root, by the sum -2 tau
assert sp.simplify(t_pos * other_pos) == -1
# |t| <= 1: root^2 - 1 = tau^2 >= 0 and root > 0 give root >= 1, so the
# denominator |tau| + root of either branch is at least 1.
assert sp.expand(root**2 - 1) == tau**2
print("1. t solves t^2 + 2 tau t - 1 = 0 on both branches; |t| <= 1")

# 2. Golub and Van Loan write the branch tau < 0 as 1/(tau - root).  It is
#    -1/(|tau| + root) with |tau| = -tau: tau - root = -(-tau + root), and a
#    negation is exact, so the two forms give the same bits.
assert sp.simplify(1 / (tau - root) - t_neg) == 0
print("2. 1/(tau - sqrt(1 + tau^2)) = -1/(|tau| + sqrt(1 + tau^2)) for tau < 0")

# 3-5.  The rotation, with a_qq = a_pp + 2 tau a_pq by the definition of tau.
for t in (t_pos, t_neg):
    a_qq = a_pp + 2 * tau * a_pq
    c = 1 / sp.sqrt(1 + t**2)
    s = t * c
    assert sp.simplify(c**2 + s**2 - 1) == 0
    b_pq = (c**2 - s**2) * a_pq + c * s * (a_pp - a_qq)
    assert sp.simplify(b_pq) == 0
    b_pp_direct = c**2 * a_pp - 2 * c * s * a_pq + s**2 * a_qq
    b_qq_direct = s**2 * a_pp + 2 * c * s * a_pq + c**2 * a_qq
    assert sp.simplify(b_pp_direct - (a_pp - t * a_pq)) == 0
    assert sp.simplify(b_qq_direct - (a_qq + t * a_pq)) == 0
    a_pj, a_qj = sp.symbols("a_pj a_qj", real=True)
    tau_r = s / (1 + c)
    assert sp.simplify((a_pj - s * (a_qj + tau_r * a_pj)) - (c * a_pj - s * a_qj)) == 0
    assert sp.simplify((a_qj + s * (a_pj - tau_r * a_qj)) - (s * a_pj + c * a_qj)) == 0
print("3. c^2 + s^2 = 1 and b_pq = 0")
print("4. b_pp = a_pp - t a_pq and b_qq = a_qq + t a_pq equal the direct forms")
print("5. the tau_R forms equal c a_pj - s a_qj and s a_pj + c a_qj")

# 6. off(B)^2 = off(A)^2 - 2 a_pq^2, checked on a general symmetric 3 x 3
#    matrix with the pivot (1, 2) and a general rotation (c, s) that
#    annihilates b_12.
x = sp.symbols("x0:6", real=True)
A = sp.Matrix([[x[0], x[1], x[2]], [x[1], x[3], x[4]], [x[2], x[4], x[5]]])
cc, ss = sp.symbols("c s", real=True)
J = sp.Matrix([[cc, ss, 0], [-ss, cc, 0], [0, 0, 1]])
B = (J.T * A * J).applyfunc(sp.expand)


def off2(M):
    return sum(M[i, j]**2 for i in range(3) for j in range(3) if i != j)


# With c^2 + s^2 = 1 imposed, off(B)^2 = off(A)^2 - 2 a_12^2 + 2 b_12^2, so
# a rotation that annihilates b_12 gives (8.5.2).
diff = sp.expand(off2(B) - off2(A) + 2 * x[1]**2 - 2 * B[0, 1]**2)
diff = sp.expand(diff.subs(ss**2, 1 - cc**2))
assert sp.simplify(diff) == 0
print("6. off(B)^2 = off(A)^2 - 2 a_pq^2 + 2 b_pq^2, so off(A)^2 - 2 a_pq^2 at b_pq = 0")
