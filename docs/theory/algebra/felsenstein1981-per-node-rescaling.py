"""Verify that per-node rescaling leaves the site log-likelihood unchanged.

Felsenstein's pruning recursion (felsenstein1981pruning, Eq. 4) gives the partial
likelihood of node k from its two children i and j,

    L_k(x) = [ sum_y P_xy(v_i) L_i(y) ] [ sum_y P_xy(v_j) L_j(y) ],

and the site likelihood from the root partials (Eq. 5),

    L = sum_x pi_x L_root(x).

Hifuku divides the partials of each internal node by a positive factor M_k (the
maximum over states, in the code) and adds log M_k to an accumulator.  The
claim is

    log L = log( sum_x pi_x L*_root(x) ) + sum_k log M_k,

where L* are the rescaled partials.  The argument runs:

1. The recursion is linear in the partial vector of each child, so dividing a
   child's partials by M divides the parent's partials by M.
2. Rescaling at a node therefore divides every partial above it, and the root
   partials, by the product of the factors below and at the root.
3. The root sum is linear in the root partials, so the rescaled site likelihood
   is L divided by that product, and the logarithm gives the claim.
4. The factor need not be the maximum: the identity holds for every positive
   M_k, so a node that is not rescaled (M_k = 1, as when the maximum is at or
   below the floor) is covered too.

No measured number enters.  The transition probabilities, tip partials,
frequencies and factors are free symbols.  The tree is (((a, b) k1, c) k2, d)
with two states, which is enough to show a factor passing through two levels.

Ref: felsenstein1981pruning (Eq. 4, the pruning recursion; Eq. 5, the root sum).
Implemented in pruning.log_likelihood and gpu_pruning.log_likelihood_gpu.
"""
import sympy as sp

S = 2   # states


def _check(name, expr):
    simplified = sp.simplify(expr)
    ok = (simplified.is_zero_matrix if isinstance(simplified, sp.MatrixBase)
          else simplified == 0)
    assert ok, f"{name}: expected 0, got {simplified}"
    print(f"  PASS  {name}")


def transition(name):
    return sp.Matrix(S, S, lambda x, y: sp.Symbol(f"{name}_{x}{y}", positive=True))


def tip(name):
    return sp.Matrix(S, 1, lambda x, _: sp.Symbol(f"{name}_{x}", nonnegative=True))


def combine(P_i, L_i, P_j, L_j):
    """Eq. 4: the element-wise product of the two children's contributions."""
    return (P_i * L_i).multiply_elementwise(P_j * L_j)


La, Lb, Lc, Ld = tip("a"), tip("b"), tip("c"), tip("d")
Pa, Pb, Pc, Pd, P1, P2 = (transition(n) for n in ("Pa", "Pb", "Pc", "Pd", "P1", "P2"))
pi = sp.Matrix(S, 1, lambda x, _: sp.Symbol(f"pi_{x}", positive=True))
M1, M2, Mr = sp.symbols("M1 M2 Mr", positive=True)

# ---------------------------------------------------------------------------
# 1. The recursion is linear in each child's partials.
print("1. dividing a child's partials by M divides the parent's by M")
_check("combine(L_i / M) == combine(L_i) / M",
       combine(Pa, La / M1, Pb, Lb) - combine(Pa, La, Pb, Lb) / M1)

# ---------------------------------------------------------------------------
# 2. The plain recursion and the rescaled one, over the whole tree.
print("2. the root partials carry the product of the factors")
L_k1 = combine(Pa, La, Pb, Lb)
L_k2 = combine(P1, L_k1, Pc, Lc)
L_root = combine(P2, L_k2, Pd, Ld)

R_k1 = L_k1 / M1                              # rescaled at k1
R_k2 = combine(P1, R_k1, Pc, Lc) / M2         # built from the rescaled k1, then rescaled
R_root = combine(P2, R_k2, Pd, Ld) / Mr       # the same at the root
_check("L*_root == L_root / (M1 M2 Mr)", R_root - L_root / (M1 * M2 * Mr))

# ---------------------------------------------------------------------------
# 3. The site log-likelihood.
print("3. log L == log(sum pi L*_root) + sum log M")
L_site = (pi.T * L_root)[0]
L_star = (pi.T * R_root)[0]
_check("sum pi L*_root == L / (M1 M2 Mr)", L_star - L_site / (M1 * M2 * Mr))
_check("log L == log(sum pi L*_root) + log M1 + log M2 + log Mr",
       sp.expand_log(sp.log(L_star) + sp.log(M1) + sp.log(M2) + sp.log(Mr)
                     - sp.log(L_site), force=True))

# ---------------------------------------------------------------------------
# 4. A node left unscaled is the case M = 1.
print("4. a node that is not rescaled contributes log 1 = 0")
_check("M2 = 1 gives the rescaling at k1 and the root alone",
       R_root.subs(M2, 1) - L_root / (M1 * Mr))

print("\nAll checks passed.")
