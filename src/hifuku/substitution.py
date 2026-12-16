"""
Substitution models: rate matrix, eigendecomposition, transition probability.

DNA models (4-state): JC69, GTR.
Amino-acid models (20-state): LG, WAG, JTT.

State order:
  DNA: A=0, C=1, G=2, T=3 (4-bit encoding bit positions from alignment.py).
  AA: A=0,R=1,N=2,D=3,C=4,Q=5,E=6,G=7,H=8,I=9,L=10,K=11,M=12,F=13,
         P=14,S=15,T=16,W=17,Y=18,V=19 (matches alignment._AA_ORDER).

The standard phylogenetics normalization is applied: the mean substitution rate
under the stationary distribution is set to 1.0, so branch lengths are in
expected substitutions per site.

Eigendecomposition of reversible (time-reversible) rate matrix Q via the
symmetric intermediate S = D_sqrt Q D_inv_sqrt (where D = diag(π)).
P(t) = D_inv_sqrt @ U @ diag(exp(λt)) @ U.T @ D_sqrt

S is built and its eigensystem computed by fixed sequences of binary64
operations that the browser repeats, so both hold the same model: the
construction of _symmetric_matrix and the cyclic Jacobi method of
jacobi_eigh.

- Ref: rutishauser1966jacobi (the Jacobi method).
- Ref: felsenstein1981pruning (transition probability via matrix exponentiation).
- Ref: tavare1986gtr (GTR rate matrix parameterization).
- Concept from: torchtree 0faf715, torchtree/evolution/substitution_model/
  abstract.py, SymmetricSubstitutionModel.p_t and AbstractSubstitutionModel.norm.
  The concepts are the computation of P(t) through the symmetrized matrix
  sqrt(pi) Q sqrt(pi)^-1 and a symmetric eigensolver, the normalization of Q by
  the mean rate -sum_i pi_i Q_ii, and the method name p_t.  The implementation
  here is Hifuku's own.
- Ref: le2008lg (LG amino-acid model).
- Ref: whelan2001wag (WAG amino-acid model).
- Ref: jones1992jtt (JTT amino-acid model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hifuku.constants import JACOBI_MAX_SWEEPS as _JACOBI_MAX_SWEEPS

# DNA state order: A=0, C=1, G=2, T=3 (bit positions in 4-bit encoding)
# (concept from libpll-2 9be0d0a, src/maps.c, pll_map_nt; see alignment.py)
_N_DNA: int = 4

# GTR exchangeability index for each unordered pair {i,j}, 0-based.
# Order: AC=0, AG=1, AT=2, CG=3, CT=4, GT=5
# (upper-triangle reading order for states A<C<G<T, the order in which
# _symmetric_matrix reads the rates; a test builds Q directly with it)
_GTR_RATE_IDX: dict[tuple[int, int], int] = {
    (0, 1): 0, (1, 0): 0,
    (0, 2): 1, (2, 0): 1,
    (0, 3): 2, (3, 0): 2,
    (1, 2): 3, (2, 1): 3,
    (1, 3): 4, (3, 1): 4,
    (2, 3): 5, (3, 2): 5,
}


@dataclass
class EigenDecomp:
    """
    Cached eigendecomposition of a reversible CTMC rate matrix.

    Attributes
    ----------
    n_states : int
        Number of character states (4 for DNA).
    freqs : np.ndarray
        float64, shape (n_states,). Stationary frequencies.
    sqrt_pi : np.ndarray
        float64, shape (n_states,). Element-wise ``sqrt(freqs)``.
    inv_sqrt_pi : np.ndarray
        float64, shape (n_states,). Element-wise ``1 / sqrt(freqs)``.
    eigvals : np.ndarray
        float64, shape (n_states,). Eigenvalues of the symmetrised matrix S,
        in ascending order.
    U : np.ndarray
        float64, shape (n_states, n_states). Eigenvectors of S (columns),
        orthonormal to within the rounding that
        :func:`hifuku.precision.model_transition_error` measures; used in the
        P(t) computation.
    S : np.ndarray
        float64, shape (n_states, n_states). The symmetric matrix
        D^(1/2) Q D^(-1/2) the eigensystem was computed from.
    exchangeabilities : np.ndarray
        float64, shape (n_states (n_states - 1) / 2,). The exchangeabilities
        r_ij, i < j, in row order, as the model was given them.
    given_freqs : np.ndarray
        float64, shape (n_states,). The frequencies as the model was given
        them, before normalization.
    """

    n_states: int           # 4 for DNA, 20 for protein
    freqs: np.ndarray       # shape (n_states,)
    sqrt_pi: np.ndarray     # shape (n_states,)
    inv_sqrt_pi: np.ndarray # shape (n_states,)
    eigvals: np.ndarray     # shape (n_states,)
    U: np.ndarray           # shape (n_states, n_states)
    S: np.ndarray           # shape (n_states, n_states)
    exchangeabilities: np.ndarray  # shape (n_states (n_states - 1) / 2,)
    given_freqs: np.ndarray        # shape (n_states,)

    def p_t(self, t: float) -> np.ndarray:
        """
        Return the transition probability matrix P(t) as float64 (n_states, n_states).

        P(t)[i,j] = probability of transitioning from state i to state j in time t.
        Rows sum to 1.  P(0) = identity.  Every entry is at least zero.

        Notes
        -----
        - Ref: felsenstein1981pruning (transition matrix via matrix exponentiation).
        - Concept from: torchtree 0faf715, torchtree/evolution/
          substitution_model/abstract.py, SubstitutionModel.p_t (the method
          name and its branch-length argument).
        """
        exp_lt = np.exp(self.eigvals * t)                   # (n_states,)
        M = (self.U * exp_lt) @ self.U.T                    # (n_states, n_states)
        # Ref: tavare1986gtr (P = D_inv_sqrt M D_sqrt)
        P = self.inv_sqrt_pi[:, None] * M * self.sqrt_pi[None, :]
        # The reconstruction builds each entry as a sum of terms of both signs,
        # so an entry whose exact value is zero can round below it.  At t = 0
        # every off-diagonal entry is such a value.  A probability below zero
        # reaches log() through the root reduction and yields NaN, which loses
        # every comparison and so is discarded without a trace.
        return np.maximum(P, 0.0)


# ---------------------------------------------------------------------------
# Internal builder

def _symmetric_matrix(exchangeabilities, freqs) -> tuple:
    """Return ``(pi, sqrt_pi, inv_sqrt_pi, S)`` of a reversible model, as lists.

    ``exchangeabilities`` holds r_ij for i < j in row order, and ``freqs``
    the frequencies, which need not sum to one.  The steps are those of the
    derivation, one rounded binary64 operation each, in this order, so that
    every implementation that follows them gets the same bits:

    1. the sum of the frequencies, from left to right;
    2. pi_i = f_i / sum;
    3. sqrt_pi_i = sqrt(pi_i) and inv_sqrt_pi_i = 1 / sqrt_pi_i;
    4. d_i = the sum over j != i, in increasing j, of r_ij * pi_j;
    5. mu = the sum over i, in increasing i, of pi_i * d_i, the mean rate;
    6. S_ij = S_ji = ((r_ij * sqrt_pi_i) * sqrt_pi_j) / mu for i < j;
    7. S_ii = -(d_i / mu).

    Each sum starts from its first term.  S is the symmetric matrix
    D^(1/2) Q D^(-1/2) of the rate matrix Q, normalized to a mean rate of
    one, with D = diag(pi).

    Derived in
    docs/theory/algebra/higham2002accuracy-tavare1986gtr-model-construction.py.
    Ref: tavare1986gtr (Eq. 2.11; q_ij = r_ij pi_j).
    """
    f = [float(x) for x in freqs]
    n = len(f)
    r = [float(x) for x in exchangeabilities]
    if len(r) != n * (n - 1) // 2:
        raise ValueError(f"{n} states need {n * (n - 1) // 2} exchangeabilities, "
                         f"and {len(r)} were given")
    if not all(x > 0.0 for x in f) or not all(x > 0.0 for x in r):
        raise ValueError("every frequency and every exchangeability must be positive")
    rate = [[0.0] * n for _ in range(n)]
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            rate[i][j] = rate[j][i] = r[k]
            k += 1
    total = f[0]
    for x in f[1:]:
        total = total + x
    pi = [x / total for x in f]
    sqrt_pi = [math.sqrt(p) for p in pi]
    inv_sqrt_pi = [1.0 / q for q in sqrt_pi]
    d = []
    for i in range(n):
        acc = None
        for j in range(n):
            if j != i:
                term = rate[i][j] * pi[j]
                acc = term if acc is None else acc + term
        d.append(acc)
    mu = pi[0] * d[0]
    for i in range(1, n):
        mu = mu + pi[i] * d[i]
    S = [[0.0] * n for _ in range(n)]
    for i in range(n):
        S[i][i] = -(d[i] / mu)
        for j in range(i + 1, n):
            S[i][j] = S[j][i] = ((rate[i][j] * sqrt_pi[i]) * sqrt_pi[j]) / mu
    return pi, sqrt_pi, inv_sqrt_pi, S


def jacobi_eigh(S) -> tuple:
    """Return ``(eigvals, U)`` of the symmetric matrix ``S``, as lists.

    The cyclic Jacobi method of Rutishauser (1966), with his rotation, his
    updates that limit rounding error, his thresholds in the first three
    sweeps, his zeroing of a negligible element after the fourth, and his
    termination when every off-diagonal element is exactly zero.  It uses
    only addition, subtraction, multiplication, division, the absolute value
    and the square root, in a fixed order, so every implementation that
    follows it in binary64 with rounding to nearest gets the same bits.
    ``U[i][k]`` is component ``i`` of eigenvector ``k``.  The eigenpairs are
    in ascending order of eigenvalue, and equal eigenvalues in the order of
    their diagonal position.

    Derived in
    docs/theory/algebra/rutishauser1966jacobi-golub2013matrix-jacobi-rotation.py.
    Ref: rutishauser1966jacobi (the procedure jacobi, pp. 3-5);
    golub2013matrix (Section 8.5).

    Raises
    ------
    RuntimeError
        If 50 sweeps leave an off-diagonal element other than zero.
    """
    n = len(S)
    a = [[float(x) for x in row] for row in S]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    d = [a[p][p] for p in range(n)]
    b = list(d)
    z = [0.0] * n

    def rotate(x, y, s, tau):
        return x - s * (y + x * tau), y + s * (x - y * tau)

    for sweep in range(1, _JACOBI_MAX_SWEEPS + 1):
        sm = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                sm = sm + abs(a[p][q])
        if sm == 0.0:
            break
        tresh = 0.2 * sm / (n * n) if sweep < 4 else 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                g = 100.0 * abs(a[p][q])
                if (sweep > 4 and abs(d[p]) + g == abs(d[p])
                        and abs(d[q]) + g == abs(d[q])):
                    a[p][q] = 0.0
                elif abs(a[p][q]) > tresh:
                    h = d[q] - d[p]
                    if abs(h) + g == abs(h):
                        t = a[p][q] / h
                    else:
                        theta = 0.5 * h / a[p][q]
                        t = 1.0 / (abs(theta) + math.sqrt(1.0 + theta * theta))
                        if theta < 0.0:
                            t = -t
                    c = 1.0 / math.sqrt(1.0 + t * t)
                    s = t * c
                    tau = s / (1.0 + c)
                    h = t * a[p][q]
                    z[p] = z[p] - h
                    z[q] = z[q] + h
                    d[p] = d[p] - h
                    d[q] = d[q] + h
                    a[p][q] = 0.0
                    for j in range(p):
                        a[j][p], a[j][q] = rotate(a[j][p], a[j][q], s, tau)
                    for j in range(p + 1, q):
                        a[p][j], a[j][q] = rotate(a[p][j], a[j][q], s, tau)
                    for j in range(q + 1, n):
                        a[p][j], a[q][j] = rotate(a[p][j], a[q][j], s, tau)
                    for j in range(n):
                        v[j][p], v[j][q] = rotate(v[j][p], v[j][q], s, tau)
        for p in range(n):
            b[p] = b[p] + z[p]
            d[p] = b[p]
            z[p] = 0.0
    else:
        if any(a[p][q] != 0.0 for p in range(n - 1) for q in range(p + 1, n)):
            raise RuntimeError(f"the Jacobi method did not converge in "
                               f"{_JACOBI_MAX_SWEEPS} sweeps")
    order = sorted(range(n), key=lambda k: (d[k], k))
    return [d[k] for k in order], [[v[i][k] for k in order] for i in range(n)]


def _build_model(exchangeabilities, freqs) -> EigenDecomp:
    """The eigensystem of a reversible model, from its exchangeabilities r_ij
    (i < j, in row order) and its frequencies.

    Both steps are shared with the browser, operation for operation, so the
    two hold the same model words.  The model's distance from its exact
    eigensystem is bounded by :func:`hifuku.precision.model_transition_error`.

    - Ref: tavare1986gtr (GTR rate matrix parameterization).
    - Concept from: torchtree 0faf715, torchtree/evolution/substitution_model/
      abstract.py, SymmetricSubstitutionModel.p_t (eigendecomposition via
      symmetrization).
    """
    pi, sqrt_pi, inv_sqrt_pi, S = _symmetric_matrix(exchangeabilities, freqs)
    eigvals, U = jacobi_eigh(S)
    return EigenDecomp(
        n_states=len(pi),
        freqs=np.array(pi, dtype=np.float64),
        sqrt_pi=np.array(sqrt_pi, dtype=np.float64),
        inv_sqrt_pi=np.array(inv_sqrt_pi, dtype=np.float64),
        eigvals=np.array(eigvals, dtype=np.float64),
        U=np.array(U, dtype=np.float64),
        S=np.array(S, dtype=np.float64),
        exchangeabilities=np.array(exchangeabilities, dtype=np.float64),
        given_freqs=np.array(freqs, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Public model constructors

def jc69() -> EigenDecomp:
    """
    JC69 rate matrix eigendecomposition.

    Equal stationary frequencies (1/4 each) and equal exchangeabilities.
    Normalised so that the mean substitution rate equals 1.

    Returns
    -------
    EigenDecomp
        Ready to pass to ``log_likelihood`` or ``log_likelihood_gpu``.

    Notes
    -----
    - Ref: felsenstein1981pruning (JC69 as special case of GTR).
    """
    # Equal exchangeabilities and frequencies; normalized, Q_ij = 1/3 and
    # Q_ii = -1.
    return _build_model(np.ones(_N_DNA * (_N_DNA - 1) // 2), np.full(_N_DNA, 0.25))


def gtr(rates: np.ndarray, freqs: np.ndarray) -> EigenDecomp:
    """
    GTR rate matrix eigendecomposition.

    Parameters
    ----------
    rates : float64 (6,) - exchangeability parameters (AC, AG, AT, CG, CT, GT).
            These are symmetric: r_{ij} = r_{ji}.
    freqs : float64 (4,) - stationary base frequencies (A, C, G, T).
            Need not sum exactly to 1; normalized internally.

    Notes
    -----
    - Ref: tavare1986gtr (GTR rate matrix parameterization).
    - Concept from: torchtree 0faf715, torchtree/evolution/substitution_model/
      abstract.py, SymmetricSubstitutionModel.p_t (eigendecomposition via
      symmetrization).
    """
    rates = np.asarray(rates, dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64)

    if rates.shape != (6,):
        raise ValueError(f"rates must have shape (6,), got {rates.shape}")
    if freqs.shape != (4,):
        raise ValueError(f"freqs must have shape (4,), got {freqs.shape}")
    if np.any(rates <= 0):
        raise ValueError("All exchangeability rates must be positive")
    if np.any(freqs <= 0):
        raise ValueError("All stationary frequencies must be positive")

    # The rates are in the row order of the upper triangle of the states
    # A < C < G < T, the order _symmetric_matrix reads.  The mean rate is
    # normalized to one there.
    # Concept from: torchtree 0faf715, abstract.py, AbstractSubstitutionModel.norm
    return _build_model(rates, freqs)


# ---------------------------------------------------------------------------
# Amino-acid substitution models
#
# State order matches alignment._AA_ORDER:
#   A=0,R=1,N=2,D=3,C=4,Q=5,E=6,G=7,H=8,I=9,L=10,K=11,M=12,F=13,
#   P=14,S=15,T=16,W=17,Y=18,V=19

_N_AA: int = 20


def _build_aa_model(upper_tri_flat: np.ndarray, freqs: np.ndarray) -> EigenDecomp:
    """Build EigenDecomp from a 190-entry upper-triangle exchangeability array."""
    if len(upper_tri_flat) != _N_AA * (_N_AA - 1) // 2 or len(freqs) != _N_AA:
        raise ValueError(f"an amino-acid model needs {_N_AA * (_N_AA - 1) // 2} "
                         f"exchangeabilities and {_N_AA} frequencies")
    return _build_model(upper_tri_flat, freqs)


def _paml_lower_to_upper_flat(flat_lower) -> np.ndarray:
    """Convert PAML lower-triangle flat sequence to upper-triangle float64 array."""
    n = _N_AA
    mat = np.zeros((n, n), dtype=np.float64)
    pos = 0
    for i in range(1, n):
        for j in range(i):
            mat[i, j] = mat[j, i] = float(flat_lower[pos])
            pos += 1
    upper = np.empty(n * (n - 1) // 2, dtype=np.float64)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            upper[k] = mat[i, j]
            k += 1
    return upper


# LG exchangeabilities: upper-triangle, row-major
# Source: Le & Gascuel (2008) doi:10.1093/molbev/msn067
_LG_EXCH: tuple = (
    # A→R..A→V (19)
    0.425093, 0.276818, 0.395144, 2.489084, 0.969894, 1.038545, 2.066040,
    0.358858, 0.149830, 0.395337, 0.536518, 1.124035, 0.253701, 1.177651,
    4.727182, 2.139501, 0.180717, 0.218959, 2.547870,
    # R→N..R→V (18)
    0.751878, 0.123954, 0.534551, 2.807908, 0.363970, 0.390192, 2.426601,
    0.126991, 0.301848, 6.326067, 0.484133, 0.052722, 0.332533, 0.858151,
    0.578987, 0.593607, 0.314440, 0.170887,
    # N→D..N→V (17)
    5.076149, 0.528768, 1.695752, 0.541712, 1.437645, 4.509238, 0.191503,
    0.068427, 2.145078, 0.371004, 0.089525, 0.161787, 4.008358, 2.000679,
    0.045376, 0.612025, 0.083688,
    # D→C..D→V (16)
    0.062556, 0.523386, 5.243870, 0.844926, 0.927114, 0.010690, 0.015076,
    0.282959, 0.025548, 0.017416, 0.394456, 1.240275, 0.425860, 0.029890,
    0.135107, 0.037967,
    # C→Q..C→V (15)
    0.084808, 0.003499, 0.569265, 0.640543, 0.320627, 0.594007, 0.013266,
    0.893680, 1.105251, 0.075382, 2.784478, 1.143480, 0.670128, 1.165532,
    1.959291,
    # Q→E..Q→V (14)
    4.128591, 0.267959, 4.813505, 0.072854, 0.582457, 3.234294, 1.672569,
    0.035855, 0.624294, 1.223828, 1.080136, 0.236199, 0.257336, 0.210332,
    # E→G..E→V (13)
    0.348847, 0.423881, 0.044265, 0.069673, 1.807177, 0.173735, 0.018811,
    0.419409, 0.611973, 0.604545, 0.077852, 0.120037, 0.245034,
    # G→H..G→V (12)
    0.311484, 0.008705, 0.044261, 0.296636, 0.139538, 0.089586, 0.196961,
    1.739990, 0.129836, 0.268491, 0.054679, 0.076701,
    # H→I..H→V (11)
    0.108882, 0.366317, 0.697264, 0.442472, 0.682139, 0.508851, 0.990012,
    0.584262, 0.597054, 5.306834, 0.119013,
    # I→L..I→V (10)
    4.145067, 0.159069, 4.273607, 1.112727, 0.078281, 0.064105, 1.033739,
    0.111660, 0.232523, 10.649107,
    # L→K..L→V (9)
    0.137500, 6.312358, 2.592692, 0.249060, 0.182287, 0.302936, 0.619632,
    0.299648, 1.702745,
    # K→M..K→V (8)
    0.656604, 0.023918, 0.390322, 0.748683, 1.136863, 0.049906, 0.131932,
    0.185202,
    # M→F..M→V (7)
    1.798853, 0.099849, 0.346960, 2.020366, 0.696175, 0.481306, 1.898718,
    # F→P..F→V (6)
    0.094464, 0.361819, 0.165001, 2.457121, 7.803902, 0.654683,
    # P→S..P→V (5)
    1.338132, 0.571468, 0.095131, 0.089613, 0.296501,
    # S→T..S→V (4)
    6.472279, 0.248862, 0.400547, 0.098369,
    # T→W..T→V (3)
    0.140825, 0.245841, 2.188158,
    # W→Y..W→V (2)
    3.151815, 0.189510,
    # Y→V (1)
    0.249313,
)  # 190 values

_LG_FREQS: tuple = (
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586,
    0.057337, 0.022355, 0.062157, 0.099081, 0.064600, 0.022951, 0.042302,
    0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
)

# WAG exchangeabilities - upper-triangle, row-major
# Source: Whelan & Goldman (2001) doi:10.1093/oxfordjournals.molbev.a003851
_WAG_EXCH: tuple = (
    # A→R..A→V (19)
    0.551571, 0.509848, 0.738998, 1.027040, 0.908598, 1.582850, 1.416720,
    0.316954, 0.193335, 0.397915, 0.906265, 0.893496, 0.210494, 1.438550,
    3.370790, 2.121110, 0.113133, 0.240735, 2.006010,
    # R→N..R→V (18)
    0.635346, 0.147304, 0.528191, 3.035500, 0.439157, 0.584665, 2.137150,
    0.186979, 0.497671, 5.351420, 0.683162, 0.102711, 0.679489, 1.224190,
    0.554413, 1.163920, 0.381533, 0.251849,
    # N→D..N→V (17)
    5.429420, 0.265256, 1.543640, 0.947198, 1.125560, 3.956290, 0.554236,
    0.131528, 3.012010, 0.198221, 0.0961621, 0.195081, 3.974230, 2.030060,
    0.0719167, 1.086000, 0.196246,
    # D→C..D→V (16)
    0.0302949, 0.616783, 6.174160, 0.865584, 0.930676, 0.039437, 0.0848047,
    0.479855, 0.103754, 0.0467304, 0.423984, 1.071760, 0.374866, 0.129767,
    0.325711, 0.152335,
    # C→Q..C→V (15), as wag.dat gives them (PAML's copy, and the copy that
    # Whelan and Goldman prepared, September 2000).
    0.0988179, 0.021352, 0.306674, 0.248972, 0.170135, 0.384287, 0.0740339,
    0.390482, 0.398020, 0.109404, 1.407660, 0.512984, 0.717070, 0.543833,
    1.002140,
    # Q→E..Q→V (14)
    5.469470, 0.330052, 4.294110, 0.113917, 0.869489, 3.894900, 1.545260,
    0.0999208, 0.933372, 1.028870, 0.857928, 0.215737, 0.227710, 0.301281,
    # E→G..E→V (13)
    0.567717, 0.570025, 0.127395, 0.154263, 2.584430, 0.315124, 0.0811339,
    0.682355, 0.704939, 0.822765, 0.156557, 0.196303, 0.588731,
    # G→H..G→V (12)
    0.249410, 0.0304501, 0.0613037, 0.373558, 0.174100, 0.049931, 0.243570,
    1.341820, 0.225833, 0.336983, 0.103604, 0.187247,
    # H→I..H→V (11)
    0.138190, 0.499462, 0.890432, 0.404141, 0.679371, 0.696198, 0.740169,
    0.473307, 0.262569, 3.873440, 0.118358,
    # I→L..I→V (10)
    3.170970, 0.323832, 4.257460, 1.059470, 0.0999288, 0.319440, 1.458160,
    0.212483, 0.420170, 7.821300,
    # L→K..L→V (9)
    0.257555, 4.854020, 2.115170, 0.415844, 0.344739, 0.326622, 0.665309,
    0.398618, 1.800340,
    # K→M..K→V (8)
    0.934276, 0.088836, 0.556896, 0.967130, 1.386980, 0.137505, 0.133264,
    0.305434,
    # M→F..M→V (7)
    1.190630, 0.171329, 0.493905, 1.516120, 0.515706, 0.428437, 2.058450,
    # F→P..F→V (6)
    0.161444, 0.545931, 0.171903, 1.529640, 6.454280, 0.649892,
    # P→S..P→V (5)
    1.613280, 0.795384, 0.139405, 0.216046, 0.314887,
    # S→T..S→V (4)
    4.378020, 0.523742, 0.786993, 0.232739,
    # T→W..T→V (3)
    0.110864, 0.291148, 1.388230,
    # W→Y..W→V (2)
    2.485390, 0.365369,
    # Y→V (1)
    0.314730,
)  # 190 values

_WAG_FREQS: tuple = (
    0.0866279, 0.043972, 0.0390894, 0.0570451, 0.0193078, 0.0367281,
    0.0580589, 0.0832518, 0.0244313, 0.048466, 0.086209, 0.0620286,
    0.0195027, 0.0384319, 0.0457631, 0.0695179, 0.0610127, 0.0143859,
    0.0352742, 0.0708956,
)

# JTT lower-triangle integers - PAML jones.dat row-by-row reading order
# Source: Jones, Taylor & Thornton (1992) doi:10.1093/bioinformatics/8.3.275
_JTT_LOWER: tuple = (
    58, 54, 45, 81, 16, 528, 56, 113, 34, 10, 57, 310, 86, 49, 9, 105, 29,
    58, 767, 5, 323, 179, 137, 81, 130, 59, 26, 119, 27, 328, 391, 112, 69,
    597, 26, 23, 36, 22, 47, 11, 17, 9, 12, 6, 16, 30, 38, 12, 7, 23, 72, 9,
    6, 56, 229, 35, 646, 263, 26, 7, 292, 181, 27, 45, 21, 14, 54, 44, 30,
    15, 31, 43, 18, 14, 33, 479, 388, 65, 15, 5, 10, 4, 78, 4, 5, 5, 40, 89,
    248, 4, 43, 194, 74, 15, 15, 14, 164, 18, 24, 115, 10, 102, 21, 16, 17,
    378, 101, 503, 59, 223, 53, 30, 201, 73, 40, 59, 47, 29, 92, 285, 475, 64,
    232, 38, 42, 51, 32, 33, 46, 245, 25, 103, 226, 12, 118, 477, 9, 126, 8,
    4, 115, 18, 10, 55, 8, 9, 52, 10, 24, 53, 6, 35, 12, 11, 20, 70, 46, 209,
    24, 7, 8, 573, 32, 24, 8, 18, 536, 10, 63, 21, 71, 298, 17, 16, 31, 62,
    20, 45, 47, 11, 961, 180, 14, 323, 62, 23, 38, 112, 25, 16,
)  # 190 values

_JTT_FREQS: tuple = (
    0.076748, 0.051691, 0.042645, 0.051544, 0.019803, 0.040752, 0.061830,
    0.073152, 0.022944, 0.053761, 0.091904, 0.058676, 0.023826, 0.040126,
    0.050901, 0.068765, 0.058565, 0.014261, 0.032102, 0.066005,
)


def lg() -> EigenDecomp:
    """
    LG amino-acid substitution model eigendecomposition.

    A reversible model, q_xy = pi_y r_xy, whose 190 exchangeabilities r_xy and
    20 equilibrium frequencies pi were both estimated by maximum likelihood
    from 3,412 Pfam training alignments (Le and Gascuel 2008, eq. 1 and the
    section "LG Replacement Matrix").  The exchangeabilities are not equal:
    most of the difference between LG and WAG lies in them.

    Returns
    -------
    EigenDecomp
        20-state model, ready to pass to ``log_likelihood``.

    Notes
    -----
    - Ref: le2008lg (empirical LG exchangeability matrix and frequencies).
    """
    return _build_aa_model(np.array(_LG_EXCH, dtype=np.float64),
                           np.array(_LG_FREQS, dtype=np.float64))


def wag() -> EigenDecomp:
    """
    WAG amino-acid substitution model eigendecomposition.

    Returns
    -------
    EigenDecomp
        20-state model, ready to pass to ``log_likelihood``.

    Notes
    -----
    - Ref: whelan2001wag (empirical WAG exchangeability matrix and frequencies).
    """
    return _build_aa_model(np.array(_WAG_EXCH, dtype=np.float64),
                           np.array(_WAG_FREQS, dtype=np.float64))


def jtt() -> EigenDecomp:
    """
    JTT amino-acid substitution model eigendecomposition.

    Returns
    -------
    EigenDecomp
        20-state model, ready to pass to ``log_likelihood``.

    Notes
    -----
    - Ref: jones1992jtt (empirical JTT exchangeability counts and frequencies).
    """
    return _build_aa_model(_paml_lower_to_upper_flat(_JTT_LOWER),
                           np.array(_JTT_FREQS, dtype=np.float64))
