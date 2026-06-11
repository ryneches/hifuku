"""
Substitution models: rate matrix, eigendecomposition, transition probability.

JC69 and GTR for DNA (4-state, A/C/G/T = states 0/1/2/3, matching the
4-bit encoding bit positions from alignment.py).

The standard phylogenetics normalisation is applied: the mean substitution rate
under the stationary distribution is set to 1.0, so branch lengths are in
expected substitutions per site.

Eigendecomposition of reversible (time-reversible) rate matrix Q via the
symmetric intermediate S = D_sqrt Q D_inv_sqrt (where D = diag(π)).
P(t) = D_inv_sqrt @ U @ diag(exp(λt)) @ U.T @ D_sqrt

Ref: felsenstein1981pruning (transition probability via matrix exponentiation).
Ref: tavare1986gtr (GTR rate matrix parameterisation).
Ref: fourment2025torchtree (eigendecomp via symmetrisation; .p_t() pattern).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

# DNA state order: A=0, C=1, G=2, T=3 (bit positions in 4-bit encoding)
# Ref: ayres2019beagle3
_N_DNA: int = 4

# GTR exchangeability index for each unordered pair {i,j}, 0-based.
# Order: AC=0, AG=1, AT=2, CG=3, CT=4, GT=5
# (upper-triangle reading order for states A<C<G<T)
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
        float64, shape (n_states, n_states). Orthonormal eigenvectors of S
        (columns); used in the P(t) computation.
    """

    n_states: int
    freqs: np.ndarray
    sqrt_pi: np.ndarray
    inv_sqrt_pi: np.ndarray
    eigvals: np.ndarray
    U: np.ndarray

    def p_t(self, t: float) -> np.ndarray:
        """
        Return the transition probability matrix P(t) as float64 (n_states, n_states).

        P(t)[i,j] = probability of transitioning from state i to state j in time t.
        Rows sum to 1.  P(0) = identity.

        Notes
        -----
        - Ref: felsenstein1981pruning (transition matrix via matrix exponentiation).
        - Ref: fourment2025torchtree (.p_t pattern).
        """
        exp_lt = np.exp(self.eigvals * t)                   # (n_states,)
        M = (self.U * exp_lt) @ self.U.T                    # (n_states, n_states)
        # Ref: tavare1986gtr (P = D_inv_sqrt M D_sqrt)
        return self.inv_sqrt_pi[:, None] * M * self.sqrt_pi[None, :]


# ---------------------------------------------------------------------------
# Internal builder

def _build_eigen(Q: np.ndarray, freqs: np.ndarray) -> EigenDecomp:
    """
    Compute eigendecomposition of the reversible rate matrix Q.

    Symmetrises Q via the standard phylogenetic transformation
    S = D_sqrt @ Q @ D_inv_sqrt, then uses scipy.linalg.eigh for real,
    orthonormal eigenpairs.

    - Ref: tavare1986gtr (GTR rate matrix parameterisation).
    - Ref: fourment2025torchtree (eigendecomposition via symmetrisation).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    sqrt_pi = np.sqrt(freqs)
    inv_sqrt_pi = 1.0 / sqrt_pi

    S = sqrt_pi[:, None] * Q * inv_sqrt_pi[None, :]
    S = (S + S.T) * 0.5  # enforce exact symmetry before passing to eigh

    eigvals, U = eigh(S)  # real eigenvalues, orthonormal columns

    return EigenDecomp(
        n_states=Q.shape[0],
        freqs=freqs.copy(),
        sqrt_pi=sqrt_pi,
        inv_sqrt_pi=inv_sqrt_pi,
        eigvals=eigvals,
        U=U,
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
    freqs = np.full(_N_DNA, 0.25)
    # Normalised JC69: Q_ii = -1, Q_ij = 1/3 for i ≠ j
    # Mean rate = -sum_i pi_i Q_ii = -4*(1/4)*(-1) = 1  ✓
    Q = np.full((_N_DNA, _N_DNA), 1.0 / 3.0)
    np.fill_diagonal(Q, -1.0)
    return _build_eigen(Q, freqs)


def gtr(rates: np.ndarray, freqs: np.ndarray) -> EigenDecomp:
    """
    GTR rate matrix eigendecomposition.

    Parameters
    ----------
    rates : float64 (6,) — exchangeability parameters (AC, AG, AT, CG, CT, GT).
            These are symmetric: r_{ij} = r_{ji}.
    freqs : float64 (4,) — stationary base frequencies (A, C, G, T).
            Need not sum exactly to 1; normalised internally.

    Notes
    -----
    - Ref: tavare1986gtr (GTR rate matrix parameterisation).
    - Ref: fourment2025torchtree (eigendecomposition via symmetrisation).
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

    freqs = freqs / freqs.sum()  # normalise

    Q = np.zeros((_N_DNA, _N_DNA), dtype=np.float64)
    for i in range(_N_DNA):
        for j in range(_N_DNA):
            if i != j:
                Q[i, j] = rates[_GTR_RATE_IDX[(i, j)]] * freqs[j]
    np.fill_diagonal(Q, -Q.sum(axis=1))

    # Normalise: mean substitution rate = 1
    # Ref: fourment2025torchtree (rate normalisation)
    mean_rate = -np.dot(freqs, np.diag(Q))
    Q /= mean_rate

    return _build_eigen(Q, freqs)
