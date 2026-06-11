"""
Well-tempered metadynamics engine for phylogenetic likelihood field mapping.

A 1-D bias potential V_bias(s) is accumulated over MCMC steps via Gaussian
deposition centered at the current collective variable (CV) s(T). The
well-tempered scheme (Barducci 2008) attenuates the deposition height as the
bias grows, preventing runaway filling and ensuring asymptotic convergence to
a distribution proportional to P(T)^(1/gamma).

Acceptance criterion (biased posterior MH):
  log_alpha = [logL(T') - logL(T)]
            + [V_bias(s') - V_bias(s)] / delta_T
            + log_hastings

where delta_T = kT * (gamma - 1).

Deposition after each accept/reject step:
  h(s_current) = w * exp(-V_bias(s_current) / delta_T)
  V_bias(s) += h(s_current) * exp(-(s - s_current)^2 / (2 sigma^2))

Multi-walker mode: walkers share a single BiasGrid. Each walker steps
sequentially; bias accumulates across all walkers on each pass.

Ref: laio2002metadynamics (original metadynamics).
Ref: barducci2008welltempered (well-tempered variant, gamma factor).
Ref: raiteri2006multiwalker (multi-walker bias accumulation).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hifuku.alignment import Alignment
from hifuku.embedding import TreeEmbedding, collective_variable
from hifuku.moves import (
    branch_scale_move,
    branch_slide_move,
    nni_move,
    spr_move,
)
from hifuku.pruning import log_likelihood
from hifuku.substitution import EigenDecomp
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree


# ---------------------------------------------------------------------------
# Bias grid

@dataclass
class BiasGrid:
    """
    1-D well-tempered bias potential on a regularly spaced grid.

    The grid spans [s_min, s_max] with n_bins points. Values between grid
    points are linearly interpolated (np.interp, clamped at boundaries).

    Parameters
    ----------
    s_min, s_max : CV range covered by the grid
    n_bins       : number of grid points
    sigma        : Gaussian half-width for each deposition
    w            : initial deposition height (logL units)
    gamma        : well-tempered bias factor > 1
    kT           : temperature in logL units (default 1.0)

    Notes
    -----
    - Ref: barducci2008welltempered (well-tempered Gaussian schedule).
    """
    s_min: float
    s_max: float
    n_bins: int
    sigma: float
    w: float
    gamma: float
    kT: float = 1.0
    _centers: np.ndarray = field(init=False, repr=False, compare=False)
    _values: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._centers = np.linspace(self.s_min, self.s_max, self.n_bins)
        self._values = np.zeros(self.n_bins, dtype=np.float64)

    @property
    def delta_T(self) -> float:
        return self.kT * (self.gamma - 1.0)

    @property
    def centers(self) -> np.ndarray:
        return self._centers.copy()

    @property
    def values(self) -> np.ndarray:
        return self._values.copy()

    def bias_at(self, s: float) -> float:
        """Linearly interpolated V_bias at s (clamped at grid boundaries)."""
        return float(np.interp(s, self._centers, self._values))

    def height_at(self, s: float) -> float:
        """Well-tempered deposition height h(s) = w·exp(-V_bias(s)/delta_T)."""
        return self.w * math.exp(-self.bias_at(s) / self.delta_T)

    def deposit(self, s: float) -> None:
        """
        Deposit a well-tempered Gaussian centered at s into V_bias.

        The height is attenuated by the current bias at s, causing the
        deposition rate to decrease as the bias fills the landscape.
        """
        h = self.height_at(s)
        ds = (self._centers - s) / self.sigma
        self._values += h * np.exp(-0.5 * ds * ds)

    def copy(self) -> "BiasGrid":
        new = BiasGrid(
            s_min=self.s_min, s_max=self.s_max, n_bins=self.n_bins,
            sigma=self.sigma, w=self.w, gamma=self.gamma, kT=self.kT,
        )
        new._values = self._values.copy()
        return new


# ---------------------------------------------------------------------------
# Trajectory container

@dataclass
class Trajectory:
    """
    Recorded history from one walker over n_steps MCMC steps.

    Attributes
    ----------
    s_history : np.ndarray
        float64, shape (n_steps,). CV value after each accept/reject.
    logL_history : np.ndarray
        float64, shape (n_steps,). Log-likelihood after each accept/reject.
    bias_history : np.ndarray
        float64, shape (n_steps,). ``V_bias(s_i)`` evaluated **before**
        deposition at step ``i``; these values are used directly for
        Tiwary-Parrinello reweighting.
    accepted : np.ndarray
        bool, shape (n_steps,). True if step ``i`` was accepted.
    """
    s_history: np.ndarray
    logL_history: np.ndarray
    bias_history: np.ndarray
    accepted: np.ndarray


# ---------------------------------------------------------------------------
# Walker

@dataclass
class Walker:
    """
    Single MCMC walker with a cached tree state.

    ``logL`` and ``s`` are computed on construction via ``__post_init__``
    and must remain consistent with ``tree`` throughout the simulation.

    Parameters
    ----------
    tree : HifukuTree
        Current tree state.
    taxon_table : TaxonTable
        Global taxon namespace.
    alignment : Alignment
        Compressed alignment for this walker's gene.
    model : EigenDecomp
        Substitution model (from :func:`~hifuku.substitution.jc69` or
        :func:`~hifuku.substitution.gtr`).
    ref_emb : TreeEmbedding
        Embedding of the reference (ML) tree; used to compute the CV.

    Attributes
    ----------
    logL : float
        Cached Felsenstein log-likelihood of the current tree.
    s : float
        Cached CV value ``s(tree)`` relative to *ref_emb*.
    """
    tree: HifukuTree
    taxon_table: TaxonTable
    alignment: Alignment
    model: EigenDecomp
    ref_emb: TreeEmbedding
    logL: float = field(default=float("nan"), init=False, repr=False)
    s: float = field(default=float("nan"), init=False, repr=False)

    def __post_init__(self) -> None:
        self.logL = log_likelihood(self.tree, self.alignment, self.model)
        self.s = collective_variable(self.tree, self.ref_emb, self.taxon_table)


# ---------------------------------------------------------------------------
# Move dispatch

_MOVE_NNI = 0
_MOVE_SCALE = 1
_MOVE_SLIDE = 2
_MOVE_SPR = 3


def _propose(
    walker: Walker,
    move_type: int,
    rng: np.random.Generator,
    scale_width: float,
    slide_sigma: float,
) -> tuple[HifukuTree, float]:
    if move_type == _MOVE_NNI:
        return nni_move(walker.tree, walker.taxon_table, rng)
    if move_type == _MOVE_SCALE:
        return branch_scale_move(walker.tree, walker.taxon_table, rng, width=scale_width)
    if move_type == _MOVE_SLIDE:
        return branch_slide_move(walker.tree, walker.taxon_table, rng, sigma=slide_sigma)
    return spr_move(walker.tree, walker.taxon_table, rng)


# ---------------------------------------------------------------------------
# Single-step function

def _step(
    walker: Walker,
    bias: BiasGrid,
    rng: np.random.Generator,
    move_probs: np.ndarray,
    scale_width: float,
    slide_sigma: float,
) -> tuple[bool, float, float, float]:
    """
    One MH step under the instantaneous well-tempered biased posterior.

    Returns (accepted, s_current, logL_current, V_bias_before_deposit)
    where V_bias_before_deposit is V_bias(s_current) evaluated after the
    accept/reject but before the Gaussian deposition at this step.

    The bias is updated in place (deposition at s_current).
    """
    move_type = int(rng.choice(len(move_probs), p=move_probs))
    new_tree, log_hr = _propose(walker, move_type, rng, scale_width, slide_sigma)

    if log_hr == -math.inf:
        V_before = bias.bias_at(walker.s)
        bias.deposit(walker.s)
        return False, walker.s, walker.logL, V_before

    logL_new = log_likelihood(new_tree, walker.alignment, walker.model)
    s_new = collective_variable(new_tree, walker.ref_emb, walker.taxon_table)

    V_curr = bias.bias_at(walker.s)
    V_new = bias.bias_at(s_new)

    log_alpha = (logL_new - walker.logL) + (V_new - V_curr) / bias.delta_T + log_hr

    if math.log(float(rng.random()) + 1e-300) < log_alpha:
        walker.tree = new_tree
        walker.logL = logL_new
        walker.s = s_new
        accepted = True
    else:
        accepted = False

    V_before = bias.bias_at(walker.s)
    bias.deposit(walker.s)
    return accepted, walker.s, walker.logL, V_before


# ---------------------------------------------------------------------------
# Multi-walker run

def run_walkers(
    walkers: list[Walker],
    bias: BiasGrid,
    n_steps: int,
    rng: np.random.Generator,
    move_probs: tuple[float, ...] = (0.35, 0.25, 0.25, 0.15),
    scale_width: float = 0.3,
    slide_sigma: float = 0.05,
) -> tuple[list[Trajectory], BiasGrid]:
    """
    Run multi-walker well-tempered metadynamics.

    Each of the n_steps rounds, every walker proposes a move, accepts or
    rejects under the shared biased posterior, and deposits a Gaussian into
    the shared BiasGrid. Walkers run sequentially within each round.

    Parameters
    ----------
    walkers     : list of initialized Walker objects (share the same TaxonTable)
    bias        : shared BiasGrid (modified in place)
    n_steps     : rounds of moves (each walker takes one step per round)
    rng         : shared random number generator
    move_probs  : proposal weights for (NNI, branch_scale, branch_slide, SPR)
    scale_width : Uniform half-width for branch_scale_move
    slide_sigma : Normal std for branch_slide_move

    Returns
    -------
    (trajectories, bias) — one Trajectory per walker; bias is modified in place.

    Notes
    -----
    - Ref: raiteri2006multiwalker (multi-walker metadynamics accumulation).
    """
    _probs = np.asarray(move_probs, dtype=np.float64)
    _probs = _probs / _probs.sum()

    n_w = len(walkers)
    s_arr = np.empty((n_w, n_steps), dtype=np.float64)
    logL_arr = np.empty((n_w, n_steps), dtype=np.float64)
    bias_arr = np.empty((n_w, n_steps), dtype=np.float64)
    acc_arr = np.empty((n_w, n_steps), dtype=bool)

    for step_i in range(n_steps):
        for wi, walker in enumerate(walkers):
            acc, s_i, ll_i, vb_i = _step(
                walker, bias, rng, _probs, scale_width, slide_sigma
            )
            s_arr[wi, step_i] = s_i
            logL_arr[wi, step_i] = ll_i
            bias_arr[wi, step_i] = vb_i
            acc_arr[wi, step_i] = acc

    trajectories = [
        Trajectory(
            s_history=s_arr[wi],
            logL_history=logL_arr[wi],
            bias_history=bias_arr[wi],
            accepted=acc_arr[wi],
        )
        for wi in range(n_w)
    ]
    return trajectories, bias
