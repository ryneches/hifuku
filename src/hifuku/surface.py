"""
surface.py - CPU 2D collective-variable (2D-CV) metadynamics surface.

Step B2: ProbeResult dataclass and probe_and_seed.
Step B3: LikelihoodSurface dataclass, _run_surface_cpu, run_surface.
Step C1: save_surface, load_surface (HDF5 schema v7).
"""

from __future__ import annotations

import datetime
import getpass
import hashlib
import math
import platform
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import h5py
import numpy as np

from hifuku.anchor_triangle import (
    AnchorTriangle,
    CBSMetric,
    TreeMetric,
    barycentric,
    validate_anchors,
)
from hifuku.constants import (
    BIAS_MEMBRANE_TENSION,
    DEFAULT_DELTA_T,
    DEFAULT_K,
    DEFAULT_KBT,
    DEFAULT_N_PARTICLES,
    DEFAULT_N_ROUNDS,
    DEFAULT_SCALE_WIDTH,
    DEFAULT_SIGMA_SLIDE,
    _N_THREADS as _CUDA_BLOCK_SIZE,
    _NNI_THRESH,
    _SPR_THRESH,
    _SLIDE_THRESH,
)
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree

_STR_DTYPE = h5py.string_dtype(encoding="utf-8")
_SCHEMA_VERSION = 7
_FIELD_TYPE = "2d"


@dataclass
class ProbeResult:
    """Statistics from the unbiased probe walk used to seed the bias surface.

    Positions are in the (lambda1, lambda2) barycentric chart.
    """

    cloud: np.ndarray
    """(N, 2) float64 - accepted probe (lambda1, lambda2) positions, pooled over all
    three anchor probes. N = 3 * (n_probe + 1) minus rejected steps that yielded
    None proposals."""
    z_residuals: np.ndarray
    """(N,) float64 - out-of-plane residual z >= 0 at each cloud position (measure-only)."""
    s_max: float
    """Maximum CBS distance from any probe tree to any anchor."""
    delta_s_mean: float
    """Mean Euclidean displacement in barycentric space over accepted moves.
    Characteristic chain step size; used to calibrate the support radius h."""
    h: float
    """Support radius = BIAS_MEMBRANE_TENSION * delta_s_mean."""


def _set_glidx(tree: HifukuTree, taxon_table: TaxonTable) -> None:
    """Set global_leaf_indices on tree in place, keyed by taxon_table."""
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = taxon_table.index_of(tree.names[i])
    tree.global_leaf_indices = glidx


def probe_and_seed(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    alignments: list,
    models: list,
    triangle: AnchorTriangle,
    taxon_table: TaxonTable,
    metric: TreeMetric | None = None,
    n_probe: int = 200,
    n_max: int = DEFAULT_N_PARTICLES,
    seed: int = 0,
    membrane_tension: float = BIAS_MEMBRANE_TENSION,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
) -> tuple[KernelParticleSurface, ProbeResult]:
    """
    Run three short unbiased probes (one per anchor) and seed a KernelParticleSurface.

    For anchor r_k (k = 1, 2, 3):
    - Start an unbiased MH chain from r_k using alignments[k-1] / models[k-1].
    - Run n_probe steps with V = 0 (no bias); accept via log alpha = logL_new - logL +
      log_hr.
    - Map each accepted or rejected current position to barycentric (lambda1, lambda2)
      via CBS distances to all three anchors. Record at every step so the cloud density
      reflects the stationary distribution.

    All (lambda1, lambda2) samples from the three probes are pooled. N_max particle
    positions are drawn uniformly from this cloud (subsample without replacement if
    N >= N_max; resample with replacement if N < N_max). All initial weights are zero.

    Support radius:
        h = BIAS_MEMBRANE_TENSION * delta_s_mean

    where delta_s_mean is the mean Euclidean displacement in barycentric space over
    all accepted moves across the three probes. Falls back to h = 0.1 if no moves are
    accepted (degenerate probe).

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees. global_leaf_indices must be set (nj_tree does this automatically;
        manually constructed trees need _set_glidx called first).
    alignments : list[Alignment], length 3
        One alignment per anchor gene. alignments[k-1] drives probe k.
    models : list[EigenDecomp], length 3
        One substitution model per alignment.
    triangle : AnchorTriangle
        Anchor geometry from validate_anchors.
    taxon_table : TaxonTable
        Global taxon namespace.
    metric : TreeMetric or None
        Distance metric. Defaults to CBSMetric().
    n_probe : int
        MCMC steps per anchor probe (default 200).
    n_max : int
        Particle budget for the seeded surface (default DEFAULT_N_PARTICLES = 256).
    seed : int
        RNG seed.

    Returns
    -------
    (surface, probe_result) : (KernelParticleSurface, ProbeResult)
        surface   - KernelParticleSurface with N_max particles, all weights zero.
        probe_result - ProbeResult with cloud, z_residuals, s_max, delta_s_mean, h.
    """
    from hifuku.moves import (
        branch_scale_move,
        branch_slide_move,
        nni_move,
        spr_move,
    )
    from hifuku.pruning import log_likelihood as _cpu_ll

    if metric is None:
        metric = CBSMetric()

    # Cumulative move-type thresholds - matches 1D field.py walker proportions:
    # SPR 10%, NNI 25%, branch_slide 60%, branch_scale 5%.
    _SPR_CUM = 0.10
    _NNI_CUM = 0.35
    _SLD_CUM = 0.95

    anchors = [r1, r2, r3]

    all_lam2: list[np.ndarray] = []
    all_z: list[float] = []
    all_s_seen: list[float] = []
    all_delta: list[float] = []

    rng = np.random.default_rng(seed)

    for rk, aln_k, model_k in zip(anchors, alignments, models):
        tree = rk
        _set_glidx(tree, taxon_table)

        logL = float(_cpu_ll(tree, aln_k, model_k))

        # Barycentric coords and out-of-plane residual at the starting position.
        s_cur = [float(metric(tree, ra)[0]) for ra in anchors]
        all_s_seen.extend(s_cur)
        lam, z = barycentric(*s_cur, triangle)
        cur_lam2 = lam[:2].copy()
        cur_z = float(z)

        all_lam2.append(cur_lam2.copy())
        all_z.append(cur_z)

        for _ in range(n_probe):
            u = float(rng.random())

            if u < _SPR_CUM:
                new_tree, log_hr = spr_move(tree, taxon_table, rng)
            elif u < _NNI_CUM:
                new_tree, log_hr = nni_move(tree, taxon_table, rng)
            elif u < _SLD_CUM:
                new_tree, log_hr = branch_slide_move(
                    tree, taxon_table, rng, sigma=sigma_slide
                )
            else:
                new_tree, log_hr = branch_scale_move(
                    tree, taxon_table, rng, width=scale_width
                )

            if new_tree is None or not math.isfinite(log_hr):
                # Proposal invalid; stay at current position.
                all_lam2.append(cur_lam2.copy())
                all_z.append(cur_z)
                continue

            _set_glidx(new_tree, taxon_table)
            logL_new = float(_cpu_ll(new_tree, aln_k, model_k))
            log_alpha = (logL_new - logL) + log_hr
            log_u = math.log(max(float(rng.random()), 1e-300))

            if log_u < log_alpha:
                # Accept: update position.
                tree = new_tree
                logL = logL_new
                s_new = [float(metric(tree, ra)[0]) for ra in anchors]
                all_s_seen.extend(s_new)
                lam, z = barycentric(*s_new, triangle)
                new_lam2 = lam[:2].copy()
                all_delta.append(float(np.linalg.norm(new_lam2 - cur_lam2)))
                cur_lam2 = new_lam2
                cur_z = float(z)

            # Record current position (accepted or staying).
            all_lam2.append(cur_lam2.copy())
            all_z.append(cur_z)

    cloud = np.array(all_lam2, dtype=np.float64)
    z_arr = np.array(all_z, dtype=np.float64)
    s_max = float(max(all_s_seen)) if all_s_seen else 0.0
    delta_s_mean = float(np.mean(all_delta)) if all_delta else 0.1
    h = membrane_tension * delta_s_mean
    if h <= 0.0:
        h = 0.1

    N = len(cloud)
    rng2 = np.random.default_rng(seed + 1)
    replace = N < n_max
    idx = rng2.choice(N, size=n_max, replace=replace)
    positions = cloud[idx]

    surface = KernelParticleSurface(positions, h)
    result = ProbeResult(
        cloud=cloud,
        z_residuals=z_arr,
        s_max=s_max,
        delta_s_mean=delta_s_mean,
        h=h,
    )
    return surface, result


# ---------------------------------------------------------------------------
# Step B3 - LikelihoodSurface dataclass and CPU 2D metadynamics loop
#
# Architecture note: there are two independent concerns here.
#
# 1. Coordinate system.  The AnchorTriangle and the probe-seeded
#    KernelParticleSurface define a 2D barycentric chart over tree space.
#    They are built once from three anchor trees (r1, r2, r3) and the probe
#    walks that initialized the particle positions.  The coordinate system
#    exists independently of any particular MSA.
#
# 2. Likelihood calculation.  _run_surface_cpu runs a biased MCMC chain that
#    computes logL for ONE alignment under ONE substitution model, in the
#    coordinate system supplied by the caller.  It does not know or care which
#    genes defined the anchor trees or the probe; r1/r2/r3 are used only to
#    compute the three CV distances.  Any alignment can be run in any coordinate
#    system.
#
# run_surface is a convenience wrapper that happens to run three calculations
# (one per gene) in the same coordinate system and happens to use the same
# genes that defined the anchors.  That coincidence is not architecturally
# required and is not baked into _run_surface_cpu.


@dataclass
class LikelihoodSurface:
    """
    In-memory result of one MSA's 2D well-tempered metadynamics calculation.

    The 2D CV coordinate system is defined by the anchor triangle (r1, r2, r3)
    supplied to ``_run_surface_cpu``; it is independent of which alignment
    produced this surface.  The same coordinate system can be used for any
    number of MSAs.

    All per-step arrays have shape (n_samples,) where
    ``n_samples = n_chains * n_rounds * steps_per_round``.

    Attributes
    ----------
    lambda1, lambda2 : float64 (n_samples,)
        Barycentric coordinates of the chain position at each step.
        ``lambda3 = 1 - lambda1 - lambda2`` is not stored (derivable).
    z_residual : float64 (n_samples,)
        Out-of-plane residual z = sqrt(max(0, -c)) at each step.
        This is a measure-only diagnostic (Section 4.11); no code path
        inside the loop branches on it.
    v_now : float64 (n_samples,)
        Bias V(lambda1, lambda2) at the accepted position BEFORE the
        deposit at each step.  Used for Tiwary-Parrinello reweighting.
    logL : float64 (n_samples,)
        Felsenstein log-likelihood of the current tree at each step.
    accepted : bool (n_samples,)
        Whether the proposal was accepted at each step.
    chain_id : int32 (n_samples,)
        Which chain produced each sample (0-indexed; -1 for unknown).
    bias_round_positions : float64 (n_rounds+1, N_max, 2)
        Kernel-particle positions at the start of each round.
        Index 0 = probe-seeded state; index r = state entering round r;
        index n_rounds = state after all rounds.
    bias_round_weights : float64 (n_rounds+1, N_max)
        Corresponding kernel-particle weights at each snapshot.
    h : float
        SPH smoothing kernel support radius.
    n_chains : int
        Number of MCMC chains.
    n_rounds : int
        Number of rounds.
    steps_per_round : int
        Steps per round per chain.
    seed : int
        Global RNG seed.
    kT : float
        Log-likelihood temperature scale (typically 1.0 nat).
    delta_T : float
        Well-tempering temperature increment; deposit height =
        ``w * exp(-v_now / delta_T)`` at each step.
    """
    lambda1: np.ndarray
    lambda2: np.ndarray
    z_residual: np.ndarray
    v_now: np.ndarray
    logL: np.ndarray
    accepted: np.ndarray
    chain_id: np.ndarray
    bias_round_positions: np.ndarray
    bias_round_weights: np.ndarray
    h: float
    n_chains: int
    n_rounds: int
    steps_per_round: int
    seed: int
    kT: float
    delta_T: float

    @property
    def n_samples(self) -> int:
        return len(self.lambda1)


def _run_surface_cpu(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    alignment,
    model,
    start_tree: HifukuTree,
    surface: KernelParticleSurface,
    triangle: AnchorTriangle,
    taxon_table: TaxonTable,
    metric: TreeMetric | None = None,
    n_chains: int = 2,
    n_rounds: int = DEFAULT_N_ROUNDS,
    steps_per_round: int = DEFAULT_K,
    seed: int = 0,
    kT: float = DEFAULT_KBT,
    delta_T: float = DEFAULT_DELTA_T,
    w: float = 1.0,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
) -> LikelihoodSurface:
    """
    CPU 2D well-tempered metadynamics loop for one MSA (permanent device='cpu' path).

    Computes the likelihood surface F(lambda1, lambda2) for ONE alignment in
    the coordinate system defined by the anchor triangle.  The anchor trees
    r1, r2, r3 are used ONLY to compute the three anchor distances (the CV);
    they are part of the coordinate system and have no relationship to the
    ``alignment`` being run here.  Any alignment can be run in any coordinate
    system.

    Runs ``n_chains`` independent MCMC chains for ``n_rounds`` rounds of
    ``steps_per_round`` steps each.  All chains use ``alignment`` and ``model``
    for the Felsenstein log-likelihood and start from ``start_tree``.

    MH acceptance criterion:

        log alpha = (logL_new - logL_curr) - (V_new - V_curr) / delta_T + log_hr

    where V = surface.evaluate(lambda_12) is the current kernel particle bias.
    A higher bias penalizes revisiting, driving chains to explore regions of
    the anchor-triangle chart not yet sampled.  After accept/reject, a new
    particle is deposited at the current position with well-tempered weight
    ``w * exp(-v_now / delta_T)``.

    Bias snapshots are taken before each round and after the final round,
    giving ``n_rounds + 1`` snapshots total.  Index 0 is the probe-seeded
    state; index r is the state entering round r; index n_rounds is final.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees defining the coordinate system; used ONLY for computing
        the three CBS distances that determine the barycentric CV coordinates.
        Their alignments do not appear here.
    alignment : Alignment
        The MSA for which the likelihood surface is being computed.
    model : EigenDecomp
        Substitution model paired with ``alignment``.
    start_tree : HifukuTree
        Starting tree for all chains.  Any tree with the correct leaf set
        works; the anchor tree for this gene's MSA is a natural choice but
        is not required.
    surface : KernelParticleSurface
        Pre-seeded bias surface for this run.  Initialized from the probe
        cloud (typically via ``probe_and_seed`` + copy of positions).
        Modified in place during the run.
    triangle : AnchorTriangle
        Anchor geometry computed by ``validate_anchors``.
    taxon_table : TaxonTable
        Global taxon namespace.
    metric : TreeMetric or None
        Distance metric for the CV (default: CBSMetric).
    n_chains : int
        Number of parallel MCMC chains (default 2).
    n_rounds : int
        Number of rounds (default DEFAULT_N_ROUNDS = 200).
    steps_per_round : int
        Steps per round per chain (default DEFAULT_K = 100).
    seed : int
        Master RNG seed; per-chain streams derived via SeedSequence.
    kT : float
        Log-likelihood scale (default DEFAULT_KBT = 1.0).
    delta_T : float
        Well-tempering increment; ``gamma = 1 + kT / delta_T``.
    w : float
        Base deposit height (default 1.0).
    sigma_slide : float
        Standard deviation for branch_slide_move proposals.
    scale_width : float
        Half-width for branch_scale_move proposals.

    Returns
    -------
    LikelihoodSurface
        All per-step samples and bias snapshots for this MSA's run.

    Notes
    -----
    ``kT`` and ``delta_T`` are log-likelihood scales, not physical temperatures.
    Metadynamics is an enhanced-sampling method with no thermodynamic ensemble.
    The bias surface is a potential of mean force along the 2D CV.

    Ref: barducci2008welltempered (well-tempered metadynamics, delta_T parameter).
    Ref: tiwary2015reweighting (Tiwary-Parrinello reweighting via v_now).
    """
    from hifuku.moves import (
        branch_scale_move,
        branch_slide_move,
        nni_move,
        spr_move,
    )
    from hifuku.pruning import log_likelihood as _cpu_ll

    if metric is None:
        metric = CBSMetric()

    anchors = [r1, r2, r3]
    n_total = n_chains * n_rounds * steps_per_round

    # Output arrays
    lam1_arr = np.empty(n_total, dtype=np.float64)
    lam2_arr = np.empty(n_total, dtype=np.float64)
    z_arr = np.empty(n_total, dtype=np.float64)
    v_arr = np.empty(n_total, dtype=np.float64)
    logL_arr = np.empty(n_total, dtype=np.float64)
    acc_arr = np.empty(n_total, dtype=bool)
    cid_arr = np.empty(n_total, dtype=np.int32)

    # Bias snapshots: n_rounds+1 (before each round + after last)
    N_max = surface.N_max
    snap_pos = np.empty((n_rounds + 1, N_max, 2), dtype=np.float64)
    snap_wts = np.empty((n_rounds + 1, N_max), dtype=np.float64)

    # Per-chain RNG streams
    chain_seeds = np.random.SeedSequence(seed).spawn(n_chains)
    chain_rngs = [np.random.default_rng(s) for s in chain_seeds]

    # Initialize all chains from start_tree
    _set_glidx(start_tree, taxon_table)
    init_logL = float(_cpu_ll(start_tree, alignment, model))
    init_s = [float(metric(start_tree, ra)[0]) for ra in anchors]
    init_lam, init_z = barycentric(*init_s, triangle)

    chain_trees: list[HifukuTree] = [start_tree] * n_chains
    chain_logLs: list[float] = [init_logL] * n_chains
    chain_lam2: list[np.ndarray] = [init_lam[:2].copy() for _ in range(n_chains)]
    chain_zs: list[float] = [float(init_z)] * n_chains

    global_idx = 0

    for r in range(n_rounds):
        # Snapshot before this round
        pos_r, wts_r, _ = surface.snapshot()
        snap_pos[r] = pos_r
        snap_wts[r] = wts_r

        for _step in range(steps_per_round):
            for ci in range(n_chains):
                tree = chain_trees[ci]
                logL_curr = chain_logLs[ci]
                cur_lam2 = chain_lam2[ci]
                rng_ci = chain_rngs[ci]

                # Propose a move
                u = float(rng_ci.random())
                if u < _SPR_THRESH:
                    new_tree, log_hr = spr_move(tree, taxon_table, rng_ci)
                elif u < _NNI_THRESH:
                    new_tree, log_hr = nni_move(tree, taxon_table, rng_ci)
                elif u < _SLIDE_THRESH:
                    new_tree, log_hr = branch_slide_move(
                        tree, taxon_table, rng_ci, sigma=sigma_slide
                    )
                else:
                    new_tree, log_hr = branch_scale_move(
                        tree, taxon_table, rng_ci, width=scale_width
                    )

                accepted = False
                if new_tree is not None and math.isfinite(log_hr):
                    _set_glidx(new_tree, taxon_table)
                    logL_new = float(_cpu_ll(new_tree, alignment, model))
                    s_new = [float(metric(new_tree, ra)[0]) for ra in anchors]
                    lam_new, z_new = barycentric(*s_new, triangle)
                    new_lam2 = lam_new[:2]

                    V_curr = surface.evaluate(cur_lam2)
                    V_new = surface.evaluate(new_lam2)
                    log_alpha = (
                        (logL_new - logL_curr)
                        - (V_new - V_curr) / delta_T
                        + log_hr
                    )
                    if math.log(max(float(rng_ci.random()), 1e-300)) < log_alpha:
                        chain_trees[ci] = new_tree
                        chain_logLs[ci] = logL_new
                        chain_lam2[ci] = new_lam2.copy()
                        chain_zs[ci] = float(z_new)
                        accepted = True

                # Capture v_now (bias at current position) before deposit
                v_now = surface.evaluate(chain_lam2[ci])

                # Record
                lam1_arr[global_idx] = chain_lam2[ci][0]
                lam2_arr[global_idx] = chain_lam2[ci][1]
                z_arr[global_idx] = chain_zs[ci]
                v_arr[global_idx] = v_now
                logL_arr[global_idx] = chain_logLs[ci]
                acc_arr[global_idx] = accepted
                cid_arr[global_idx] = ci
                global_idx += 1

                # Deposit at current position with well-tempered weight
                deposit_weight = w * math.exp(-v_now / delta_T)
                surface.deposit(chain_lam2[ci], deposit_weight)

    # Final snapshot after all rounds
    pos_f, wts_f, _ = surface.snapshot()
    snap_pos[n_rounds] = pos_f
    snap_wts[n_rounds] = wts_f

    return LikelihoodSurface(
        lambda1=lam1_arr,
        lambda2=lam2_arr,
        z_residual=z_arr,
        v_now=v_arr,
        logL=logL_arr,
        accepted=acc_arr,
        chain_id=cid_arr,
        bias_round_positions=snap_pos,
        bias_round_weights=snap_wts,
        h=surface.h,
        n_chains=n_chains,
        n_rounds=n_rounds,
        steps_per_round=steps_per_round,
        seed=seed,
        kT=kT,
        delta_T=delta_T,
    )


def _precompute_triangle_arrays(
    triangle: AnchorTriangle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute anchor geometry for the GPU barycentric device function.

    The trilateration system (PLAN_2D_CV.md Section 4.3) solves for in-plane
    position X from three squared CBS distances by canceling |X|^2:

        2 (P2 - P1)^T X = (|P2|^2 - |P1|^2) - (s2^2 - s1^2)    [row 0 of A_mat]
        2 (P3 - P1)^T X = (|P3|^2 - |P1|^2) - (s3^2 - s1^2)    [row 1 of A_mat]

    A_mat is the 2x2 coefficient matrix on the left.  A_inv = A_mat^{-1} and the
    constant rhs_off = [|P2|^2 - |P1|^2, |P3|^2 - |P1|^2] are precomputed here
    so that the GPU device function needs only two dot products and one solve.

    The barycentric step solves [P1-P3 | P2-P3] lam12 = X - P3 for lam12.
    Mbary_inv is the row-major inverse of that column-stacked matrix.

    Returns
    -------
    A_inv     : float64 (4,) row-major A_mat^{-1}
    Mbary_inv : float64 (4,) row-major barycentric matrix inverse
    rhs_off   : float64 (2,) constant RHS offsets
    P3        : float64 (2,) anchor P3 position
    """
    P1, P2, P3 = triangle.P1, triangle.P2, triangle.P3
    A_mat = 2.0 * np.array([P2 - P1, P3 - P1])      # (2, 2)
    A_inv = np.linalg.inv(A_mat).ravel().astype(np.float64)
    rhs_off = np.array([
        float(np.dot(P2, P2) - np.dot(P1, P1)),
        float(np.dot(P3, P3) - np.dot(P1, P1)),
    ], dtype=np.float64)
    M_bary = np.column_stack([P1 - P3, P2 - P3])    # (2, 2), columns are P1-P3 and P2-P3
    Mbary_inv = np.linalg.inv(M_bary).ravel().astype(np.float64)
    p3_arr = P3.astype(np.float64).copy()
    return A_inv, Mbary_inv, rhs_off, p3_arr


def _run_surface_gpu(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    alignment,
    model,
    start_tree: HifukuTree,
    surface: KernelParticleSurface,
    triangle: AnchorTriangle,
    taxon_table: TaxonTable,
    n_chains: int = 2,
    n_rounds: int = DEFAULT_N_ROUNDS,
    steps_per_round: int = DEFAULT_K,
    seed: int = 0,
    kT: float = DEFAULT_KBT,
    delta_T: float = DEFAULT_DELTA_T,
    w: float = 1.0,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
) -> LikelihoodSurface:
    """
    GPU 2D well-tempered metadynamics loop for one MSA (device='cuda' path).

    Mirrors _run_surface_cpu with the following structural differences:

    - All n_chains MCMC chains run in parallel (one CUDA block per chain,
      _CUDA_BLOCK_SIZE GPU threads per block for Felsenstein parallelism).
    - The bias surface is a read-only snapshot for each round; deposits are
      batched after each round sync (M * K deposits per round, step-major
      order matching the CPU path).
    - Anchor geometry (A_inv, Mbary_inv, rhs_off, P3) is precomputed once
      and uploaded as small float64 device arrays.
    - CBS constants C1, C2, C3 come from the ChainTrees2D object; they are
      anchor-independent scalars.

    Parameters and return value are identical to _run_surface_cpu.
    """
    from numba import cuda
    from hifuku.chain_tree import init_chain_trees_2d
    from hifuku.gpu_surface import kstep_kernel_2d_dna, kstep_kernel_2d_aa
    from hifuku.kernel_particle import build_particle_hash

    M = n_chains
    K = steps_per_round
    n_total = M * n_rounds * K

    _set_glidx(start_tree, taxon_table)
    ct = init_chain_trees_2d(
        [start_tree] * M,
        anchor_ref1=r1,
        anchor_ref2=r2,
        anchor_ref3=r3,
        global_seed=seed,
        alignment=alignment,
        model=model,
    )
    n_nodes = ct.n_nodes
    n_leaves = ct.n_leaves
    n_internal = ct.n_internal
    n_patterns = ct.n_patterns
    n_ref = ct.n_ref
    is_dna = alignment.seq_type == "DNA"
    kstep_fn = kstep_kernel_2d_dna if is_dna else kstep_kernel_2d_aa

    # Anchor geometry device arrays
    A_inv, Mbary_inv, rhs_off, P3_arr = _precompute_triangle_arrays(triangle)
    d_A_inv = cuda.to_device(A_inv)
    d_Mbary_inv = cuda.to_device(Mbary_inv)
    d_rhs_off = cuda.to_device(rhs_off)
    d_P3 = cuda.to_device(P3_arr)

    # Model device arrays
    d_model_U = cuda.to_device(model.U.astype(np.float64))
    d_model_eigvals = cuda.to_device(model.eigvals.astype(np.float64))
    d_model_inv_sqrt_pi = cuda.to_device(model.inv_sqrt_pi.astype(np.float64))
    d_model_sqrt_pi = cuda.to_device(model.sqrt_pi.astype(np.float64))
    d_freqs = cuda.to_device(model.freqs.astype(np.float64))
    d_weights = cuda.to_device(alignment.weights.astype(np.float64))

    # Per-round output device arrays
    d_out_lam1 = cuda.device_array((M, K), dtype=np.float64)
    d_out_lam2 = cuda.device_array((M, K), dtype=np.float64)
    d_out_z = cuda.device_array((M, K), dtype=np.float64)
    d_out_vn = cuda.device_array((M, K), dtype=np.float64)
    d_out_logL = cuda.device_array((M, K), dtype=np.float64)
    d_out_acc = cuda.device_array((M, K), dtype=np.int32)
    d_move_accept = cuda.to_device(np.zeros((M, 4), dtype=np.int32))
    d_move_total = cuda.to_device(np.zeros((M, 4), dtype=np.int32))

    # Host output arrays
    lam1_arr = np.empty(n_total, dtype=np.float64)
    lam2_arr = np.empty(n_total, dtype=np.float64)
    z_arr = np.empty(n_total, dtype=np.float64)
    v_arr = np.empty(n_total, dtype=np.float64)
    logL_arr = np.empty(n_total, dtype=np.float64)
    acc_arr = np.empty(n_total, dtype=bool)
    cid_arr = np.empty(n_total, dtype=np.int32)

    N_max = surface.N_max
    snap_pos = np.empty((n_rounds + 1, N_max, 2), dtype=np.float64)
    snap_wts = np.empty((n_rounds + 1, N_max), dtype=np.float64)

    # CBS anchor constants (anchor-independent scalar A; per-anchor C_k)
    C1_ref = np.float64(ct.C1)
    C2_ref = np.float64(ct.C2)
    C3_ref = np.float64(ct.C3)

    # SPH surface constants (read-only; h and normalization constant)
    C_sph = np.float32(40.0 / (7.0 * math.pi * surface.h ** 2))
    d_h_arr = cuda.to_device(np.array([np.float32(surface.h)], dtype=np.float32))
    d_C_arr = cuda.to_device(np.array([C_sph], dtype=np.float32))

    # step-major chain IDs for one round: (step=0, ci=0..M-1), (step=1, ci=0..M-1), ...
    round_cids = np.tile(np.arange(M, dtype=np.int32), K)

    global_idx = 0

    for r in range(n_rounds):
        # Snapshot bias surface state before this round
        pos_r, wts_r, _ = surface.snapshot()
        snap_pos[r] = pos_r
        snap_wts[r] = wts_r

        # Build GPU hash from current surface (float32 positions)
        pos_f32 = surface.positions.astype(np.float32)
        wts_f32 = surface.weights.astype(np.float32)
        s_idx, h_ix, h_iy, h_start, h_count = build_particle_hash(
            pos_f32, float(surface.h)
        )
        N_hash = len(h_ix)
        d_pos = cuda.to_device(pos_f32)
        d_wts = cuda.to_device(wts_f32)
        d_sidx = cuda.to_device(s_idx)
        d_hix = cuda.to_device(h_ix)
        d_hiy = cuda.to_device(h_iy)
        d_hstart = cuda.to_device(h_start)
        d_hcount = cuda.to_device(h_count)
        d_nhash = cuda.to_device(np.array([N_hash], dtype=np.int32))

        # Launch: M CUDA blocks (one per chain), _CUDA_BLOCK_SIZE GPU threads each
        kstep_fn[M, _CUDA_BLOCK_SIZE](
            ct.parent, ct.left_child, ct.right_child, ct.edge_len,
            ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
            ct.A, ct.B1, ct.B2, ct.B3, ct.rng_state,
            ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
            ct.d_ref_hashes_1, ct.d_ref_lengths_1,
            ct.d_ref_hashes_2, ct.d_ref_lengths_2,
            ct.d_ref_hashes_3, ct.d_ref_lengths_3,
            ct.partials, ct.P_mat, ct.log_scale, ct.log_L,
            ct.scratch, ct.scratch_log_scale, ct.proposal_log_L,
            ct.save_parent, ct.save_lc, ct.save_rc, ct.save_edge_len,
            ct.save_rln_1, ct.save_rln_2, ct.save_rln_3,
            ct.save_A, ct.save_B1, ct.save_B2, ct.save_B3,
            ct.save_P_mat_row,
            ct.leaf_global_idx,
            d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
            d_freqs, d_weights,
            d_pos, d_wts, d_h_arr, d_C_arr,
            d_sidx, d_hix, d_hiy, d_hstart, d_hcount, d_nhash,
            d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            C1_ref, C2_ref, C3_ref,
            d_out_lam1, d_out_lam2, d_out_z, d_out_vn, d_out_logL, d_out_acc,
            d_move_accept, d_move_total,
            np.int32(K), np.int32(n_leaves), np.int32(n_nodes),
            np.int32(n_internal), np.int32(n_patterns), np.int32(n_ref),
            np.float64(sigma_slide), np.float64(scale_width),
            np.float64(delta_T), np.float64(kT),
        )
        cuda.synchronize()

        # Download per-round outputs
        h_lam1 = d_out_lam1.copy_to_host()   # (M, K)
        h_lam2 = d_out_lam2.copy_to_host()
        h_z = d_out_z.copy_to_host()
        h_vn = d_out_vn.copy_to_host()
        h_logL = d_out_logL.copy_to_host()
        h_acc = d_out_acc.copy_to_host()

        # Flatten step-major: (M, K).T.reshape(-1) = (K*M,) with step 0 all chains first
        n_r = K * M
        lam1_arr[global_idx:global_idx + n_r] = h_lam1.T.reshape(-1)
        lam2_arr[global_idx:global_idx + n_r] = h_lam2.T.reshape(-1)
        z_arr[global_idx:global_idx + n_r] = h_z.T.reshape(-1)
        v_arr[global_idx:global_idx + n_r] = h_vn.T.reshape(-1)
        logL_arr[global_idx:global_idx + n_r] = h_logL.T.reshape(-1)
        acc_arr[global_idx:global_idx + n_r] = h_acc.T.reshape(-1).astype(bool)
        cid_arr[global_idx:global_idx + n_r] = round_cids
        global_idx += n_r

        # CPU deposits: step-major order matching _run_surface_cpu
        for step in range(K):
            for m in range(M):
                lam_pos = np.array([h_lam1[m, step], h_lam2[m, step]])
                v_now = float(h_vn[m, step])
                surface.deposit(lam_pos, w * math.exp(-v_now / delta_T))

    # Final snapshot after all rounds
    pos_f, wts_f, _ = surface.snapshot()
    snap_pos[n_rounds] = pos_f
    snap_wts[n_rounds] = wts_f

    return LikelihoodSurface(
        lambda1=lam1_arr,
        lambda2=lam2_arr,
        z_residual=z_arr,
        v_now=v_arr,
        logL=logL_arr,
        accepted=acc_arr,
        chain_id=cid_arr,
        bias_round_positions=snap_pos,
        bias_round_weights=snap_wts,
        h=surface.h,
        n_chains=M,
        n_rounds=n_rounds,
        steps_per_round=K,
        seed=seed,
        kT=kT,
        delta_T=delta_T,
    )


def run_surface(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    alignments: list,
    models: list,
    start_trees: list,
    triangle: AnchorTriangle,
    taxon_table: TaxonTable,
    probe_alignments: list | None = None,
    probe_models: list | None = None,
    metric: TreeMetric | None = None,
    n_chains: int = 2,
    n_rounds: int = DEFAULT_N_ROUNDS,
    steps_per_round: int = DEFAULT_K,
    n_probe: int = 200,
    n_max: int = DEFAULT_N_PARTICLES,
    seed: int = 0,
    kT: float = DEFAULT_KBT,
    delta_T: float = DEFAULT_DELTA_T,
    w: float = 1.0,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
    membrane_tension: float = BIAS_MEMBRANE_TENSION,
    device: str = "cpu",
) -> tuple[list[LikelihoodSurface], ProbeResult]:
    """
    Convenience wrapper: build the coordinate system and run one calculation per MSA.

    Separates the two concerns explicitly:

    1. **Coordinate system setup** (once): ``probe_and_seed`` runs unbiased probes
       from each anchor using ``probe_alignments`` / ``probe_models`` (defaulting
       to the same list as ``alignments`` / ``models`` when the anchor genes and
       the target genes coincide, which is the common case but not required).  The
       resulting probe cloud determines the shared particle positions and support
       radius ``h`` for all runs.

    2. **Per-MSA calculation**: ``_run_surface_cpu`` is called once per entry in
       ``alignments``.  Each call gets an independent copy of the probe-seeded
       particle positions with its own (initially zero) weights and its own RNG
       stream.  The ``start_trees`` list provides the initial tree for each run;
       typically the anchor tree for each gene, but any tree with the right taxa works.

    Comparing the returned surfaces in the shared (lambda1, lambda2) chart reveals
    how consistently different MSAs support different regions of tree space.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees that define the coordinate system.  Used only for CV
        distance computation; their own alignments are not accessed here.
    alignments : list[Alignment]
        MSAs for which surfaces are computed.  Length n_msa.
    models : list[EigenDecomp]
        Substitution models; models[k] pairs with alignments[k].
    start_trees : list[HifukuTree]
        Initial trees for each run; start_trees[k] is used for alignments[k].
        Typically [r1, r2, r3] when the anchor genes and target genes coincide.
    triangle : AnchorTriangle
        Anchor geometry from validate_anchors.
    taxon_table : TaxonTable
        Global taxon namespace.
    probe_alignments : list[Alignment] or None
        MSAs used during the probe walk for coordinate-system initialization.
        Defaults to ``alignments`` when None (the common case: same genes as
        anchors and targets).  Must be length 3 (one per anchor).
    probe_models : list[EigenDecomp] or None
        Models for the probe walk.  Defaults to ``models[:3]`` when None.
    metric : TreeMetric or None
        Distance metric (default: CBSMetric).
    n_chains : int
        Number of parallel MCMC chains per MSA run (default 2).
    n_rounds : int
        Number of rounds per run (default DEFAULT_N_ROUNDS = 200).
    steps_per_round : int
        Steps per round per chain (default DEFAULT_K = 100).
    n_probe : int
        Steps per anchor probe (default 200).
    n_max : int
        Particle budget per surface (default DEFAULT_N_PARTICLES = 256).
    seed : int
        Master seed.  Probe uses ``seed``; run k uses ``seed + 1000 + k``.
    kT : float
        Log-likelihood scale (default 1.0).
    delta_T : float
        Well-tempering increment (default DEFAULT_DELTA_T = 4.0).
    w : float
        Base deposit height (default 1.0).
    sigma_slide, scale_width : float
        Proposal widths.
    device : str
        Compute device: ``'cpu'`` (default, permanent reference path) or
        ``'cuda'`` (GPU path via kstep_kernel_2d_dna / kstep_kernel_2d_aa).
        When ``'cuda'``, ``metric`` is ignored (the GPU path uses the CBS
        metric hardcoded in ChainTrees2D).

    Returns
    -------
    (surfaces, probe_result) : (list[LikelihoodSurface], ProbeResult)
        ``surfaces[k]`` is the likelihood surface for alignments[k].
        ``probe_result`` contains the shared probe cloud statistics.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")

    p_alns = probe_alignments if probe_alignments is not None else alignments
    p_mods = probe_models if probe_models is not None else models

    kps_template, probe_result = probe_and_seed(
        r1=r1, r2=r2, r3=r3,
        alignments=p_alns, models=p_mods,
        triangle=triangle, taxon_table=taxon_table,
        metric=metric, n_probe=n_probe, n_max=n_max, seed=seed,
        membrane_tension=membrane_tension,
        sigma_slide=sigma_slide, scale_width=scale_width,
    )

    run_fn = _run_surface_cpu if device == "cpu" else _run_surface_gpu

    surfaces: list[LikelihoodSurface] = []
    for k, (aln_k, model_k, start_k) in enumerate(
        zip(alignments, models, start_trees)
    ):
        # Independent bias surface for each run; same initial particle positions,
        # independent (zero) weights and a fresh RNG stream.
        kps_k = KernelParticleSurface(kps_template.positions.copy(), kps_template.h)
        kwargs: dict = dict(
            r1=r1, r2=r2, r3=r3,
            alignment=aln_k, model=model_k,
            start_tree=start_k,
            surface=kps_k,
            triangle=triangle, taxon_table=taxon_table,
            n_chains=n_chains, n_rounds=n_rounds, steps_per_round=steps_per_round,
            seed=seed + 1000 + k,
            kT=kT, delta_T=delta_T, w=w,
            sigma_slide=sigma_slide, scale_width=scale_width,
        )
        if device == "cpu":
            kwargs["metric"] = metric
        result_k = run_fn(**kwargs)
        surfaces.append(result_k)

    return surfaces, probe_result


# ---------------------------------------------------------------------------
# Step C1 - HDF5 schema v7 save / load

def _provenance_v7() -> dict:
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    cuda_driver = gpu_name = "cpu-only"
    try:
        from numba import cuda
        if cuda.is_available():
            ctx = cuda.current_context()
            gpu_name = ctx.device.name.decode() if isinstance(ctx.device.name, bytes) else str(ctx.device.name)
            cuda_driver = str(cuda.runtime.get_version())
    except Exception:
        pass
    return {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "username": getpass.getuser(),
        "hifuku_version": hv,
        "python_version": sys.version,
        "cuda_driver_version": cuda_driver,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
    }


def save_surface(
    surfaces: list[LikelihoodSurface],
    path: Union[str, Path],
    *,
    alignment_paths: list[Union[str, Path, None]],
    gene_labels: list[str],
    anchor_trees: list[HifukuTree],
    taxon_names: list[str],
    anchor_distances: np.ndarray,
    metric_quality: np.ndarray,
    global_positions: np.ndarray,
    seed: int = 0,
    metric: str = "cbs",
) -> None:
    """Write a list of LikelihoodSurface objects to an HDF5 file (schema v7).

    The schema layout mirrors Section 4.9 of PLAN_2D_CV.md:

        /  attrs: schema_version=7, field_type="2d", metric, seed,
                  n_genes, n_triplets
        /namespace/taxon_names
        /genes/{i}/  attrs: gene_label, alignment_path, alignment_sha256
                    /nj_tree   (scalar UTF-8 Newick string)
        /anchor_graph/  anchor_distances (n_genes, n_genes)
                        metric_quality   (n_genes, n_genes)
                        global_positions (n_genes, 2)
                        laman_edges      (3, 2)
        /triplets/{j}/  attrs: gene_indices (3,)
                       /samples/  lambda1, lambda2, z_residual, v_now,
                                  logL, accepted, chain_id
                       /bias_rounds/  positions (n_rounds+1, N_max, 2)
                                      weights   (n_rounds+1, N_max)
                                      h         (scalar attr)

    Parameters
    ----------
    surfaces : list[LikelihoodSurface]
        One surface per gene; surfaces[k] pairs with gene_labels[k] and
        alignment_paths[k].  Current Phase 7 always produces one triplet
        covering all three genes (gene_indices = [0, 1, 2]).
    alignment_paths : list[str | Path | None]
        File path for each alignment (for provenance).  Pass None for a gene
        whose source file is not available; SHA-256 will be stored as "".
    gene_labels : list[str]
        Human-readable label for each gene (length == len(surfaces)).
    anchor_trees : list[HifukuTree]
        The three NJ anchor trees (r1, r2, r3); restricted to the shared
        namespace and serialized as Newick.
    taxon_names : list[str]
        Global taxon namespace (shared by all genes and anchors).
    anchor_distances : np.ndarray, shape (n_genes, n_genes)
        Pairwise CBS distances from compute_anchor_distances.
    metric_quality : np.ndarray, shape (n_genes, n_genes)
        Pairwise B_frac quality scores.
    global_positions : np.ndarray, shape (n_genes, 2)
        2D positions of the anchor trees in the barycentric chart (P1, P2, P3
        stacked row-wise).
    seed : int
        Master RNG seed recorded in root attrs.
    metric : str
        Name of the tree-distance metric used (default "cbs").
    """
    path = Path(path)
    n_genes = len(surfaces)
    laman_edges = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)

    with h5py.File(path, "w") as f:
        f.attrs["schema_version"] = _SCHEMA_VERSION
        f.attrs["field_type"] = _FIELD_TYPE
        f.attrs["metric"] = metric
        f.attrs["seed"] = seed
        f.attrs["n_genes"] = n_genes
        f.attrs["n_triplets"] = 1

        # Namespace
        ns = f.create_group("namespace")
        ns.create_dataset(
            "taxon_names",
            data=np.array(taxon_names, dtype=object),
            dtype=_STR_DTYPE,
        )

        # Per-gene metadata
        for i, (label, aln_path_raw, anchor) in enumerate(
            zip(gene_labels, alignment_paths, anchor_trees)
        ):
            g = f.create_group(f"genes/{i}")
            g.attrs["gene_label"] = label
            aln_path = Path(aln_path_raw) if aln_path_raw else None
            g.attrs["alignment_path"] = str(aln_path) if aln_path else ""
            if aln_path and aln_path.exists():
                sha = hashlib.sha256(aln_path.read_bytes()).hexdigest()
            else:
                sha = ""
            g.attrs["alignment_sha256"] = sha
            restricted = anchor.restrict(taxon_names)
            g.create_dataset("nj_tree", data=restricted.as_newick(), dtype=_STR_DTYPE)

        # Anchor graph
        ag = f.create_group("anchor_graph")
        ag.create_dataset("anchor_distances", data=anchor_distances.astype(np.float64))
        ag.create_dataset("metric_quality", data=metric_quality.astype(np.float64))
        ag.create_dataset("global_positions", data=global_positions.astype(np.float64))
        ag.create_dataset("laman_edges", data=laman_edges)

        # Single triplet covering all three genes
        tj = f.create_group("triplets/0")
        tj.attrs["gene_indices"] = np.array([0, 1, 2], dtype=np.int32)

        # One surface per gene stored as separate sample arrays under the triplet.
        # Phase 7 runs one surface per gene; the triplet holds three genes,
        # and each gene's samples are stored in triplets/0/genes/{k}/.
        for k, surf in enumerate(surfaces):
            sg = tj.create_group(f"genes/{k}/samples")
            sg.create_dataset("lambda1",    data=surf.lambda1)
            sg.create_dataset("lambda2",    data=surf.lambda2)
            sg.create_dataset("z_residual", data=surf.z_residual)
            sg.create_dataset("v_now",      data=surf.v_now)
            sg.create_dataset("logL",       data=surf.logL)
            sg.create_dataset("accepted",   data=surf.accepted)
            sg.create_dataset("chain_id",   data=surf.chain_id)

            br = tj.create_group(f"genes/{k}/bias_rounds")
            br.attrs["h"] = surf.h
            br.attrs["n_chains"] = surf.n_chains
            br.attrs["n_rounds"] = surf.n_rounds
            br.attrs["steps_per_round"] = surf.steps_per_round
            br.attrs["kT"] = surf.kT
            br.attrs["delta_T"] = surf.delta_T
            br.attrs["seed"] = surf.seed
            br.create_dataset(
                "positions",
                data=surf.bias_round_positions,
                compression="gzip", compression_opts=4,
            )
            br.create_dataset(
                "weights",
                data=surf.bias_round_weights,
                compression="gzip", compression_opts=4,
            )

        # Provenance
        pv = f.create_group("provenance")
        for k, v in _provenance_v7().items():
            pv.attrs[k] = str(v)


def load_surface(path: Union[str, Path]) -> tuple[list[LikelihoodSurface], dict]:
    """Load LikelihoodSurface objects from an HDF5 file written by save_surface.

    Returns
    -------
    (surfaces, meta) : (list[LikelihoodSurface], dict)
        ``surfaces[k]`` is the surface for gene k of triplet 0.
        ``meta`` holds namespace, gene labels, anchor graph arrays, and
        provenance as plain Python dicts/lists/arrays.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        sv = int(f.attrs.get("schema_version", 0))
        if sv != _SCHEMA_VERSION:
            raise ValueError(
                f"Expected HDF5 schema v{_SCHEMA_VERSION}, got v{sv} in {path}. "
                f"Use load_field() for v6 (1D) files."
            )
        ft = str(f.attrs.get("field_type", ""))
        if ft != _FIELD_TYPE:
            raise ValueError(
                f"Expected field_type='2d', got '{ft}' in {path}."
            )

        def _str(x):
            return x.decode("utf-8") if isinstance(x, bytes) else str(x)

        taxon_names = [_str(s) for s in f["namespace/taxon_names"][:]]

        n_genes = int(f.attrs["n_genes"])
        gene_labels = []
        alignment_paths = []
        alignment_sha256s = []
        nj_trees_nwk = []
        for i in range(n_genes):
            g = f[f"genes/{i}"]
            gene_labels.append(_str(g.attrs["gene_label"]))
            alignment_paths.append(_str(g.attrs["alignment_path"]))
            alignment_sha256s.append(_str(g.attrs["alignment_sha256"]))
            nwk_raw = g["nj_tree"][()]
            nj_trees_nwk.append(_str(nwk_raw) if not isinstance(nwk_raw, np.ndarray)
                                 else _str(nwk_raw.flat[0]))

        ag = f["anchor_graph"]
        anchor_distances = ag["anchor_distances"][:]
        metric_quality = ag["metric_quality"][:]
        global_positions = ag["global_positions"][:]
        laman_edges = ag["laman_edges"][:]

        surfaces = []
        tj = f["triplets/0"]
        gene_indices = list(tj.attrs["gene_indices"])
        for k in range(n_genes):
            sg = tj[f"genes/{k}/samples"]
            br = tj[f"genes/{k}/bias_rounds"]
            surfaces.append(LikelihoodSurface(
                lambda1=sg["lambda1"][:],
                lambda2=sg["lambda2"][:],
                z_residual=sg["z_residual"][:],
                v_now=sg["v_now"][:],
                logL=sg["logL"][:],
                accepted=sg["accepted"][:],
                chain_id=sg["chain_id"][:],
                bias_round_positions=br["positions"][:],
                bias_round_weights=br["weights"][:],
                h=float(br.attrs["h"]),
                n_chains=int(br.attrs["n_chains"]),
                n_rounds=int(br.attrs["n_rounds"]),
                steps_per_round=int(br.attrs["steps_per_round"]),
                seed=int(br.attrs["seed"]),
                kT=float(br.attrs["kT"]),
                delta_T=float(br.attrs["delta_T"]),
            ))

        provenance = dict(f["provenance"].attrs) if "provenance" in f else {}

    meta = {
        "taxon_names": taxon_names,
        "gene_labels": gene_labels,
        "alignment_paths": alignment_paths,
        "alignment_sha256s": alignment_sha256s,
        "nj_trees_nwk": nj_trees_nwk,
        "anchor_distances": anchor_distances,
        "metric_quality": metric_quality,
        "global_positions": global_positions,
        "laman_edges": laman_edges,
        "gene_indices": gene_indices,
        "provenance": provenance,
    }
    return surfaces, meta
