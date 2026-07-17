"""
surface.py - CPU 2D collective-variable (2D-CV) metadynamics surface.

Step B2: ProbeResult dataclass and probe_and_seed.
Step B3: LikelihoodSurface dataclass, _run_surface_cpu, run_surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hifuku.anchor_triangle import AnchorTriangle, CBSMetric, TreeMetric, barycentric
from hifuku.constants import (
    BIAS_MEMBRANE_TENSION,
    DEFAULT_DELTA_T,
    DEFAULT_K,
    DEFAULT_KBT,
    DEFAULT_N_PARTICLES,
    DEFAULT_N_ROUNDS,
    DEFAULT_SCALE_WIDTH,
    DEFAULT_SIGMA_SLIDE,
    _NNI_THRESH,
    _SPR_THRESH,
    _SLIDE_THRESH,
)
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree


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
                    tree, taxon_table, rng, sigma=DEFAULT_SIGMA_SLIDE
                )
            else:
                new_tree, log_hr = branch_scale_move(
                    tree, taxon_table, rng, width=DEFAULT_SCALE_WIDTH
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
    h = BIAS_MEMBRANE_TENSION * delta_s_mean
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

    Returns
    -------
    (surfaces, probe_result) : (list[LikelihoodSurface], ProbeResult)
        ``surfaces[k]`` is the likelihood surface for alignments[k].
        ``probe_result`` contains the shared probe cloud statistics.
    """
    p_alns = probe_alignments if probe_alignments is not None else alignments
    p_mods = probe_models if probe_models is not None else models

    kps_template, probe_result = probe_and_seed(
        r1=r1, r2=r2, r3=r3,
        alignments=p_alns, models=p_mods,
        triangle=triangle, taxon_table=taxon_table,
        metric=metric, n_probe=n_probe, n_max=n_max, seed=seed,
    )

    surfaces: list[LikelihoodSurface] = []
    for k, (aln_k, model_k, start_k) in enumerate(
        zip(alignments, models, start_trees)
    ):
        # Independent bias surface for each run; same initial particle positions,
        # independent (zero) weights and a fresh RNG stream.
        kps_k = KernelParticleSurface(kps_template.positions.copy(), kps_template.h)
        result_k = _run_surface_cpu(
            r1=r1, r2=r2, r3=r3,
            alignment=aln_k, model=model_k,
            start_tree=start_k,
            surface=kps_k,
            triangle=triangle, taxon_table=taxon_table,
            metric=metric,
            n_chains=n_chains, n_rounds=n_rounds, steps_per_round=steps_per_round,
            seed=seed + 1000 + k,
            kT=kT, delta_T=delta_T, w=w,
            sigma_slide=sigma_slide, scale_width=scale_width,
        )
        surfaces.append(result_k)

    return surfaces, probe_result
