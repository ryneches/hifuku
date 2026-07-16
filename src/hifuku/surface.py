"""
surface.py - CPU 2D collective-variable (2D-CV) metadynamics surface.

Step B2: ProbeResult dataclass and probe_and_seed.
Step B3 (_run_surface_cpu, LikelihoodSurface) will be appended here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hifuku.anchor_triangle import AnchorTriangle, CBSMetric, TreeMetric, barycentric
from hifuku.constants import (
    BIAS_MEMBRANE_TENSION,
    DEFAULT_N_PARTICLES,
    DEFAULT_SCALE_WIDTH,
    DEFAULT_SIGMA_SLIDE,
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
