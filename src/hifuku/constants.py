"""
Centralized constants and default parameter values for Hifuku.

Every fixed numeric value used across chain_tree.py, gpu_metadynamics.py, and
field.py lives here, documented by purpose and citation.  The distinction
between structural constants (set by hardware or algorithm design) and tunable
defaults (runtime parameters users may override) is fluid, so both categories
live in this single module for cross-reference.

---------------------------------------------------------------------
Structural constants - not overridable at runtime
---------------------------------------------------------------------

The following constants define the hardware interface or enforce algorithmic
invariants.  They are not exposed as function kwargs.  The CUDA constants are
baked into kernel shared-memory array literals and require numba recompilation
to change.  The invariant constants are required for correctness (e.g. detailed
balance) and have no sensible alternative value.

_N_THREADS : int = 128
    CUDA block width (threads per block) for all kstep and Felsenstein kernels.
    Each thread handles one site-pattern column.  128 threads matches the
    warp-multiple heuristic for NVIDIA Blackwell (sm_12x) hardware; the value
    is baked into the shared-memory array literal in kstep_kernel, so changing
    it requires editing the kernels directly.
    STRUCTURAL: compile-time literal in kstep_kernel shared-memory declaration.

_N_DNA : int = 4
    Number of DNA character states (A, C, G, T).
    STRUCTURAL: biological constant; inner Felsenstein loops unroll over exactly 4 states.

_N_AA : int = 20
    Number of amino-acid character states.
    STRUCTURAL: biological constant; inner Felsenstein loops unroll over exactly 20 states.

_MAX_LEAVES : int = 512
    Maximum number of leaves supported per tree.  Sets the compile-time size of
    cuda.local.array membership bitmasks in nni_device and spr_device
    (chain_tree.py); numba CUDA requires a literal integer size at JIT compile
    time.  A tree with n leaves requires 2n - 1 nodes; 512 leaves supports up
    to 1 023-node trees, covering typical phylogenomic datasets.
    STRUCTURAL: compile-time cuda.local.array size; changing requires kernel recompilation.

_SPR_STACK : int = 2 * _MAX_LEAVES
    Size of the iterative DFS stack in _rebuild_node_order_dfs_device.
    The worst-case DFS depth for an n-leaf binary tree is n - 1 (caterpillar
    topology); 2 * _MAX_LEAVES provides a factor-of-two safety margin and
    accommodates the two-phase DFS used by spr_device.
    STRUCTURAL: derived from _MAX_LEAVES; same compile-time constraint.

---------------------------------------------------------------------
Felsenstein pruning
---------------------------------------------------------------------

_RESCALE_THRESHOLD : float = 1e-20
    Minimum float32 partial-likelihood value below which per-node rescaling is
    applied during the Felsenstein peeling recursion.  Prevents float32
    underflow on long-branch or high-pattern-count trees.  The numba-wrapped
    float32 version _RESCALE_THRESHOLD_F32 is declared locally in
    gpu_metadynamics.py after importing this raw Python float.
    Used in: gpu_metadynamics.py (kstep_kernel* Felsenstein phase).
    Ref: ayres2019beagle3 (rescalePartials strategy).

---------------------------------------------------------------------
Metadynamics bias deposition
---------------------------------------------------------------------

_DEPOSIT_N_SIGMA : float = 4.0
    Support half-width for each well-tempered Gaussian deposit, measured in
    units of sigma_G.  Bins outside [s_obs - N*sigma_G, s_obs + N*sigma_G]
    are skipped.  Four sigma captures 99.994 percent of the Gaussian mass;
    extending to five covers only 0.006 percent more while visiting more
    bias-grid bins.
    Used in: gpu_metadynamics.py (deposit_kernel).
    Ref: barducci2008welltempered (Gaussian deposition schedule).

---------------------------------------------------------------------
Move probability schedule
---------------------------------------------------------------------

The move mix follows SCALEABLE_SPEC.md D-A11.  A single Uniform(0, 1) draw
u_move is compared against cumulative thresholds in kstep_kernel:

  u_move < _SPR_THRESH   (0.10)  -> SPR        (10%)
  u_move < _NNI_THRESH   (0.35)  -> NNI        (25%)
  u_move < _SLIDE_THRESH (0.95)  -> slide      (60%)
  else                            -> scale      ( 5%)

SPR and NNI explore topology space.  Branch-slide provides fine-grained
branch-length tuning.  Branch-scale makes occasional global rescalings; its
budget is capped at 5 percent because every rejection triggers a full
O(n * n_patterns) Felsenstein recomputation (all P_mats change).  The freed
budget goes to branch-slide.
Ref: minh2020iqtree2 (NNI/SPR topology move framework).

P_MOVE_SPR, P_MOVE_NNI, P_MOVE_SLIDE, P_MOVE_SCALE : float
    Individual move probabilities (must sum to 1.0).

_SPR_THRESH, _NNI_THRESH, _SLIDE_THRESH : float
    Cumulative thresholds for the single-draw move selection in kstep_kernel.
    Used in: gpu_metadynamics.py (kstep_kernel* move selection phase).

_P_NNI_SWAP_LEFT : float = 0.5
    Probability of choosing a left swap (vs. right) for an NNI move.  Equal
    probability of both directions makes the NNI proposal symmetric, giving
    log_hastings_ratio = 0.
    STRUCTURAL: the 0.5/0.5 split is required for the NNI Hastings ratio to be 0;
    any other value breaks detailed balance.
    Used in: gpu_metadynamics.py (kstep_kernel* NNI swap direction draw).
    Ref: minh2020iqtree2 (symmetric NNI, doNNI).

---------------------------------------------------------------------
Move type indices
---------------------------------------------------------------------

Integer indices into the per-chain move accept/total count arrays
(move_accept_cnt and move_total_cnt, both shape (M, _N_MOVE_TYPES)).  These
must match the move_type values stored by thread 0 in flags[1] inside
kstep_kernel.
STRUCTURAL: these indices are hard-coded into the GPU kernel; changing them
requires editing kstep_kernel* and all code that reads the count arrays.

_MOVE_NNI   : int = 0
_MOVE_SLIDE : int = 1
_MOVE_SCALE : int = 2
_MOVE_SPR   : int = 3
_N_MOVE_TYPES : int = 4

---------------------------------------------------------------------
Default proposal widths (GPU path)
---------------------------------------------------------------------

DEFAULT_SIGMA_SLIDE : float = 0.01
    Initial standard deviation for the Normal(0, sigma_slide) branch_slide
    proposal.  Adapted during warmup by the Robbins-Monro scheme in run_chains.
    Used in: gpu_metadynamics.py (run_chains default), field.py.

DEFAULT_SCALE_WIDTH : float = 0.2
    Initial half-width for the Uniform(-scale_width/2, scale_width/2)
    branch_scale exponent U, where exp(U) is the global branch multiplier.
    Adapted during warmup by the Robbins-Monro scheme.
    Used in: gpu_metadynamics.py (run_chains default), field.py.

---------------------------------------------------------------------
Default bias grid geometry
---------------------------------------------------------------------

DEFAULT_S_MIN : float = 0.0
    Lower bound of the 1-D CV bias grid.  The CV s = ||embed(T) - embed(T_ref)||_2
    is always >= 0 (Euclidean distance), so s_min = 0 is exact.

DEFAULT_S_MAX : float = 5.0
    Initial upper bound of the bias grid.  For typical phylogenomic datasets
    the CV rarely exceeds 3-4; 5.0 provides margin for early exploration.

DEFAULT_N_BIAS_BINS : int = 100
    Number of equally-spaced grid bins over [s_min, s_max].

DEFAULT_SIGMA_G : float = 0.2
    Gaussian deposition kernel width sigma_G.  Chosen to span approximately
    4 grid bins with the default n_bins=100 and s_max=5.0 (bin width = 0.05).
    Ref: barducci2008welltempered (Gaussian metadynamics schedule).
    Ref: raiteri2006multiwalker (multi-walker metadynamics).

---------------------------------------------------------------------
Default metadynamics parameters
---------------------------------------------------------------------

DEFAULT_KBT : float = 1.0
    Thermal energy kT in the same units as log-likelihood (nats).  Setting
    kT = 1 and working in nats is the natural choice; the MH acceptance
    criterion is then log_alpha = delta_logL + delta_V / delta_T + log_hr.

DEFAULT_GAMMA = "auto"
    Well-tempered bias factor gamma > 1, or "auto" to infer from the probe.
    "auto" (the default) estimates gamma = 1 + _GAMMA_AUTO_C * sigma_logL^2 / kT
    from the adaptive warmup probe's measured per-step logL standard deviation.
    Pass a float to override (e.g. gamma=10.0 for faster convergence on known
    landscapes).  Requires warmup="adaptive"; raises ValueError otherwise.
    Ref: barducci2008welltempered (well-tempered schedule, gamma parameter).

DEFAULT_DELTA_T : float = 4.0
    Fallback well-tempering temperature increment used as a placeholder during
    the probe phase when gamma="auto".  Equals kT*(5-1) with kT=1.  The
    actual delta_T used for deposits is inferred from the probe and may differ.
    Ref: barducci2008welltempered.

_GAMMA_AUTO_C : float = 2.0
    Multiplier in the auto-gamma heuristic: gamma = 1 + _GAMMA_AUTO_C * sigma_logL^2 / kT.
    Derived from empirical F_barrier / sigma_logL^2 ratios across three genes
    (1.5-2.5); C=2 gives gamma values in the range 32-50 for typical alignments.

_GAMMA_AUTO_MIN : float = 5.0
    Minimum gamma returned by auto-inference (floor).  Values below 5 give
    delta_T < 4*kT, which barely outpaces unbiased sampling.

_GAMMA_AUTO_MAX : float = 1000.0
    Maximum gamma returned by auto-inference (ceiling).  Very large gamma
    approaches standard (non-tempered) metadynamics.

DEFAULT_K : int = 100
    Steps per round per chain in the three-kernel loop.  Larger K amortizes
    kernel-launch overhead and snapshot cost; K = 100 gives approximately
    5-20 us overhead per step at typical tree and alignment sizes.
    Ref: raiteri2006multiwalker (Raiteri protocol; K steps between syncs).

DEFAULT_N_ROUNDS : int = 200
    Default number of rounds (n_rounds * K steps per chain = total steps).

DEFAULT_N_ROUNDS_AUTO_MAX : int = 1000
    Upper bound on rounds when running with n_rounds='auto'.  The run halts
    earlier once the convergence gate fires; this cap prevents runaway
    execution on pathological landscapes.

GATE_N_BINS : int = 40
    Number of histogram bins used by ConvergenceGate to estimate F(s).

GATE_CUM_FRAC : float = 0.90
    Fraction of TW-weighted probability mass defining the informative bins
    for the density-masked ΔF_max comparison.

GATE_DF_THRESH : float = 2.0
    Halt threshold for density-masked ΔF_max(W3/W4) in nats.

GATE_N_WINDOWS : int = 4
    Number of equal time windows used by the gate for the F(s) comparison.

GATE_N_CONSEC : int = 3
    Number of consecutive rounds that must all pass before the gate fires.

GATE_MIN_CT : int = 5
    Minimum raw sample count per histogram bin for a bin to be considered
    valid in the gate F(s) estimate.

GATE_INTERIOR_PEARSON : float = 0.9
    Threshold for the interior check of the 2D map-fidelity gate.  The check is a
    count-weighted Pearson correlation of the two windows' per-cell mean
    log-likelihood.  The map has settled when the correlation reaches this value.
    Used in: convergence2d.py.

GATE_FOOTPRINT_IOU : float = 0.9
    Threshold for the footprint check of the 2D map-fidelity gate.  The check is
    the weighted Jaccard of the two windows' per-cell sample counts.  Coverage has
    settled when the overlap reaches this value.
    Used in: convergence2d.py.

GATE_WINDOW_ROUNDS : int = 5
    Number of rounds per time window in the 2D map-fidelity gate.  The gate
    compares the last two non-overlapping windows, so it needs at least twice this
    many rounds before it can report convergence.
    Used in: convergence2d.py, surface.py.

GATE_N_GRID : int = 32
    Grid resolution per axis for the map-fidelity gate.  A coarse grid gives more
    samples per cell and a cheaper check than the render grid.
    Used in: convergence2d.py, surface.py.

GATE_GRID_MARGIN : float = 0.25
    Margin in barycentric units around the unit chart for the map-fidelity gate
    grid.  The fixed extent is [-margin, 1 + margin] on each axis.  A sample
    outside the extent is dropped.
    Used in: convergence2d.py, surface.py.

DEFAULT_M : int = 32
    Default number of chains.  For production runs on Blackwell (GB10, 48 SMs)
    at least 96 chains are needed to fill all SMs (D-A1 in SCALEABLE_SPEC.md).
    32 is a development and smoke-test default.

---------------------------------------------------------------------
Tree saving and thinning
---------------------------------------------------------------------

DEFAULT_FE_N_BINS : int = 50
    Number of bins in the free-energy histogram F(s) computed from the
    reweighted samples.

DEFAULT_THINNING_LEAF_THRESHOLD : int = 50
    If n_leaves <= this value, thinning_t = DEFAULT_THINNING_SMALL; otherwise
    thinning_t = DEFAULT_THINNING_LARGE.

DEFAULT_THINNING_SMALL : int = 1
    Save every accepted tree for small trees (n_leaves <= threshold).

DEFAULT_THINNING_LARGE : int = 10
    Save every 10th accepted tree for large trees (n_leaves > threshold).

---------------------------------------------------------------------
Adaptive warmup probe
---------------------------------------------------------------------

The adaptive warmup begins with a short probe phase: _N_PROBE_ROUNDS rounds
of _K_PROBE steps each at _BETA_PROBE, with no bias deposits.  From the
chain-to-chain variation in logL and s across those rounds, _derive_warmup_schedule
in gpu_metadynamics.py derives beta_warmup and n_warmup automatically.

_N_PROBE_ROUNDS : int = 5
    Number of probe rounds.  With M=256 chains and _N_PROBE_ROUNDS-1=4
    consecutive-round differences, we obtain 4*256=1024 DlogL and Ds
    samples -- enough for a stable standard-deviation estimate without
    significantly advancing the chains.

_K_PROBE : int = 1
    Steps per probe round.  A single step per round gives the sharpest
    per-step statistics; more steps per round would conflate consecutive
    moves and underestimate sigma_logL.

_BETA_PROBE : float = 0.10
    Beta used during the probe phase.  Low enough (effective proposal width
    1/sqrt(0.1) ~ 3x the adapted width) that chains begin dispersing and
    typical barriers are crossed; high enough that branch-scale proposals
    (Uniform(-w, w) exponent) remain bounded and s does not diverge.
    Used in: gpu_metadynamics.py (_derive_warmup_schedule, probe loop).

_BETA_FLOOR : float = 0.05
    Minimum beta that _derive_warmup_schedule will return during warmup.
    Keeping it at or below _BETA_PROBE avoids a discontinuity at the
    probe-to-warmup transition.
    Used in: gpu_metadynamics.py (_derive_warmup_schedule).

_S_MAX_PROBE_FACTOR : float = 3.0
    When s_max=None is passed to run_chains (auto-derive mode), the bias
    grid upper bound is set to _S_MAX_PROBE_FACTOR * max_s_warmup, where
    max_s_warmup is the maximum s observed over all chains across the probe
    and the zero-deposit warmup rounds.  A factor of 3 gives a 3x safety
    margin over the warmup exploration range, which is comparable to the
    full production range (warmup explores ~80% of the production range at
    beta_warmup).  The bias grid is finalized before the first deposit round,
    so no bias is placed in incorrect bins.
    Used in: gpu_metadynamics.py (run_chains, auto s_max derivation).

---------------------------------------------------------------------
Adaptive proposal tuning (Robbins-Monro)
---------------------------------------------------------------------

sigma_slide and scale_width are adapted during the first n_adapt_rounds of
run_chains to drive per-move acceptance rates toward a target.  The adaptation
uses a log-scale stochastic approximation:

    log(w_{t+1}) = log(w_t) + gamma_t * (alpha_hat_t - alpha*)
    gamma_t = step_scale / (t + t0) ** kappa

where w is the proposal width (sigma_slide or scale_width), alpha_hat_t is the
observed acceptance rate in round t, alpha* is the target rate, and gamma_t is
a decreasing step size satisfying the Robbins-Monro conditions (sum = inf,
sum of squares < inf) when kappa in (0.5, 1].
Ref: atchade2005adaptive (adaptive MCMC via Robbins-Monro stochastic approximation).
Ref: roberts1997scaling (23.4 percent optimal acceptance for RW Metropolis proposals).

DEFAULT_TARGET_ACCEPTANCE : float = 0.234
    Optimal MH acceptance rate for random-walk proposals in the limit of many
    dimensions.  Empirically 20-30 percent is a robust target.
    Ref: roberts1997scaling.

DEFAULT_ADAPT_KAPPA : float = 0.75
    Robbins-Monro decay exponent for the adaptation step size gamma_t.
    Must be in (0.5, 1]; kappa = 0.75 is the standard choice.
    Ref: atchade2005adaptive.

DEFAULT_ADAPT_T0 : int = 10
    Initial offset t0 that slows adaptation during early rounds when the
    acceptance estimate is noisy.  With t0 = 10 the first step size is
    step_scale / 10**0.75 ~= 0.18 (for step_scale = 1.0).
    Ref: atchade2005adaptive.

DEFAULT_ADAPT_STEP_SCALE : float = 1.0
    Multiplicative scale for the adaptation step size.

DEFAULT_SIGMA_SLIDE_MIN : float = 1e-6
    Floor for sigma_slide after adaptation; prevents collapse to zero.

DEFAULT_SIGMA_SLIDE_MAX : float = 10.0
    Ceiling for sigma_slide; prevents runaway for degenerate chains.

DEFAULT_SCALE_WIDTH_MIN : float = 1e-4
    Floor for scale_width.

DEFAULT_SCALE_WIDTH_MAX : float = 10.0
    Ceiling for scale_width.

---------------------------------------------------------------------
2D CV: kernel particle bias surface
---------------------------------------------------------------------

BIAS_MEMBRANE_TENSION : float = 2.0
    Dimensionless ratio h / (mean MCMC step size delta_s), where h is the
    support radius of the SPH cubic smoothing kernel W used as the bias-surface
    basis.  Analogous to sigma / step_size in conventional metadynamics;
    Barducci-Laio guidance is 1 to 5, start 2 to 4.  The name "membrane
    tension" is a deliberate metaphor: h sets the spatial extent of each bias
    deposit, just as surface tension sets the length scale of a membrane's
    response to point forces.  To recover h at runtime:
        h = BIAS_MEMBRANE_TENSION * mean_step_size
    Used in: kernel_particle.py, surface.py.
    Ref: barducci2008welltempered (sigma choice guidance).
    Ref: monaghan1992sph (SPH cubic smoothing kernel W and support radius).

DEFAULT_N_PARTICLES : int = 256
    Fixed particle budget N_max for the kernel particle bias surface.  All
    N_max particles are seeded from the probe cloud at initialization (weights
    zero); the budget never changes during a run.  A deposit scatters its weight
    onto fixed particles by kernel proximity; field-preserving migration
    redistributes particles between rounds.
    The GPU hash table size is derived automatically as the next power of 2
    >= 2 * N_max (load factor <= 0.5).
    Used in: kernel_particle.py, surface.py.

---------------------------------------------------------------------
Tree metric (normalized branch score)
---------------------------------------------------------------------

METRIC_W : float = 0.0
    Topology weight of the normalized branch-score metric, in [0, 1].  The tree
    distance is d = sqrt((1 - w) * CBS^2 / C_ref + w * RF / R_ref), a weighted
    combination of the clade branch score CBS and the Robinson-Foulds count RF.
    w = 0 is the pure branch score; w = 1 is pure topology.  C_ref and R_ref
    normalize the two terms to a common scale (the mean CBS^2 and mean RF over the
    anchor set), so w means the same across datasets with different branch-length
    magnitudes.  The normalizers are computed once over the full anchor set, so
    every chart built on those anchors uses the same metric and can be stitched
    into one frame.  The metric does not encode where it saturates; z (the
    out-of-plane residual) and B_frac carry that separately.
    Used in: metric/branch_score.py.
    Ref: kuhner1994branch (branch score), robinson1981rf (topological distance).

---------------------------------------------------------------------
2D CV: anchor validation thresholds
---------------------------------------------------------------------

B_FRAC_THRESHOLD : float = 0.35
    Minimum CBS metric quality score B_frac = 2*B / (A + C_ref) required for
    each anchor pair.  B_frac in [0, 1]; near 0 means the split branch score
    has lost resolution for that pair (metric saturation - distinct from
    substitution saturation, which is a property of the sequence evolution
    model, not the tree-distance metric).  Any pair below this threshold
    causes a hard error naming the pair and its B_frac value.
    Used in: anchor_triangle.py.
    Ref: kuhner1994branch (split branch score, B_frac definition).

ANCHOR_Q_MIN : float = 0.05
    Minimum triangle quality Q = lambda_min / lambda_max of the 2x2 covariance
    of the three anchor positions P1, P2, P3 in the triangle embedding.  Q is
    in (0, 1]: Q = 1 for an equilateral triangle, Q -> 0 as the anchors become
    collinear.  It is the anchor-only proxy for geometric dilution of precision
    (GDOP): trilateration is best-conditioned when the query sees the three
    anchors approximately 120 degrees apart, which occurs at the centroid of an
    equilateral triangle.  Anchors with Q < ANCHOR_Q_MIN are too near-collinear
    for the second axis to carry useful information; a hard error is raised with
    the diagnostic (d12, d13, d23, both eigenvalues, and Q).
    Used in: anchor_triangle.py.
    Ref: parkinson1996gdop (GDOP, geometric dilution of precision in navigation).

---------------------------------------------------------------------
Field-preserving migration (SPH adaptive mesh)
---------------------------------------------------------------------

BIAS_MONITOR_CURVATURE_WEIGHT : float = 0.1
    Weight w of the curvature term in the migration monitor
    M = |grad V| + w * |lap V|.  The monitor is the information density that
    drives equidistribution.  Migration moves particles from low-M regions to
    high-M regions.  The gradient term is robust from sparse particles.  It marks
    the edges of features, where the bias acts on the walkers.  The curvature
    term marks local maxima, where the gradient is zero.  Keep w small so the
    gradient dominates.
    Used in: kernel_particle.py.
    Ref: berger1989amr (adaptive mesh refinement).
    Ref: huang2011movingmesh (equidistribution, monitor function).

BIAS_MIGRATION_INTERVAL : int = 5
    Run the migration phase once every BIAS_MIGRATION_INTERVAL deposit rounds.
    Migration is a periodic batch, aligned to the GPU round schedule.  It runs
    slow relative to chain mixing.  A field-preserving re-grid does not change the
    field the walkers sample, so this interval sets representation quality, not
    stability.
    Used in: surface.py.

BIAS_MIGRATION_COOLDOWN : int = 2
    A particle that was just split or merged cannot migrate for this many
    migration phases.  The cooldown and the deadband together stop the
    representation from re-gridding the same region repeatedly.
    Used in: kernel_particle.py.

BIAS_SPLIT_OFFSET_FRAC : float = 0.25
    Offset of a split's two children from the parent position, as a fraction of
    h.  Each child carries half the parent weight and sits at the parent position
    plus or minus BIAS_SPLIT_OFFSET_FRAC * h along the split direction.  This
    preserves the total weight and the center of mass.  A value of 0.25 places the
    children 0.5 h apart, well within one kernel width.
    Used in: kernel_particle.py.
    Ref: vacondio2013splitmerge (conservative particle split).

BIAS_MIGRATION_DEFICIT_RATIO : float = 3.0
    Relative threshold that stops migration.  The resolution deficit of a
    particle is monitor(p) / (1 + crowd), where crowd is the number of other
    particles within h.  A migration phase moves particles into the highest-
    deficit region until the worst deficit falls below
    BIAS_MIGRATION_DEFICIT_RATIO times the mean deficit.  A larger value migrates
    less often and tolerates more imbalance.
    Used in: kernel_particle.py.
    Ref: berger1989amr (refine where the error indicator is largest).

---------------------------------------------------------------------
Reserve queue (deposits outside particle range)
---------------------------------------------------------------------

BIAS_RESERVE_TARGET : int = 32
    Q_target, the number of weight-zero reserve particles in the free list
    [A, N), where A is the active-particle count and N is DEFAULT_N_PARTICLES.
    A deposit that lands where no particle is within range takes one reserve
    particle and places it there.  Migration reclaims low-monitor particles to
    refill the reserve toward this target.  Size it to cover the number of new
    regions first sampled per migration interval.  An empty reserve (A -> N)
    signals that the complexity or the deposit rate exceeds the particle budget.
    Used in: kernel_particle.py, surface.py.
    Ref: vacondio2013splitmerge (variable-resolution particle management).

---------------------------------------------------------------------
Interest-state exploration kernel
---------------------------------------------------------------------

INTEREST_STAGNATION_PATIENCE : int = 20
    Number of walker steps without a change in log-likelihood before the
    extremum-search mode makes a long jump or restarts.
    Used in: surface.py.
    Ref: wales1997basinhopping (basin hopping restarts).
    Ref: lourenco2003ils (iterated local search, stagnation).

INTEREST_LEVY_MU : float = 2.0
    Flight exponent of the Levy long-jump proposal.  The jump length l follows
    P(l) ~ l^(-mu) for l >= 1, with 1 < mu <= 3.  This constant denotes the flight
    exponent mu, not the Levy-stable stability index alpha; the two relate by
    mu = 1 + alpha.  The value 2.0 is the optimum for sparse targets in
    viswanathan1999levy.  The long jump gives ergodic coverage, including coverage
    of low-likelihood regions.
    Used in: moves.py.
    Ref: viswanathan1999levy (Levy-flight random search, optimal mu = 2).

INTEREST_LEVY_MAX_MOVES : int = 50
    Cap on the number of SPR moves in one Levy jump.  It bounds the cost of a rare
    very long jump.
    Used in: moves.py.

INTEREST_CONTOUR_FRAC : float = 0.25
    Tolerance for a contour-following move, as a fraction of the probe
    log-likelihood scale sigma.  A move stays on-contour when
    |delta logL| < INTEREST_CONTOUR_FRAC * sigma.  This supports the mid-band
    sampling that equalizes time across elevation levels.
    Used in: surface.py.
    Ref: wang2001wanglandau (flat-histogram sampling across levels).
    Ref: marinari1992tempering (simulated tempering).

INTEREST_LOWZ_WEIGHT : float = 0.1
    Mild preference weight for low out-of-plane residual z in the low-elevation
    basin mode.  Keep it small.  A strong low-z preference would prevent the
    exploration from finding genuine off-plane structure.
    Used in: modes.py.

INTEREST_N_BANDS_MIN : int = 2
INTEREST_N_BANDS_MAX : int = 8
    Lower and upper bounds on the adaptive elevation-band count.  The count grows
    with the ratio of the whole-run log-likelihood spread to the median per-walker
    spread, then clamps to this range.
    Used in: interest.py.

INTEREST_BAND_RAMP_CAP : float = 0.7
    Upper bound on the banding coefficient.  The coefficient scales how often the
    elevation band chooses a walker move mode.  A cap below 1 keeps the bands as a
    guide, so walkers still diffuse across and out of the bands.
    Used in: interest.py, modes.py.

INTEREST_STD_WINDOW : int = 50
    Length of the recent log-likelihood window that gives each walker spread.  The
    median of these spreads is the denominator of the band-count ratio.
    Used in: interest.py.

INTEREST_GRADIENT_EMA : float = 0.3
    Smoothing factor for the local log-likelihood gradient.  The gradient is an
    exponential moving average of |delta logL| / sigma.
    Used in: interest.py.

INTEREST_BAND_RECOMPUTE_INTERVAL : int = 1
    Number of rounds between refreshes of the band edges, count, and coefficient.
    Used in: surface.py.

INTEREST_SIGMA_FLOOR : float = 1.0
    Floor on the log-likelihood scale that normalizes the gradient and the
    stagnation test.  It prevents division by a near-zero spread early in a run.
    Used in: surface.py, interest.py.

MODE_RAMBLE_BETA : float = 0.3
    Tempering factor on the log-likelihood term in the mid-elevation ramble
    acceptance.  A value below 1 lets the walker spread across elevation.
    Used in: modes.py.
    Ref: marinari1992tempering (simulated tempering).

MODE_BASIN_STEP_SCALE : float = 3.0
    Proposal-scale multiplier for the low-elevation basin mode.  Large steps cover
    ground.
    Used in: modes.py.
    Ref: wales1997basinhopping (basin hopping).

MODE_EXTREMUM_STEP_SCALE : float = 0.3
    Proposal-scale multiplier for the extremum mode.  Small steps refine a peak.
    Used in: modes.py.

MODE_BASIN_TOPO_PROB : float = 0.6
MODE_RAMBLE_TOPO_PROB : float = 0.35
MODE_EXTREMUM_TOPO_PROB : float = 0.1
    Probability that a proposal is a topology move (SPR or NNI) rather than a
    branch move, per mode.  Basin favors topology moves to cover tree space.
    Extremum favors branch moves to refine.
    Used in: modes.py.

MODE_TOPO_SPR_FRAC : float = 0.3
    Probability that a topology move is an SPR rather than an NNI.
    Used in: modes.py.

MODE_BRANCH_SLIDE_FRAC : float = 0.9
    Probability that a branch move is a slide rather than a global scale.
    Used in: modes.py.

MODE_QUANTILE_BASIN : float = 1.0 / 3.0
MODE_QUANTILE_EXTREMUM : float = 2.0 / 3.0
    Elevation-quantile thresholds that split walkers into basin, ramble, and
    extremum modes.
    Used in: modes.py.

"""

# ---- CUDA kernel layout ----
_N_THREADS: int = 128
_N_DNA: int = 4
_N_AA: int = 20
_MAX_LEAVES: int = 512
_SPR_STACK: int = 2 * _MAX_LEAVES

# ---- Felsenstein pruning ----
_RESCALE_THRESHOLD: float = 1e-20

# ---- Metadynamics bias deposition ----
_DEPOSIT_N_SIGMA: float = 4.0

# ---- Move probability schedule ----
P_MOVE_SPR: float = 0.10
P_MOVE_NNI: float = 0.25
P_MOVE_SLIDE: float = 0.60
P_MOVE_SCALE: float = 0.05

_SPR_THRESH: float = P_MOVE_SPR
_NNI_THRESH: float = P_MOVE_SPR + P_MOVE_NNI
_SLIDE_THRESH: float = P_MOVE_SPR + P_MOVE_NNI + P_MOVE_SLIDE

_P_NNI_SWAP_LEFT: float = 0.5

# ---- Move type indices ----
_MOVE_NNI: int = 0
_MOVE_SLIDE: int = 1
_MOVE_SCALE: int = 2
_MOVE_SPR: int = 3
_N_MOVE_TYPES: int = 4

# ---- Default proposal widths ----
DEFAULT_SIGMA_SLIDE: float = 0.01
DEFAULT_SCALE_WIDTH: float = 0.2

# ---- Elite-archive survey (MAP-Elites) ----
# Niche grid over the barycentric chart.  The grid is unbounded: a niche is a
# square cell of side ARCHIVE_CELL, indexed by integer coordinates from the
# origin, and exploration is bounded by the log-likelihood gate, not a chart
# window.  ARCHIVE_GPU_EXTENT is the half-width of the device's dense niche
# allocation (a memory bound, not a domain); the gate stops the fill inside it,
# and the survey warns if the filled region ever reaches the allocation edge.
ARCHIVE_CELL: float = 0.02        # niche side in barycentric units
ARCHIVE_GPU_EXTENT: float = 4.0   # device allocation half-width (both axes)
ARCHIVE_N_ITERS: int = 60000   # survey budget cap (variations); the auto-halt usually stops first

# Auto-halt on discovery saturation.  The survey runs in batches; the halt reads
# trailing-window rates.  Coverage is the crisp signal (new niches per batch);
# precision is the elite gain per batch as a fraction of the elite range, with a
# loose threshold because within-niche refinement never fully stops.
ARCHIVE_BATCH: int = 500          # variations per convergence batch
ARCHIVE_GATE_WINDOW: int = 10     # trailing window (batches) for the rates
# Halt thresholds on the scale-invariant rates (see archive._windowed_rates): the
# fractional growth of the filled set per batch, and the mean per-niche elite gain
# per batch as a fraction of the elite range.  Dividing by the filled count makes
# these independent of the domain size, so one pair fits any cell and margin.
ARCHIVE_COVERAGE_EPS: float = 2.0e-4    # halt when the domain grows < 0.02% per batch
ARCHIVE_PRECISION_EPS: float = 1.0e-4   # halt when the mean per-niche refinement is tiny

# GPU survey worker geometry.  Each batch runs ARCHIVE_WALK_M device blocks (one
# per worker), each an unconditional walk of ARCHIVE_WALK_K steps, so a batch is
# ARCHIVE_WALK_M * ARCHIVE_WALK_K variations, chosen near ARCHIVE_BATCH so the
# trailing-window halt reads the same rate scale as the CPU survey.  The default
# is K = 1: with a full Felsenstein per step there is no incremental reuse to
# amortize, so worker persistence gives no wall-time gain, while K > 1 both
# starves occupancy and lets the unconditional walk drift downhill off the elite
# set.  K = 1 with large M is vanilla batched MAP-Elites and matches the CPU
# archive.  K stays a knob for a future dirty-path Felsenstein.
ARCHIVE_WALK_M: int = 512         # device blocks (walkers) per batch
ARCHIVE_WALK_K: int = 1           # unconditional steps per walker
# Batches launched back-to-back between host checkpoints.  The GPU runs this many
# walk-and-place pairs without a host sync, then one checkpoint copies the fitness
# array, updates the stats and the running best, refreshes the selectable keys,
# and tests the halt.  Larger keeps the GPU busier but coarsens the halt and lets
# selection use slightly older keys.
ARCHIVE_STREAM_CHECK: int = 8
# The streaming survey halts after this many consecutive checkpoints whose
# scale-invariant coverage and precision rates are both below threshold.  The
# gated domain has a soft boundary that trickles niches, so a debounce over
# consecutive quiet checkpoints is steadier than one long windowed average: a
# lone spike resets it, a sustained lull fires it.
ARCHIVE_STREAM_HALT: int = 5

# Log-likelihood domain gate.  Exploration should map a region safely larger than
# the usable one (good logL and acceptable out-of-plane residual z), then the
# usable domain is clipped offline on a closed contour.  A candidate niche is
# created only when its tree is within this many nats of the best tree found, a
# relative floor that follows the best.  This is a suggested margin, chosen well
# beyond the usable band so the survey overshoots without chasing the far fringe;
# the survey also accepts an absolute floor instead.  The gate is off unless a
# margin or floor is passed.
ARCHIVE_LOGL_MARGIN: float = 100.0

# ---- Default bias grid geometry ----
DEFAULT_S_MIN: float = 0.0
DEFAULT_S_MAX: float = 5.0
DEFAULT_N_BIAS_BINS: int = 100
DEFAULT_SIGMA_G: float = 0.2

# ---- Default metadynamics parameters ----
DEFAULT_KBT: float = 1.0
DEFAULT_GAMMA = "auto"
DEFAULT_DELTA_T: float = 4.0  # fallback for probe phase; actual value inferred from probe
DEFAULT_K: int = 100
DEFAULT_N_ROUNDS: int = 200
DEFAULT_N_ROUNDS_AUTO_MAX: int = 1000

# ---- Convergence gate ----
GATE_N_BINS: int = 40
GATE_CUM_FRAC: float = 0.90
GATE_DF_THRESH: float = 2.0
GATE_N_WINDOWS: int = 4
GATE_N_CONSEC: int = 3
GATE_MIN_CT: int = 5
# 2D map-fidelity gate
GATE_INTERIOR_PEARSON: float = 0.9
GATE_FOOTPRINT_IOU: float = 0.9
GATE_WINDOW_ROUNDS: int = 5
GATE_N_GRID: int = 32
GATE_GRID_MARGIN: float = 0.25

DEFAULT_M: int = 32

# ---- Tree saving and thinning ----
DEFAULT_FE_N_BINS: int = 50
DEFAULT_THINNING_LEAF_THRESHOLD: int = 50
DEFAULT_THINNING_SMALL: int = 1
DEFAULT_THINNING_LARGE: int = 10

# ---- Adaptive proposal tuning ----
DEFAULT_TARGET_ACCEPTANCE: float = 0.234
DEFAULT_ADAPT_KAPPA: float = 0.75
DEFAULT_ADAPT_T0: int = 10
DEFAULT_ADAPT_STEP_SCALE: float = 1.0
DEFAULT_SIGMA_SLIDE_MIN: float = 1e-6
DEFAULT_SIGMA_SLIDE_MAX: float = 10.0
DEFAULT_SCALE_WIDTH_MIN: float = 1e-4
DEFAULT_SCALE_WIDTH_MAX: float = 10.0

# ---- Adaptive warmup probe ----
_N_PROBE_ROUNDS: int   = 5
_K_PROBE:        int   = 1
_BETA_PROBE:     float = 0.10
_BETA_FLOOR:     float = 0.05
_GAMMA_AUTO_C:   float = 2.0
_GAMMA_AUTO_MIN: float = 5.0
_GAMMA_AUTO_MAX: float = 1000.0
_S_MAX_PROBE_FACTOR: float = 3.0

# ---- 2D CV: kernel particle bias surface ----
BIAS_MEMBRANE_TENSION: float = 2.0
DEFAULT_N_PARTICLES: int = 256

# ---- Tree metric (normalized branch score) ----
METRIC_W: float = 0.0

# ---- 2D CV: anchor validation thresholds ----
B_FRAC_THRESHOLD: float = 0.35
ANCHOR_Q_MIN: float = 0.05

# ---- 2D CV: offline analysis ----
DEFAULT_MOVIE_N_GRID: int = 64   # grid resolution for the analysis2d 2D renderers
CACHE_SNAP_STRIDE: int = 10      # store V_grid every N rounds in the postprocess cache
DEFAULT_ELEVATION_QUANTILE: float = 0.9  # per-cell logL quantile for elevation_map (1.0 = strict max)

# ---- Field-preserving migration (SPH adaptive mesh) ----
BIAS_MONITOR_CURVATURE_WEIGHT: float = 0.1
BIAS_MIGRATION_INTERVAL: int = 5
BIAS_MIGRATION_COOLDOWN: int = 2
BIAS_SPLIT_OFFSET_FRAC: float = 0.25
BIAS_MIGRATION_DEFICIT_RATIO: float = 3.0

# ---- Reserve queue (deposits outside particle range) ----
BIAS_RESERVE_TARGET: int = 32

# ---- Interest-state exploration kernel ----
INTEREST_STAGNATION_PATIENCE: int = 20
INTEREST_LEVY_MU: float = 2.0
INTEREST_LEVY_MAX_MOVES: int = 50
INTEREST_CONTOUR_FRAC: float = 0.25
INTEREST_LOWZ_WEIGHT: float = 0.1
INTEREST_N_BANDS_MIN: int = 2
INTEREST_N_BANDS_MAX: int = 8
INTEREST_BAND_RAMP_CAP: float = 0.7
INTEREST_STD_WINDOW: int = 50
INTEREST_GRADIENT_EMA: float = 0.3
INTEREST_BAND_RECOMPUTE_INTERVAL: int = 1
INTEREST_SIGMA_FLOOR: float = 1.0

# ---- Mode controller ----
MODE_RAMBLE_BETA: float = 0.3
MODE_BASIN_STEP_SCALE: float = 3.0
MODE_EXTREMUM_STEP_SCALE: float = 0.3
MODE_BASIN_TOPO_PROB: float = 0.6
MODE_RAMBLE_TOPO_PROB: float = 0.35
MODE_EXTREMUM_TOPO_PROB: float = 0.1
MODE_TOPO_SPR_FRAC: float = 0.3
MODE_BRANCH_SLIDE_FRAC: float = 0.9
MODE_QUANTILE_BASIN: float = 1.0 / 3.0
MODE_QUANTILE_EXTREMUM: float = 2.0 / 3.0
