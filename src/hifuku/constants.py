"""
Centralized constants for the elite-archive tree-space survey.

Every fixed numeric value used across the survey lives here, grouped by purpose.
Some are STRUCTURAL (compile-time literals baked into device-kernel array shapes)
and cannot change without editing the kernels; the rest are tuning defaults.
"""
from __future__ import annotations

# ---- CUDA kernel layout (STRUCTURAL) ----
# Block width for the device kernels; also the shared-memory reduction size.
_N_THREADS: int = 128
# Substitution-model state counts.
_N_DNA: int = 4
_N_AA: int = 20
# Compile-time upper bound on leaves, sizing cuda.local.array DFS buffers.
_MAX_LEAVES: int = 512
# Two-phase DFS stack depth used by spr_device_2d.
_SPR_STACK: int = 2 * _MAX_LEAVES

# ---- Felsenstein pruning ----
# Per-node rescaling floor for float32 partials (never switch partials to f64).
_RESCALE_THRESHOLD: float = 1e-20

# ---- Move mix ----
# Proposal probabilities: SPR 10%, NNI 25%, branch-slide 60%, branch-scale 5%.
# One Uniform(0,1) draw is compared against the cumulative thresholds below.
P_MOVE_SPR: float = 0.10
P_MOVE_NNI: float = 0.25
P_MOVE_SLIDE: float = 0.60
_SPR_THRESH: float = P_MOVE_SPR
_NNI_THRESH: float = P_MOVE_SPR + P_MOVE_NNI
_SLIDE_THRESH: float = P_MOVE_SPR + P_MOVE_NNI + P_MOVE_SLIDE
# Probability an NNI swaps the left (vs right) child.
_P_NNI_SWAP_LEFT: float = 0.5

# ---- Proposal widths ----
# Branch-slide step std (log-scale) and branch-scale half-width.
DEFAULT_SIGMA_SLIDE: float = 0.01
DEFAULT_SCALE_WIDTH: float = 0.2

# ---- Levy relocation move ----
# Heavy-tailed relocation: flight exponent and per-move step cap.
# Ref: viswanathan1999levy.
INTEREST_LEVY_MU: float = 2.0
INTEREST_LEVY_MAX_MOVES: int = 50

# ---- Elite-archive survey (MAP-Elites) ----
# Niche side in barycentric units (the grid is unbounded; the log-likelihood
# gate, not a chart box, bounds exploration).
ARCHIVE_CELL: float = 0.02
# Half-extent of the device niche allocation (a memory bound, not a domain).
ARCHIVE_GPU_EXTENT: float = 4.0
# Survey budget cap in variations.
ARCHIVE_N_ITERS: int = 60000
# Variations per convergence batch (CPU survey).
ARCHIVE_BATCH: int = 500
# Trailing window (batches) for the discovery-saturation halt.
ARCHIVE_GATE_WINDOW: int = 10
# Halt thresholds on the windowed coverage and precision rates.
ARCHIVE_COVERAGE_EPS: float = 2.0e-4
ARCHIVE_PRECISION_EPS: float = 1.0e-4
# Walkers per pass and walk steps per walker.  One pass draws ARCHIVE_WALK_M
# parents, moves each of them ARCHIVE_WALK_K times, and places every candidate
# together.  The GPU runs the walkers in parallel blocks.  The CPU runs them in
# a loop.  ARCHIVE_WALK_M = 1 gives one parent and one move per pass, which is
# the mode that compares the two engines walker by walker.
ARCHIVE_WALK_M: int = 512
ARCHIVE_WALK_K: int = 1
# Variations between two checkpoints.  A checkpoint reads the survey statistics,
# tests the halt, and calls the monitor.  The value divides by the pass size to
# give the number of passes per checkpoint on either engine.
ARCHIVE_CHECKPOINT_EVERY: int = 4096
# Streaming loop: walk-place pairs per device interval, and consecutive quiet
# intervals that trigger the halt.
ARCHIVE_STREAM_CHECK: int = 8
ARCHIVE_STREAM_HALT: int = 5
# Relative log-likelihood gate: a variation makes a niche only within this many
# nats of the best tree found.
ARCHIVE_LOGL_MARGIN: float = 100.0

# ---- Tree metric (normalized branch score) ----
# Topology weight in [0, 1]: 0 = branch length (CBS), 1 = topology (RF).
METRIC_W: float = 0.0

# ---- Anchor validation thresholds ----
# Minimum per-pair B_frac quality (metric-saturation guard) and minimum triangle
# quality Q (near-collinear-anchor guard).
B_FRAC_THRESHOLD: float = 0.35
ANCHOR_Q_MIN: float = 0.05

# ---- Offline chart analysis ----
# Grid resolution for rendered maps and the elevation quantile per cell.
DEFAULT_MOVIE_N_GRID: int = 64
DEFAULT_ELEVATION_QUANTILE: float = 0.9
