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

# ---- Substitution model ----
# The sweeps after which the shared Jacobi eigensolver of the substitution
# model stops.  The method usually needs 6 to 10; this is Rutishauser's cap,
# and the browser's solver uses the same value.
# Ref: rutishauser1966jacobi (pp. 2-3).
JACOBI_MAX_SWEEPS: int = 50

# ---- Felsenstein pruning ----
# Per-node rescaling floor for float32 partials (never switch partials to f64).
_RESCALE_THRESHOLD: float = 1e-20

# ---- Random draws ----
# Scale that turns the top 24 bits of a 64-bit draw into a float32 in [0, 1).
# A float32 significand holds 24 bits, so taking 24 gives a largest value of
# (2**24 - 1) * 2**-24, the largest float32 below one, and both operands of the
# product are exactly representable.  Keeping more bits than the significand
# holds rounds the top of the range up to exactly 1.0.
# Ref: goualard2022drawing.
_UNIT_FLOAT32_SCALE: float = 2.0 ** -24

# ---- Rounding error ----
# The float types that a recorded precision can name, coarsest first.
# "float-float" is a value held as two float32 parts (the WGSL engine).
FLOAT_TYPES: tuple = ("float32", "float-float", "float64")
# The unit roundoff of each float type: half its machine epsilon, and the largest
# relative error of rounding a real number in range to the nearest float.  It
# shares a magnitude with _UNIT_FLOAT32_SCALE, which is a draw scale and moves
# independently.
# Ref: higham2002accuracy (Theorem 2.2).
UNIT_ROUNDOFF: dict = {"float32": 2.0 ** -24, "float64": 2.0 ** -53}
# The compensated sum Python uses for floats, which accumulates its corrections
# separately (the variant of Kielbasinski and of Neumaier), keeps each term within
# this many unit roundoffs of its exact value, provided that n^2 u is at most the
# limit.
# Ref: higham2002accuracy (section 4.3, p. 85, eq. 4.10).
_COMPENSATED_SUM_TERM: float = 2.1
_COMPENSATED_SUM_LIMIT: float = 0.1
# The bind group that holds the runtime zero of the WGSL float-float library.
# Group 0 belongs to each kernel's own buffers, so the library's binding cannot
# collide with them.
WGSL_RUNTIME_GROUP: int = 1

#: The limits that the WebGPU specification grants every device unless a
#: page asks for more: the largest storage buffer that one binding holds, the
#: largest buffer, the largest workgroup count of one dispatch dimension, and
#: the largest workgroup memory of one kernel, in bytes.
#: A survey exported for the browser is sized to these, so that it runs on
#: any WebGPU device.
WEBGPU_DEFAULT_LIMITS: dict = {"storage": 134217728, "buffer": 268435456,
                               "workgroups": 65535, "workgroup_storage": 16384}

# Invocations per workgroup in the WGSL likelihood kernels, one invocation per
# site pattern.  64 is a multiple of the SIMD width of NVIDIA, Apple and AMD
# GPUs (32 or 64 lanes) and is within the WebGPU default limit of 256.  The
# product kernel's tree reduction needs a power of two.
WGSL_WORKGROUP_SIZE: int = 64
# The workgroups of each walker in the WGSL quartet column dispatch
# (quartet.wgsl).  Each invocation reads one quartet column at a time, so a
# walker has this many times WGSL_WORKGROUP_SIZE columns in progress.  Each
# workgroup first writes the post-order row of every internal node to its
# workgroup memory.  Measured on an NVIDIA GB10 (Vulkan), for the column and
# placement dispatches of one step: on the NCLDV markers (61 taxa,
# N_g = 3650, 192 walkers) 1.48 ms at 4 groups, 1.35 ms at 8 and 1.21 ms at
# 16; on 512 GTDB taxa (N_g = 2549, 128 walkers) 1.44, 1.29 and 1.25 ms.
# The walk step changed by less than its noise of about 1%.
WGSL_QUARTET_COLUMN_GROUPS: int = 16
# Invocations per workgroup of the WGSL quartet pair kernel (quartet.wgsl,
# section pairs), which takes one pair of trees per workgroup.  The tree
# reduction needs a power of two.  Measured for 1,000 trees of 61 taxa on a
# sample of 16,384 quartets (499,500 pairs, 16,384 pairs per submit), as the
# sum of the device time of the submits: on an NVIDIA GB10 (Vulkan) 0.35 s at
# 32 threads, 0.31 s at 64, 0.41 s at 128 and 0.45 s at 256; on Mesa
# llvmpipe (LLVM 20, 20 cores of the same machine) 8.3, 8.4 and 8.4 s at 32,
# 64 and 128.
QUARTET_PAIR_THREADS: int = 64
# The most pairs of trees in one submit of the WGSL quartet pair kernel.  The
# host reads the distances back, reports the progress and checks for a stop
# after each submit, so this value sets the time of one submit.  The value is
# a declared limit of cost.  Measured as for QUARTET_PAIR_THREADS, at 64
# threads, as the device time of all submits and of the longest one: on the
# NVIDIA GB10 0.46 s and 0.010 s at 4,096 pairs, 0.31 s and 0.019 s at
# 16,384, and 0.29 s and 0.060 s at 65,536; on llvmpipe 9.8 s and 0.11 s,
# 8.4 s and 0.34 s, and 15.0 s and 2.1 s.
QUARTET_PAIR_SUBMIT: int = 16384
# The largest value of path_edges + N + 1 for which the float32 bound of the
# WGSL quartet pair kernel holds, with N the quartet count of the sample.  It
# is u / (2 w) for the float32 unit roundoff u = 2^-24 and the float64
# division error w = 2^-53 (section 1d of
# docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py).
QUARTET_PAIR_SIZE_LIMIT: int = 2 ** 28
# The compiled WGSL pipelines kept for reuse, least recently used first out.
# A kernel whose source holds per-call sizes or offsets compiles once for each
# distinct source, so the cache needs a bound.  A survey runs a few dozen
# distinct kernels, which this holds with room to spare.
WGSL_PIPELINE_CACHE_SIZE: int = 256
# The WGSL pruning kernel returns each pattern's exponent to the host as an f32,
# and the product kernel takes it back as one.  An f32 holds every integer below
# 2^24 exactly, so the host refuses a tree whose exponent could reach this.
WGSL_EXPONENT_TRANSFER_LIMIT: int = 2 ** 24
# Every exponent inside the WGSL product kernel is an i32, whose range ends at
# 2^31.  The host refuses an input whose exponents could reach this smaller
# limit, which leaves a factor of two for the sums of the tree reduction.
WGSL_PRODUCT_EXPONENT_LIMIT: int = 2 ** 30
# The domains on which the WGSL TwoSum and TwoProduct are exact.  A WGSL
# implementation may flush a subnormal operand, result or error to zero, so
# each must be zero or normal.  TwoSum: each operand zero or at least
# FF_TWO_SUM_MIN = 2^(e_min + p - 1) in magnitude, so that every value is a
# multiple of 2^e_min.  TwoProduct: normal factors with |a b| at least
# FF_TWO_PROD_MIN = 2^(e_min + 2p - 1), so that the error is a multiple of
# 2^e_min.  For float32, e_min = -126 and p = 24.  With gradual underflow the
# product bound would be 2^(e_min + p); flushing raises it by p - 1.
# Ref: joldes2017tight (p. 3); derived in
# docs/theory/algebra/joldes2017tight-error-free-domain.py.
FF_TWO_SUM_MIN: float = 2.0 ** -103
FF_TWO_PROD_MIN: float = 2.0 ** -79
# The relative error bound of one float-float addition, ff_add, which is
# AccurateDWPlusDW with its 2Sums done as a comparison and Fast2Sum.  The
# bound holds for p >= 3 and is asymptotically optimal.
# Ref: joldes2017tight (Theorem 3.1, p. 7; p. 3 for the Fast2Sum form);
# muller2022formalization (Property 2.2, p. 5).
FF_ADD_RELATIVE_ERROR: float = (
    3 * UNIT_ROUNDOFF["float32"] ** 2 / (1 - 4 * UNIT_ROUNDOFF["float32"]))
# The relative error bound of one float-float multiplication, ff_mul, which is
# DWTimesDW1, or DWTimesDW2 when a compiler contracts it to an fma.  Both
# bounds assume rounding to nearest, which the WGSL specification does not
# promise and hifuku.wgsl.device.rounds_to_nearest checks; the specification
# also names no tie-breaking rule, so this is the larger of the two bounds
# that hold for any rule: 11u^2 / (2 (1 + u)^2)
# for DWTimesDW1 (p >= 6) and 5u^2 / (1 + u)^2 for DWTimesDW2 (p >= 5).
# Ref: muller2022formalization (Theorems 2.7 and 2.8, p. 9).
# The chain bounds that use both constants are derived in
# docs/theory/algebra/joldes2017tight-ff-chain-bounds.py.
FF_MUL_RELATIVE_ERROR: float = (
    11 * UNIT_ROUNDOFF["float32"] ** 2 / (2 * (1 + UNIT_ROUNDOFF["float32"]) ** 2))
# The unit roundoff of float-float arithmetic: the larger of the bounds of its
# sum and product, so that each satisfies the standard model with it.
# Derived in docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py.
UNIT_ROUNDOFF["float-float"] = max(FF_ADD_RELATIVE_ERROR, FF_MUL_RELATIVE_ERROR)
# The error of the operations and library functions that a computation at each
# precision uses, beyond the unit roundoff of +, - and *.  One unit in the last
# place (ULP) of a result y is at most 2u |y|.
#   "division": the relative error of a division.
#   "sqrt": the relative error of a square root.
#   "exp": (e0, e1); the computed exp(-x) has relative error at most e0 + e1 x
#       for a normal result.
#   "log": (a_l, r_l); the computed log(y) has error at most a_l + r_l |log y|.
#       At float64 a computed log1p also has relative error at most r_l.  At
#       float32 the figures have no source for log1p, because WGSL has none,
#       so a device log1p needs its own sourced figure.
#   "min_normal": the smallest normal number.
# float64 is the host.  Division and sqrt are correctly rounded (IEEE 754).
# exp, log, log1p, log2 and cosh are taken as 2 ULP (4u): the largest maximum
# known error that the GNU C Library manual lists for these functions in
# double precision on x86_64 and AArch64 (its table of known maximum errors of
# the math functions).  The list holds measured errors, not guarantees, and
# it does not list log2.  So the value is an assumption.
# float32 is a device, with the figures of the WGSL specification for f32
# (section 15.7.4.1): a division within 2.5 ULP, sqrt inherited from
# 1 / inverseSqrt (inverseSqrt within 2 ULP, then the division), exp within
# 3 + 2|x| ULP, and log within an absolute 2^-21 on [0.5, 2] and 3 ULP outside.
# The CUDA guide (section 5.6) gives, for the float32 functions that numba
# calls without fastmath, the largest observed distance from the correctly
# rounded result: 0 ULP for a division and for sqrtf (IEEE 754), 2 ULP for
# expf and 1 ULP for logf.  With the half ULP of the correct rounding, each is
# within the WGSL figure above, so the same figures cover the CUDA engine.
# The guide states that these are measured errors, not guarantees.  The fast
# intrinsics (__logf: 3 ULP outside [0.5, 2] from the correctly rounded
# result) are not covered, so a CUDA kernel of this bound must not use
# fastmath.
# Ref: w3c2026wgsl (section 15.7.4.1); glibc_manual (known maximum errors of
# the math functions); cuda_math_accuracy (section 5.6, the accuracy tables);
# higham2002accuracy (Theorem 2.2).
ARITHMETIC_ERROR: dict = {
    "float64": {
        "division": UNIT_ROUNDOFF["float64"],
        "sqrt": UNIT_ROUNDOFF["float64"],
        "exp": (4 * UNIT_ROUNDOFF["float64"], 0.0),
        "log": (0.0, 4 * UNIT_ROUNDOFF["float64"]),
        "min_normal": 2.0 ** -1022,
    },
    "float32": {
        "division": 5 * UNIT_ROUNDOFF["float32"],
        "sqrt": ((1 + 5 * UNIT_ROUNDOFF["float32"])
                 / (1 - 4 * UNIT_ROUNDOFF["float32"]) - 1),
        "exp": (6 * UNIT_ROUNDOFF["float32"], 4 * UNIT_ROUNDOFF["float32"]),
        "log": (2.0 ** -21, 6 * UNIT_ROUNDOFF["float32"]),
        "min_normal": 2.0 ** -126,
    },
}
# The relative error of the host hypot of two float64 numbers, in Python
# (math.hypot) and in JavaScript (Math.hypot).  Neither language specifies the
# accuracy of its hypot, so the value is an assumption, not a sourced value:
# 2 ULP, the figure that ARITHMETIC_ERROR gives the float64 exp.  The bound on
# two readings of the chart misfit uses it
# (hifuku.precision.quartet_misfit_error).
HOST_HYPOT_ERROR: float = 4 * UNIT_ROUNDOFF["float64"]
# The relative error of the host sine and cosine of a float64 number in Python
# (math.sin, math.cos), which call the platform's C library.  The table of known
# maximum errors of the GNU C Library manual lists these functions, but no
# source states the accuracy of the macOS library, so the value is an
# assumption, not a sourced value: 2 ULP, as for HOST_HYPOT_ERROR.  The
# comparison of the tree-space conformance fixture across platforms uses it
# (tests/test_phylo_conformance.py).
# Ref: glibc_manual (known maximum errors of the math functions).
HOST_TRIG_ERROR: float = 4 * UNIT_ROUNDOFF["float64"]
# The smallest low part that the WGSL product kernel keeps.  The kernel holds
# each float-float value as a high part in [1/2, 1) and a low part, times a
# power of two, and sets a low part below this to zero.  Every TwoSum operand
# in a product is then a multiple of 2^e_min, whether or not the compiler
# fuses the cross terms, so every TwoSum is exact on a device that flushes
# subnormal values.  The relative change is below 2 FF_LOW_PART_MIN = 2^-78
# for each product.  It shares a magnitude with FF_TWO_PROD_MIN and moves
# independently.
# Derived in docs/theory/algebra/joldes2017tight-higham2002accuracy-weighted-product.py.
# Ref: joldes2017tight (p. 3).
FF_LOW_PART_MIN: float = 2.0 ** -79
# The degree of the Taylor polynomial of the float-float expm1 of the WGSL
# engine: the smallest N whose relative truncation error,
# |r|^N e^(2|r|) / (N+1)!, is below 2^-48 for |r| up to ln 2 / 2.
# The argument at or below which that expm1 returns -1: the largest integer L
# with e^L <= 2^-50.
# Derived in docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py.
FF_EXPM1_TERMS: int = 12
FF_EXPM1_FLOOR: float = -35.0
# The Newton steps of the float-float reciprocal square root of the WGSL
# engine: the fewest that bring the exact-arithmetic error of a start from
# WGSL's inverseSqrt (2 ULP) below 2^-48.  Derived in
# docs/theory/algebra/w3c2026wgsl-joldes2017tight-ff-rsqrt.py.
FF_RSQRT_NEWTON_STEPS: int = 2

# ---- Numerical floors ----
# Each floor is the smallest input one operation accepts, not a tolerance on a
# result.  A floor and a threshold that share a magnitude are still separate
# values: they guard different operations and move independently.
#
# Smallest uniform draw passed to log() in the Box-Muller transform.
_BOX_MULLER_U_FLOOR: float = 1e-20
# Smallest site likelihood passed to log() in the Felsenstein root reduction.
_SITE_L_FLOOR: float = 1e-300
# Smallest half-edge written when an SPR splits a graft edge in two.
_MIN_SPLIT_EDGE: float = 1e-6
# The domain of the WGSL float-float reciprocal square root, [2^-60, 2^100].
# Below 2^-60 a flushed subnormal low part of the argument moves the result
# by more than its bound allows; above 2^100 the result's low part can flush.
# The WGSL placement returns z = 0 when -c lies below the lower end, and
# scales a sum of squared lengths below it by a power of two.  Derived in
# docs/theory/algebra/w3c2026wgsl-joldes2017tight-ff-rsqrt.py.
FF_RSQRT_DOMAIN: tuple = (2.0 ** -60, 2.0 ** 100)
# Smallest distance used in a Shepard weight, so a grid point that coincides
# with a sample gets a large finite weight.
_SHEPARD_DIST_FLOOR: float = 1e-9
# Smallest out-of-plane scale that attenuates a Shepard weight.
_Z_SCALE_FLOOR: float = 1e-9
# The support of the smoothed surface (utils.wendland_grid), as a multiple of
# Shepard's density radius, pi r^2 = 7 A / N.  At 1 the surface covers the
# points that Shepard's own surface covers, and about seven elites share the
# weight at a point.  A larger factor smooths more and bridges wider gaps.
# Derived in docs/theory/algebra/wendland1995rbf-shepard1968-smoothed-surface.py.
WENDLAND_SUPPORT_FACTOR: float = 1.0
# Below either of these the GDOP of a placement is reported as infinite: the
# first when the placement sits on an anchor vertex, the second when the
# geometry matrix is singular.
_GDOP_NORM_FLOOR: float = 1e-12
_GDOP_DET_FLOOR: float = 1e-30

# ---- Neighbor joining ----
# Distance assigned to a saturated pair, where the correction has no finite
# value.
_SATURATED_DIST: float = 10.0

# The occupancy a taxon needs to enter a gene tree, over and above carrying
# anything at all: the fraction of the alignment's sites at which it holds a
# residue.  Zero asks for nothing further, which is the default.
#
# Two separate things decide whether a taxon is placed, and only the second is
# tunable.
#
# A taxon carrying no residue is always dropped, whatever this is set to.  A
# taxon-matched set of alignments holds a row for every taxon in every gene, so
# the set concatenates into one partitioned matrix, and a taxon lacking a gene
# is an all-gap row.  That is right for a concatenated species tree and unusable
# in a tree of that gene alone: nothing in the row can be compared, so every
# distance from it is capped and it lands wherever the cap puts it.  Refusing it
# is validation of the input rather than a choice about it.
#
# All-gap is the extreme of a continuous problem, and this constant is where the
# rest of that problem is answered.  A truncated gene carries some sites without
# carrying enough to place reliably.  Measured over 122 archaeal marker-gene
# alignments of 2339 taxa each, most genes are close to bimodal: a taxon is
# either absent or above three quarters occupancy, with under 10 percent in
# between.
# Dropping the empty rows alone takes the capped fraction of pairs from between
# 18 and 41 percent to between 0.0 and 0.3, and asking for 0.75 on top removes a
# further 3 to 11 percent of taxa for no further gain.  On such a gene this
# value hardly matters.
#
# It matters where an alignment is fragmentary throughout.  One of the 122 holds
# 68 percent of its taxa below half occupancy; dropping the empty rows leaves
# 14.1 percent of its pairs capped, which is above SATURATED_PAIR_WARN_FRAC, and
# clearing it needs 0.25 here, which costs 59 percent of the taxa.  The default
# does not make that trade silently: it leaves the pairs capped, the correction
# records them, and the run warns, so the choice stays with the caller.
#
# trimAl removes a sequence on a different reading, its overlap with the rest of
# the alignment rather than its own completeness; see ``taxon_occupancy``.
# Ref: capella2009trimal.
MIN_TAXON_OCCUPANCY: float = 0.0

# ---- Weighted re-embedding (SMACOF) ----
# Iteration cap and the stress change that stops the majorization.
_SMACOF_ITERS: int = 300
_SMACOF_TOL: float = 1e-9

# How many candidate chart sets one stacked solve holds.  The solve keeps about
# a dozen arrays of shape (C, n, n) at once, so the memory a round of selection
# needs would otherwise grow with the number of candidates, which is itself
# cubic in the anchor count: a pool of 30 anchors admits 4059 triples, and one
# of 50 admits 19600.  Scoring a round in chunks of this size bounds that at
# about a dozen arrays of (SMACOF_BATCH, n, n), and a chunk this wide still
# fills the vector units, so bounding the memory costs no measurable speed.
SMACOF_BATCH: int = 512

# ---- Scoring a candidate framework ----
# Which quantile of the per-gene misfit scores a framework.  Each gene's misfit
# is its flatness on whichever chosen chart suits it best, as a length in the
# units of the metric, and the quantile says that nearly every gene is well
# charted.  The median would let a framework score well while serving a
# substantial minority of genes poorly, the mean would let a few pathological
# genes decide, and the worst gene alone would make most candidates look alike.
FRAMEWORK_SCORE_QUANTILE: float = 0.90

# ---- Searching for an anchor pool ----
# The search scores a random sample of the candidate pools and reports how its
# best draw ranks.  SEARCH_QUANTILE is the fraction of pools the best draw is
# claimed to fall in, and SEARCH_CONFIDENCE the probability of that claim: the
# draws they ask for are log(1 - c) / log(1 - q), which is 59 for these two and
# does not depend on how many pools there are.  Derived in
# docs/theory/algebra/bergstra2012random-sample-confidence.py.
SEARCH_QUANTILE: float = 0.05
SEARCH_CONFIDENCE: float = 0.95

# How many pools the search may discard, as a multiple of the draws it wants,
# before it gives up.  A pool is discarded when no triple of its anchors makes
# a usable chart or when it leaves a gene on none of its charts, and a gene set
# that cannot supply one usable pool should say so rather than draw forever.
SEARCH_MAX_DISCARDS: int = 10

# ---- Progress reporting ----
# Checkpoint reports a monitor emits over a survey when it is given no explicit
# count.
_DEFAULT_REPORTS: int = 8

# ---- Move mix ----
# Proposal frequencies: prune-regraft, nearest-neighbor interchange, branch
# slide, branch scale.  One Uniform(0,1) draw picks the move, compared against
# the running total of these four.  They are one distribution over the moves and
# must sum to exactly 1.
P_MOVE_SPR: float = 0.10
P_MOVE_NNI: float = 0.25
P_MOVE_SLIDE: float = 0.60
P_MOVE_SCALE: float = 0.05
# Probability an NNI swaps the left (vs right) child.
_P_NNI_SWAP_LEFT: float = 0.5
# How many branch lengths one move can rewrite, apart from a branch scale.  A
# prune-regraft sets the edge above the pruned subtree's former sibling, the
# edge above the graft point, and the edge above the node the graft edge splits
# into.  A branch slide sets one.  An NNI sets none.  A transition matrix
# depends only on the length of the edge above its node, so a move reports the
# nodes it wrote and only those matrices are rebuilt.  A branch scale multiplies
# every edge and is handled by rebuilding all of them.
_N_CHANGED_EDGES: int = 3

# Registers the walk kernel may use per thread.  The kernel is limited by how
# many blocks an SM holds at once, not by its arithmetic, so trading registers
# for blocks pays: a block of 128 threads at 128 registers each fills a quarter
# of the 65536 registers an SM holds, which puts four blocks on an SM instead of
# the three that 150 registers allow.  The spill this causes is cheaper than the
# latency the extra block hides.  Measured on a GB10.
_WALK_MAX_REGISTERS: int = 128

# ---- Proposal widths ----
# Branch-slide step std (log-scale) and branch-scale half-width.
DEFAULT_SIGMA_SLIDE: float = 0.01
DEFAULT_SCALE_WIDTH: float = 0.2

# ---- Elite-archive survey (MAP-Elites) ----
# Niche side in barycentric units (the grid is unbounded; the log-likelihood
# gate, not a chart box, bounds exploration).
ARCHIVE_CELL: float = 0.02
# Half-extent of the device niche allocation (a memory bound, not a domain).
ARCHIVE_GPU_EXTENT: float = 4.0
# Survey budget cap in variations.  The halt rule is meant to end a survey,
# and the cap stops one that does not halt.  On the ten Nucleocytoviricota
# core genes (49 taxa, protein), one gene halted at tau = 0.25 within 600,000
# variations, and fits to the others' QD-score histories put their halts
# between about 260,000 and 15 million variations (studies/chart-fidelity,
# results_survey/20261222T094751Z).  At this cap most surveys of data of that
# size end at the halt.  A cap is a choice of cost, not a derived quantity.
ARCHIVE_N_ITERS: int = 2_000_000
# The budget of the browser application's "quick" survey, its default: a
# first look at a chart in seconds to minutes, which Continue carries on.
# Surveys of real data do not halt at this budget.
ARCHIVE_N_ITERS_QUICK: int = 60_000
# Variations between two checkpoints of the CPU survey.
ARCHIVE_BATCH: int = 500
# The halt rule a survey runs when the caller names none.  The QD-score rule
# halts when a doubling of effort multiplies the archive's QD-score by
# 2**HALT_QD_TAU or less; see hifuku.halt.  The rate rule stays available.
HALT_RULE_DEFAULT: str = "qd_score"
# Growth exponent at which a survey halts under the QD-score rule.  On the
# NCLDV surveys it reproduces the precision of the rate rule's halts, which
# were judged sufficient by inspection of the hypsometric curves; a smaller
# value buys precision at more variations.  The value is a user's choice of
# precision, not a derived quantity.
HALT_QD_TAU: float = 0.25
# Doublings of effort past the first checkpoint before a QD-score halt can
# count.  The growth exponent is an estimate from two checkpoints, and a
# stopping rule on an estimated rate needs a minimum run so that an early
# dip cannot stop it (Chow and Robbins 1965; Dalal and Mallows 1988).
HALT_QD_GUARD_DOUBLINGS: int = 2
# Variations before a QD-score halt can count, whatever the checkpoint size.
# The guard in doublings scales with the first checkpoint, and a device fit
# that lands at one walker has a checkpoint of a few variations: such surveys
# of 1024-taxon classes halted after 32 variations, when the archive had
# changed in a few niches and the growth exponent measured nothing.  Surveys
# of the same classes at 48 walkers read beta near 0.8 from 768 variations
# on.  The value (2000) is the guard the host survey has at its batch size,
# so the host survey is unchanged and a device survey gets at least the same
# minimum run.
HALT_QD_GUARD_VARIATIONS: int = 2 ** HALT_QD_GUARD_DOUBLINGS * ARCHIVE_BATCH
# Checkpoints the automatic cadence leaves in a budget under the QD-score
# rule: enough to pass the guard (two doublings need at least four
# checkpoints) and to measure the growth exponent at several checkpoints
# after it.
HALT_QD_MIN_CHECKPOINTS: int = 8
# Trailing window (checkpoints) for the discovery-saturation halt of the rate
# rule.
HALT_RATE_WINDOW: int = 10
# Rate-rule halt thresholds on the windowed coverage and precision rates.
HALT_RATE_COVERAGE_EPS: float = 2.0e-4
HALT_RATE_PRECISION_EPS: float = 1.0e-4

# ---- Datum and shorelines ----
# Conventional levels for a default datum on the per-tree Kishino-Hasegawa
# scale: two-sided standard-normal points for about 68%, 90% and 95%.  A
# study's default datum is the largest of them below the lowest edge z of its
# archives.  The levels are nominal, because each archive's best tree is
# selected from the same data (Shimodaira and Hasegawa 1999).
# Ref: kishino1989logl, shimodaira1999logl.
DATUM_LEVELS: tuple = (1.0, 1.645, 1.96)

# Relative half-width of the band of heights around the gate height whose
# trees give the z at which the gate falls.  A narrow band keeps trees of other
# heights, whose per-site noise differs, out of the median.
SHORELINE_GATE_BAND: float = 0.10

# Fewest trees in that band for a median z at the gate.  With fewer, the
# gate's z is not reported.
SHORELINE_GATE_MIN_ELITES: int = 10

# Walkers per pass and walk steps per walker.  One pass draws ARCHIVE_WALK_M
# parents, moves each of them ARCHIVE_WALK_K times, and places every candidate
# together.  The GPU runs the walkers in parallel blocks.  The CPU runs them in
# a loop.  ARCHIVE_WALK_M = 1 gives one parent and one move per pass, which is
# the mode that compares the two engines walker by walker.
#
# The walkers of one pass are the batch of a MAP-Elites generation.  Lim et al.
# (2022, §5.2) find that the batch size leaves the final QD-score unchanged in
# archives that approach their bound, and that a larger batch makes the
# QD-score rise more slowly per evaluation.  A Hifuku archive of a large gene
# does not approach its bound, so the batch could instead stretch the curve and
# move the halt.  On an NVIDIA GB10, at 48 to 384 walkers and 8 passes between
# parent snapshots, the QD-score curves of dna-256taxa-100sites and
# dna-1024taxa-100sites agree to within the spread between seeds
# (the study studies/batch-effort-scale/).  At the batch sizes a fitted survey uses,
# the walker count therefore changes the speed of a survey and not its curve.
# On a device this is a bound: the device fits choose the count below it
# (hifuku.walker_probe).
# Ref: lim2022accelerated (§5.2, pp. 5-7).
ARCHIVE_WALK_M: int = 512
ARCHIVE_WALK_K: int = 1
# Variations between two checkpoints.  A checkpoint reads the survey statistics,
# tests the halt, and calls the monitor.  The value divides by the pass size to
# give the number of passes per checkpoint on either engine.
ARCHIVE_CHECKPOINT_EVERY: int = 4096
# Sequential device passes that may share one parent snapshot before the survey
# loses reach.  The device draws every pass's parent niche when the batch
# begins, so a niche found during the batch cannot be walked from until the next
# one, and the walk cannot chain outward.  Measured at one walker on the
# synthetic triple over three seeds, as the niche count against the host survey:
# 0.98 at 128 passes, 0.95 at 256, 0.94 at 512 and at 1024, 0.88 at 2048, and
# 0.74 at 4096.  The production shape, 512 walkers, runs 8 passes per snapshot.
_MAX_PASSES_PER_SNAPSHOT: int = 1024
# Fraction of free device memory a run may allocate.  The niche allocation, the
# walkers, the candidate buffers, the chain set seeding builds and the host
# buffers the initializer stages are all counted against it by name, so what
# this covers is the part that has no name: the CUDA context, the allocator's
# rounding, and the local memory a kernel launch reserves.  Measured on an
# NVIDIA GB10 over the widest archaeal RNA polymerase marker, 1958 taxa at 867
# patterns, the named total runs 2% below what the device gives out, and a run
# sized under this fraction peaked at 82% of free memory with 21 GiB to spare.
DEVICE_MEMORY_HEADROOM: float = 0.8
# Waves of walkers a fitted run aims for.  One walker is one block, and a wave
# is the walkers the device holds resident at once: the multiprocessor count
# times the blocks one multiprocessor has registers for.  A walker count above
# a whole number of waves leaves a second wave nearly empty and pays its full
# cost, so a fitted count is rounded down to a wave.  Measured on an NVIDIA
# GB10, 48 multiprocessors and a wave of 192, over three archaeal RNA
# polymerase markers: one wave against one wave and one walker is 1.086 s
# against 1.339 s for 0.5% more work, and 1.25 waves costs 1.68 times one wave
# for 1.25 times the work.  Filling further waves amortizes the launch and
# gains 9.5% from the first wave to the second, 3.4% to the third and 1.7% to
# the fourth, so two waves take 95% of the rate four reach and the memory the
# further waves would take is left unallocated.
#
# This is the shape that Volkov (2016, §3.5) gives through Little's law:
# throughput rises with the concurrent work while latency limits it, and
# approaches a constant, gradually, once a throughput limit binds.  The
# occupancy needed is about the latency times the throughput (§3.10), and it
# depends on the code of the walk, so it is measured and not predicted.  The
# waves give a bound; the walker probe measures the count below it.
# Ref: little1961queuing (Theorem 2, p. 386); volkov2016latency
# (§3.1, p. 22; §3.5, pp. 26-28; §3.10, p. 36).
DEVICE_WALK_WAVES: int = 2
# Largest share of the memory left after the fixed costs that the walkers may
# take.  The elite pool gets what the walkers leave, so this share divides one
# pool of memory between the search and what it finds.  Without a limit, a gene
# whose walkers are expensive takes all of the memory: the widest archaeal RNA
# polymerase marker, 1958 taxa at 867 patterns, gave its walkers 93 of 94 GiB
# and had room for 2787 elites, having found 3352 by 24576 variations.
#
# The share divides memory.  It does not predict the elite count, which the
# budget does not predict either.  Over the halting benchmark on an NVIDIA GB10
# (18 classes of 16 to 1024 taxa, 3 seeds, up to 24 million variations), no
# survey kept more than 0.2% of its variations as elites, and the largest count
# was 7778.  The highest ratio of elites to variations ran from 0.002 to 0.02
# across the classes, against 0.136 on the polymerase markers.  The growth
# exponent over one doubling late in a survey reached 1.04, so an early
# exponent does not bound the growth that follows.  A reserve set as a fraction
# of the budget asked for 6 million slots at 1024 taxa, more than the device
# holds, and left those surveys one walker.
#
# Fewer walkers cost speed, not results: in MAP-Elites a smaller batch reaches
# the same QD-score in no more evaluations (Lim et al. 2022), and on the
# halting benchmark's classes the QD-score curve did not depend on the walker
# count (see ARCHIVE_WALK_M).  A full pool drops the niches it has no room for,
# and the survey reports how many.
DEVICE_WALKER_MEMORY_SHARE: float = 0.5
# The throughput probe (hifuku.walker_probe).  A device fit bounds the walker
# count by memory, the bindings and the waves, then times survey passes at the
# bound and at each halving of it, down to WALKER_PROBE_SMALLEST, and keeps the
# smallest count whose pass throughput is at least WALKER_PROBE_FRACTION of the
# best measured.  Volkov (2016, pp. 52 and 91) reports the occupancy needed to
# reach a peak the same way, as the smallest that attains 90% of the best
# throughput, because throughput approaches the peak gradually and a threshold
# closer to it is sensitive to noise (p. 83).  Throughput can also fall at large
# working sets, which no device query reports (§6.7, p. 90): on an NVIDIA GB10
# the CUDA walk ran at a third of its best rate once the walkers' partials passed
# about 20 GiB, so dna-256taxa-10000sites ran fastest at 96 walkers where the
# memory and wave bounds gave 192.  Each count is timed over WALKER_PROBE_PASSES
# passes after WALKER_PROBE_WARMUP untimed ones, and the fastest pass counts.
WALKER_PROBE_FRACTION: float = 0.9
# A probe result serves genes of other sizes on the same device (the walker
# probe's buckets).  The size of a gene is the bytes of one walker's partial
# likelihoods and transition matrices (walker_probe.walker_size).  By Little's
# law the knee is where the walkers keep a fixed amount of work in flight, so
# under the model in which a walker's work in flight is in proportion to its
# size, the knee falls as size**WALKER_PROBE_KNEE_EXPONENT, with the exponent
# -1 (docs/theory/algebra/little1961queuing-volkov2016latency-walker-knee-bucket.py).
# A result serves a gene within WALKER_PROBE_BUCKET_OCTAVES octaves of its own
# size.  Between two results the knee is interpolated on log-log axes, which is
# exact for any power law; from one result it is scaled by the exponent.  A
# real kernel departs from the model, so both values are starting points for
# measurement.  Used unchanged, one result is off by at most 2**(|b| h) within
# the bucket: a factor of 2 at these values.
WALKER_PROBE_BUCKET_OCTAVES: float = 1.0
WALKER_PROBE_KNEE_EXPONENT: float = -1.0
WALKER_PROBE_SMALLEST: int = 8
WALKER_PROBE_PASSES: int = 5
WALKER_PROBE_WARMUP: int = 2
# Device passes between two checkpoints when the survey sizes itself.  The
# checkpoint cadence follows the walker count so that this holds whatever the
# gene costs, which keeps a fitted run clear of _MAX_PASSES_PER_SNAPSHOT.  The
# value is the ratio the tuned constants above give: 4096 over 512 walkers.
DEVICE_PASSES_PER_CHECKPOINT: int = ARCHIVE_CHECKPOINT_EVERY // (
    ARCHIVE_WALK_M * ARCHIVE_WALK_K)
# Relative log-likelihood gate: a variation makes a niche only within this many
# nats of the best tree found.  Set explicitly, this is a fixed number of nats
# whatever the alignment.
ARCHIVE_LOGL_MARGIN: float = 100.0
# The default gate instead scales with the alignment, as this coefficient times
# the square root of the site count.  A log-likelihood is a sum over sites, so a
# fixed margin is a loose gate on a short alignment and a tight one on a long
# alignment: over the ten NCLDV genes, 73 to 1128 patterns, a flat 100 nats
# spans 2.1% of the total log-likelihood at one end and 0.15% at the other.
#
# The square root is the scale a difference of log-likelihoods varies on.
# Kishino and Hasegawa estimate the variance of that difference as n times the
# per-site variance of the log-likelihood ratio (their equation 12), so its
# standard error grows as sqrt(n).  Their Table 1 bears this out: over seven
# data sets spanning 232 to 5198 sites, the standard error divided by sqrt(n)
# varies by 2.4x where the same error divided by n varies by 6.6x.
#
# The value is an exploration bound rather than a significance threshold.  It
# reproduces the 100-nat default at a 400-site alignment, which makes the gate
# about seven times the 95% half-width of their equation 13, so the survey can
# cross the region between competing topologies instead of stopping at the edge
# of the set it would report.
# Ref: kishino1989logl.  Verified in
# docs/theory/algebra/kishino1989logl-margin-scaling.py.
ARCHIVE_LOGL_MARGIN_COEFF: float = 5.0

# ---- Tree metric (normalized branch score) ----
# Least taxa two trees must share before the distance between them is reported.
#
# The distance is read from the splits of the subtree the two trees induce on
# the taxa they share.  That subtree carries 2 m - 3 splits over m shared taxa,
# so the distance is an estimate from that many coordinates and its error falls
# as one over the square root of that count: about 0.09 at 10 shared taxa, 0.045
# at 35, and 0.013 at 400.  Error in a distance matrix buys negative eigenvalue
# mass of about a tenth of its size, which the plane embedding cannot hold.
#
# Measured over six-tree configurations drawn from eight archaeal marker genes:
# below 10 shared taxa 51% of configurations carried negative mass, 14% between
# 10 and 20, 5% between 20 and 35, and none of 154 configurations above 35.  The
# overlap fraction does not predict it, and holding every tree under 90 taxa
# gives the same bands, so the count is what matters rather than the proportion.
METRIC_MIN_SHARED_TAXA: int = 35
# Topology weight in [0, 1]: 0 = branch length (normalized branch score),
# 1 = topology (RF).
# The default gives the two terms equal coefficients in d^2, not equal
# contributions: each term's share of the chart position follows its spread over
# the trees of a gene, and so on the data.  Over elite-to-anchor pairs of the
# ten Nucleocytoviricota core genes (studies/chart-fidelity), the standard
# deviation of the length term against the topology term was 0.036 against
# 0.083 for dnapol, where topology dominates, and 0.205 against 0.108 for
# capsid, where length dominates.
# Branch length alone makes some anchor triples near-collinear, and the
# topology term separates them.
METRIC_W: float = 0.5
# The squared branch score is formed as A - 2B + C, a difference of three terms
# near A, so a result far below their magnitude is rounding and not distance.
# Below this fraction of (A + C) it reads as zero, which makes the distance from
# a tree to itself exactly zero.  The measured residual is about one unit in the
# last place, 1.4e-16 of (A + C).  The smallest branch change the walk proposes,
# one standard deviation of a slide, sits at 2.5e-7 of it, so the two are
# separated by seven orders of magnitude.
_BRANCH_SCORE_SNAP: float = 1e-14
# The anchor snap.  A walker that holds one of the chart's anchors is at squared
# distance zero from it in exact arithmetic, and the vertex rule places it at
# that anchor's vertex only when every engine computes the zero.  Each engine
# forms the length term 1 - cos from its own sums, so with the topology term
# zero (rf = 0) the length term reads as zero when it is at most
# tau(n) = c0 + c1 n, n the split count.  tau bounds every engine's computed
# 1 - cos for a walker that is the anchor (hifuku.precision.anchor_snap,
# derived in docs/theory/algebra/kuhner1994branch-joldes2017tight-anchor-snap.py).
# The bound holds for up to ANCHOR_SNAP_MAX_SPLITS splits, past the 2^22 leaves
# that the device memory fit searches.  ANCHOR_SNAP_MARGIN multiplies it, to
# cover the float32 evaluation of tau on a device.
#
# Without the snap, the WebGPU engine on an Apple GPU (Metal) placed each anchor
# 2e-10 from its vertex, where the NVIDIA GB10 computed a cosine of exactly one.
# With the margin, tau is about 2.6e-13 + 5.9e-14 n.  A branch slide of one
# standard deviation (DEFAULT_SIGMA_SLIDE) on one of n splits of equal length
# gives 1 - cos of about 5e-5 / n, which is 200 times tau at 1024 taxa and 40
# times at 2339, the GTDB archaeal surveys.  The two meet near 29000 splits
# (about 15000 taxa).
ANCHOR_SNAP_MAX_SPLITS: int = 2 ** 23
ANCHOR_SNAP_MARGIN: float = 2.0

# ---- Tree metric (quartet Jensen-Shannon distance) ----
# The largest quartet sample, and the size of the sample that the chart
# search, the quality floor and ordination compare two trees on.  When the taxa
# give at most this many quartets, the metric uses all of them.
#
# A survey places each gene on each chart from a sample of N_g quartets, the
# smallest size at which the position error of the gene matches the cell
# (anchor_triangle.quartet_sample_size).  N_g is estimated on a pilot of this
# many quartets and is at most this value.  So the value is the pilot size and
# the cap.
#
# The value is a declared limit of cost, not a property of a dataset.  The
# reason is a timing: on the NVIDIA GB10, the quartet phase of a CUDA walk step
# added up to 32% to the step at 16,384 quartets and at most 5% at 4,096
# (studies/quartet-metric, device_columns.py).  A gene that needs more
# quartets than the cap gets the cap, and the survey warns.
QUARTET_N: int = 16384
# The largest share of the first-order position error that the second-order
# term of a quartet placement may have.  The first-order error of a coordinate
# is sigma_i f and the root mean square of its second-order term is
# (1/2) f^2 R_i, f^2 = (Q - N) / (N (Q - 1)), so the share rises as N falls.
# The placement sample of a gene is at least the size at which the share is at
# most this value (docs/theory/algebra/
# estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
# section 3j; anchor_triangle.quartet_sample_floor).  The value is a declared
# tolerance, not derived and not measured.
#
# The reason for 0.1: the floor is where the first-order error stops being a
# good estimate, and a share of 0.1 changes that estimate very little.  The
# deviations of the sample means are taken as normal, which is the limit for
# a large sample.  Under that approximation the first- and second-order terms
# are uncorrelated (section 3k).  So at a share s the whole error is the
# first-order error times sqrt(1 + s^2), which is 1.005 at s = 0.1.  A sample
# sized to the cell from the whole error would be larger by a factor of about
# 1 + s^2, so by about 1% at the floor.  Above the floor the share falls as
# 1/sqrt(N).  On the ten Nucleocytoviricota markers the floor is 10 to 46
# quartets, and the cell of 0.02 needs 1,666 to 4,674, so the floor seldom
# sets N_g.  It sets N_g for a cell much wider than the position error.
QUARTET_SECOND_ORDER_TOLERANCE: float = 0.1
# The largest quartet sample on which the host survey computes the distances
# from a walker to the three anchors on one thread.  A larger sample uses
# every numba thread.  The value is a declared limit of cost, not a property
# of a dataset.  A parallel region that starts after the serial likelihood
# waits for the threads to start again.  On the NVIDIA GB10 (20 threads),
# after about 1 ms of serial work, one call took 1.19 ms on one thread and
# 1.27 ms at best on 2 to 20 threads at 4,000 quartets, and 2.42 ms against
# 2.12 ms at 8,000 quartets.  The result does not depend on the number of
# threads.
QUARTET_SERIAL_MAX_QUARTETS: int = 4096
# The salt that the seed of the quartet sample mixes with the taxa.  The value
# is arbitrary.  It is a fixed odd 64-bit integer, below 2^63 so that it is
# also a non-negative int64.  A change to it changes every sample, and so every
# quartet distance.
QUARTET_SALT: int = 0x2F6A9C35D1E84B07
# The scaled length x* where the Fisher information of the quartet
# distribution with respect to ln x has its maximum, so where a relative change
# of length moves the distribution most.  The tree-scaled length is
# x = k_F c / s, with s the mean total quartet length of the tree and
# k_F = x* r_F a constant of each framework.  r_F is the geometric mean of
# s_A / cbar_A over the anchor trees, computed from the anchors and not stored
# here.  So a quartet of an anchor at its mean central length cbar_A gets x
# near x*.  Derived in docs/theory/algebra/
# endres2003metric-tavare1986-quartet-scale-and-rate.py, section 1.
QUARTET_X_STAR: float = 1.7737363239205020
# The default weight of the rate term in the squared quartet distance,
# d^2 = (1 - rho) d_shape^2 + rho H^2.  At 0 the distance compares the shapes
# of the trees only.  The two terms have different scales, so rho is not the
# importance of the rate.  Derived as a metric in docs/theory/algebra/
# endres2003metric-tavare1986-quartet-scale-and-rate.py, section 3.
QUARTET_RHO: float = 0.0
# The least number of taxa that a gene must share with the three anchors of a
# chart before the quartet distance places the gene on that chart.
#
# The value is measured, not derived.  In studies/quartet-metric (FINDINGS.md,
# "Missing taxa must not count as distance"), quartets from the shared taxa
# gave a Spearman correlation of 0.95 to 0.99 with the complete trees while
# about 25 or more taxa were shared.  Below about 20 shared taxa the agreement
# fell.
QUARTET_MIN_TAXA: int = 25
# The false-pass level of the quality floor of the quartet metric.  A pair of
# trees passes the floor when its quality is above
#     q_min = sqrt((1 - delta)/delta) sqrt(V) / E0,
# with V the variance of d_shape^2 under a random relabeling of the taxa.
# Cantelli's inequality limits the probability that an unrelated pair passes
# to delta, apart from the parts that the derivation does not fix: a remainder
# of V, and the offset b = E0 - E[d_shape^2] of the mean, which the floor sets
# to 0 by declaration.  The
# formula is derived in docs/theory/algebra/
# hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py.
# delta is declared, not derived and not measured.  The study run
# studies/quartet-metric/results_quality_floors/20261223T160737Z compares the
# floor with a shuffle test.
QUARTET_QUALITY_DELTA: float = 0.01
# The largest number of groups of scaled lengths in each tree when the quality
# floor computes V_pair.  Up to this number of distinct lengths among the
# resolved quartets of the sample, each distinct length is one group and the
# floor is exact.  A tree with more distinct lengths is put into this number
# of groups of equal count, and each group takes its mean length.  The value
# is a declared limit of cost and memory, not a derived value: the floor keeps
# matrices of this size squared.  The change of the floor from the groups is
# measured in studies/quartet-metric/results_floor_binning/20261223T153234Z.
QUARTET_FLOOR_BINS: int = 2048

# ---- Anchor validation thresholds ----
# Minimum per-pair B_frac quality (metric-saturation guard) and minimum triangle
# quality Q (near-collinear-anchor guard).
#
# B_frac = 2B/(A+C) is what the metric reports about its own resolution, and the
# floor exists to refuse a pair the metric cannot read.  It is a floor rather
# than a working threshold: B_frac is written to every survey file as the
# per-pair "qual" matrix, so a reader judges a marginal pair from the recorded
# value, and this constant only has to catch the degenerate case.
#
# Measured over the 28 pairs of the eight nucleocytoplasmic large DNA virus
# genes, B_frac runs 0.304 to 0.939 with a median of 0.661, and the distance
# it corresponds to runs 0.376 to 0.795 against a ceiling of 1.0.  A pair at the
# bottom of that range is far from saturated, and its distance overlaps the
# range of pairs well above it.  B_frac also ranks those pairs at Spearman
# -0.919 against the distance itself, so a high floor rejects pairs for being
# far apart rather than for being unreadable.  Degenerate pairs read far lower:
# neighbor-joining trees from 20-site alignments give B_frac near 0.007.
B_FRAC_THRESHOLD: float = 0.05
ANCHOR_Q_MIN: float = 0.05

# ---- Distance correction ----
# The fraction of capped pairs above which a distance matrix should not be
# trusted as an additive one.
#
# Neighbor joining recovers the correct topology from an additive matrix
# (saitou1987nj), and the model correction is what restores additivity to an
# observed proportion of differences.  A pair the correction cannot invert is
# capped at _SATURATED_DIST, which is neither its distance nor an additive
# estimate of it.
#
# One capped pair in a quartet moves one of the three four-point sums off the
# data.  Two capped pairs in one quartet is worse: both carry the same constant,
# so two sums agree because the constant equals itself, and the four-point
# condition reports additivity without consulting the sequences.  A quartet
# holds six pairs, so a capped fraction f puts
# 1 - (1-f)^6 - 6f(1-f)^5 of quartets in that state.  This constant is the f at
# which that reaches one in ten, derived in
# docs/theory/algebra/saitou1987nj-capped-pair-additivity.py.
#
# Below it the capped pairs are recorded in the survey file and the reader
# judges them; above it the run warns, because the check that would catch the
# damage is the one the caps defeat.
SATURATED_PAIR_WARN_FRAC: float = 0.0926

# ---- Landscape record ----
# Quantiles of elite log-likelihood above the gate floor, recorded at every
# checkpoint.  Twenty-one levels put a quantile at every 5% of the niches, which
# is fine enough to recompute the volume above a later floor to within one
# twentieth of the elites' spread (see the halt evaluation).
LANDSCAPE_QUANTILES: int = 21
# Local peaks of the elite map recorded at every checkpoint, highest first.
LANDSCAPE_PEAKS: int = 3
# The most cells of the dense grid that the peak search fills over the bounding
# box of the occupied niches.  A larger box goes to the exact search over a
# dict instead, so a sparse archive cannot claim a large grid.  At 2**24 cells
# the grid of values and the grid of occupancy take about 150 MB.  A box of
# 4096 by 4096 niches fits under the limit.
LANDSCAPE_PEAK_GRID_CELLS: int = 2**24
# Floor, best, niche count and volume, then the quantiles, then (i, j, logL)
# per peak.
LANDSCAPE_WIDTH: int = 4 + LANDSCAPE_QUANTILES + 3 * LANDSCAPE_PEAKS

# ---- Move tally ----
# The counters kept for each move type, in column order.  Every counter is an
# integer so that device atomics sum it exactly in any order and a replayed
# segment reproduces it.
MOVE_COUNTERS: tuple = (
    "proposals", "off_chart", "below_floor", "nonfinite", "new_niche",
    "improved", "lost", "gain_fixed", "parent_top",
    "sum_di", "sum_dj", "sum_di2", "sum_dj2", "sum_didj")
# Elite gain is summed in fixed point, in units of 2**-GAIN_FIXED_BITS
# log-likelihood: 2**-20 is below float32 resolution at any log-likelihood the
# surveys reach, and 2**43 units of headroom hold 8.4e6 log-likelihood.
GAIN_FIXED_BITS: int = 20
# A parent counts as near the summit when its elite lies within this share of
# the gate margin below the best tree at the draw.
PARENT_TIER_TOP: float = 0.1

# ---- Survey file ----
# gzip level for the stored elite trees.  A newick is highly repetitive text and
# compresses by roughly ten to one at this level, while level 9 gains a few more
# percent for several times the write cost.  At a few thousand taxa and a few
# thousand niches a gene, this is the difference between a file that fits on a
# workstation and one that does not.
TREE_COMPRESSION_LEVEL: int = 4

# Longest derived label for a cloud, in characters.  A cloud with no name of
# its own is named after the runs it spans, which reads well while those runs
# have short names and badly once they do not: three joined chart labels run to
# eighty characters and read as one run rather than three.  Past this the count
# is what a person can actually use, so the name becomes one.
CLOUD_LABEL_MAX_CHARS: int = 48

# ---- Ordination ----
# The number of nearest cloud points over which project_landmarks averages the
# embedded position of a landmark.  An embedding such as t-SNE keeps
# neighborhoods and not distances, so an average of embedded positions means
# something only within one neighborhood.  Averaged over every point instead,
# a large cluster a little farther away in the original space outweighs the
# small cluster a landmark is nearest to, and the landmark lands among another
# cluster or between clusters.  On the ten NCLDV marker genes this misplaced 4
# of 10 anchor trees; 10 nearest points placed every anchor among its own gene.
LANDMARK_NEIGHBORS: int = 10
# The most pairs of trees for which an ordination under the quartet metric
# computes the distance directly (hifuku.ordination.quartet_distances).  Up to
# this number, every pair is computed.  Above it, the pairs of a subset of the
# trees, and the pairs between that subset and the other trees, are computed,
# to this number in total, and the other trees are placed by the rule of
# project_landmarks.  The value is a declared limit of cost, not a property of
# a dataset: a pair costs N divergences, and on the NVIDIA GB10 with 20 numba
# threads the pair kernel computed 12,800 pairs per second at N = 16,384 (200
# trees of 60 taxa).  So the limit is about 5 minutes there, and the full
# computation reaches 2,828 trees.  The 9,351 elites of the Nucleocytoviricota
# survey, 4.4e7 pairs, would take about an hour.
QUARTET_ORDINATION_MAX_PAIRS: int = 4_000_000

# ---- Chart fidelity ----
# The neighborhood size of the trustworthiness and continuity of a chart.  On
# the ten Nucleocytoviricota core genes (studies/chart-fidelity) the smallest
# archive holds about 400 elites, so ten neighbors is a local neighborhood in
# every archive and stays below the n / 2 that the measures need.
FIDELITY_NEIGHBORS: int = 10
# Above this many elites, trustworthiness and continuity are estimated from a
# random sample of elites rather than computed from every elite.  The exact
# measures cost time quadratic in the elite count (each elite needs the ranks of
# every other one), and the estimate costs time linear in it.  On elites of 49
# taxa on the NVIDIA GB10, the exact measures took 0.6 s for 2,000 elites, 1.8 s
# for 4,000 and 6.8 s for 8,000; the estimate took 0.2 to 0.4 s.
FIDELITY_EXACT_MAX: int = 4000
# The elites sampled above FIDELITY_EXACT_MAX.  The standard error of the
# estimate falls as one over the square root of this.  On capsid-polinto (1,615
# elites), 400 sampled elites estimated a trustworthiness of 0.8232 with a
# standard error of 0.006.
FIDELITY_SAMPLE: int = 400
# The limit of FIDELITY_EXACT_MAX for the quartet metric, a declared cost limit.
# A quartet distance costs one divergence for each quartet of the sample, so the
# record measure reads far fewer distances for this metric than for the branch
# score.  Up to this limit it reads every pair, n (n - 1) / 2; above it, it reads
# FIDELITY_SAMPLE rows of n.  The two counts are equal at n = 2 FIDELITY_SAMPLE
# + 1, one above the limit, so from the limit to the next n the count rises by
# n, as below the limit (319,600 to 320,400 pairs), and the cost has no step at
# the limit.  On the NVIDIA GB10 (20 CPU
# threads), the pair kernel read 15,000 to 18,400 distances a second on a sample
# of 16,384 quartets, the cap QUARTET_N (records of 1,251 to 2,397 elites of 49
# taxa).  At the cap, a record of up to this many elites then takes at most
# about 21 s, and a larger record 22 to 27 ms for each elite: about 4 minutes
# for 10,000 elites.  The time is proportional to the sample size.
QUARTET_FIDELITY_EXACT_MAX: int = 2 * FIDELITY_SAMPLE
# The chart fidelity printed by the command line prints a progress line after
# each record once it has run this long, in seconds.
FIDELITY_PROGRESS_SECONDS: float = 30.0
# Elites whose distances to every other elite are computed at one time.  The
# memory of one block is about four arrays of this many rows by the elite count,
# in float64.
FIDELITY_BLOCK_ROWS: int = 256

# ---- Provenance digests ----
# The digest scheme's own version, mixed into every digest this package makes.
# A change to what a digest covers, or to how the bytes are laid out, changes
# this, so that a digest from an older scheme is recognizably different rather
# than quietly incomparable.
#
# Scheme 3 covers two changes to what a framework digest reads.  The taxon
# namespace is hashed in its own order rather than as a set, because a taxon's
# position is its global index and the index decides how every tree is
# numbered.  And a branch length is written at the precision that reads back
# exactly rather than truncated, which changes the newick a digest covers.
#
# Scheme 4 leaves the budget (n_iters) and the halt's tau (qd_tau) out of the
# task digest.  They set how long a survey runs, and the record holds that as
# outcomes: the variations made, and beta at each checkpoint.  A survey carried
# on with another budget or tau then asks the same question.
DIGEST_SCHEME: str = "hifuku-digest-4"

# ---- CPU threads ----
# The environment variable that sets the CPU thread limit at import.  Its
# value is a whole number of threads, at least 1.  hifuku.set_threads and the
# --threads option of the command line set the same limit.
THREADS_VARIABLE: str = "HIFUKU_THREADS"
