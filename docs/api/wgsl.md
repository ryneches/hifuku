# WGSL Kernels

The WGSL engine runs its kernels through wgpu, on Metal, Vulkan or Direct3D
12. WGSL has no 64-bit float, so the kernels carry the quantities that need
more than float32 precision as float-float values: the unevaluated sum of two
float32 values.

Float-float arithmetic rests on two error-free transformations, TwoSum and
TwoProduct, which return a rounded result and its exact error. The WGSL
specification lets a compiler reassociate floating-point operations, and a
compiler that does so can remove the error. Each transformation therefore
comes in more than one form, and a variant of the library names one form of
each. `ARITHMETICS` lists the variants a host tries, fastest first.

The WGSL specification also lets a device flush subnormal values to zero, and
it does not specify a rounding mode. The error-free transformations are
therefore exact on stated domains, `FF_TWO_SUM_MIN` and `FF_TWO_PROD_MIN` in
`hifuku.precision`, and on a device that rounds to nearest, which
`rounds_to_nearest` checks.

`hifuku.wgsl.arithmetic` needs only the standard library.
`hifuku.wgsl.device` and `hifuku.wgsl.likelihood` need the extra
`hifuku[wgsl]`.

## The likelihood kernels

`hifuku.wgsl.likelihood` computes the log-likelihood of a tree in two kernels.
The pruning kernel runs one invocation per site pattern. It keeps the partial
likelihoods in float32 and scales them by powers of two, which is exact, so the
exponent is an integer. It returns the scaled site likelihood and the exponent
of each pattern, and the host takes the float64 log, as the CPU engine does.
The product kernel raises each site likelihood to the weight of its pattern and
multiplies the results in float-float. The host takes one float64 log per
workgroup.

At first use, `choose_arithmetic` runs the product kernel in each variant on a
fixed input. It keeps the fastest variant whose total lies within the derived
error bound of the host's float64 sum of the same values.

The tolerances between the engines come from `pruning_log_error` and
`weighted_product_log_error` in `hifuku.precision`. Their derivations are in
`docs/theory/algebra/`.

## The float-float library and the device

::: hifuku.wgsl.arithmetic.Arithmetic

::: hifuku.wgsl.arithmetic.ARITHMETICS

::: hifuku.wgsl.arithmetic.wgsl_source

::: hifuku.wgsl.device.default_device

::: hifuku.wgsl.device.choose_adapter

::: hifuku.wgsl.device.run_kernel

::: hifuku.wgsl.device.rounds_to_nearest

::: hifuku.wgsl.device.fused_fma

::: hifuku.wgsl.device.adapter_summary

::: hifuku.wgsl.device.storage_limit

::: hifuku.wgsl.device.workgroup_limit

::: hifuku.wgsl.device.profiling

::: hifuku.wgsl.device.KernelRecord

::: hifuku.wgsl.device.clear_pipeline_cache

::: hifuku.wgsl.device.cached_pipeline_count

## Survey primitives

The survey engine keys splits by 64-bit values and draws from a generator
with 64-bit state. WGSL has no 64-bit integer, so `u64.wgsl` holds one as
`vec2<u32>(low, high)`, with exact addition, subtraction, the low half of a
product, shifts, rotations and comparisons.

`xoroshiro.wgsl` advances the xoroshiro128+ generator of the CUDA engine and
draws its float32 uniform, the top 24 bits of a word times 2^-24. The host
seeds the walkers with `initial_states`, as Numba seeds them, so the WGSL and
CUDA engines draw the same words from the same seed. A walker's state is the
two words that the CUDA engine saves in a checkpoint.

`splits.wgsl` computes leaf values, clade values and split keys as
`hifuku.tree_io` does, and `split_search.wgsl` searches an anchor's sorted
key table. `library` assembles these files with their dependencies.

A browser allows 8 storage buffers for each shader stage. `pack` lays many
typed arrays in one buffer, and `wgsl_offsets` gives the start of each as a
WGSL constant.

`run_kernel` compiles each kernel source once. Inside `profiling`, it records
the time of each call in a `KernelRecord`.

::: hifuku.wgsl.library.library

::: hifuku.wgsl.library.wgsl_f32

::: hifuku.wgsl.packing.pack

::: hifuku.wgsl.packing.unpack

::: hifuku.wgsl.packing.wgsl_offsets

::: hifuku.wgsl.xoroshiro.initial_states

::: hifuku.wgsl.xoroshiro.initial_states_reference

::: hifuku.wgsl.xoroshiro.next_word

::: hifuku.wgsl.xoroshiro.jump

::: hifuku.wgsl.xoroshiro.uniform_float32

## Transition matrices

The CUDA engine rebuilds a transition matrix in float64 by the exp form
P = D^-½ U diag(e^{λt}) Uᵀ D^½ and rounds it to float32. WGSL has no float64.
In float32 the exp form loses the small entries of a short branch, because
each one is a sum of terms of both signs whose size does not shrink with t.
`transition_matrices_ff` uses the expm1 form
P = I + D^-½ U diag(expm1(λt)) Uᵀ D^½ instead. In this form the terms of an
off-diagonal entry shrink with t, as the entry does. The rebuild computes
this form in float-float, with the float-float `ff_expm1` of `ff_expm1.wgsl`,
and rounds each entry to float32. It is a baseline for correctness. A faster
rebuild will be measured against it.

`ff_expm1` reduces its argument by multiples of ln 2 and sums a Taylor
polynomial of degree `FF_EXPM1_TERMS` in float-float. Below `FF_EXPM1_FLOOR`
it returns −1. `ff_expm1_error` gives its error bound, and
`transition_matrix_error` gives the bound of one matrix entry, for this rebuild and
for the CUDA engine's float64 rebuild.

For float64 eigenvectors, the two forms differ by R_ij (UUᵀ)_ij − δ_ij at
every t, with R_ij = √(π_j/π_i). The cause is that an eigensolver returns a
U that is orthonormal only to its rounding. `form_difference` gives this
difference. It is 2.5×10⁻¹⁶ for JC69 and 8.4×10⁻¹⁴ for WAG, so the two
engines' matrices can differ by this much at t = 0.
`docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py` derives
every bound in this section.

The `transition_matrices` workload of `scripts/bench.py` times the rebuild
against the CUDA engine's.

::: hifuku.wgsl.pmat.transition_matrices_ff

::: hifuku.wgsl.library.expm1_source

::: hifuku.precision.ff_expm1_error

::: hifuku.precision.transition_matrix_error

::: hifuku.precision.form_difference

## Walker fitness

The CUDA walk kernel computes each walker's log-likelihood fitness after
every move. `walker_fitness` computes it on a WebGPU device from the walker
states that the archive stores, with four kernels, each timed by
`profiling`:

1. `walker_orders` gives the post-order of each tree by the depth-first
   search of the CUDA walk, bit for bit.
2. `transition_matrices_ff` rebuilds the matrix of every edge.
3. A peel kernel with one workgroup per walker and block of 64 patterns peels
   each pattern, with float32 partials scaled by powers of two, and writes the
   site value of the pattern.
4. A product kernel with one workgroup per walker raises each site value to
   its weight and multiplies the powers in float-float, and it reduces them by
   a tree. One invocation then forms the fitness `log(h) + E ln 2` from the
   product `(h + l) 2^E`.

The fitness uses WGSL's float32 `log`, whose absolute error the WGSL
specification bounds by 2^-21 on [0.5, 2.0]. `walker_fitness_error` gives the
allowed distance from the CUDA engine's fitness for the same tree.
`docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py`
derives it. The `walker_fitness` workload of `scripts/bench.py` times the four
kernels, and `walker_evaluation` times them with the placement against the CUDA
engine's seed-evaluation kernel.

::: hifuku.wgsl.walker.walker_fitness

::: hifuku.wgsl.walker.walker_orders

::: hifuku.wgsl.walker.WalkerResult

::: hifuku.precision.walker_fitness_error

::: hifuku.precision.walker_product_log_error

::: hifuku.precision.fitness_log_error

## Walker placement

The CUDA walk reads each walker against its chart's three anchors after every
move and places it on the chart. `walker_placement` does the same on a WebGPU
device, from the archive's walker states. One kernel takes one workgroup per
walker. For each anchor it runs the masked post-order sweep that keys each
split of the walker restricted to the shared taxa and adds each run of merged
edges in float32, as the CUDA sweep does. It then searches the anchor's sorted
split keys, adds the branch-score parts A and B in float-float and counts the
shared splits. From the parts it forms the squared distance in float-float,
then the barycentric coordinates, the residual z and the niche, with the
chart's float64 constants split into two float32 parts.

The cosine B / sqrt(A C) and z = sqrt(-c) use `ff_rsqrt`, a float-float
reciprocal square root. It starts from WGSL's `inverseSqrt`, which the WGSL
specification bounds by 2 ULP, and takes two Newton steps. Its bound,
`ff_rsqrt_error`, holds for arguments in [2^-60, 2^100].

The precision kind of this reading is `"float-float"`.
`z_squared_tolerance` and `lambda_tolerance` bound how far two readings put
z^2 and each barycentric coordinate. Both devices add the runs and read the
anchors' lengths in float32, and that rounding sets the bound of each device
against the exact value. Float-float arithmetic does not reduce that bound
below the float32 kind's.
`docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py`
derives the bounds. The `walker_placement` workload of `scripts/bench.py` times
the placement.

::: hifuku.wgsl.placement.walker_placement

::: hifuku.wgsl.placement.anchor_parts

::: hifuku.wgsl.placement.chart_data

::: hifuku.wgsl.library.rsqrt_source

::: hifuku.precision.ff_rsqrt_error

::: hifuku.precision.lambda_tolerance

::: hifuku.precision.z_squared_tolerance

## Quartet pair distances

The minimum spanning tree of a survey's elites needs the distance of every
pair of elites. Under the quartet metric, each pair costs one divergence for
each quartet of the sample. `pair_squared_distances` computes these sums on a
WebGPU device, with one workgroup for each pair. The host reads the quartet
columns of each tree once, and the device forms the scaled lengths and adds
the divergences in float32, in a fixed order. The host adds the rate term in
float64. The result is the condensed upper triangle of the squared
distances, in the order of `scipy.spatial.distance.squareform`.

The columns of many trees do not fit one storage binding. The trees therefore
go in blocks of `block_size` trees, and the kernel binds two blocks at a time.
One submit holds at most `QUARTET_PAIR_SUBMIT` pairs, so no single dispatch
runs for long. The host reports the progress and checks for a stop between
submits. Each value is within `pair_squared_bounds` of the numba distance,
squared. That bound adds the float64 bound of `quartet_squared_distance_error`,
gamma_3 of float64 times d^2 for the square, and the float32 bound at the
depth of the device reduction. The function raises `ValueError` when the
longest path plus the sample size plus 1 is more than 2^28, the condition of
the float32 bound.

The browser page runs the same kernel to draw the minimum spanning tree of a
quartet survey's elites. A tree drawn from these device distances is a
minimum spanning tree of the exact distances, up to edges whose competing
lengths differ by less than the float32 bound. Where two candidate edges are
that close, the float32 tree and the float64 tree can choose different
edges. On an NVIDIA GB10, on the full records of the NCLDV quartet survey (primase, 1,251
elites; capsid-polinto, 1,446; vltf3, 1,582), no edge of the float32 tree
differed from the float64 tree, and the extension factors were equal.

::: hifuku.wgsl.pairs.pair_squared_distances

::: hifuku.wgsl.pairs.pair_columns

::: hifuku.wgsl.pairs.block_size

::: hifuku.wgsl.pairs.PairsStopped

## Walker moves

`walk_moves` applies the CUDA walk's moves to walker states on a WebGPU
device, one invocation per walker and K steps in sequence, as thread 0 of the
CUDA walk does. Each step draws the move kind from the walker's xoroshiro128+
generator. It then applies a prune-regraft with uniform prune and graft
selection, a nearest-neighbor interchange, a branch slide or a branch scale,
and rebuilds the post-order and the leaf counts. From the same parents and
generator states, the topology of every step and the generator stream are
bit-identical to the CUDA walk's. The CUDA walk's float64 sum of two merged
lengths and its comparison with the minimum split length are reproduced
exactly.

The slide's normal draw and the scale factor are the floating-point
outcomes. `normal_f32` draws by Box-Muller in float32 and reduces the angle
to [-pi, pi], where the WGSL specification states the accuracy of `cos`.
`scale_factor` computes the exponential in float-float. `normal_draw_error`
bounds the distance between the two walks' normal draws, and
`scale_factor_band` the band in which their scale factors can round apart.
A fixed-seed WGSL walk therefore follows the CUDA walk exactly up to its
first slide or scale.

`hifuku.gpu_walk.walk_gpu` runs the CUDA walk kernel from given trees and
generator states, and is the reference for these comparisons.
The `walker_moves` workload of `scripts/bench.py` times the moves.

::: hifuku.wgsl.moves.walk_moves

::: hifuku.wgsl.moves.draws_source

::: hifuku.gpu_walk.walk_gpu

::: hifuku.precision.normal_draw_error

::: hifuku.precision.scale_factor_band

## The likelihood functions

::: hifuku.wgsl.likelihood.pattern_log_likelihoods

::: hifuku.wgsl.likelihood.log_likelihood

::: hifuku.wgsl.likelihood.site_values

::: hifuku.wgsl.likelihood.choose_arithmetic

::: hifuku.wgsl.likelihood.self_test

::: hifuku.precision.pruning_log_error

::: hifuku.precision.weighted_product_log_error

::: hifuku.precision.engine_total_difference_error

## Resident buffers

A survey keeps its walkers, its elite pool and its counters on the device for
the whole run. `Resident` holds storage buffers by name, fills them on the
device, and reads back only the range a caller asks for. `Resident.run`
encodes a sequence of dispatches in one submission. WebGPU makes the writes of
each dispatch visible to the dispatches after it, so a sequence needs no
barrier of its own.

::: hifuku.wgsl.resident.Resident

::: hifuku.wgsl.resident.Step

## The elite pool

`WgslArchive` keeps the elite pool and its counters on the device, and gives
the operations of `hifuku.gpu_archive`. A new cell claims a pool slot while
slots remain. The incumbent elite wins every tie, and among equal candidates
the highest index wins. From the same candidates, the pool, the outcomes, the
move tally, the best and the smallest fitness are those of the CUDA pool.

WGSL has 32-bit atomics only. A 64-bit counter is a pair of words, and
`atomic_i64_source` writes the add for one buffer of them. The winner of a slot
comes from two atomic maxima, one of the ordered fitness and one of the index,
where the CUDA pool uses one 64-bit maximum. The gain counter is the exact sum
of the fixed-point gains. It equals the CUDA float64 counter under three
conditions: both counters start at zero, `gain_is_exact` holds for every
improvement, and the sum of the absolute gains stays below 2^33. Elsewhere it
is within `gain_error` of it. The derivation is in
`docs/theory/algebra/higham2002accuracy-fixed-point-gain.py`.

The kernels compare fitnesses through their ordered words, not as floats,
because WGSL lets an implementation assume that a float comparison sees no
NaN and no infinity, and a fitness can be `-inf`.

::: hifuku.wgsl.archive.WgslArchive

::: hifuku.wgsl.archive.parent_threshold

::: hifuku.wgsl.library.atomic_i64_source

::: hifuku.precision.gain_is_exact

::: hifuku.precision.gain_error

## The walk on the device

`WgslWalk` runs one survey pass in one submission. Each walker loads its
parent from a pool slot and walks `K` steps. Every step's candidate goes into
the pool's candidate buffers, and the pool's placement and move tally follow.
The host reads nothing during the pass.

A step is a sequence of dispatches of the move, post-order, matrix, peel and
placement kernels, which are the kernels the separate functions above run and
test. Small kernels join them, and write each candidate in the canonical form
and with the flags of the CUDA walk kernel. Each dispatch is short. This
matters because a browser or Windows stops a GPU task that runs for about two
seconds.

From the same parents and generator words, the pass draws the same moves and
the same generator stream as the CUDA walk. Topology moves give the same
trees, bit for bit. The fitness is within `walker_fitness_error`, and a niche
differs only at a cell edge, within `lambda_tolerance`. The first step of a
pass rebuilds every transition matrix and peels every node. A later step
rebuilds only the matrices whose edge length changed, and peels only the
internal nodes whose children, child matrices or child partials changed. The
candidates are the same, bit for bit, as when every step does everything.

::: hifuku.wgsl.walk.WgslWalk

## The survey backend

`WgslBackend` runs a whole survey through the shared driver, selected as
`device="wgsl"`. It seeds its walker generators as the CUDA engine does. A
survey of one seed therefore draws one generator stream on both engines, and
a snapshot of either engine continues on the other. With prune-regraft and
interchange moves only, a WGSL survey reaches the same niches with the same
trees as a CUDA survey, and each fitness is within the walker bound.
The `survey` workload of `scripts/bench.py` compares the CPU, CUDA and WGSL
engines on one budget.

A resume across the two engines restores the elites, the parent draw and the
walker generators exactly, with two differences in the counters it carries.
The WGSL pool holds its gain in units of 2^-20, so a CUDA gain counter
resumed on WGSL is rounded to that unit, which is exact where
`gain_is_exact` holds. The WGSL pool holds each residual as a float-float
pair, so the residual of a restored elite is the pair nearest the CUDA
float64 value. Neither changes what the walk does next.

The WGSL engine does not measure device time. A WGSL record's
`device_seconds` is zero, as on the host, and its device work is in
`wall_seconds`. Each pass is one submission, which the host waits for, so
that a browser or a driver does not stop a long one.

WebGPU reports neither the total nor the free memory of a device, for reasons
of portability and privacy. The engine therefore checks each buffer against
the storage limit of one binding before it allocates, and finds the total by
allocation. `WgslBackend.fit` allocates the walkers' largest buffers and halves
a walker count left to the engine until they allocate. That count is a bound:
the walker probe then times survey passes at counts up to it and keeps the
smallest count near the best throughput. `prepare` halves the
pool's capacity the same way, but never below the trees it must place. A
walker count the caller states is not lowered: a device that cannot hold it
refuses the run. This method relies on the driver to report an out-of-memory
error. Some drivers stop the device instead. On a device that shares the
host's memory, the host can begin to swap before the driver reports anything.
