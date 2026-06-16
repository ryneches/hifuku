# Hifuku — Scaleable GPU Implementation Spec

## Motivation

The Phase 5/6 implementation achieves ~6% GPU utilization on the GB10. Root cause: all
mutable state lives on the CPU. The GPU is called as a stateless subroutine once per MCMC
step, paying ~0.25 ms kernel-launch overhead for every few microseconds of compute. With
4 walkers and 113 site patterns the GPU launches 4 blocks (8% SM utilization).

The obstacle analysis identified four compounding failures:

1. **CPU-GPU sync at every step.** The MH accept/reject oracle (bias lookup + comparison)
   sits on the CPU between every pair of GPU evaluations.
2. **O(n²) embedding materialization.** The full n(n−1)/2 patristic distance vector is
   computed and stored per step per walker, even though the algorithm only needs the scalar
   s at proposal time.
3. **Tree structure is CPU-native.** HifukuTree is a Python object; NNI/SPR are Python
   functions. No tree mutation can run inside a CUDA kernel.
4. **Insufficient occupancy.** With 4 walkers and small alignments the grid never fills
   the 48 SMs of the GB10.

## Objective

Structure the metadynamics loop so that **all mutable state is GPU-resident** and the loop
runs on-device. The CPU is involved only at initialization and at infrequent global
synchronization points (every K steps).

---

## Host-Side Implementation Convention

For all host-side (CPU) code — initialization, seeding, pre-computation, post-processing —
prefer Python standard library or NumPy over custom implementations. Only write custom code
when no standard equivalent exists or when a standard tool has a documented correctness or
performance problem for our specific use case. The GPU kernel code is inherently custom;
the host side should not be.

Examples:
- Use `numpy.random.SeedSequence` for deriving per-chain RNG seeds from a global seed;
  do not hand-roll SplitMix64 or any other mixing function on the host.
- Use `numpy.random.default_rng()` for any host-side random sampling during initialization.
- Use NumPy array operations for pre-computing anchor-tree statistics (R_k, C, cross-subtree
  depth sums) at initialization.
- Use Python stdlib for run provenance: `datetime.datetime.now(datetime.timezone.utc)` for
  timestamps, `socket.gethostname()` for hostname, `getpass.getuser()` for username,
  `platform.platform()` for OS/hardware string, `hashlib.sha256()` for data hashing.

---

## Architectural Decisions

### D-A1: Local-chain ensemble with K steps between syncs

Run M chains where M is chosen to saturate the GPU's SMs (M >= 96 for GB10 to fill 48 SMs
at 2 active blocks/SM). Each chain runs K MCMC steps under a frozen bias-grid snapshot, then
all chains deposit their K observations atomically into the shared bias grid at the end of
the block. One CUDA cooperative-groups grid sync per K-step block.

Move distribution per K-step block per chain:

  K steps    ->   ~1 GPU kernel per K-step block   (not K kernels)
  M chains   ->   M blocks in the grid
  M x K obs  ->   all deposited at one sync

**Why NOT Option B (SMC/population resampling):**  SMC resampling concentrates particles
toward high-probability regions; well-tempered deposition repels chains from visited regions.
These forces directly oppose. In a multi-anchor (K-dimensional) CV space the conflict causes
exponential effective-sample-size collapse. Option A is compatible with multi-anchor CV;
Option B is not. See project memory `project_multianchor_bias_grid.md`.

**Raiteri invariant preserved:** all chains read the same frozen bias snapshot at the start
of each K-step block, then deposit at the end. This is the Raiteri (2006) multi-walker
protocol with the sync period extended from 1 to K.

### D-A2: Two tree representations

#### Anchor tree — immutable RMQ-CSR

Reference trees (initially one T_ref; later K anchors for multi-anchor ordination) are
never modified during a run. They require O(1) LCA queries to compute patristic distances
on demand. Euler-tour + sparse-table RMQ gives O(1) LCA (quarimo design pattern).

Built once at initialization; lives in GPU global memory (read-only for all chains).

Anchor tree provides:
- d_ref(i,j) for all leaf pairs: computed once O(n²), stored as float32 array.
- Per-leaf row sums R_k = sum_{j != k} d_ref(k,j): O(n) array, precomputed once.
- Cross-subtree reference distance sums for delta-B after NNI: O(n) auxiliary array
  computed by one DFS over the anchor tree at initialization.

#### Mutable chain tree — flat-packed + auxiliary statistics

Each chain maintains its own GPU-resident tree state. Per-chain state:

```
parent            int32  (n_nodes,)
left_child        int32  (n_nodes,)
right_child       int32  (n_nodes,)
edge_len          float32 (n_nodes,)
scale_factor      float32 scalar       -- lazy global branch-scale multiplier
node_order        int32  (n_internal, 3) -- explicit [node, lc, rc] post-order list
partials          float32 (n_nodes, n_states, n_patterns)
dirty             bool   (n_nodes,)
subtree_depth_sum float32 (n_nodes,)   -- sum of leaf depths in subtree(v)
subtree_leaf_cnt  int32  (n_nodes,)
leaf_row_sum      float32 (n_leaves,)  -- sum_{j!=k} d_T(k,j) for branch-slide delta-A
A                 float64 scalar       -- running sum d_T(i,j)^2
B                 float64 scalar       -- running sum d_T(i,j) * d_ref(i,j)
rng_state         uint64 [2]           -- per-chain xorshift64 state
```

**Mutation costs (data-structure update only, excluding Felsenstein recomputation):**

| Move | Topology/branch update | Dirty-path + subtree-sum update | delta-(A,B) update |
|------|----------------------|--------------------------------|---------------------|
| NNI  | O(1) — 4 int writes | O(depth)                       | O(1)               |
| branch_slide (leaf k, delta) | O(1) — 1 float write | O(depth) | O(1) using leaf_row_sum[k] and R_k |
| branch_scale (by c) | O(1) — update scale_factor | O(n) dirty (all nodes) | O(1): A <- c^2*A, B <- c*B |
| SPR  | O(1) — O(1) pointer writes | O(depth)                | O(depth)           |

Dirty-path propagation: walk from the changed node to the root, marking dirty bits and
updating subtree_depth_sum along the path. O(depth) — tight lower bound.

Felsenstein recomputation: O(depth x n_patterns) with dirty-path — also a tight lower
bound (at least one path of nodes must be recomputed to refresh logL). branch_scale is the
exception: makes all nodes dirty, costs O(n x n_patterns).

**Elimination of Newick round-trip (supersedes D-010):** The node_order array (explicit
post-order list) is maintained alongside the topology. After NNI or SPR, only the affected
path is updated: O(depth). The quarimo DFS-ordering invariant (parent index < child index)
is NOT required for GPU kernels; correctness is ensured by node_order.

### D-A3: Incremental CV — no distance matrix in the hot loop

The CV scalar is computed as:

  s(T)^2 = A - 2*B + C

where C = sum d_ref(i,j)^2 is a precomputed constant. A and B are updated per step:

- NNI at edge of length e: delta-A and delta-B expressible in O(1) from subtree depth
  sums and precomputed cross-subtree reference distance sums.
- branch_slide on leaf k by delta: delta-B = delta * R_k; delta-A from leaf_row_sum[k].
  Both O(1).
- branch_scale by c: A <- c^2 * A, B <- c * B. O(1).

The full n(n-1)/2 distance matrix is NEVER materialized during sampling. It may be
computed on demand as a post-processing step.

### D-A4: GPU-resident bias grid with cooperative-groups sync

The 1-D bias grid (float64, n_bias_bins entries) lives in GPU global memory. Each chain
reads it via linear interpolation for the MH criterion (read from frozen snapshot, copied to
shared memory at round start). After each K-step block, chains deposit their K observations
via cuda.atomic.add. CUDA cooperative groups provide the grid-level barrier between the
read phase and the write phase.

For the multi-anchor case (future): the bias representation is a pluggable component
(factored/separable -> sparse kernel density -> learned MLP). The sampling loop is
independent of the bias representation. See `project_multianchor_bias_grid.md`.

### D-A5: Scalar-only trajectory recording in the hot loop

Per step, each chain writes three float64 scalars to a GPU output buffer:
  (s, logL, V_bias_before_deposit)

Full embedding coordinates are NOT computed or stored during the K-step loop. The
embeddings array in LikelihoodField is populated as a post-processing step by passing
the trajectory of accepted trees through embed() after the run completes.

### D-A6: 1-D single-anchor CV first; multi-anchor deferred

The single-anchor radial CV (s = distance from one reference tree T_ref) is preserved for
the initial scaleable implementation. Multi-anchor ordination (effective dimension, angular
blindness, size ladder) is deferred. The bias grid and CV infrastructure are designed as
pluggable to admit K-dimensional extension without restructuring the sampling loop.

### D-A7: Depth-limited scratch buffer for proposal state management

When MH rejects a proposal, the Felsenstein dirty-path pass has already overwritten the
main_partials entries for dirty-path nodes with values computed for the proposed tree.
Double-buffering the full partials array (2x memory, O(1) pointer swap on accept) avoids
this but is expensive at scale. Re-dirtying on reject avoids extra memory but accumulates
dirty nodes across consecutive rejections, degrading toward full recomputation.

**Chosen approach: depth-limited scratch buffer.**

Two new per-chain arrays in GPU global memory:
- `scratch: float32 (M, 2*max_depth, n_states, n_patterns)` — scratch partials for the
  dirty path
- `dirty_path: int32 (M, 2*max_depth)` — ordered list of dirty node IDs built by thread 0
  during dirty-bit propagation

Sized at 2*max_depth (not max_depth) to accommodate SPR's forked dirty set: SPR marks two
linear paths dirty (prune site and graft site), both converging at their LCA. Total dirty
nodes for SPR is still O(depth), bounded by 2*max_depth. NNI and branch_slide mark a single
linear path and use only the first max_depth slots.

**Felsenstein dirty-path pass:**
For each dirty-path node at position i (post-order, 0 = shallowest):
- Clean children: read from main_partials
- Dirty children already computed in this pass: read from scratch[wi][i-1]
- Write result to scratch[wi][i]

logL is reduced from scratch[wi][dirty_depth-1] (the root's new partials).

**On accept:** All threads participate in parallel memcpy scratch -> main_partials for dirty
nodes. Thread t handles pattern t; the outer loop runs over dirty_depth entries. Cost is one
extra memory pass over O(depth x n_states x n_patterns) data — same bandwidth class as the
Felsenstein pass.

**On reject:** No-op. scratch is stale for those nodes; main_partials is untouched and
still valid for the accepted tree. No dirty-bit accumulation, no rollback logic.

**branch_scale exception:** branch_scale invalidates ALL partials (all P_mats change with a
global scale). The dirty set is the entire tree — too large for depth-limited scratch.
branch_scale is handled as an in-place operation directly into main_partials, with no
scratch involvement. On rejection, all nodes are re-dirtied (O(n) loop in thread 0), and
the next step pays a full O(n x n_patterns) Felsenstein. See obstacle #6 for the proposal
to reduce branch_scale's move frequency.

### D-A8: GPU RNG — xorshift128+ with host-side SeedSequence seeding

Each of M chains maintains a per-chain RNG state of two uint64 values (s0, s1) in chain
state. The generator is xorshift128+: three XOR-shifts and a mix, five lines of device
code, period 2^128 - 1.

**Seeding (host side):** Use `numpy.random.SeedSequence(global_seed).generate_state(M * 2)`
to derive M pairs of uint64 initial states. SeedSequence is designed specifically for this
purpose — generating multiple independent, well-separated streams from a single global seed
— with stronger independence guarantees than hand-rolled mixing. The resulting M * 2 array
of uint64s is uploaded to device memory as the initial (s0, s1) pairs for all chains.

**Draws per step:** Each MCMC step consumes up to four uniform draws:
1. Move-type selection: uniform int in [0, 3] via modulo
2. Target selection: uniform int over valid edges or leaves via modulo
3. Proposal parameter: Uniform float (branch_scale) or Normal float (branch_slide)
4. MH acceptance deviate: Uniform float in [0, 1)

Normal draws for branch_slide use Box-Muller: given uniforms u1, u2,
z = sqrt(-2 * log(u1)) * cos(2 * pi * u2). Consumes two uniforms; the second deviate is
discarded. Ziggurat would be faster but adds ~100 lines of lookup-table initialization.

**Reproducibility:** Fixed (global_seed, M, K, initial trees) -> deterministic trajectory
on the same hardware. Reproducibility does NOT hold across different M values: chain i is
seeded from SeedSequence position i, so changing M changes all chain seeds. Document this
in the user API as a configuration-versioning concern.

### D-A9: Three-kernel round structure instead of cooperative groups

The original design used a CUDA cooperative kernel with `grid.sync()` to synchronize all
M chains between the K-step phase and the bias deposit. This was rejected for three reasons:
- Cooperative kernels require all blocks to be simultaneously resident; M is bounded by
  (resident blocks/SM) x 48 SMs. For our parameters this ceiling is ~480-768 — above our
  target M = 96, but an unnecessary constraint.
- The numba.cuda cooperative groups API is less mature than the standard kernel path.
- The synchronization granularity (every K steps) maps naturally to a kernel boundary,
  making in-kernel grid sync unnecessary complexity.

**Chosen design: three kernels per round, host-orchestrated.**

```
# Host loop (Python, once per round):
snapshot_kernel[n_bins_blocks, 128](bias_grid, bias_snapshot, n_bins)
kstep_kernel[M, n_threads](chain_state..., bias_snapshot, out_s, out_logL, K, ...)
cuda.synchronize()
deposit_kernel[ceil(M*K/128), 128](bias_grid, out_s, out_logL, M, K, ...)
cuda.synchronize()
```

- **snapshot_kernel**: copies `bias_grid` -> `bias_snapshot` (device-side copy, trivial).
  All chains read from the frozen `bias_snapshot` during K steps; `bias_grid` is not touched
  until deposit. Separating snapshot from grid removes any read/write race.

- **kstep_kernel**: standard `@cuda.jit` kernel, M blocks, each block runs K MCMC steps
  independently. Reads from frozen `bias_snapshot` (shared memory, loaded once per block at
  kernel start). Writes `(s, logL)` records to `out_s[M, K]` and `out_logL[M, K]` buffers.
  No inter-block communication. No cooperative launch.

- **deposit_kernel**: reads all M x K records from `out_s`, deposits Gaussians into
  `bias_grid` via `cuda.atomic.add`. One thread per record; M x K threads total.

**Overhead per round:** two `cuda.synchronize()` calls plus three kernel launches ~0.5-2 ms
total. Amortized over K steps: ~5-20 us per step. Negligible for any realistic tree and
alignment size.

**Bias snapshot buffer:** `float64 (n_bins,)` device array, allocated once at initialization.
The kstep_kernel loads it into shared memory at block start (one load per block per round,
not one per step). For n_bins = 1000: 8 KB per block — well within Blackwell's shared memory.

### D-A10: Three-level kernel recording; post-processing embedding reconstruction

The kernel supports three recording levels, selected at launch. All recording happens in
thread 0's sequential phases only — no conditional branching in the Felsenstein hot path.

**RECORD_SCALARS (default)**
Output buffers: `out_s[M, K]`, `out_logL[M, K]` — accepted-state scalars per step.
Sufficient for F(s) free-energy reconstruction and Tiwary-Parrinello reweighting.
No tree states recorded.

**RECORD_TREES (trajectory mode)**
All of RECORD_SCALARS, plus:
- `out_s_prop[M, K]`, `out_logL_prop[M, K]`, `out_accepted[M, K]` — proposed scalars
  and accept/reject flag per step.
- `out_trees[M, n_accepted_thinned, n_nodes, 4]` — accepted tree states at a configurable
  thinning rate t. Thread 0 writes on accepted steps when the per-chain acceptance counter
  is divisible by t. Thinning defaults are tree-size dependent (t=1 for n<=50, t=10 for
  larger n).

**RECORD_FULL (diagnostic)**
All of RECORD_TREES with t=1, plus:
- `out_tree_prop[M, K, n_nodes, 4]` — proposed tree state at every step. Thread 0 writes
  this BEFORE calling rollback on rejection, so the proposed topology is captured even for
  rejected steps.
- `out_rng[M, K, 2]` — per-chain RNG state (s0, s1) snapshot before each step, enabling
  exact replay of any step.
Not intended for long production runs. For M=96, K=100, n=100, one round of RECORD_FULL
output is ~1.2 GB. Use for short verification runs only.

**Post-processing embedding reconstruction**
If tree states were recorded (RECORD_TREES or RECORD_FULL), the full n*(n-1)/2 patristic
distance embedding is computed as a post-processing step: saved flat-packed tree arrays
are reconstructed into HifukuTree objects and passed through the existing CPU-side embed()
function, O(n^2) per tree. This uses the chain tree structure directly — the anchor RMQ
is not involved (it provides distances within T_ref, not within the chain trees).

**LikelihoodField changes**
- `scalars (M x K_total, 3)` always present; the primary output.
- `accepted_indices (n_accepted_thinned,)` maps saved tree positions into the step
  sequence for reweighting alignment.
- `embeddings (n_accepted_thinned, n_pairs)` lazy: absent if RECORD_SCALARS was used;
  computed on first access from stored tree states if available.
- New HDF5 groups:
  - `samples/accepted_trees` — present if RECORD_TREES or RECORD_FULL
  - `samples/proposed_trees` — present if RECORD_FULL
  - `samples/rng_states` — present if RECORD_FULL

### D-A11: branch_scale move frequency reduced to 5%; lazy-γ approach dismissed

**Dismissal of lazy-γ (option b):** The lazy-γ idea was to maintain γ as a per-chain
scalar and compute P(γ × t_stored[k]) on the fly from the eigendecomposition, avoiding
explicit P_mat updates when γ changes. This was dismissed after analysis: the partial
likelihood at each internal node depends on every P_mat in the tree, and there is no
algebraic relationship between P(γ × c × t) and P(γ × t) for a general rate matrix —
the matrix exponential does not factor usefully. A full Felsenstein recomputation is
unavoidable after any γ change. Computing P_mats on the fly from the eigendecomposition
inside the Felsenstein kernel would replace cheap memory reads with expensive exp() calls
(10-20x costlier on GPU), making the lazy-γ approach strictly worse.

**Resolution: reduce branch_scale to 5% of moves (configurable default).**

Two independent justifications:

*Computational.* At 5% frequency with ~70% rejection rate, the branch_scale rejection
overhead under the D-A7 in-place exception is 0.05 × 0.70 = 3.5% of steps paying an
extra full O(n × n_patterns) Felsenstein — negligible. At 25% (the current default) this
overhead was 17.5% of steps, dominating the dirty-path savings on all other move types.

*Algorithmic.* The CV s ≈ ||embed(T) - embed(T_ref)||_2. A global scale by c multiplies
every patristic distance by c, so s jumps by approximately factor c in one step. For
c = exp(U) with U ~ Uniform(-w/2, w/2), this can cross many bias-grid bins at once. The
acceptance criterion penalizes this via the (V_new - V_curr) / delta_T term, driving
acceptance rates very low for large γ changes. The move is then largely self-defeating in
a metadynamics context: it costs a full Felsenstein regardless of acceptance, and the bias
causes it to reject at high rates.

Branch_slide on individual branches achieves the same branch-length exploration far more
efficiently for metadynamics: each move makes a fine-grained, local change to s, allowing
the bias to fill in F(s) at high resolution. The 20% freed from branch_scale goes to
branch_slide in the default move mix.

Default move mix: NNI 35%, branch_slide 60%, branch_scale 5%.

---

## Obstacles Resolved

| Obstacle | Resolution |
|----------|-----------|
| Path dependence forces #threads = #walkers | Local-chain ensemble: K steps per thread, M threads fills GPU (D-A1) |
| CPU-GPU sync at every step | Accept/reject and bias lookup move on-device; bias grid GPU-resident (D-A1, D-A4) |
| O(n^2) CV per step | Incremental A, B statistics; no distance matrix (D-A3) |
| Insufficient SM occupancy | M chains chosen to fill SMs regardless of tree size or n_patterns (D-A1) |
| SMC incompatible with multi-anchor | SMC discarded; local-chain ensemble used (D-A1) |
| Proposal rollback without double-buffering partials | Depth-limited scratch buffer; accept = parallel memcpy; reject = no-op (D-A7) |
| GPU RNG: per-chain independent streams, reproducible | xorshift128+ seeded via numpy.random.SeedSequence on host (D-A8) |
| Cooperative groups complexity and M ceiling | Three-kernel round structure: snapshot + K-step + deposit (D-A9) |
| Embedding in hot loop; O(n^2) per step | Three-level recording; embedding as post-processing step on saved tree states (D-A10) |
| branch_scale causes full Felsenstein every ~4th step | Frequency reduced to 5%; lazy-γ dismissed; freed budget to branch_slide (D-A11) |

---

## Obstacles Remaining (in blocking order)

**1. GPU-native tree mutation [BLOCKS EVERYTHING ABOVE]**

NNI, SPR, branch_slide, and branch_scale must be CUDA device functions operating on the
flat-packed arrays in per-chain GPU memory. Currently these are Python functions (moves.py)
producing new HifukuTree objects. Nothing in the K-step kernel can run until this exists.

Sub-tasks:
- Implement flat-packed mutable tree as GPU-resident struct (arrays in device memory,
  indexed per-chain as chain_id * stride)
- Implement nni_device(), spr_device(), branch_slide_device(), branch_scale_device()
  as @cuda.jit device functions
- Implement propagate_dirty() and update_subtree_sums() as device functions (O(depth))
- Implement update_node_order() as device function (replaces Newick round-trip, D-010 amended)

**2. Dirty-path Felsenstein**

The HIFUKU_AGENT_PROMPT.md Phase 3 named this "the main performance lever." Currently
unimplemented: BatchedGPUEvaluator recomputes all n_internal nodes every call.

Design (see D-A7 for the proposal state management that makes this correct):
- Thread 0 builds dirty_path[wi][0..depth-1] during dirty-bit propagation (post-order,
  shallowest node first)
- All threads run the dirty-path Felsenstein: read children from main_partials (if clean)
  or scratch (if dirty and already computed in this pass); write to scratch
- logL reduced from scratch[wi][depth-1]
- On accept: all threads parallel-memcpy scratch -> main_partials for dirty nodes
- On accept: thread 0 clears dirty bits
- On reject: no-op (see D-A7)

Thread layout within each MCMC step:
1. Thread 0: pick move, apply topology/edge_len change, propagate dirty bits and
   subtree_depth_sum, build dirty_path, update A and B — all O(depth), sequential
2. syncthreads()
3. All threads: dirty-path Felsenstein into scratch — O(depth x n_patterns / n_threads)
4. syncthreads()
5. Thread 0: MH accept/reject; on accept, commit s/logL/scale; update or re-dirty
6. All threads: if accepted, parallel memcpy scratch -> main_partials — O(depth x
   n_patterns / n_threads)
7. Thread 0: write (s, logL, bias) to output buffer

Steps 3 and 6 are the only phases using all threads. Steps 1, 5, 7 are sequential on
thread 0; all other threads wait. For large alignments step 3 dominates. For small
alignments, M chains fills the SMs laterally.

**3. SPR moves [DEFERRED — see cost-benefit below]**

Two obstacles specific to SPR on GPU:

*Hastings ratio computation.* The MH acceptance ratio for SPR requires
log(n_valid_prune(T)) - log(n_valid_prune(T')), where n_valid_prune is the count of
subtrees with leaf_count <= n-2. The current CPU implementation computes this via an O(n)
recursive scan (_N helper in moves.py). On GPU, thread 0 would need to either:
a) Walk the whole tree before and after each SPR proposal — O(n) sequential work per step,
   serializing the block and dominating the dirty-path cost for small trees.
b) Maintain n_valid_prune as a per-chain counter updated O(1) per move. Feasible but
   requires deriving how each move type (NNI, branch_slide, branch_scale, SPR itself)
   changes the count, and adding the counter to chain state.

*Pointer manipulation.* NNI is four integer writes (two child updates, two parent updates).
SPR is a prune-then-reattach sequence: disconnect u from parent(u), reconnect grandparent(u)
to sibling(u), insert parent(u) into the graft edge — roughly eight to ten pointer writes,
with more conditional logic. The dirty set is forked (two linear paths from prune and graft
sites converging at their LCA), which is now handled by the 2*max_depth scratch sizing in
D-A7. The forked dirty-path traversal adds bookkeeping complexity but is not a fundamental
blocker.

**Cost-benefit of deferring SPR:**

NNI is ergodic — it can reach any topology via a sequence of moves — but it explores
topology space locally. The NNI graph diameter is O(n log n): reaching a topology far from
the current one can require O(n log n) sequential NNI moves. In a K-step chain with K ~ 100,
a chain can explore a topological neighborhood of radius ~K / 3 NNI steps. SPR can jump to
any topology in one move, exploring the same space with a neighborhood of radius 1 SPR step.

Practical consequences by tree size:
- n <= 20 (e.g., min4): topology space is small; NNI covers it fully within K ~ 100 steps.
  SPR provides negligible benefit. Cost of deferral: none.
- n = 50-200: topology space is large. NNI mixing time grows; the bias potential fills only
  a local NNI neighborhood per round. Well-tempered bias compensates by driving chains away
  from visited regions in CV space, but CV space and topology space are not equivalent —
  two topologically distant trees can have similar s values. Convergence of F(s) will be
  slower without SPR. Cost of deferral: moderate; more rounds needed for convergence.
- n > 200: SPR becomes the dominant mixing mechanism in ML tree search (IQ-TREE, RAxML).
  NNI-only sampling risks failing to escape large topological basins even with well-tempered
  bias. Cost of deferral: significant for production use; acceptable for proof-of-concept.

Decision: defer SPR until NNI + branch moves are validated in the GPU kernel. Implement the
n_valid_prune counter (option b above) when SPR is added, not before.

**4. Multi-anchor ordination system [DEFERRED]**

Phase 3 items: effective dimension, radial dilution, angular blindness, multi-anchor frame,
size ladder. Not started. The pluggable bias-grid design (D-A4, D-A6) and the two-
representation tree design (D-A2) are the prerequisites.

---

## Kernel Structure (target)

Three kernels per round. Host orchestration in Python (see D-A9).

```python
# --- Host loop (one round) ---
snapshot_kernel[ceil(n_bins/128), 128](bias_grid, bias_snapshot, n_bins)
kstep_kernel[M, n_threads](
    chain_parent, chain_lc, chain_rc, chain_edge_len, chain_scale,
    chain_node_order, chain_partials, chain_dirty,
    chain_subtree_depth_sum, chain_subtree_leaf_cnt, chain_leaf_row_sum,
    chain_A, chain_B, chain_rng,
    chain_scratch, chain_dirty_path,      # D-A7
    bias_snapshot,                        # frozen for duration of K steps
    anchor_R_k, anchor_C,
    out_s, out_logL,                      # float64 (M, K) output buffers
    K, delta_T, n_patterns,
    model_freqs, model_weights,
)
cuda.synchronize()
deposit_kernel[ceil(M*K/128), 128](bias_grid, out_s, M, K, delta_T, sigma_G)
cuda.synchronize()
```

```
# --- kstep_kernel: one block per chain ---
@cuda.jit
def kstep_kernel(...):
    wi = cuda.blockIdx.x
    ti = cuda.threadIdx.x

    # load frozen bias snapshot into shared memory once per block
    bias_shared = cuda.shared.array(shape=(MAX_BINS,), dtype=float64)
    for i in range(ti, n_bins, n_threads):
        bias_shared[i] = bias_snapshot[i]
    cuda.syncthreads()

    for k in range(K):
        # phase 1: thread 0 proposes and mutates
        if ti == 0:
            move, target, param = draw_proposal(chain_rng[wi])
            apply_move(wi, move, target, param, ...)   # O(1) pointer writes
            propagate_dirty(wi, move, ...)             # O(depth), builds dirty_path
            update_AB(wi, move, ...)                   # O(1)
            s_new = sqrt(chain_A[wi] - 2*chain_B[wi] + anchor_C)
        cuda.syncthreads()

        # phase 2: all threads — dirty-path Felsenstein into scratch
        logL_new = felsenstein_dirty_scratch(wi, ti, ...)   # reads main_partials,
                                                            # writes scratch (D-A7)
        cuda.syncthreads()

        # phase 3: thread 0 accepts/rejects
        if ti == 0:
            V_curr = interp(chain_s[wi], bias_shared)
            V_new  = interp(s_new, bias_shared)
            log_alpha = (logL_new - chain_logL[wi]) + (V_new - V_curr)/delta_T \
                        + chain_log_hr[wi]
            accepted = log(xorshift_uniform(chain_rng[wi])) < log_alpha
            chain_accepted[wi] = accepted              # flag for phase 4
            if accepted:
                chain_s[wi]    = s_new
                chain_logL[wi] = logL_new
                # topology/edge_len/A/B already updated in phase 1
            else:
                rollback_move(wi, move, ...)           # O(1) pointer restore
                rollback_AB(wi, ...)                   # O(1)
                # dirty_path nodes re-dirtied in phase 4 (on reject)
            out_s[wi, k]    = chain_s[wi]
            out_logL[wi, k] = chain_logL[wi]
        cuda.syncthreads()

        # phase 4: all threads — commit or discard scratch
        if chain_accepted[wi]:
            parallel_memcpy_scratch_to_main(wi, ti, ...)  # O(depth x n_patterns/n_threads)
            if ti == 0:
                clear_dirty_bits(wi, ...)
        else:
            if ti == 0:
                restore_dirty_bits(wi, ...)            # re-dirty the path (D-A7)
        cuda.syncthreads()
```

```
# --- deposit_kernel: one thread per (chain, step) record ---
@cuda.jit
def deposit_kernel(bias_grid, out_s, M, K, delta_T, sigma_G):
    idx = cuda.grid(1)
    if idx < M * K:
        wi, k = divmod(idx, K)
        s = out_s[wi, k]
        height = w0 * exp(-interp(s, bias_grid) / delta_T)
        # deposit Gaussian: atomic adds over grid bins within ~3*sigma_G
        ...
```

---

## Codebase Impact and Migration Plan

The redesign replaces the hot path entirely. The table below classifies every source file.

| File | Status | Reason |
|------|--------|--------|
| `gpu_embedding.py` (407 lines) | **DELETED** | GPUTreeEmbedder superseded by anchor RMQ-CSR (D-A2); per-step CV materialization eliminated (D-A3) |
| `gpu_pruning.py` (917 lines) | **HEAVILY CUT** | GPULikelihoodEvaluator and BatchedGPUEvaluator deleted; stateless helper functions and tip-partial LUTs kept as utilities for the new kernel |
| `metadynamics.py` (442 lines) | **GUTTED** | Walker and run_walkers() deleted; BiasGrid kept as host-side initialization and post-processing helper; Trajectory replaced by scalar output buffers |
| `field.py` (492 lines) | **REWRITTEN** | run_field() replaced by three-kernel round loop; LikelihoodField data model updated (lazy embeddings, new HDF5 schema) |
| `moves.py` (405 lines) | **KEPT AS CPU ORACLE** | Python move functions kept for testing and validation against GPU device functions; Newick round-trip (_round_trip) kept for CPU-side HifukuTree reconstruction from flat-packed arrays |
| `cli.py` (288 lines) | **UPDATED** | New parameters (M, K, record_mode); walker count replaced by chain count; old parameter names retired |
| `tree_io.py` (461 lines) | **MINOR ADDITIONS** | HifukuTree unchanged; add to_flat_packed() and from_flat_packed() class methods for conversion between HifukuTree and the chain-tree array format |
| `reweighting.py` (123 lines) | **MINOR UPDATES** | tiwary_weights() and free_energy_profile() adapt to scalar output buffer format; Trajectory dataclass may be retired |
| `taxa.py` (164 lines) | **UNCHANGED** | Host-side bookkeeping; not in hot path |
| `alignment.py` (243 lines) | **UNCHANGED** | Preprocessing only |
| `substitution.py` (458 lines) | **UNCHANGED** | EigenDecomp used at initialization for P_mat precomputation; API unchanged |
| `pruning.py` (200 lines) | **UNCHANGED** | CPU Felsenstein; retained as validation oracle and for CPU fallback |
| `embedding.py` (279 lines) | **UNCHANGED** | embed() and collective_variable() become post-processing tools only; no hot-path role |

### New Files

Three new modules cover the GPU-resident components:

**`src/hifuku/anchor_tree.py`**
Builds and queries the immutable anchor-tree RMQ structure (D-A2). Takes a HifukuTree at
initialization; uploads Euler tour + sparse table to GPU read-only memory. Exposes:
- `d_ref` (float32 flat array, all leaf-pair distances — computed once O(n^2))
- `R_k` (float32 array, per-leaf reference row sums)
- `cross_subtree_ref_sums` (float32 array, for delta-B after NNI)
- `C` (float64 scalar, sum of d_ref squared)
Replaces the query role of GPUTreeEmbedder for the anchor tree.

**`src/hifuku/chain_tree.py`**
GPU-resident mutable chain tree struct (D-A2). Allocates all M chains' flat-packed arrays
in device memory (parent, left_child, right_child, edge_len, partials, dirty, scratch,
dirty_path, subtree_depth_sum, subtree_leaf_cnt, leaf_row_sum, A, B, rng_state). Exposes:
- `initialize_from(tree, anchor, alignment, model)` — uploads initial state for all chains
- `to_hifuku_tree(chain_idx)` — reconstructs HifukuTree from one chain's device arrays
  (host-side, for post-processing and diagnostics)
@cuda.jit device functions for NNI, branch_slide, branch_scale (D-A2, D-A11 move mix);
dirty-path propagation; scratch-buffer Felsenstein (D-A7).

**`src/hifuku/gpu_metadynamics.py`**
The three kernels (D-A9) and the host-side round loop. Replaces the 3-phase loop in
field.py and the ThreadPoolExecutor walker orchestration in metadynamics.py:
- `snapshot_kernel` — copies bias_grid → bias_snapshot
- `kstep_kernel` — M-block K-step sampler; records to output buffers (D-A10 record modes)
- `deposit_kernel` — atomic Gaussian deposits from M×K records
- `run_chains(chain_tree, anchor, alignment, model, bias_grid, n_rounds, K, ...)` — host
  loop; returns scalar output buffers; handles all three record modes

### Test Coverage Changes

**Tests deleted (classes under test are removed):**
- `test_likelihood_gpu.py`: TestGPULikelihoodDNA, TestGPULikelihoodAA, TestBatchedGPU
  (GPULikelihoodEvaluator and BatchedGPUEvaluator deleted)
- `test_embedding.py`: TestGPUEmbedding (GPUTreeEmbedder deleted)
- `test_metadynamics.py`: TestWalker, TestRunWalkers (Walker and run_walkers() deleted)

**Tests kept without change:**
- `test_io.py` — tree I/O, taxa, alignment (all unchanged)
- `test_likelihood_cpu.py`, `test_likelihood_protein.py` — CPU pruning (unchanged)
- `test_embedding.py`: TestEmbedding, TestMaskedDistance, TestCollectiveVariable
- `test_metadynamics.py`: TestNNI, TestSPR, TestBranchScale, TestBranchSlide, TestBiasGrid
  (CPU move functions and BiasGrid kept; these become the oracle for GPU move validation)

**Tests updated:**
- `test_field.py`: TestLikelihoodField and TestRunField updated for new data model and
  three-kernel structure; TestFieldSerialization updated for new HDF5 schema;
  TestFieldReweighting mostly unchanged

**New tests:**
- `tests/test_anchor_tree.py` — RMQ-CSR correctness: d_ref spot-checks against pruning.py
  distances; R_k sums; C scalar; cross-subtree sums for NNI delta-B
- `tests/test_chain_tree.py` — GPU move correctness: for each move type, compare GPU
  device function output against CPU oracle (moves.py); dirty-path propagation; A/B update;
  scratch buffer accept/reject round-trip
- `tests/test_gpu_metadynamics.py` — kernel integration: RECORD_FULL mode trajectory
  matches CPU reference implementation step-by-step (fixed seed, same M, K, n_rounds);
  bias grid convergence smoke test. This CPU/GPU cross-validation is the primary mechanism
  for verifying kernel correctness — component-level unit tests catch move bugs; this test
  catches any discrepancy between the full CPU and GPU sampling paths on identical inputs.

### Migration Strategy

Work proceeds in three stages, each ending in a passing test suite:

**Stage 1 — Foundation (no deletions yet)**
Implement anchor_tree.py and chain_tree.py alongside existing code. Validate with
test_anchor_tree.py and test_chain_tree.py. All existing tests continue to pass.
Amend D-010 in moves.py (replace Newick round-trip, D-018) — existing CPU move tests
verify correctness of the replacement.

**Stage 2 — Kernel (existing GPU tests become obsolete)**
Implement gpu_metadynamics.py. Wire run_field() to the new three-kernel path for GPU
runs; retain the existing CPU 3-phase loop as a permanent `device='cpu'` path (controlled
by a `device: Literal['cpu', 'cuda'] = 'cuda'` parameter on run_field()). Validate
test_gpu_metadynamics.py. The RECORD_FULL mode step-by-step comparison against the CPU
path is the primary correctness test for this stage: both paths are run on the same small
tree at fixed seed; scalar outputs (s, logL) must agree to float32 tolerance.

**Stage 3 — Cleanup (deletions)**
With Stage 2 validated: delete GPULikelihoodEvaluator, BatchedGPUEvaluator, and
gpu_embedding.py. Delete Walker, run_walkers(), _propose_only(), _propose_step() from
metadynamics.py. The CPU 3-phase loop in field.py is NOT deleted — it becomes the
permanent `device='cpu'` execution path (see below). Update LikelihoodField to the new
data model and HDF5 schema (v2). Update cli.py parameters.

**CPU-only mode is a permanent first-class feature, not a transitional fallback.** It
serves two purposes that never go away: (1) running on hardware without CUDA; (2)
cross-validation of the GPU kernel in the test suite. The `device='cpu'` path calls the
Python move functions in moves.py and the CPU Felsenstein in pruning.py — the same code
used as a correctness oracle in tests/test_chain_tree.py. A `--device cpu` CLI flag
exposes this to users.

### HDF5 Schema v2

The new schema is incompatible with v0.6.0 files. No migration utility is provided — this
is a research tool and v0.6.0 output was generated with a fundamentally different sampling
algorithm. Schema version is recorded as a root attribute (`schema_version = 2`).

New and changed groups relative to v0.6.0:

```
/
├── attrs: schema_version=2, M, K, n_rounds, record_mode  [new]
│          (n_walkers, n_steps replaced by M, K, n_rounds)
├── namespace/            [unchanged]
├── samples/
│   ├── s                 [unchanged semantics]
│   ├── logL              [unchanged]
│   ├── bias              [unchanged]
│   ├── accepted          [unchanged]
│   ├── chain_id          [NEW] (M*K_total,) int32 — which chain produced this step
│   ├── accepted_indices  [NEW] (n_accepted_thinned,) int64 — step indices of saved trees
│   ├── accepted_trees    [NEW, RECORD_TREES+] (n_accepted_thinned, n_nodes, 4) int32/float32
│   ├── proposed_trees    [NEW, RECORD_FULL] (M, K_total, n_nodes, 4)
│   ├── rng_states        [NEW, RECORD_FULL] (M, K_total, 2) uint64
│   └── embeddings        [LAZY] absent from file; computed on first access from accepted_trees
│                          (was eagerly populated every step in v1)
├── provenance/           [NEW] run metadata for data traceability
│   ├── created_at        str — ISO 8601 UTC timestamp (datetime.datetime.now(tz.utc).isoformat())
│   ├── hostname          str — socket.gethostname()
│   ├── username          str — getpass.getuser()
│   ├── hifuku_version    str — hifuku.__version__
│   ├── python_version    str — sys.version
│   ├── cuda_driver_version  str — from numba.cuda if available, else "cpu-only"
│   ├── gpu_name          str — from numba.cuda if available, else "cpu-only"
│   ├── platform          str — platform.platform()
│   │   (all fields above populated automatically by save_field(); no new deps —
│   │    datetime, socket, getpass, sys, platform are all Python stdlib)
│   ├── run_notes         [OPTIONAL] str — free-form user notes; markdown encouraged
│   ├── run_label         [OPTIONAL] str — short display label for this run
│   ├── experiment_id     [OPTIONAL] str — user-defined identifier (UUID or arbitrary)
│   ├── data_hash         [FORWARD] str — SHA-256 of canonical form of samples/{s,logL,bias,accepted}
│   │                      computed via hashlib.sha256; no new dependency
│   ├── gpg_signature     [FORWARD, OPTIONAL] str — ASCII-armored GPG signature of data_hash
│   │                      requires system GPG; no Python package added to env.lock
│   └── gpg_key_fingerprint  [FORWARD, OPTIONAL] str — fingerprint of signing key
│       (FORWARD fields are reserved in the schema now; implementation deferred.
│        GPG signing gated on `gpg` availability; `hifuku inspect --verify-signature`
│        would be the verification command. python-gnupg or similar must NOT enter env.lock.)
├── free_energy/          [unchanged]
└── bias_grid/            [unchanged]
```

The `run_notes`, `run_label`, and `experiment_id` fields are passed via keyword arguments
to save_field(); all are optional and omitted if not provided. The `data_hash` field is
computed automatically on save when the FORWARD implementation is added; it covers the
four canonically fixed arrays and provides tamper detection without requiring GPG.
