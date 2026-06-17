# Hifuku - Architectural Decision Log

Append-only. Each entry: date, decision, rationale.

---

## 2026-06-10 - Phase 0

### D-001: Repo root is /home/russell/Projects/hifuku/
The project directory is the git repo root; `src/hifuku/` is the package layout.
hatchling + hatch-vcs derives `__version__` from git tags (PEP 440: phase N → v0.N.0).

### D-005: prior_art/ excluded from git (2026-06-10)
prior_art/ is listed in .gitignore. The repos are 1.3 GB total and read-only
reference material. Restore per PREP_README.md; re-index per D-002 if needed.
The graphify query workflow does not require committing the indexes to git.

### D-002: graphify query syntax for per-repo prior_art
Each prior-art repo is indexed individually under `prior_art/{name}/graphify-out/`.
To query: `cd prior_art/{name}/ && graphify query "<question>"`
(graphify reads graphify-out/graph.json relative to CWD).

Trial query confirmed Phase 0 (2026-06-10):
  cd prior_art/beagle-lib && graphify query "partial likelihood buffer layout stateCount patternCount categoryCount GPU memory"
  → returned nodes from BeagleGPUImpl.h (community 12), KernelLauncher.cpp, CUDAPlugin.h;
    EigenDecomposition params (stateCount, categoryCount, patternCount) confirm the
    partials tensor shape. No full-file read required.
This confirms the indexing is functional; constraint §3 of CONSTRAINTS.md is satisfiable.

### D-003: numba.cuda used for GPU kernels (not cupy or pycuda)
numba 0.65.0 is in env.lock; `numba.cuda.is_available()` returns True on GB10.
cupy and pycuda are not in env.lock. numba CUDA JIT is the locked toolchain choice.

### D-006: quarimo array layout as tree representation pattern (2026-06-10)
HifukuTree uses flat parallel numpy arrays indexed by node id, with leaves at
0…n_leaves-1 (DFS left-first), non-root internals at n_leaves…n_nodes-2, and
root at n_nodes-1. Arrays: parent int32, left_child int32, right_child int32,
edge_len float64 (NaN for root). Polytomies are binarised with zero-length
edges; had_multifurcations tracks this. Design follows quarimo's `_tree.py`
array layout (iterative parser, stack-based traversal). quarimo is NOT used as
a runtime dependency; HifukuTree is an original implementation.
Ref: quarimo (design pattern). Prior-art index: prior_art/quarimo/graphify-out/

### D-009: Tree embedding design - patristic/topological flat vectors (2026-06-11)
The embedding represents a tree as a flat float64 vector of length n_global*(n_global-1)//2,
indexed in upper-triangle order over the global taxon namespace. Each entry [_pair_idx(i,j)]
holds the patristic (branch-length sum) or topological (edge-count) distance between global
taxa i and j. Pairs where either taxon is absent from the tree are set to NaN, enabling
masked Euclidean distance over co-observed coordinates only. The global namespace indexing
(not local leaf order) is the mechanism that makes comparisons across trees with different
taxon subsets well-defined.

Restriction-invariance holds because: (a) the patristic distance between two leaves equals
the sum of edge lengths on their unique path; (b) restrict() collapses degree-2 nodes by
summing adjacent edge lengths, preserving all inter-leaf path lengths; (c) the embedding
uses global indices (not local), so absent taxa are NaN rather than re-indexed.

Depth arrays are computed in O(n) using the quarimo layout: root depth = 0; internal nodes
processed in forward pre-order (parent index < child index, D-006); leaves last (parents
already filled). LCA is found via ancestor-set intersection.

The collective variable s(T) = masked_distance(embed(T), embed(T_ref)) measures distance
from a reference (e.g., ML) tree in the patristic embedding, restricted to co-observed taxa.
Ref: billera2001bhv (patristic distances as coordinates in BHV tree space).
Ref: robinson1981rf (topological distance as comparison metric).

### D-008: GPU kernel parallelism - one thread per site pattern (2026-06-11)
The Felsenstein peeling recursion has sequential inter-node dependencies (each
internal node depends on its children), but each site pattern is completely
independent within a node. Phase 3 therefore parallelises over patterns: one
CUDA thread per site pattern, with all 4 states computed per thread. Nodes are
iterated in post-order on the host (D-007); the per-node matrix-vector products
are dispatched as a kernel launch per node. Thread p is the sole writer of
log_scale[p] across the entire traversal, so no atomic operations are needed.
Grid: ceil(n_patterns / 128) blocks of 128 threads. Root reduction (freqs @
root_partial, weighted logL sum) is performed on the host in float64 (D-004).
Memory layout: float32 (n_nodes, 4, n_patterns) partials; float32 (n_nodes, 4, 4)
transition matrices (indexed by child node id); float64 (n_patterns,) log_scale.
Ref: felsenstein1981pruning. Ref: ayres2019beagle3 (rescaling).
Ref: quarimo (numba.cuda @cuda.jit, cuda.grid, cuda.local.array patterns).

### D-010: MCMC tree move design - NNI, SPR, branch-scale, branch-slide (2026-06-11)
All moves return (new_tree, log_hastings_ratio) and round-trip through
_arrays_to_newick + read_tree to restore quarimo DFS pre-order (D-006) after
any topology change.

NNI: pick any internal non-root node u; swap one child of u with u's sibling
across the connecting edge. The count of valid NNI edges is 2(n-2) for any
binary tree with n leaves (topology-independent), so the proposal is symmetric
and log_hastings = 0. Ref: minh2020iqtree2 (doNNI).

SPR: build a mutable _N recursive copy; prune a subtree chosen uniformly from
valid edges (leaf_count ≤ n-2); collapse the degree-2 parent; reattach at a
uniformly chosen edge in the remaining tree (split evenly). The graft-count
term 2*(n-leaf_count)-2 is identical in both directions, so:
log_hastings = log(n_valid_prune(T)) - log(n_valid_prune(T')).
Ref: minh2020iqtree2 (SPR framework).

branch_scale: multiply all finite edge lengths by exp(U), U~Uniform(-w/2, w/2).
Jacobian gives log_hastings = n_branches * U.

branch_slide: add Normal(0, sigma) to one random branch length, reflecting at 0.
Symmetric proposal: log_hastings = 0.

### D-011: Well-tempered metadynamics engine design (2026-06-11)
BiasGrid: 1-D regular grid over CV s ∈ [s_min, s_max] with linear interpolation.
Well-tempered deposition: h(s) = w * exp(-V_bias(s) / delta_T) where
delta_T = kT * (gamma - 1). Deposition at each MCMC step after accept/reject.

Acceptance (biased MH):
log_alpha = [logL(T') - logL(T)] + [V_bias(s') - V_bias(s)] / delta_T + log_hr

Multi-walker: walkers share a single BiasGrid; each steps sequentially within
each round, depositing into the shared grid. Bias accumulates n_walkers times
faster than single-walker.

Reweighting (Tiwary-Parrinello): w_i = exp(+V_bias(s_i, t_i) / kT) normalized.
bias_history[i] stores V_bias(s_i) BEFORE the deposition at step i, so it
reflects the bias state that was active during sampling. Free-energy profile:
F(s) = -kT * log rho(s) where rho is the reweighted histogram density.
Ref: laio2002metadynamics, barducci2008welltempered, raiteri2006multiwalker,
tiwary2015reweighted.

### D-012: LikelihoodField commensurability - pre-registration contract (2026-06-11)
For multi-gene joint analysis, all reference trees must be loaded into the shared
TaxonTable BEFORE run_field is called on any gene. The field stores a snapshot of
taxon_table.labels at call time; if geneB adds taxa after geneA has run, fa.taxon_names
will be shorter than fb.taxon_names and the fields will not be commensurable.

Correct pattern:
  shared_tt = TaxonTable()
  read_tree(geneA_ref, shared_tt)   # pre-register all taxa
  read_tree(geneB_ref, shared_tt)   # ...
  fa = run_field(geneA_aln, geneA_ref, model, taxon_table=shared_tt)
  fb = run_field(geneB_aln, geneB_ref, model, taxon_table=shared_tt)
  assert fa.is_commensurable_with(fb)

This is analogous to building a shared vocabulary before fitting per-document models.
The constraint is documented in run_field's docstring.

### D-004: float32 partials + host float64 accumulation
Mandated by CONSTRAINTS.md §5 and HIFUKU_AGENT_PROMPT.md §1. GB10 has weak FP64;
bandwidth is the bottleneck, not FLOP. Per-node rescaling in float32; log-scale
factors and final site-logL reduction in float64 on host.

### D-013: Local-chain ensemble with K steps between syncs (2026-06-16)
Replaces the 4-walker-per-step CPU-synchronized scheme from D-011 for the scaleable
implementation. Run M chains where M is chosen to saturate the GB10's SMs:
  M * ceil(n_patterns / 128) >= 96   (48 SMs x 2 active blocks/SM)
For min4 (113 patterns, 1 block/walker): M >= 96 chains.

Each chain runs K MCMC steps under a FROZEN bias-grid snapshot before the next global
sync. After K steps, all M chains deposit their M*K observations atomically into the
shared bias grid via cuda.atomic.add. CUDA cooperative-groups grid.sync() provides the
barrier. K amortizes the per-sync overhead; K ~ 100 is the working estimate.

SMC / population-resampling (Option B) was explicitly rejected: resampling concentrates
particles toward high-probability regions while well-tempered deposition repels them from
visited regions — opposing forces that cause exponential ESS collapse in any multi-anchor
(K-dimensional) CV space. Option A is architecturally compatible with multi-anchor; B is
not. See SCALEABLE_SPEC.md §D-A1 and project memory project_multianchor_bias_grid.md.

Ref: raiteri2006multiwalker. SCALEABLE_SPEC.md §D-A1.

### D-014: Two tree representations — anchor RMQ-CSR + mutable flat-packed (2026-06-16)
The scaleable implementation requires two distinct tree representations.

ANCHOR TREE (immutable, RMQ-CSR):
Reference trees are never modified during a run; they require O(1) LCA queries.
Euler-tour + sparse-table RMQ (quarimo design pattern) gives O(1) LCA -> O(1) per
patristic distance. Built once at initialization; resides in GPU global memory
as read-only. Provides: d_ref(i,j) flat array (float32, computed once O(n^2)),
per-leaf row sums R_k = sum_{j!=k} d_ref(k,j) (O(n) array), and cross-subtree
reference distance sums for delta-B after NNI.

MUTABLE CHAIN TREE (flat-packed arrays + auxiliary statistics):
Each of M chains holds its own GPU-resident state tuple:
  parent, left_child, right_child (int32, n_nodes each) — topology
  edge_len (float32, n_nodes)
  scale_factor (float32 scalar) — lazy global branch-scale multiplier
  node_order (int32, n_internal x 3) — explicit [node, lc, rc] post-order list
  partials (float32, n_nodes x n_states x n_patterns)
  dirty (bool, n_nodes) — dirty-path mask
  subtree_depth_sum (float32, n_nodes)
  subtree_leaf_cnt (int32, n_nodes)
  leaf_row_sum (float32, n_leaves) — for branch-slide delta-A
  A (float64 scalar) — running sum d_T(i,j)^2
  B (float64 scalar) — running sum d_T(i,j)*d_ref(i,j)
  rng_state (uint64 x 2) — per-chain xorshift64

Mutation costs (topology/branch update only, excluding Felsenstein):
  NNI: O(1) topology + O(depth) dirty/subtree + O(1) delta-(A,B)
  branch_slide (leaf k, delta): O(1) edge_len + O(depth) dirty + O(1) delta-(A,B)
  branch_scale (by c): O(1) scale_factor + O(n) dirty (all nodes) + O(1) delta-(A,B)
  SPR: O(1) pointers + O(depth) dirty/subtree + O(depth) delta-(A,B)

node_order replaces the Newick round-trip from D-010 (see D-018 amendment).
Ref: SCALEABLE_SPEC.md §D-A2.

### D-015: Incremental CV — running scalars A and B; no distance matrix (2026-06-16)
The CV scalar s(T) satisfies s^2 = A - 2*B + C where:
  A = sum d_T(i,j)^2    (running, maintained per chain)
  B = sum d_T(i,j)*d_ref(i,j)    (running, maintained per chain)
  C = sum d_ref(i,j)^2  (precomputed constant from anchor tree at init)

Each move type updates A and B in O(1):
  NNI: O(1) from precomputed cross-subtree depth sums
  branch_slide (leaf k, delta): delta-B = delta*R_k; delta-A uses leaf_row_sum[k]
  branch_scale (by c): A <- c^2*A, B <- c*B

The full n*(n-1)/2 distance matrix is NEVER materialized during sampling.
Full embeddings may be computed as a post-processing step via embed() on saved tree states.
Ref: SCALEABLE_SPEC.md §D-A3.

### D-016: GPU-resident bias grid with cooperative-groups sync (2026-06-16)
The 1-D bias grid (float64, n_bias_bins entries) lives in GPU global memory. Each
chain reads it via linear interpolation for the MH criterion, using a frozen snapshot
copied to shared memory at the start of each K-step block. After K steps, all chains
atomically deposit their observations via cuda.atomic.add. CUDA cooperative groups
provide the grid-level barrier (grid.sync()) between read and write phases.

The bias representation is designed as a pluggable component for future multi-anchor
extension (factored/separable -> sparse kernel density -> learned MLP). See
project memory project_multianchor_bias_grid.md.
Ref: SCALEABLE_SPEC.md §D-A4.

### D-017: Scalar-only trajectory recording in the hot loop (2026-06-16)
Each chain writes three float64 scalars per step to a GPU output buffer:
  (s, logL, V_bias_before_deposit)
The full embedding vector (n*(n-1)/2 floats) is NOT computed or stored during
the K-step kernel. Embedding reconstruction is a post-processing pass using the anchor
RMQ structure. This eliminates the O(n^2) recording step from the hot path.
Ref: SCALEABLE_SPEC.md §D-A5.

### D-018: D-010 amendment — Newick round-trip eliminated (2026-06-16)
D-010 mandated Newick round-trip after NNI/SPR to restore quarimo DFS pre-order.
This is incompatible with GPU-native tree mutation and impossible inside a CUDA kernel.

Amendment: the quarimo DFS-ordering invariant (parent index < child index) is NOT
required for GPU-resident chain trees. Traversal order is provided by the explicit
node_order array (int32, n_internal x 3), maintained per-chain in GPU memory.
After NNI or SPR, only the affected path in node_order is updated: O(depth).

The anchor tree (immutable, D-014) retains the quarimo DFS ordering for correct
Euler-tour construction at initialization.

D-010 remains valid for the CPU-side HifukuTree / moves.py code path used in tests
and the legacy field.py. The D-018 amendment applies only to the scaleable GPU
implementation described in SCALEABLE_SPEC.md.

### D-019: NNI node_order rebuild must use DFS, not partial path update (2026-06-17)

D-018 stated "after NNI or SPR, only the affected path in node_order is updated:
O(depth)." This is incorrect for NNI when C_node (the sibling being swapped into u's
subtree) is an internal node whose current row index in node_order is AFTER u's row.

Concrete example: initial post-order [(n6,A,B), (n5,D,E), (n7,C,n5), (root,n6,n7)].
NNI at u=n6 (row 0), C_node=n7 (row 2, right child of root). After the swap, n7
becomes a child of n6, but n7 is still at row 2 > row 0 of n6. A subsequent full
recompute of subtree_depth_sum processes n6 (parent) before n7 (child), reading
stale dsum[n7]. This corrupts dsum[root], and the O_dsum term in the NNI delta_A
formula picks up a spurious contribution even when O_cnt = 0 (p == root). The error
manifests as delta_A drift that accumulates over hundreds of MCMC steps.

Fix: In nni_device (chain_tree.py) and all NNI and SPR rollback paths in
gpu_metadynamics.py (4 kstep kernels), replace any quarimo-index-based or
partial-path node_order rebuild with a full DFS post-order rebuild via
_rebuild_node_order_dfs_device. Then recompute subtree_depth_sum and
subtree_leaf_cnt from scratch using the now-valid post-order.

Cost: O(n) per topology move rather than O(depth). For the tree sizes targeted
by SCALEABLE_SPEC.md (n <= 200) this difference is negligible; the O(n x n_patterns)
branch_scale Felsenstein dominates.

Invariant enforced: after any call to nni_device or any rollback of a topology move,
node_order[m, :, 0] must appear in true DFS post-order (every internal child before
its parent). This is verified by test_nni_node_order_valid_post_order in TestNNIDevice
(test_chain_tree.py) and test_node_order_valid_post_order in TestSPRDevice
(test_gpu_metadynamics.py).

D-018 amendment: the "O(depth)" claim for NNI node_order update is superseded by this
decision. D-018 remains correct for its main purpose: eliminating the Newick round-trip.

### D-007: Felsenstein traversal order for quarimo node layout (2026-06-10)
The quarimo array layout (D-006) assigns internal nodes in DFS pre-order within
block n_leaves…n_nodes-2: any ancestor of an internal node has a strictly smaller
index than that node. Reversing the block (iterating from n_nodes-2 down to n_leaves)
therefore processes every internal node after all of its internal children
(post-order / peeling order). Tips (0…n_leaves-1) are initialized as leaf partials
before the loop; root (n_nodes-1) is reduced last. This traversal is implemented in
pruning.log_likelihood() and is also used by _reference_logL() in the test suite.
Ref: felsenstein1981pruning (peeling/post-order requirement).
Ref: ayres2019beagle3 (rescaling per-pattern per-node, float32 partials).
