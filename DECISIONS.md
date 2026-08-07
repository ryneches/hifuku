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

### D-006: quarimo array layout as tree representation pattern (2026-06-10) [DEPRECATED]
HifukuTree uses flat parallel numpy arrays indexed by node id, with leaves at
0…n_leaves-1 (DFS left-first), non-root internals at n_leaves…n_nodes-2, and
root at n_nodes-1. Arrays: parent int32, left_child int32, right_child int32,
edge_len float64 (NaN for root). Polytomies are binarised with zero-length
edges; had_multifurcations tracks this. Design follows quarimo's `_tree.py`
array layout (iterative parser, stack-based traversal). quarimo is NOT used as
a runtime dependency; HifukuTree is an original implementation.
Ref: quarimo (design pattern). Prior-art index: prior_art/quarimo/graphify-out/

DEPRECATED: D-006 assumed that nodes are always assigned in DFS pre-order so
that iterating index range high-to-low yields post-order. This assumption fails
after topology moves (_n_to_tree assigns post-order) and was always fragile.
The node_order field (HifukuTree.compute_node_order()) gives the correct
post-order regardless of how indices were assigned. All code that relied on the
index-range shortcut has been updated to use node_order. See D-007 deprecation.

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

Depth arrays are computed in O(n): root depth = 0; internal nodes processed parents-before-children
(reverse of node_order post-order); leaves last (parents already filled). LCA is found via
ancestor-set intersection.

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
All moves return (new_tree, log_hastings_ratio). After any topology change,
node_order is rebuilt via HifukuTree.compute_node_order() (explicit DFS post-order).
Newick round-trips are not used.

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

### D-007: Felsenstein traversal order for quarimo node layout (2026-06-10) [DEPRECATED]
The quarimo array layout (D-006) assigns internal nodes in DFS pre-order within
block n_leaves…n_nodes-2: any ancestor of an internal node has a strictly smaller
index than that node. Reversing the block (iterating from n_nodes-2 down to n_leaves)
therefore processes every internal node after all of its internal children
(post-order / peeling order). Tips (0…n_leaves-1) are initialized as leaf partials
before the loop; root (n_nodes-1) is reduced last. This traversal is implemented in
pruning.log_likelihood() and is also used by _reference_logL() in the test suite.
Ref: felsenstein1981pruning (peeling/post-order requirement).
Ref: ayres2019beagle3 (rescaling per-pattern per-node, float32 partials).

DEPRECATED: superseded by HifukuTree.compute_node_order() / the node_order field,
which uses explicit DFS to compute the correct post-order regardless of index layout.
The index-range shortcut is removed from all traversal code.

---

## 2026-07-16 - Phase 7 Step 0.1

### D-020: Phase 7 citation keys resolved

Eight new citation keys added to `scripts/build_refs.sh` for Phase 7 (2D CV).
Three resolve via Crossref (Saitou-Nei NJ: `saitou1987nj`; Monaghan SPH kernel:
`monaghan1992sph`; Wendland CS-RBF: `wendland1995rbf`). Five are hand-maintained
book or book-chapter entries with no Crossref lookup: `jukes1969` (JC69 DNA
distance correction), `kimura1983` (protein distance correction d = -ln(1-p-0.2p²),
used in the NJ distance step), `wahba1990` (spline smoothing / thin-plate spline
connection), `duchon1977` (thin-plate spline Sobolev semi-norm), and
`parkinson1996gdop` (GDOP canonical navigation reference, cited in all GDOP
docstrings). All 40 entries in `references/refs.bib` fetch or render cleanly.
Existing reusable keys: `kuhner1994branch`, `sukumaran2010dendropy`,
`laio2002metadynamics`, `barducci2008welltempered`, `tiwary2015reweighting`.

### D-021: Phase 7 constants added to constants.py

Four new constants added to `src/hifuku/constants.py` for the 2D CV (Step 0.2):

- `BIAS_MEMBRANE_TENSION = 2.0` - dimensionless h / mean-step-size ratio for the
  SPH smoothing kernel support radius; analogous to sigma / step_size in conventional
  metadynamics. Docstring documents the h = BIAS_MEMBRANE_TENSION * delta_s formula
  and the membrane-tension metaphor.
- `DEFAULT_N_PARTICLES = 256` - fixed kernel particle budget N_max; never changes
  during a run (no growth phase).
- `B_FRAC_THRESHOLD = 0.35` - CBS metric quality saturation floor; anchor pairs below
  this B_frac trigger a hard error. Docstring flags metric saturation as distinct from
  substitution saturation.
- `ANCHOR_Q_MIN = 0.05` - triangle quality Q floor; anchors with Q below this are
  near-collinear and trigger a hard error.

Existing constants reused by the 2D path without modification: `GATE_CUM_FRAC`,
`GATE_DF_THRESH`, `GATE_N_WINDOWS`, `DEFAULT_KBT`, `DEFAULT_GAMMA`, `DEFAULT_K`,
`DEFAULT_N_ROUNDS`, `DEFAULT_M`. All 466 tests pass after the addition.

### D-022: nj.py design decisions (Step A1)

`nj_tree(alignment, taxon_table) -> HifukuTree`:

- Distance model: JC69 for DNA (`d = -(3/4)*ln(1-(4/3)*p)`), Kimura 1983 for
  protein (`d = -ln(1 - p - 0.2*p^2)`). Both are single-parameter analytic
  corrections appropriate for NJ anchor seeds (model-based ML distances
  deliberately not used: NJ anchors are coordinate seeds, not ML estimates).
  Saturated pairs capped at `_SATURATED_DIST = 10.0` with a warning.
- DendroPy 5.x API: `PhylogeneticDistanceMatrix().compile_from_dict(d, ns)` with
  Taxon objects as keys (not strings; `from_dict` classmethod does not exist in 5.x).
- DendroPy Newick output prepends `[&U]`; tree_io silently drops it via the
  `\[[^\]]*\]` token pattern.
- Negative branch lengths (NJ artifact on non-tree-metric input) are clamped to
  0.0 in-place after parsing.
- Restriction to the caller's taxon_table: the NJ Newick is parsed into a
  temporary local TaxonTable (not the global one) so that pruned taxa are never
  registered into the global namespace. The caller controls the effective namespace.
- Protein fixture uses L and Q (amino acids not in IUPAC DNA alphabet) to force
  DendroPy to detect the alignment as protein, not DNA.
- 30 new tests in test_nj.py; 496 total pass.

### D-023: anchor_triangle.py design decisions (Steps A2/A3)

`src/hifuku/anchor_triangle.py` implements the full 2D anchor geometry:

**CBS distance and quality (Part 1 / Step A2):**
- `_cbs_dist_quality(t1, t2) -> (float, float)` - private CBS helper; calls
  `build_split_ref`, `init_ref_len_by_node`, `compute_A`, `compute_B`,
  `cv_from_scalars` from split_embedding.py. Returns (s, B_frac) where
  B_frac = 2B/(A+C). Self-distance is not exactly 0 due to float32 branch
  lengths; tolerance for tests is abs=1e-6.
- `compute_anchor_distances(r1,r2,r3) -> (dist(3,3), qual(3,3))` - symmetric
  pairwise distance/quality matrices; diagonal dist=0, qual=1.
- `embed_anchor_triangle(d12,d13,d23) -> (P1,P2,P3)` - classical MDS for three
  points (law of cosines). P1=(0,0), P2=(d12,0), P3=(x3,y3) with y3>=0 (canonical
  orientation). Raises ValueError on d12==0 or negative radicand (Schoenberg
  chartability condition).
- `triangle_quality(P1,P2,P3) -> (Q, lmin, lmax)` - Q = lambda_min/lambda_max of
  (1/3)*sum(Pi-centroid)(Pi-centroid)^T. Q=1 for equilateral, Q=0 for collinear,
  raises on all-identical. Scale-invariant GDOP proxy (parkinson1996gdop).
- `validate_anchors(r1,r2,r3) -> (P1,P2,P3,dist,qual)` - three sequential hard
  checks in order: (1) metric saturation (B_frac < B_FRAC_THRESHOLD for any pair),
  (2) chartability (negative radicand in embed), (3) triangle quality (Q < ANCHOR_Q_MIN).
  Error messages name the failing pair/triple with diagnostic values.

**TreeMetric protocol + barycentric solve (Part 2 / Step A3):**
- `TreeMetric` - runtime_checkable Protocol: `(HifukuTree, HifukuTree) -> (float, float)`.
- `CBSMetric` - CBS implementation of TreeMetric; isinstance check confirms protocol.
- `AnchorTriangle` - dataclass (P1,P2,P3, r1,r2,r3, dist(3,3), qual(3,3)).
- `barycentric(s1,s2,s3, triangle) -> (lambdas(3,), z)` - linear trilateration: subtract
  sphere equations to cancel |X|^2, solve 2x2 system for in-plane X, convert to
  barycentric via M=[P1-P3, P2-P3]. Out-of-plane residual z = sqrt(max(0, -c)) where
  c = |X-P1|^2 - s1^2; z is MEASURE-ONLY, no code may branch on it in Phase 7.
- `gdop(X, triangle) -> float` - GDOP = sqrt(trace((H^T H)^{-1})) with H = unit
  line-of-sight vectors. Returns inf when X is at an anchor. At equilateral centroid:
  GDOP = 2/sqrt(3). MEASURE-ONLY, no code may branch on it in Phase 7.

52 new tests in test_anchor_triangle.py; 548 total pass.

### D-024: kernel_particle.py design decisions (Step B1)

`src/hifuku/kernel_particle.py` - CS-RBF kernel particle bias surface:

- **SPH cubic B-spline kernel**: `W(q) = (40/(7*pi*h^2)) * {1-6q^2+6q^3 (q<0.5); 2(1-q)^3 (q<1); 0}`
  with q=r/h. The plan wrote `6/(pi*h^2)` but the analytic integral (polynomial, exact):
  `C * 2*pi * I = 1` where `I = 7/80` (from two definite integrals) gives `C = 40/(7*pi*h^2)`.
  The code uses the correct constant so the kernel integrates to exactly 1 over R^2.
  Verified on a fine grid to 0.5% in the test suite.
- **Analytic 2D Laplacian** (from lap f(r) = f''(r) + (1/r)*f'(r)):
  `lapW(q) = (40/(7*pi*h^4)) * {-24+54q (q<0.5); 6(1-q)(3q-1)/q (0.5≤q<1)}`. C1-continuous
  at q=0.5 (both give sigma*3). The j=i self-term vanishes exactly ((a_i-a_i)=0).
  (The plan wrote `6/(pi*h^4)`; the correct prefactor sigma = 40/(7*pi*h^4) follows from
  the normalization constant C = 40/(7*pi*h^2) and the d/dr chain.)
- **SPH Laplacian estimator** for reclaim criterion: `lap V(c_i) ≈ sum_{j≠i} (a_i-a_j)*lapW(r_ij/h)`.
  Zero on flat surfaces (all a_j equal); non-zero at peaks/valleys. Chosen per plan
  Section 4.4 as a cheap flatness proxy; uses particle weights directly rather than
  full V evaluation at particle positions.
- **Deposit convention**: `deposit(point, weight)` takes the ALREADY COMPUTED well-tempered
  weight (caller does h0*exp(-V(point)/delta_T)). Matches the 1D `metadynamics.py`
  convention (BiasGrid.deposit). The `evaluate` call before deposit is the caller's
  responsibility.
- **Spatial hash**: cell size = h; 3x3 neighbor query guarantees no false negatives within
  support radius h. Slot reuse on deposit (reclaim slot k gets new particle data; no
  array compaction). O(N_max * n_avg_neighbors) per deposit (acceptable for N_max=256).
- **N_max invariant**: fixed at construction, verified across many deposits in tests.
- `evaluate(point)`, `evaluate_batch(points)`, `laplacian(i)`, `deposit(point, weight)`,
  `snapshot() -> (positions.copy(), weights.copy(), h)`.
- 42 new tests in test_kernel_particle.py; brute-force oracle confirms spatial-hash
  correctness; property-based tests verify deposit reclaims global argmin |Laplacian|.
  590 total pass.

### D-025: surface.py Step B2 design decisions (probe seeding)

`src/hifuku/surface.py` - ProbeResult dataclass and probe_and_seed:

- **Probe structure**: one unbiased MH chain per anchor (3 probes total). Probe k
  starts from r_k and uses alignments[k-1] / models[k-1] for log-likelihood. V=0
  (no bias); acceptance via log alpha = logL_new - logL + log_hr. Records barycentric
  position at every step (accepted or rejected) so the cloud density reflects the
  stationary distribution under the gene-k model.
- **Move proportions**: SPR 10%, NNI 25%, branch_slide 60%, branch_scale 5% - identical
  to the 1D field.py walker proportions. DEFAULT_SIGMA_SLIDE and DEFAULT_SCALE_WIDTH
  from constants.py are used for branch moves.
- **Barycentric recording**: CBS distances to ALL THREE anchors are recomputed only on
  accepted moves. Rejected moves reuse the previous lambdas and z. This avoids redundant
  CBS calls on rejection.
- **delta_s_mean**: mean Euclidean displacement in barycentric space over ACCEPTED moves
  only (not rejected steps, which contribute delta=0). Represents the characteristic
  chain step length rather than the mean displacement under rejection mixing.
- **Support radius h**: `BIAS_MEMBRANE_TENSION * delta_s_mean`. Falls back to 0.1 if
  no moves are accepted (degenerate probe where every proposal is rejected).
- **Seeding**: cloud = all (lambda1, lambda2) positions, pooled over 3 probes.
  `N_max` positions drawn uniformly without replacement if N >= N_max; with replacement
  if N < N_max. All initial weights zero. Preserves probe density (denser near vertices
  that the probe visits more often). Subsample chosen over k-means to maintain density
  shape from the probe.
- **NJ saturation issue for tests**: NJ trees from nearly-saturated 20-site alignments
  have B_frac ≈ 0.007 (long internal branches dominate CBS distance; leaf branches are
  very short from the JC69 correction). Tests use manually-constructed trees with
  leaf=0.1, internal=0.05, giving B_frac ≈ 0.889. The real use case (longer alignments,
  realistic branch lengths) passes validate_anchors without issue.
- **_set_glidx helper**: sets global_leaf_indices on any tree in place from taxon_table.
  Required for probe trees from moves.py (which round-trip through Newick and do NOT
  preserve global_leaf_indices). Private to surface.py; exposed to tests directly.
- 21 new tests in test_surface.py: ProbeAndSeed (5), ProbeResult (8), ProbeSeeding (3),
  ProbeReproducibility (3), SetGlidx (3). 478 total pass.

### D-026: surface.py Step B3 design decisions (LikelihoodSurface and CPU 2D loop)

`src/hifuku/surface.py` - LikelihoodSurface dataclass, _run_surface_cpu, run_surface:

- **Architectural separation**: two concerns are explicitly decoupled.
  (1) The coordinate system: AnchorTriangle + probe-seeded KernelParticleSurface, built
  once from three anchor trees. This exists independently of any particular MSA.
  (2) Per-MSA likelihood calculation: _run_surface_cpu takes ONE alignment, ONE model,
  and ONE start_tree. It uses r1/r2/r3 ONLY to compute the three CBS distances that
  define the 2D CV; it has no knowledge of which genes the anchors came from. Any
  alignment can be run in any coordinate system.
  This design supports N coordinate systems x M alignments without coupling.
- **_run_surface_cpu signature**: `(r1, r2, r3, alignment, model, start_tree, surface,
  triangle, taxon_table, ...)`. The `surface` argument is a fresh KernelParticleSurface
  (independent copy of probe-seeded positions, zero weights) modified in place during
  the run. All chains start from `start_tree`; typically the anchor tree for the target
  gene but any tree with the correct taxa is valid.
- **MH criterion**: `log_alpha = (logL_new - logL_curr) - (V_new - V_curr) / delta_T + log_hr`.
  V is the KernelParticleSurface bias evaluated at the proposed barycentric position.
  The temperature-scaled bias difference penalizes revisiting, driving exploration in
  the barycentric chart. kT scales the logL contribution; delta_T controls well-tempering.
- **Deposit weight**: `w * exp(-v_now / delta_T)` where `v_now = surface.evaluate(cur_lam2)`
  is the bias at the CURRENT position BEFORE deposit. Consistent with BiasGrid.deposit
  in metadynamics.py and D-025. The evaluate call is always the caller's responsibility
  (KernelParticleSurface.deposit takes a pre-computed weight).
- **Loop order**: rounds -> steps_per_round -> chains (interleaved), matching the 1D
  field.py walker loop. All chains share one surface and see each other's deposits
  (synchronous shared bias within each step).
- **Bias snapshots**: `n_rounds + 1` total. Index 0 = probe-seeded state (before any
  deposits; all weights zero from the independent-copy initialization). Index r = state
  entering round r (after r-1 rounds of deposits). Index n_rounds = final state.
  Used for convergence diagnostics and free-energy reconstruction via Tiwary-Parrinello
  reweighting with v_now.
- **Per-chain RNG streams**: derived via `np.random.SeedSequence(seed).spawn(n_chains)`.
  Each chain has an independent numpy Generator; reproducibility holds per-seed.
- **run_surface wrapper**: `(r1, r2, r3, alignments, models, start_trees, triangle, tt,
  probe_alignments=None, probe_models=None, ...)`. Calls `probe_and_seed` once to build
  the shared coordinate system (using probe_alignments if provided; defaults to alignments).
  For each MSA k, creates `KernelParticleSurface(kps_template.positions.copy(), h)` -
  independent particle array, zero weights - and calls _run_surface_cpu with
  `seed = seed + 1000 + k`. Returns `(list[LikelihoodSurface], ProbeResult)`.
- **probe_alignments decoupling**: allows the coordinate system to be seeded with a
  different set of MSAs than the target calculation. Common case (same genes as anchors
  and targets) defaults to `alignments`; advanced case passes separate probe_alignments
  for cross-gene coordinate systems.
- **v_now semantics**: records the bias AT the current position AFTER the accept/reject
  decision, BEFORE the deposit. This is the correct input for Tiwary-Parrinello
  reweighting: exp(+v_now / kT) corrects for the accumulated bias at sample time.
  (The deposit at this step arrives at the surface after v_now is recorded.)
- 17 new tests across TestRunSurfaceCPU (14) and TestRunSurface (3 added, 4 total);
  corrected test_different_genes_differ to check lambda1 positions rather than logL
  (toy 4-taxon 20-site data has degenerate likelihood landscape where logL coincidentally
  matches across different starting trees). 632 total pass.

### D-027: convergence2d.py design decisions (Step B4)

`src/hifuku/convergence2d.py` - converged_2d post-run W3/W4 convergence gate:

- **Post-run stateless function**: unlike the 1D online ConvergenceGate (convergence.py),
  converged_2d operates on a completed LikelihoodSurface result. It is called once after
  the run, not inside the round loop. Returns (bool, dF_max, trigger_round).
- **Evaluation points: accepted W4 MCMC sample positions**, not particle positions.
  Particle positions migrate between rounds and do not represent stationary-distribution
  samples. The W4 accepted positions (lambda1, lambda2 from the flat per-step arrays)
  lie in the explored region by construction and query both W3 and W4 bias snapshots.
- **Time windows**: W3 = rounds [2*w_len, 3*w_len), W4 = rounds [3*w_len, n_rounds),
  where w_len = max(1, n_rounds // n_windows). W4 flat range in the sample arrays:
  [w4_idx * spr * n_chains, n_rounds * spr * n_chains). Early return with (False, nan,
  None) if w4_idx >= n_rounds (fewer than n_windows rounds).
- **90% TW-mass selection**: weight each W4 accepted sample j by exp(v_now_j / kT)
  (the Tiwary-Parrinello correction factor at sampling time, stored in LikelihoodSurface.v_now).
  Sort descending; take the prefix covering >= cum_frac (default GATE_CUM_FRAC = 0.90) of
  total TW mass. The gate applies to this subset only.
  Note: tail v_now values must not be so negative that exp(v_now/kT) underflows to zero
  relative to the high-weight samples in float64; such tail samples would be invisible to
  the cumsum and excluded even at cum_frac=1.0 (not a concern in practice since v_now is
  bounded by the accumulated bias which stays finite).
- **dF formula**: dF_j = (gamma / (gamma-1)) * |V_W4(lambda_j) - V_W3(lambda_j)|
  where gamma = (kT + delta_T) / kT and V_Wk is evaluated from the bias-surface snapshot
  at the start of window Wk via KernelParticleSurface.evaluate_batch. Snapshots are
  reconstructed from bias_round_positions[w_idx] / bias_round_weights[w_idx] + h from
  LikelihoodSurface; weights are set in-place on the fresh KPS after construction
  (KPS.__init__ zeros weights; _weights[:] = ... sets them without rebuilding the spatial
  hash, which depends only on positions).
- **trigger_round**: when converged, returns w4_idx (the bias snapshot index at the start
  of W4) to identify which round the gate fired. When not converged, returns None.
  Analogous to ConvergenceGate.trigger_prod_round for the 1D gate.
- **No z-gating**: z_residual in LikelihoodSurface is measure-only (Phase 7, Section 4.11).
  converged_2d does not read z_residual.
- **Constants reused**: GATE_CUM_FRAC (0.90), GATE_DF_THRESH (2.0), GATE_N_WINDOWS (4)
  from constants.py. No new constants needed.
- **Test oracle strategy**: synthetic LikelihoodSurface objects with controlled bias
  snapshots and W4 sample positions. Key oracle tests:
  (1) Identical W3/W4 snapshots -> dF_max = 0.0 (converged).
  (2) W3 zero / W4 large -> dF_max matches gamma_ratio * V_W4(sample) oracle.
  (3) TW-mass filter: 6 high-weight samples at P_HIGH with dF=0; 2 tail samples at P_TAIL
      (separated by 0.849 > h=0.5) with dF>>2 and v_now=0 (TW weight=1). At 90% mass,
      only P_HIGH samples selected; dF_max=0 (converged). At 100% mass, P_TAIL included;
      dF_max>>2 (not converged). v_now for tail must be 0 (not -100), because exp(-100)
      underflows below float64 resolution relative to the high-weight 6*exp(3), so
      cumsum[5] = 1.0 exactly and cum_frac=1.0 still excludes the tail.
  21 new tests in test_convergence2d.py. 653 total pass.

## D-028 - HDF5 schema v7: save_surface / load_surface (Step C1)

- **What:** `save_surface` and `load_surface` added to `surface.py` for the
  three-tier v7 schema (Section 4.9 of PLAN_2D_CV.md). Schema attributes:
  `schema_version=7`, `field_type="2d"`, `metric="cbs"`. Groups:
  `namespace/`, `genes/{i}/`, `anchor_graph/`, `triplets/0/genes/{k}/`.
- **Why separate from save_field (v6):** The 2D surface schema is structurally
  different (triplet/gene decomposition, barycentric arrays, bias_rounds) and
  shares no code path with the 1D field. load_surface rejects v6 files and
  load_field remains untouched.
- **API:** `save_surface(surfaces, path, *, alignment_paths, gene_labels,
  anchor_trees, taxon_names, anchor_distances, metric_quality,
  global_positions, seed, metric)`. `alignment_paths` is separate from
  `Alignment` objects because `Alignment` is a pattern-compressed array with
  no stored path. `load_surface` returns `(list[LikelihoodSurface], meta_dict)`.
- **Per-gene samples:** stored under `triplets/0/genes/{k}/samples/` and
  `bias_rounds/`. The single triplet always uses `gene_indices=[0,1,2]`.
- **Tests:** 24 new tests in `test_save_surface.py`. Round-trip equality
  asserted for all arrays and scalar attrs; error paths check schema_version
  mismatch, field_type mismatch, and None alignment_path -> empty SHA. 677 total pass.

## D-029 - `hifuku surface` CLI subcommand (Step C2)

- **What:** `_cmd_surface` and a `surface` subparser added to `cli.py`. Reads
  exactly 3 FASTA files, auto-computes NJ anchor trees, runs `validate_anchors`,
  calls `run_surface`, and writes a schema-v7 HDF5 via `save_surface`.
- **Label resolution:** `--relabel` absent → file stems (error on collision);
  `--relabel` present with no value → `gene_0,gene_1,gene_2`; `--relabel a,b,c`
  → explicit labels. Implemented in standalone `_resolve_labels` helper for
  unit-testability.
- **`--delta-t` default 30.0:** The existing `DEFAULT_DELTA_T=4.0` in
  `constants.py` is documented as the GPU probe-phase fallback (gamma="auto"
  placeholder). For the CPU surface path, 4.0 causes a "volcano ejection"
  artifact (bias reaches ~49 nats near each anchor; acceptance boost +12
  log-units catapults chains out, and they cannot return). sigma_logL ≈ 3.8
  nats on demo data → auto-gamma ≈ 30 → delta_T ≈ 29; rounded to 30.0 as the
  CLI default. `--device cuda` raises a clear not-implemented error.
- **Test fixtures:** 4-taxon/80-site sequences constructed so the NJ internal
  branch is ≤1.2× the leaf branch, giving B_frac ≈ 0.73 (well above the 0.35
  threshold). Earlier 20-site fixtures failed with B_frac=0.007 because the
  internal branch dominated at 5.6× leaf.
- **Tests:** 16 new tests in `test_cli_surface.py`. 559 total pass.

## D-030 - `hifuku inspect-surface` CLI subcommand and auto-dispatch (Step C3)

- **What:** `_cmd_inspect_surface` added to `cli.py`. The `inspect` subcommand
  now handles both 1D field files and 2D surface files: it peeks at the
  `field_type` HDF5 attribute and routes to `_cmd_inspect_surface` when the
  value is `"2d"`. No separate `inspect-surface` subcommand is exposed to the
  user.
- **Fields reported:** file provenance (path, SHA-256, schema version,
  timestamp); anchor triangle geometry (Q, B_frac per pair, pairwise distances);
  per-gene diagnostics (n_samples, acceptance rate, mean logL, v_now_max, h,
  kT, delta_T); convergence flag (from `converged_2d`); planar fidelity
  (TW-weighted RMS z / d_bar, where d_bar = mean off-diagonal anchor distance);
  off-chart fraction (share of samples with any lambda_i < 0); GDOP summary
  (mean / p50 / p90); exploration ratio (std of radial displacement from
  centroid, normalized by d_bar). JSON output via `--json`.
- **`_gdop_vec`:** module-level helper computing GDOP for N query points via
  `np.einsum` for HtH construction and a direct 2x2 inverse formula. Returns
  `nan` for degenerate geometry; `isfinite` filter applied before percentiles.
- **Auto-dispatch adapter:** `_cmd_inspect` opens the HDF5, reads
  `field_type`, and forwards to `_cmd_inspect_surface` via
  `types.SimpleNamespace(surface=args.field, json=args.json)`. The `load_field`
  API is kept strict (raises on non-1D files); routing happens at the CLI layer.
- **Test fixture bugs fixed (collateral):** `DNA_FASTA_5TAX` had taxon E as
  all-T's (p ≈ 0.95 with every in-group taxon, triggering unintentional JC69
  saturation warnings in restriction tests). Redesigned to
  `CCCCCCCCCCAAAAAAAAGT` (max p = 0.55, well below the 0.75 threshold).
  `AA_FASTA_4TAX` had A = `LLLLLLLLLLQQQQQQQQQQ` and C = `QQQQQQQQQQLLLLLLLLLL`
  (p(A,C) = 1.0, comment claimed 0.5). Redesigned with clade-signal and
  private-site architecture so max inter-clade p = 0.35. Both fixes eliminate
  6 UserWarnings without touching `pytest.warns`.
- **`_patristic` depth bug fixed (collateral):** The helper in `test_nj.py`
  iterated nodes ascending (0 to n_nodes-1), but quarimo layout guarantees
  parent[i] > i always. Processing a child before its parent left
  `depth[parent] = 0` at computation time, so every node's depth equaled only
  its own edge length. Fixed by iterating `range(n_nodes-1, -1, -1)` (root
  first). The test had been passing for the wrong reason: with the buggy formula
  the patristic came out negative (−0.83), which is trivially less than the
  expected larger distance. On some NJ branch-length configurations the buggy
  formula produces a positive-but-wrong value, causing an intermittent failure.
- **Tests:** 14 new tests in `TestInspectSurface` (test_cli_surface.py), plus
  `test_inspect_handles_2d_file`. 710 total pass.

## D-034 - Wire GPU into 'hifuku surface' CLI (Step D4)

- **What:** three edits to `cli.py`: removed the early-exit guard that rejected
  `--device cuda`; added `device=args.device` to the `run_surface` call; updated
  the `--device` help text to remove "cuda not yet implemented".
  Replaced `test_device_cuda_exits` in `test_cli_surface.py` with
  `test_device_cuda_runs_end_to_end` (skipped when CUDA is not available).
- **Why:** D3 wired the GPU dispatch into `run_surface`; D4 is the single guard
  removal that exposes it at the CLI.  No new logic was needed.
- **Tests:** 789/789 pass.

## D-033 - GPU 2D metadynamics loop: kstep_kernel_2d and _run_surface_gpu (Step D3)

- **What:** `src/hifuku/gpu_surface.py` (new file) — `kstep_kernel_2d_dna` and
  `kstep_kernel_2d_aa` CUDA kernels; `_save_state_2d_device`, `_restore_state_2d_device`,
  `_barycentric_device` device helpers.  `src/hifuku/surface.py` — new
  `_precompute_triangle_arrays`, `_run_surface_gpu`, and `device='cpu'|'cuda'` dispatch
  in `run_surface`.
- **Kernel structure:** five phases identical to `kstep_kernel_dna` in `gpu_metadynamics.py`
  except Phases 1 and 5 handle three CBS distances and a 2D barycentric solve instead of
  a single 1D CV.  One CUDA block per chain; `_CUDA_BLOCK_SIZE` GPU threads per block for
  Felsenstein parallelism.
- **Barycentric solve:** trilateration linear system (`PLAN_2D_CV.md` Section 4.3)
  is precomputed on the CPU into `A_inv`, `Mbary_inv`, `rhs_off`, `P3` (total 12
  float64 scalars) and uploaded as small device arrays.  The GPU device function
  requires two dot products and no matrix allocations.  P1 = (0, 0) by anchor
  construction, simplifying `z = sqrt(max(0, s1^2 - |X|^2))`.
- **Deposit batching:** the GPU loop runs K steps per round with a read-only bias
  surface snapshot; M × K deposits are applied on the CPU in step-major order after
  each round, matching the `_run_surface_cpu` deposit ordering.
- **Nomenclature:** `_N_THREADS` from `constants.py` is imported as `_CUDA_BLOCK_SIZE`
  in `gpu_surface.py` and `surface.py` to distinguish GPU kernel threads from CPU
  threads in hybrid host/device files.
- **Out-of-plane residual:** `z = sqrt(max(0, -c))` is computed in `_barycentric_device`
  and recorded as `out_z`; it is a measure-only diagnostic per `PLAN_2D_CV.md` Section 4.11.
  No kernel code branches on `z`.
- **Tests:** 31 new tests in `tests/test_gpu_surface.py`: geometry parity
  (`TestPrecomputeTriangleArrays`, 7 tests), output shapes and dtypes
  (`TestRunSurfaceGPUShapes`, 11 tests), statistical validity
  (`TestRunSurfaceGPUNumerics`, 10 tests), dispatch guard
  (`TestRunSurfaceDispatch`, 3 tests).  789 total pass.

## D-032 - GPU kernel particle hash: numba-jitted builder (Step D2)

- **What:** `build_particle_hash` in `kernel_particle.py` now delegates the
  hash-insertion loop to `_fill_hash_table_jit`, a `@numba.jit(nopython=True)`
  function.  The numpy argsort step remains unchanged (already vectorized).
- **Why:** Python-level multiply-xor hash arithmetic raised `OverflowError` for
  negative cell indices (e.g. `np.uint32(-1)`), and even after masking with
  `& 0xFFFFFFFF` still boxed every scalar through Python objects.  In numba
  nopython mode `np.uint32(cx) * np.uint32(2654435761)` wraps as C uint32 with
  no boxing and no exceptions.
- **Cell key:** upgraded from `ix * 65536 + iy` to the perfect 64-bit bijection
  `(ix << 32) | (iy & 0xFFFFFFFF)`, eliminating the theoretical (0, 65536) vs
  (1, 0) collision for extreme cell indices.
- **GPU device function unchanged:** `_cell_hash_device` already used the
  correct `numba.uint32` arithmetic; `_fill_hash_table_jit` uses identical
  multiply-xor logic so CPU and GPU hash tables are consistent.
- **Tests:** 18/18 `TestKernelParticleGPU` pass; 758 total pass.

## D-035 - Offline analysis module: analysis2d (Step E2)

- **What:** new module `src/hifuku/analysis2d.py` with two public functions:
  `movie_frames(surface, n_grid)` and `final_free_energy(surface, n_grid, bandwidth)`.
- **movie_frames:** reconstructs a `KernelParticleSurface` from each stored
  `bias_round_positions` / `bias_round_weights` snapshot and evaluates
  F = -(gamma/(gamma-1)) * V on a fixed (n_grid, n_grid) grid.  Returns a
  masked array; cells with V == 0 (no kernel support) and cells outside the
  simplex (lambda1 + lambda2 > 1) are masked.  Frame count is n_rounds + 1.
- **final_free_energy:** uses `scipy.stats.gaussian_kde` with per-sample
  Tiwary-Parrinello weights w_j = exp(v_now_j / kT), not the SPH W kernel,
  so the two estimates are produced by independent methods.  Scott's rule is
  the default bandwidth; a singular-covariance fallback (h = 0.15) handles
  heavily-converged runs where TP weights concentrate on a small subset of
  samples, collapsing the weighted covariance matrix.
- **Grid constant:** `DEFAULT_MOVIE_N_GRID = 64` added to `constants.py`;
  both functions accept `n_grid` to override it.
- **No run-loop changes:** both functions read from a completed
  `LikelihoodSurface` and write nothing back; they are pure offline utilities.

## D-031 - Three-anchor GPU state: ChainTrees2D and fused B1/B2/B3 update (Step D1)

- **What:** `ChainTrees2D` dataclass and `init_chain_trees_2d` added to
  `chain_tree.py`; `update_nni_b3_device` added to `split_embedding.py`;
  four 2D device functions added to `chain_tree.py`: `nni_device_2d`,
  `branch_slide_device_2d`, `branch_scale_device_2d`, `spr_device_2d`.
- **Layout:** B1, B2, B3 are separate float32 device arrays (M,) for
  stride-1 coalesced access when all M chains update Bk in a single CUDA
  kernel round (PLAN_2D_CV.md Section 4.7).  A remains float64 and is
  anchor-independent; C1, C2, C3 are scalar float constants computed once
  at initialization.
- **Fused traversal:** `update_nni_b3_device` computes the split hash at
  the rearranged node once, then performs three binary-search lookups (one
  per anchor table), updating B1/B2/B3 and ref_len_by_node_k in a single
  pass.  `spr_device_2d` similarly iterates over all non-root nodes once,
  computing each split hash once and looking it up in all three anchor
  tables.
- **Felsenstein dominates:** at ~3300 patterns the Felsenstein cost per
  step dwarfs the O(3n) fused B-update cost; the factor-of-3 relative to
  the 1D path is free at any realistic tree size.
- **Tests:** 30 new tests in `tests/test_chain_tree_2d.py` covering
  initialization (C1/C2/C3 and B1/B2/B3 vs CPU oracle), NNI, slide, scale,
  and SPR for all four move types.  740 total pass.

## D-036 - Phase 8 record-keeping scaffolding (Step 0.1)

- **What:** created `CHANGELOG.md` (Keep a Changelog style, present-tense entries, an
  `Unreleased` section) at the repo root, and appended a "Phase 8 (cartographic
  redesign) progress" ledger to `CHECKPOINT.md` in the `PLAN_CARTOGRAPHY.md` Section 2
  format (all 22 step IDs, `current step: 0.2` after this step closes).
- **Why:** Phase 8 uses the same wayfinding discipline as Phase 7. The durable records
  (ledger for position, `DECISIONS.md` for rationale, `CHANGELOG.md` for change history)
  must exist before any code step so cold-start resume works from step 0.2 onward.
- **Versioning:** the latest git tag is `v0.12.0` (the package's `0.12.1.dev0` is the
  hatch-vcs dev version, commits ahead of that tag, not a tag). Per the plan, each task
  bumps the patch and each phase the minor, computed from `git describe --tags
  --abbrev=0`; this step tags `v0.12.1`.
- **Tests:** no code changed; full suite green as a baseline (see commit).

## D-037 - Phase 8 citations resolved (Step 0.2)

- **What:** Step 0.2 adds twelve prior-art keys to `build_refs.sh`. They resolve in
  `references/refs.bib`. Six keys support the coding steps: `berger1989amr`,
  `vacondio2013splitmerge`, `shepard1968`, `wales1997basinhopping`, `wang2001wanglandau`,
  and `viswanathan1999levy`. Six keys support the documentation:
  `marinari1992tempering`, `berg1992multicanonical`, `shahriari2016bayesopt`,
  `lourenco2003ils`, `huang2011movingmesh`, and `mouret2015mapelites`.
- **Why:** Phase 8 cites these methods. The plan needs every citation to resolve before a
  coding step that names it starts.
- **Notes:** `mouret2015mapelites` is an arXiv paper. Crossref does not serve its DOI, so
  `build_refs.sh` writes a manual entry for it. The source PDFs are in
  `docs/theory/literature/` and stay local, per `.gitignore`.
- **Tests:** no code changed. The suite stays green at 848.

## D-038 - Phase 8 constants and naming glossary (Step 0.3)

- **What:** Step 0.3 adds the Phase 8 engine constants to `constants.py` with docstrings.
  The migration group is BIAS_MONITOR_CURVATURE_WEIGHT, BIAS_DEADBAND_QUANTILE,
  BIAS_MIGRATION_INTERVAL, and BIAS_MIGRATION_COOLDOWN.  The reserve group is
  BIAS_RESERVE_TARGET.  The interest-state group is INTEREST_N_ELEVATION_BANDS,
  INTEREST_STAGNATION_PATIENCE, INTEREST_LEVY_ALPHA, INTEREST_CONTOUR_FRAC, and
  INTEREST_LOWZ_WEIGHT.  The interest-state values are provisional, and Phase C refines
  them.
- **Retirement:** BIAS_DEAD_WEIGHT_FRAC carries a comment that marks it for removal.  The
  field-preserving migration replaces dormant-particle redistribution.  The constant
  stays until Phase B or F deletes its surface.py caller.
- **Glossary:** docs/naming.md gives the biologist-first vocabulary and two notes for
  readers from another field.  mkdocs.yml adds the page to the nav.
- **Writing discipline:** CLAUDE.md and the plan now require plain technical prose in
  documentation, docstrings, and comments.  The plan keeps its cartographic metaphors as
  internal aids and requires disciplined output.
- **Tests:** tests/test_phase8_constants.py checks presence and range.  851 pass.

## D-039 - Elevation from measured log-likelihood (Step A1)

- **What:** analysis2d.elevation_map renders map elevation from the per-sample
  log-likelihood.  For each grid cell it takes a quantile of the log-likelihood over the
  samples in that cell (scipy.stats.binned_statistic_2d).  The function reads only
  lambda1, lambda2, logL, and h, so the elevation does not depend on delta_T or the bias.
- **Parameters:** quantile (default DEFAULT_ELEVATION_QUANTILE = 0.9; 1.0 gives the strict
  cell maximum), datum (an offset the caller subtracts, for example surface.logL.max()),
  threshold (masks low cells), and extent (grid bounds; the default comes from the sample
  positions).
- **Constant:** constants.py gains DEFAULT_ELEVATION_QUANTILE = 0.9.
- **Tests:** tests/test_analysis2d_elevation.py checks the per-cell quantile, independence
  from delta_T, empty-cell masking, the threshold, and the datum offset.  857 pass.

## D-040 - Two-component z fidelity (Step A2)

- **What:** analysis2d.z_fidelity_map returns a per-cell aliasing indicator.  Within each
  chart cell it splits the variance of the residual z into two parts.  The within-walker
  part is genuine out-of-plane roughness.  The between-walker part is aliasing, several
  smooth sheets at one chart point.  The indicator is between_var / total_var in [0, 1].
  It reads only lambda1, lambda2, z_residual, chain_id, n_chains, and h, so it is a
  measure-only diagnostic.
- **Method:** the exact law-of-total-variance split, grouped by (cell, walker) with
  numpy.bincount.  The within-walker term is the pooled within-walker variance, not the
  increment form.  Section 4.3 flags the increment form as a later refinement.
- **Verification:** docs/theory/algebra/zfidelity-variance-decomposition.py confirms with
  SymPy that within + between = total and that the bincount between-var form matches.
- **Tests:** tests/test_analysis2d_zfidelity.py covers stacked sheets (aliasing near 1), a
  single rough sheet (near 0), flat-z and sparse masking, and the unit interval.  862 pass.

## D-041 - Rename bias-derived diagnostics (Step A3)

- **What:** analysis2d renames the bias-derived renderers and drops the free-energy
  language.  movie_frames is now bias_frames, movie_frames_from_cache is
  bias_frames_from_cache, and final_free_energy is reweighted_coverage.  The computations
  are unchanged.  The docstrings describe the outputs as exploration diagnostics, not a
  free energy.  The module docstring points to docs/naming.md.
- **Callers:** tests/test_analysis2d.py, the demo notebook, and one constants.py comment
  follow the rename.  The 1D free_energy references in cli.py stay untouched (frozen path).
- **Notebook:** it now plots elevation_map as the map and labels the bias renders as
  diagnostics.  It compiles.  A headless run needs the GPU and the demo data.
- **Detour:** a stale non-editable hifuku copy sat in site-packages, so a plain
  import hifuku loaded old code.  pip install -e . restored the editable link to src.
  pytest was already correct (pythonpath = src).
- **Tests:** 862 pass.

## D-042 - Deposit as scatter onto fixed particles (Step B1)

- **What:** KernelParticleSurface.deposit now scatters its weight onto the in-range
  particles by kernel proximity, Delta w_p = weight * phi_p / sum_q phi_q.  The total
  weight rises by exactly the deposit magnitude, and no particle moves.  If no particle is
  in range, all the weight goes to the nearest one.  Step B4 replaces this with the
  reserve queue.
- **Removed:** the reclaim-and-insert path (relocate the flattest particle and overwrite
  its weight).  The laplacian method stays for the Step B3 migration monitor.
- **Conservation:** total weight is the exact invariant.  The field basis phi has
  phi(0) = 1 and integrates to 7*pi*h^2/40.  So integral V grows in proportion to the
  deposited weight, not equal to it.
- **Verification:** docs/theory/algebra/monaghan1992sph-kernel-integral.py confirms with
  SymPy that integral phi = 7*pi*h^2/40.
- **Tests:** scatter tests replace the reclaim-specific kernel_particle tests
  (total-weight conservation, positions unchanged, closest share, void fallback, and a
  hypothesis property).  The GPU deposit kernel is unchanged and is ported in Phase E.
  863 pass.

## D-043 - Migration monitor and conservative split/merge (Step B2)

- **What:** KernelParticleSurface gains the migration monitor and the two conservative
  operations that a later step orchestrates.  gradient(i) is the exact analytic field
  gradient.  monitor(i) = |gradient| + BIAS_MONITOR_CURVATURE_WEIGHT * |laplacian|.
  merge(a, b) combines two particles into slot a at the weighted centroid and frees slot
  b.  split(a, free, direction) makes two half-weight children at the parent position plus
  or minus BIAS_SPLIT_OFFSET_FRAC * h.  Merge and split preserve total weight and
  sum(w_j c_j) exactly.
- **Field conservation:** the kernel first moment is zero and its integral is constant, so
  merge preserves integral V and integral x V exactly.  The residual is only in the second
  moment.
- **Constant:** BIAS_SPLIT_OFFSET_FRAC = 0.25.
- **Verification:** docs/theory/algebra/vacondio2013splitmerge-moment-conservation.py
  confirms with SymPy that the kernel first moment is zero, computes the second moment
  (31*pi*h^4/1120), and checks the particle-level conservation.
- **Naming:** the CLAUDE.md and plan rules now allow phase and step labels as temporary
  wayfinding, with Step F1 scrubbing them before the final tag.
- **Tests:** the gradient matches a finite difference.  The monitor is zero for an
  isolated particle and positive at a feature.  Merge and split conserve mass and center
  of mass (hypothesis).  Merging coincident particles preserves the field exactly.
  871 pass.

## D-044 - Field-preserving migration phase (Step B3)

- **What:** KernelParticleSurface.migrate runs one field-preserving migration phase.  It
  moves particles into the region of most severe resolution deficit.  The deficit of a
  particle is monitor(p) / (1 + crowd), where crowd is the number of other particles
  within h.  Each move reclaims the lowest-deficit particle (merged into a neighbor) and
  splits the highest-deficit particle into the freed slot.  Total weight and center of mass
  are preserved.  When the worst deficit is below BIAS_MIGRATION_DEFICIT_RATIO times the
  mean deficit, the phase is a no-op.  A per-particle cooldown stops immediate re-moves.
- **Why deficit, not raw monitor:** migration is field-preserving, so the monitor never
  changes.  A pure "insert at highest monitor" rule would pile every particle onto the
  single highest-monitor point.  Balancing the monitor against local density gives density
  proportional to the monitor and a natural stopping point.  Section 4.7 is updated.
- **Schedule:** _run_surface_cpu calls migrate() every BIAS_MIGRATION_INTERVAL rounds.
- **Constant:** BIAS_MIGRATION_DEFICIT_RATIO = 3.0.  BIAS_DEADBAND_QUANTILE is superseded
  and marked for removal in Step F1.
- **Tests:** migrate is a no-op on a flat state.  It conserves total weight and center of
  mass.  It moves a particle into a constructed feature and sets the cooldown.  A six-round
  run exercises the schedule.  878 pass.

## D-045 - Reserve-queue void handling (Step B4)

- **What:** KernelParticleSurface holds a reserve of free slots (weight 0, kept out of the
  spatial hash) so a void deposit can place a particle at the deposit point.  deposit()
  yanks a reserve slot and places it at the void location, so the field appears there.  If
  the reserve is empty, it falls back to the nearest active particle.  migrate() refills
  the reserve toward q_target by reclaiming the flattest active particles (merged into
  neighbors), which conserves total weight.
- **CPU vs GPU:** the CPU reference uses a free-list (a set of slot indices).  The Phase E
  GPU port uses the atomic bump-pointer on [0, A) and [A, N).  The semantics match.
- **Free slots out of the hash:** every hash-based computation (evaluate, gradient,
  laplacian, monitor, crowd) ignores free slots automatically.  _deficits and migrate also
  exclude them from selection.
- **q_target = min(BIAS_RESERVE_TARGET, N // 4).**  reserve_size is the back-pressure gauge.
- **Tests:** a void deposit with a reserve creates a particle at the deposit point and
  grows total weight by exactly the deposit.  An empty reserve falls back to the nearest.
  Migration refills the reserve to q_target.  Total weight is conserved across a deposit
  and migration cycle.  882 pass.

## D-046 - Adaptive elevation bands and interest state (Step C1)

- **What:** `interest.py` adds `ElevationBands` (gene-level) and `InterestState` (per-walker).
  `ElevationBands` sets equal-occupancy band edges from quantiles of the current walker
  log-likelihoods, so each band holds an equal number of walkers and the outer bands stay
  open. The band count and the banding coefficient grow with the ratio of the whole-run
  log-likelihood spread to the median per-walker spread. The coefficient caps below 1. A warm
  start seeds the whole-run spread from probe trees. `InterestState` tracks the local
  log-likelihood gradient (an EMA of |delta logL| / sigma), a stagnation counter, `z`, and a
  recent-log-likelihood window.
- **Why quantile bands:** a new best tree extends the top band, so there is no
  boundary-shifting event to disturb exploration. A lone wasteland tree only lands in the
  bottom band, so the bands resist outliers.
- **Why the variance ratio:** it measures resolvable elevation structure. A cold start gives
  a ratio near one and few bands. As walkers spread, the ratio grows and bands appear.
- **For C2:** the controller reads the soft signal (`elevation_quantile`, `band`) and scales
  the band steering by `coefficient`, never a hard boundary. The band bias targets mode
  allocation, not band occupancy.
- **Constants:** `INTEREST_N_BANDS_MIN=2`, `INTEREST_N_BANDS_MAX=8`, `INTEREST_BAND_RAMP_CAP=0.7`,
  `INTEREST_STD_WINDOW=50`, `INTEREST_GRADIENT_EMA=0.3`, `INTEREST_BAND_RECOMPUTE_INTERVAL=1`.
  `INTEREST_N_ELEVATION_BANDS` is superseded and marked for F1 removal.
- **Tests:** 895 pass (12 interest tests, 1 constant test).

## D-047 - Mode controller and acceptance (Step C2)

- **What:** `modes.py` adds the four move modes and wires them into `_run_surface_cpu`.
  `select_mode` maps a walker interest state to a mode. A stagnation count forces Teleport.
  Otherwise the elevation quantile picks Basin, Ramble, or Extremum, softened by the band
  coefficient, so a cold run explores freely in Basin. `propose` supplies the per-mode
  proposal (scale and topology mix). `log_alpha` supplies the per-mode acceptance.
- **Acceptance rules:** Basin adds a mild low-`z` term to biased MH. Ramble tempers the
  log-likelihood term by `MODE_RAMBLE_BETA`, so it spreads across elevation. Extremum uses
  plain biased MH. Teleport accepts unconditionally.
- **Non-reversibility:** the walkers are a coverage process, so these rules need no detailed
  balance (Section 4.9). There is no integral or balance condition to verify, so no SymPy.
- **Teleport:** a chain of `MODE_TELEPORT_MOVES` SPR moves. Phase C3 replaces it with the
  heavy-tailed jump.
- **Loop wiring:** one shared `ElevationBands` (warm-started from probe log-likelihoods
  through the new `warm_logL` argument) and one `InterestState` per chain. `update_global`
  runs each step. `recompute` and the per-walker scale refresh run every
  `INTEREST_BAND_RECOMPUTE_INTERVAL` rounds. The deposit and migration machinery is unchanged.
- **GPU parity:** the mode logic stays scalar for the Phase E port.
- **Constants:** `MODE_RAMBLE_BETA`, `MODE_BASIN_STEP_SCALE`, `MODE_EXTREMUM_STEP_SCALE`, the
  per-mode topology probabilities, `MODE_TOPO_SPR_FRAC`, `MODE_BRANCH_SLIDE_FRAC`, the
  quantile thresholds, `MODE_TELEPORT_MOVES`, `INTEREST_SIGMA_FLOOR`.
- **Tests:** 909 pass (13 mode tests, 1 warm-start surface test).

## D-048 - Heavy-tailed Levy jump and coverage (Step C3)

- **What:** `moves.py` adds `levy_jump_move`, a heavy-tailed teleport that applies a
  Levy-distributed number of SPR moves. The jump length follows P(l) ~ l^(-mu) for l >= 1
  (viswanathan1999levy). `_levy_length` draws it by inverse transform, l = V^(-1/(mu-1)),
  and returns round(l) capped at `INTEREST_LEVY_MAX_MOVES`. The mode controller teleport
  now calls this jump. The C2 scramble is removed.
- **Coverage:** most jumps are short, and rare long jumps reach distant topologies. This
  gives ergodic coverage and reconnaissance of low-likelihood wastelands. SPR moves connect
  all topologies, so a scale-free jump count reaches any topology.
- **Convention:** `INTEREST_LEVY_ALPHA` is renamed `INTEREST_LEVY_MU` and set to 2.0. The
  constant denotes the flight exponent mu of P(l) ~ l^(-mu), not the Levy-stable stability
  index alpha. The two relate by mu = 1 + alpha. 2.0 is the sparse-target optimum in
  viswanathan1999levy. `MODE_TELEPORT_MOVES` is superseded and marked for F1 removal.
- **SymPy:** `docs/theory/algebra/viswanathan1999levy-flight-length.py` confirms the pdf
  normalizes, the CDF, the inverse-transform sampler, and the tail exponent. The empirical
  survival slope for mu = 2 is -1.00.
- **Tests:** 917 pass. The jump length is heavy-tailed and reaches the cap. A jump changes
  topology. Repeated jumps cover many topologies. Repeated jumps from a near-optimal anchor
  reach a lower-likelihood wasteland within 20 jumps.

## D-049 - Map-fidelity convergence gate (Step D1)

- **What:** `convergence2d` is rewritten as a sort-free, reliability-weighted map-fidelity
  gate.  `ConvergenceMonitor` keeps per-round per-cell sample counts and log-likelihood sums
  on a fixed coarse grid.  `check` compares the last two trailing windows: a count-weighted
  Pearson of the per-cell mean log-likelihood (interior) and a weighted Jaccard of the
  per-cell counts (footprint).  The run converges when both pass their thresholds.
  `map_fidelity` replays the monitor on a stored surface.
- **In-loop auto-halt:** `_run_surface_cpu` checks after each round, then re-balances the
  bias grid and adjusts the interest state.  On convergence it halts and truncates the output,
  unless `force_full_run` runs the full `n_rounds` for benchmarking.  The surface stores
  `interior_trace`, `footprint_trace`, `converged`, and `halt_round`.
- **Outlier handling by weighting, not a threshold:** each cell is weighted by its sample
  count, so a single-hit wasteland cell contributes almost nothing without a hard cutoff.
- **The render waterline is display-only.**  No convergence decision derives from it.  The
  gate focuses on the settled region through coverage density (the weights), not an elevation
  threshold.
- **Removed:** `converged_2d` (the dF gate), `convergence_stats_2d`, and the
  rounds-to-converge estimate.  The cache builder, `cli.py`, and save/load use the new trace
  and attrs.  HDF5 schema is v8.  `GATE_DF_THRESH` stays for the 1D `convergence.py` and
  `gpu_metadynamics.py`.
- **No SymPy:** the gate uses standard statistics.  `weighted_pearson` is unit-tested against
  scipy `pearsonr` at uniform weights.
- **Constants:** `GATE_INTERIOR_PEARSON`, `GATE_FOOTPRINT_IOU`, `GATE_WINDOW_ROUNDS`,
  `GATE_N_GRID`, `GATE_GRID_MARGIN`.
- **Tests:** 911 pass.

## D-050 - GPU deposit scatter and host migration (Step E1)

- **What:** the GPU deposit is a normalized two-pass scatter matching the CPU
  `KernelParticleSurface.deposit`.  `_deposit_norm_2d` computes each deposit's phi-sum over
  particles and its nearest particle.  `deposit_scatter_2d` gathers each particle's normalized
  share, `Delta w_p = w_d * phi_p / norm_d`, so the added weight sums to exactly `w_d`.  A void
  deposit adds `w_d` to the nearest particle.  Particles do not move.
- **Migration on the host:** `_run_surface_gpu` migrates on the periodic schedule with the host
  `KernelParticleSurface` (`migrate(refill=False)`).  The host owns positions and the migration
  state; weights sync device to host before migration and positions and weights sync back after.
  The old dead-particle relocation is removed.
- **refill flag:** `migrate(refill=False)` skips the reserve refill, so no free slots are
  created.  The device has no reserve until E2, so the deposit stays consistent with the host.
- **Parity:** GPU deposit weights match a CPU deposit loop within float32 tolerance, total
  weight is conserved, void deposits go to nearest, and positions are unchanged.  compute-
  sanitizer memcheck and racecheck are clean on the two kernels.
- **Per-deposit weight:** `w_scale = w * ramp` (the `/K` aggregation is dropped), so each of the
  M*K events has the CPU per-step weight `w * exp(-v_now / delta_T)`.
- **Tests:** 915 pass.

## D-051 - GPU reserve queue with atomic bump-pointer (Step E2)

- **What:** the GPU deposit handles a void by yanking a reserve particle.  Active particles
  occupy [0, A) and the reserve [A, N), with A a single device counter.  `_deposit_norm_yank_2d`
  computes each deposit's phi-sum and nearest over the active range; for a void (norm == 0) it
  bumps A with one `cuda.atomic.add`, places the yanked slot at the deposit point, and records
  `dep_target`.  If the reserve is exhausted the void falls back to the nearest active particle.
  `deposit_scatter_2d` gives normal deposits their normalized share over active particles and
  gives each void its `w_d` to the single `dep_target` slot.
- **Order-independence gives a bump-pointer, not a free list:** reserve particles are
  interchangeable, so a single atomic counter is a lock-free allocator.  Concurrent yanks each
  get a distinct slot and order does not matter.  This removes the free-list array, the ordered
  stack, and the sentinel positions of the first plan.  The norm read touches [0, A_start) and
  the yank write touches [A_start, N), so the merged kernel is race-free with no barrier.
- **Host reconciliation only on migration rounds:** the loop rebuilds a surface from the active
  particles, marks the reserve free, runs `migrate(refill=True)` to replenish the reserve,
  repacks the active particles into [0, A'), and uploads.  The counter over-increments on an
  exhausted reserve and is clamped and reset at the next round start.
- **Conservation:** total added weight is exactly `sum_d w_d` whether a deposit scatters or
  yanks.
- **compute-sanitizer:** memcheck and racecheck clean under 256 concurrent void yanks and
  reserve exhaustion.
- **Tests:** 917 pass.

## D-052 - GPU interest-state kernel: bands, state, modes (Step E3a)

- **What:** the GPU walker uses the interest-state mode controller.  Device functions in
  `gpu_surface.py` (shared by the DNA and AA kstep kernels) mirror the CPU: `_band_of_device`,
  `_elevation_quantile_device`, `_select_mode_device`, `_mode_log_alpha_device`,
  `_update_interest_device`, `_mode_thresholds_device`.  Thread 0 selects the mode from the
  walker's stagnation and elevation quantile (softened by the band coefficient), dispatches
  the move with the mode's topology mix and scale multiplier, accepts with the mode log_alpha,
  and updates the per-walker gradient, stagnation, and prev-logL.
- **Bands on the host.** A host `ElevationBands` is recomputed each round from the round's
  `out_logL` (update_global over all samples; per-walker local_std from the round's K values;
  walker positions the last step).  Its edges, sorted logL, coefficient, and sigma upload for
  the next round.  No band computation on the device.
- **Simplifications for E3a.** No device ring buffer (local_std comes from the round's
  out_logL).  Band and elevation quantile recompute at select time from the current logL.  The
  only device state per walker is gradient, stagnation, prev_logL, has_prev.
- **Neutral mode for the probe.** A device-only `_MODE_NEUTRAL` reproduces the fixed move
  schedule and plain biased MH.  The probe passes force_mode = NEUTRAL so its statistics stay
  comparable to the CPU probe; the main loop passes force_mode = -1.  The interest state resets
  after the probe.
- **Teleport placeholder.** Teleport routes through the SPR branch with unconditional
  acceptance.  The heavy-tailed Levy jump is Step E3b.
- **Tests.** The device functions match the CPU on controlled inputs; the device mode occupancy
  is sane; the GPU surface runs to completion with the interest kernel.  922 pass.  No new SymPy.

## D-053 - GPU Levy teleport and statistical parity (Step E3b)

- **What:** the placeholder teleport is replaced by the device Levy jump.  `_levy_length_device`
  draws `round(u^(-1/(mu-1)))` capped at `INTEREST_LEVY_MAX_MOVES`, matching the CPU
  `moves._levy_length`.  The teleport branch in both kstep kernels applies that many SPR moves,
  then recomputes all branch transition matrices once via `_recompute_all_pmats_device`.
  Teleport is accepted unconditionally.
- **AA kernel fix:** the E3a mode-dispatch threshold edits had matched only the DNA kernel (the
  AA kernel's move-dispatch comments differed), so the AA path was half-wired.  This step brings
  the AA kstep dispatch in line with the DNA one (mode thresholds, teleport branch), so both
  kernels use the interest-state modes.
- **compute-sanitizer:** memcheck is clean on a full GPU run with modes and teleport.
- **Tests:** `_levy_length_device` is heavy-tailed and matches the CPU formula within the
  rounding boundary; a GPU run and a CPU run on the demo reach comparable chart coverage.  The
  mode-selection and acceptance parity is established by the E3a device-function tests.  924 pass.
- **No new SymPy** (the Levy sampler was verified in Step C3).

## D-054 - Full-loop GPU/CPU parity gate (Step E4)

- **What:** an end-to-end parity harness runs the GPU and CPU surface on the same demo gene
  with matched parameters and compares the map features.  The elevation is a landscape
  property, not a sampler property, so the maps agree statistically even though the
  trajectories differ (float32 vs float64, independent RNG).
- **Checks:** the summit (max logL) agrees within a fraction of the logL range; the
  map-fidelity convergence verdict, computed offline from both stored surfaces, agrees; the
  per-cell elevation topography (max logL over co-sampled cells) agrees by Spearman rank; the
  mean out-of-plane residual agrees; and chart coverage is comparable (Step E3b).
- **compute-sanitizer:** memcheck and racecheck are clean on a full `run_surface(device="cuda")`
  over the demo, exercising the probe, modes, teleport, deposit, reserve yank, and migration.
- **GPU auto-halt deferred.** The GPU path has no in-loop convergence monitor, so the verdict
  is computed offline from the stored surface.  Wiring the in-loop monitor and auto-halt into
  the GPU loop is deferred to Phase F.
- **Tests:** 928 pass.  No new SymPy.

## D-055 - Retire superseded code and scrub scaffolding names (Step F1)

- **Deleted retired constants:** `BIAS_DEADBAND_QUANTILE` and `BIAS_DEAD_WEIGHT_FRAC` (the old
  dormant-particle redistribution), `INTEREST_N_ELEVATION_BANDS` (superseded by the adaptive
  band count), and `MODE_TELEPORT_MOVES` (superseded by the Levy jump), with their docstrings
  and the now-unused `gpu_surface` import.
- **Scrubbed construction-scaffolding labels** from code, comments, and docstrings: the
  "Phase 8" and "Phase 7" section and docstring headers in `constants.py`, the "Step A2/A3" and
  "Phase 7" references in `anchor_triangle.py`, the step IDs in `surface.py` and the test
  docstrings, and the "for Phase 1" warmup wording.  The kernel "Phase 1-5" comments stay: they
  name the kernel's five runtime execution stages, not a construction phase.
- **Renamed files:** `tests/test_phase8_constants.py` to `tests/test_engine_constants.py` and
  `tests/test_smoke_e1.py` to `tests/test_smoke_realdata.py`.
- **Scope:** the 1D metadynamics system's internal structure is unchanged; F1 touched only the
  overlapping retired constants.  The deferred GPU in-loop auto-halt is a later Phase F item.
- **Tests:** 928 pass.  No reference to any deleted constant or scaffolding label remains in
  `src/` (except the algorithmic kernel phases).

## D-056 - Real-data smoke and map sanity (Step F2)

- **What:** a map-sanity smoke on a committed synthetic dataset and on the real Phylome205
  surfaces.  `scripts/generate_test_dataset.py` reproduces the 2D demo notebook's generation at a
  smaller scale (8 taxa, 250 sites, three genes at 0/2/4 NNI moves, JC69 through IQ-TREE AliSim)
  and writes `datasets/synthetic_2d/`.  The dataset is committed, so the test suite loads it
  without regeneration and without an IQ-TREE dependency.
- **Checks (shared, applied to synthetic and real):** `elevation_map` tracks `logL` (finite,
  within the `logL` range, top near the summit).  The shoreline splits sampled cells into land
  and sea at a display waterline.  `z_fidelity_map` values lie in [0, 1].  `map_fidelity`
  computed offline agrees with the surface's in-loop `converged` flag.
- **The render waterline is display-only:** the coastline check uses a display threshold, not a
  convergence input.
- **Tests:** `test_map_sanity.py` (synthetic, always runs) plus `TestRealMapSanity` in
  `test_smoke_realdata.py` (skips when Phylome205 is absent).  937 pass.
- **No src changes; no new SymPy.**

## D-057 - Documentation reframe, HDF5 schema note, and literature audit (Step F3)

- **What:** the method documentation states the cartographic frame directly.  The elevation is
  the measured alignment log-likelihood.  The metadynamics bias is coverage, not the map.
  `docs/index.md` and `docs/theory/index.md` carry this framing.  The theory overview removes
  the "posterior" and free-energy-estimator language from Sections 4 to 8 and adds Sections 9
  to 13: the two-dimensional chart, the elevation from the log-likelihood, the adaptive
  coverage mesh, interest-state exploration, and map-fidelity convergence.
- **Schema note:** `docs/theory/2d_cv.md` is renamed `docs/theory/hdf5_schema.md` and rewritten
  as the HDF5 surface schema (v8) reference, with mkdocstrings links to `save_surface` and
  `load_surface`.  The stale schema-v7 labels in `surface.py`, `cli.py`, and the smoke test are
  corrected to v8, and `_provenance_v7` is renamed `_provenance`.
- **API pages:** eight pages document the 2D modules (`surface`, `anchor_triangle`, `nj`,
  `kernel_particle`, `interest`, `modes`, `convergence2d`, `analysis2d`), added to the
  navigation.  This resolves the mkdocstrings cross-references and brings the API reference to
  the 2D design.
- **Audit fixes:** the mini-reviews describe what Hifuku does.  The false ModelFinder and
  IQ-TREE claims are removed.  AliSim is attributed to the distributed test tooling.  The
  DendroPy and PhylomeDB uses are corrected.  `kuhner1994.md` states the branch score as the
  tree-distance metric behind the 2D chart, not as a one-dimensional collective variable.
- **Reasoning steps:** five mini-reviews link an executable SymPy derivation.  Three use the
  existing scripts (kernel integral, moment conservation, Levy flight length).  Two scripts are
  new: `parkinson1996gdop-dilution.py` (the GDOP trace identity and the centroid value
  2/sqrt(3)) and `duchon1977-wahba1990-thin-plate.py` (rotation invariance of the bending
  seminorm and the biharmonic thin-plate kernel).
- **Flagged for later:** three mini-reviews may warrant new SymPy scripts and are left for
  case-by-case review (`berger1989amr`/`huang2011movingmesh` equidistribution;
  `wendland1995rbf` positive-definiteness; `marinari1992tempering`/`wang2001wanglandau`
  acceptance flattening).
- **Code fix:** the `gdop` docstring value at the equilateral centroid is corrected from 0.58
  to 2/sqrt(3) ~= 1.155, verified by the new script and by running the function.
- **Tests:** 937 pass.  Two new SymPy scripts; all six algebra scripts green.  `mkdocs build`
  is clean.

## D-058 - GPU in-loop map-fidelity gate and auto-halt

- **What:** `_run_surface_gpu` runs the map-fidelity monitor in the round loop and auto-halts,
  matching `_run_surface_cpu`.  This clears the deferred Phase F item.  The GPU path previously
  ran all rounds and left the convergence fields at their defaults, so the verdict was computed
  offline.
- **How:** the loop flattens each round's samples right after the device download, then calls
  `ConvergenceMonitor.add_round` and `check` on the host.  `ConvergenceMonitor` is host-side
  numpy that needs only the round's `lam1`, `lam2`, and `logL`, which the loop already
  downloads.  When the gate reports convergence and `force_full_run` is off, the loop records
  `halt_round`, sizes the snapshots and sample arrays to the rounds that ran, and breaks before
  the migration and band-recompute, in the same order as the CPU path.
- **Dispatch:** `run_surface` now passes `force_full_run` to the GPU path.  `metric` stays
  CPU-only.
- **No device code changed.**  The reorder moves only host-side downloads and adds a host-side
  monitor; the kstep and deposit kernels are untouched.  `compute-sanitizer` memcheck is clean
  on the auto-halt tests.
- **Tests:** 940 pass (three new GPU tests: auto-halt truncation, `force_full_run` disables the
  halt, and the traces fill on a non-converging run).  No new SymPy.

## D-059 - Phase 8 final gate and release (Step F4)

- **What:** the cartographic redesign closes.  The map elevation is the measured alignment
  log-likelihood.  The metadynamics bias is an exploration diagnostic, never the elevation.
  The 1D field path remains for the conceptual example; the 2D surface path is the product.
- **Gate results:** the full suite is 940 pass with no skips (CUDA is available, so the GPU
  tests run).  `mkdocs build` is clean.  `compute-sanitizer` is clean on both GPU test files:
  memcheck reports 0 errors and racecheck reports 0 hazards on `test_gpu_surface.py` and
  `test_gpu_metadynamics.py`.
- **Release:** the `CHANGELOG.md` Phase 8 section is finalized under version 0.19.0.  The tag is
  a minor bump from v0.18.4, computed from `git describe`, on the green suite.
- **No src or test changes in this step.**  F4 is the gate and the release.

## D-060 - Elite-archive survey, CPU reference (MAP-Elites Phase 0)

- **What:** a CPU MAP-Elites survey (`archive.py`).  The archive maps each niche of the
  barycentric chart to the best tree found there.  The loop selects a random occupied niche,
  varies its elite with one tree move, evaluates the offspring, and stores it when the niche is
  empty or the offspring is better.  Fitness is the alignment log-likelihood.  There is no bias,
  no temperature, and no acceptance ratio.  This is built alongside the metadynamics engine;
  `run_surface` is untouched.  Plan: `PLAN_MAP_ELITES.md`.
- **Reuse:** the barycentric CV (`anchor_triangle`), the CPU Felsenstein (`pruning`), and the
  tree moves (`moves`).  New constants `ARCHIVE_N_GRID`, `ARCHIVE_LO`, `ARCHIVE_HI`,
  `ARCHIVE_N_ITERS`.  The variation operator reuses the `P_MOVE_*` schedule.
- **Gate amended.**  The correlation with the v0.19.0 `elevation_map` was dropped as a gate.
  That reference does not self-correlate on an aliased chart, so it cannot certify a better map
  (it scored about 0.2).  The gate is now internal: the elite surface is spatially coherent
  (lag-1 autocorrelation about 0.7), reproducible across seeds (Pearson about 0.8 on the
  synthetic fixture), and the seed disagreement tracks the out-of-plane residual `z` (Pearson
  about 0.65).  The last point confirms `z` as an error channel: the map is reliable where the
  2D chart is faithful (low `z`) and noisy where it is lossy (high `z`).  The best elite matches
  or beats the metadynamics peak.
- **Tests:** `test_archive.py`, 13 tests: archive fill, monotone coverage, the elite ratchet,
  stored-tree consistency, and the three reliability checks.  953 pass.  No new SymPy.
- **Not tagged.**  Intermediate steps on the throwaway experiment branch are committed but not
  tagged, to keep the tag namespace clean.  The minor tag lands at the release or on merge.

## D-061 - Archive auto-halt on discovery saturation (MAP-Elites Phase A)

- **What:** `run_archive` runs in batches and auto-halts on discovery saturation.  The halt
  reads two trailing-window rates: the coverage rate (new niches per batch) and the precision
  rate (elite gain per batch as a fraction of the elite range).  It stops when both fall below
  their thresholds.  A `force_full_run` override runs the full budget.  New constants
  `ARCHIVE_BATCH`, `ARCHIVE_GATE_WINDOW`, `ARCHIVE_COVERAGE_EPS`, `ARCHIVE_PRECISION_EPS`.  On
  the synthetic gene the survey halts near 29k variations.
- **Why these signals:** prototyping showed coverage saturates crisply (new niches fall to zero
  within a few batches), but the elite gain has a persistent within-niche-refinement tail that
  never reaches zero.  So coverage is the crisp gate and precision uses a loose threshold on the
  gain relative to the elite range, which is the effort-per-landscape normalization: a wider or
  rougher landscape keeps gaining longer and runs longer.
- **Fringe tolerated, not excluded.**  A `z`-core filter was tested and did not clean the tail,
  because the tail is within-niche refinement everywhere, not the high-`z` fringe.  The trailing
  window absorbs the sporadic late discoveries.  A formal reachable-set or `z`-core rule and the
  hierarchical coarse-to-fine refinement are deferred to A2.
- **No new SymPy.**  The estimators are counts and finite differences, not algebra.
- **Tests:** `test_archive.py` gains five convergence tests: the survey auto-halts before the
  budget, the halt rates sit below their thresholds, the windowed deficits decline,
  `force_full_run` disables the halt, and a short budget reports not-converged.  958 pass.

## D-062 - Shepard render of the elite archive (MAP-Elites Phase C, single gene)

- **What:** `archive_render.py` paints the elite archive into a raster by Shepard
  inverse-distance interpolation.  Each elite sits at its niche center with its elite logL; a
  pixel value is the compact-support weighted average of the nearby elites.  A pixel with no
  elite within the support radius is blank, so the render frame may extend past the sampled
  region.  The out-of-plane residual `z` enters as a fidelity weight, `exp(-z / z_scale)`, that
  down-weights elites where the 2D chart is lossy.  The render is offline and does not touch the
  survey.
- **Reorder honored.**  This is the CPU render, built before the GPU port (Phase B), so the
  science can be validated first.
- **SymPy:** `docs/theory/algebra/shepard1968-weight.py` verifies Shepard's compact-support
  weight is continuous and C1 at both breakpoints, with `s(r/3) = 3/r`, `s'(r/3) = -9/r^2`,
  joining the zero tail smoothly.  The radius is the density radius `pi r^2 = 7 A / N`.
- **Tests:** `test_archive_render.py`, 9 tests: the weight support, the radius formula, render
  shape, single-elite constancy, boundedness (a weighted average stays within the data range),
  blank beyond support, empty archive, `z` down-weighting, and a survey-archive integration.
  967 pass.
- **Deferred to C2:** the multi-gene MDS projection of pooled elites into a unified frame.

## D-063 - MAP-Elites validation and keep decision (Phase D)

- **What:** `notebooks/elites.py` runs the elite engine end to end on the three 12-taxon genes,
  renders the elite maps with Shepard interpolation, and compares head-to-head against the
  metadynamics baseline (`run_surface`) on the same data.
- **Result:** the elite engine finds a better tree in all three genes (geneA -4709.2 vs -4711.2,
  geneB -4801.6 vs -4813.0, geneC -4727.7 vs -4735.4), all three auto-halt near 50k variations,
  and it uses a fraction of the machinery: no bias surface, no well-tempered schedule, no
  temperature, no acceptance ratio, no elevation bands, no move modes, no map-fidelity gate.
  Wall-time is 72 s on CPU against 32 s on GPU for metadynamics; the elite engine has no GPU path
  yet, which Phase B adds.
- **Decision: keep.**  Proceed to the GPU port (Phase B), then the cleanup and release (Phase E,
  `v0.20.0`).  None of the kill criteria were triggered: the archive fills and converges, the
  map is better, and CPU-GPU parity is a Phase B target rather than a demonstrated failure.
- **No src or test changes in this step.**  Phase D is the validation and the decision; the
  notebook is the artifact.

## D-064 - GPU archive placement primitive (MAP-Elites Phase B, part 1)

- **What:** `gpu_archive.py` carries the device-resident archive placement.  A batch of
  candidates (niche, fitness, state) is merged with three small kernels: seed each niche's
  packed best from the incumbent fitness at a sentinel slot; reduce with a single packed
  `atomicMax` over `(ordered_fitness << 32) | candidate_index`; then the winner per niche writes
  its fitness and state and appends a newly filled niche to the key list with an atomic counter.
  A candidate must strictly beat the incumbent to win; candidate ties break to the larger index.
- **Why packed:** one atomic per candidate settles the winner deterministically, so the
  expensive evaluation (part 2) stays race-free and the only racy work is this small isolated
  pass.  `libdevice.float_as_int` gives the order-preserving float32-to-uint32 map (negatives
  flip all bits, non-negatives set the sign bit), confirmed by round-trip.
- **Isolation:** the placement runs on a generic float state buffer, so the logic is tested
  without any Felsenstein or tree state.  Part 2 replaces the state buffer with the real tree
  arrays and adds the walk kernel.
- **Gate:** 7 tests match a CPU reference that mirrors the packed semantics (new niches,
  candidate beats incumbent, incumbent holds, candidate tie break, winner-only state write, key
  bookkeeping, and a 5000-candidate heavy-collision case).  `compute-sanitizer` memcheck reports
  0 errors and racecheck reports 0 hazards on the atomics.  974 pass.

## D-065 - GPU elite-archive survey: the walk kernel and its driver (MAP-Elites Phase B, part 2)

- **What:** `gpu_walk.py` adds the device walk kernel and the host driver `run_archive_gpu`.
  A batch selects an occupied niche for each of `M` blocks, copies that niche's elite tree into
  the block's chain, and runs `K` unconditional tree moves. Each step writes one candidate
  (niche, log-likelihood, flat tree state). The batch merges into the device archive by the B1
  packed-atomicMax placement (D-064). The host loops walk then place. It halts on the same
  discovery-saturation signal as the CPU survey. `archive.py` now exposes `_windowed_rates` and
  `_survey_converged`, so the CPU and GPU loops read one halt implementation.
- **Lean kernel.** The walk is unconditional (`beta=0`). It has no bias potential, no Metropolis
  acceptance, and no move modes, so a step never rejects and the kernel needs no state save or
  restore. A full Felsenstein runs each step, so the log-likelihood is a pure function of the tree
  state. The forward device moves rebuild `node_order` and the leaf counts on their own, so the
  walk relies on that each step. The module vendors `_barycentric_device` and
  `_recompute_p_mat_device`, so it does not depend on the metadynamics modules that Phase E removes.
- **Flat archive state.** A niche's elite is a float32 vector of length `7*n_nodes + 4`: the seven
  per-node arrays (`parent`, `left_child`, `right_child`, `edge_len`, three `ref_len_by_node`) and
  the four scalars `A, B1, B2, B3`. This is exactly B1's generic float `state` buffer, so the
  placement is reused unchanged. An off-grid step routes to a sink niche with an empty fitness, so
  it never wins and needs no host-side guard.
- **Shared leaf order.** `init_chain_trees_2d` carries one tip-partials array and one
  leaf-global-index array, both from `tree0`, so every chain must share one leaf order. The three
  anchors have different leaf orders. `run_archive_gpu` relabels every seed tree to one shared
  order before init. The relabel re-indexes leaf nodes only. The topology, the taxa, the branch
  lengths, and the label-based CBS do not change. Without the relabel, a chain seeded from another
  anchor reports the likelihood of a relabeled tree, off by tens of nats.
- **K = 1 with large M, settled by measurement.** The design map assumed short K-step walks would
  help GPU use through incremental Felsenstein reuse. The walk does a full Felsenstein each step,
  so persistence amortizes nothing. Wall-time is flat in K (about 1.7 s for 120k variations at
  every K on the 8-taxon synthetic). Large K starves occupancy and lets the unconditional walk
  drift downhill off the elite set, so the per-niche elites degrade. The mean per-niche gap to the
  CPU archive is -1.6 nats at K=1, -3 at K=4, -14 at K=8, and -21 at K=16. K=1 with M=512
  reproduces the CPU archive and is vanilla batched MAP-Elites (mouret2015mapelites, Section 9.2).
  K stays a knob for a future dirty-path Felsenstein. New constants `ARCHIVE_WALK_M`,
  `ARCHIVE_WALK_K`.
- **Gate:** `test_gpu_walk.py`, 15 tests. The seed-eval kernel log-likelihood matches the CPU
  pruning to float32. The survey fills, ratchets, and matches the CPU archive on coverage, best
  log-likelihood, and the per-niche elite envelope at K=1. It auto-halts on the synthetic data and
  reports not-converged under a short budget or a forced full run. `compute-sanitizer` memcheck
  reports 0 errors and racecheck reports 0 hazards over the whole walk-and-place loop. 989 pass.

## D-066 - Chart coordinate helpers (utils.py)

- **What:** `utils.py` adds vectorized coordinate helpers for chart data.
  `barycentric_to_cartesian` and `cartesian_to_barycentric` map between the
  barycentric chart pair `(lambda1, lambda2)` and the true Euclidean CBS plane
  `(x, y)` through the affine map `(x, y) = lambda1 P1 + lambda2 P2 + lambda3 P3`.
  `out_of_plane_residual` returns the residual `z` from the three CBS distances.
  `anchor_corners` and `triangle_path` give the anchor-triangle overlay in either
  coordinate system.  `elite_arrays` and `elite_frame` extract an `EliteArchive`
  into aligned NumPy columns or a pandas or polars dataframe.
- **Why:** barycentric coordinates plotted on orthogonal axes draw the anchor
  triangle as a right isoceles triangle, which is a shear of the true scalene
  shape.  The barycentric math (`anchor_triangle.barycentric`,
  `gpu_walk._barycentric_device`) already uses the real anchor positions, so the
  right-triangle form is only a display choice, never an assumption in the
  survey, the CBS distances, the niche assignment, or the likelihoods.  These
  helpers make the conversion one call for HDF5, matplotlib, and dataframe work.
- **Vectorized and permissive inputs.**  Every coordinate argument accepts a
  scalar, a list, a NumPy array, or a pandas or polars Series and returns NumPy
  output.  The anchor argument accepts an `AnchorTriangle` or a `(3, 2)` array of
  the three points, so data loaded from HDF5 needs no triangle object.
- **SymPy:** `docs/theory/algebra/barycentric_cartesian.py` verifies the forward
  corner map `(1,0)->P1, (0,1)->P2, (0,0)->P3`, that `cartesian_to_barycentric`
  is the exact inverse, and that the trilateration residual satisfies `c = -h^2`,
  so `z` recovers the perpendicular lift.
- **Tests:** `test_utils.py`, 16 tests: round-trip identity, broadcasting, Series
  input, the raw-point-array anchor form, residual recovery, the overlay helpers,
  and the archive extractors on both dataframe backends.  1006 pass.

## D-067 - Log-likelihood domain gate for the elite survey

- **What:** `run_archive` and `run_archive_gpu` gain an optional log-likelihood
  gate.  A variation creates a niche only when its tree is within `logl_margin`
  nats of the best tree found (a relative floor that follows the best) or scores
  at least `logl_floor` (an absolute floor).  The two are mutually exclusive.
  Seed trees are placed ungated.  `utils.usable_mask` clips an elite set to the
  usable domain offline, on a log-likelihood floor and an optional out-of-plane
  residual ceiling.
- **Why:** the rectangular niche window is an arbitrary domain that clips
  exploration at a coordinate box.  The log-likelihood level set is the real,
  data-driven domain, and it is a closed contour because the log-likelihood falls
  monotonically away from the peak.  The gate lets the survey overshoot the usable
  region with a generous margin, then the usable domain is clipped offline.  A
  single margin overshoots both the usable log-likelihood band and the acceptable
  `z` band, because a usable niche always has good log-likelihood.  The absolute
  floor gives a common domain across genes.
- **Measured:** on geneA (12 taxa) with a generous box, `logl_margin=100` cut the
  survey from 57224 niches in 32 s to 13827 niches in 13 s, with the deepest
  elite exactly at the -100 floor, against -1374 without the gate.
- **Next:** the box still bounds the device allocation and can clip the contour on
  one side (the run above still reached the box edge in one direction).  The
  rectangular domain pathway is a design mistake and is removed next; the gate is
  the sole domain, on an unbounded grid.
- **Tests:** `test_archive.py::TestLogLGate` (margin shrinks the domain and lifts
  the floor, absolute floor bounds the walk niches, mutual exclusion),
  `test_gpu_walk.py::TestLogLGate`, and `test_utils.py::TestUsableMask`.  1016 pass.

## D-068 - Remove the rectangular domain; the log-likelihood gate is the sole domain

- **What:** the elite archive is now an unbounded grid.  `EliteArchive` is
  parameterized by `cell` (niche side) and `origin`, and `niche_of` always
  returns a key, so there is no chart window.  `run_archive` and `run_archive_gpu`
  take `cell` instead of `n_grid/lo/hi`, and the log-likelihood gate defaults on
  (`logl_margin = ARCHIVE_LOGL_MARGIN`), so the domain is always the data-driven
  contour.  Render extents and `elevation_grid` come from the filled bounding box.
- **Why:** the rectangular niche window was an arbitrary domain.  It clipped
  exploration at a coordinate box, and no fixed box reliably contains the
  log-likelihood contour: D-067 showed a generous box still clipped one side.  The
  log-likelihood level set is the real domain.  It is closed, because the
  log-likelihood falls away from the peak, and it is per-gene.
- **GPU allocation.**  The device placement needs a dense array, so the GPU keeps
  an internal allocation of half-width `ARCHIVE_GPU_EXTENT` around the origin.
  This is a memory bound, not a domain: the gate stops the fill inside it, and the
  survey warns if the filled region reaches the allocation edge (the contour
  exceeds the extent).  The CPU archive is truly unbounded.
- **Constants:** `ARCHIVE_N_GRID`, `ARCHIVE_LO`, `ARCHIVE_HI` removed;
  `ARCHIVE_CELL` and `ARCHIVE_GPU_EXTENT` added.
- **API:** `EliteArchive(cell, origin)` gains `niche_center`, `index_bounds`,
  `filled_bounds`, and an `elevation_grid` over the filled bounding box.
  `evaluate_gpu` returns `(logL, ij)` with archive niche indices.
- **Tests:** the elite tests move to `cell`; the CPU/GPU parity uses a larger
  gated domain so the soft contour boundary is a small fraction of the niches and
  the niche sets agree.  `compute-sanitizer` memcheck and racecheck clean on a
  cell-based gated run.  1016 pass.

## D-069 - Plotting interface: archive accessors and Shepard as a utility

- **What:** `EliteArchive` gains analysis accessors: `points(coords)` returns the
  scattered elite `(x, y, logL, z)` arrays, `frame(anchors, backend)` returns a
  tidy pandas or polars dataframe, and `surface(n, coords, anchors)` returns
  `(X, Y, Z)` meshgrids ready for `ax.contourf(X, Y, Z)`, in barycentric or
  Cartesian coordinates, with one call.  The Shepard interpolation moves to
  `utils.shepard_grid`, a standalone utility, with `density_radius` and the
  compact-support weight.  The image-rendering module `archive_render.py`
  (`render_elevation`, `elite_points`) is removed.
- **Why:** hifuku should compute and return arrays and dataframes, not render
  images.  Downstream plotting and analysis belong to conventional tools (polars,
  pandas, matplotlib, seaborn).  A caller now gets a contour-ready grid in either
  coordinate system from a single accessor, and the interpolation is a reusable
  function rather than a baked-in raster.
- **Tests:** `test_utils.py::TestShepard` (weight, density radius, single-value
  constancy, boundedness, blank beyond support, `z` down-weight, empty) and
  `test_archive.py::TestAccessors` (points in both frames, cartesian needs
  anchors, frame, contour grid in both frames, empty raises).  1021 pass.

## D-070 - Scale-invariant halt for the log-likelihood-gated survey

- **What:** the discovery-saturation halt now uses scale-invariant rates.
  Coverage is the fractional growth of the filled set per batch (new niches
  divided by the filled count); precision is the mean per-niche elite gain per
  batch as a fraction of the elite range.  Both divide by the filled count, so
  they settle toward zero on any domain size.  ``ARCHIVE_COVERAGE_EPS`` and
  ``ARCHIVE_PRECISION_EPS`` are recalibrated to the relative scale (2e-4, 1e-4).
- **Why:** the absolute new-niches-per-batch rate was calibrated for the old
  rectangular box (about 130 niches).  On the unbounded log-likelihood-gated grid
  (cell 0.02, margin 100, about 15000 niches) the domain has a long soft boundary
  that trickles new niches indefinitely, so the absolute rate plateaued above the
  threshold and the survey never halted (halt_iter -1).  A fractional rate settles
  regardless of domain size, so one pair of thresholds fits any cell and margin.
- **Measured:** on geneA (12 taxa, cell 0.02) the survey now halts at about 894k
  variations with 10590 niches, the peak long since found at -4709.1, where before
  it ran the full budget without halting.
- **Tests:** the CPU and GPU convergence tests and the reliability tests pass at
  both the small (8-taxon, margin 15) and large domains.  1021 pass.

## D-071 - Streaming/checkpointed GPU survey loop

- **What:** `run_archive_gpu` launches `ARCHIVE_STREAM_CHECK` walk-and-place pairs
  back to back on the default stream with no host sync inside the interval, the
  interval's assigns uploaded once and the gate floor held fixed.  It then does
  one checkpoint: a single sync, one fitness copy, the per-batch-normalized
  interval stats, a refresh of the selectable keys and the running best, and the
  halt test.  The packed-placement scratch (`niche_best`) is preallocated in the
  archive dict and reused.  The halt is a debounce: it converges after
  `ARCHIVE_STREAM_HALT` consecutive checkpoints whose coverage and precision rates
  are both below threshold.
- **Why:** a profile (nsys) showed the walk kernel is 94.6% of GPU time but about
  60% of the loop wall was per-batch host bookkeeping (a sync and three ~640KB
  D2H copies for keys and the before/after fitness).  Moving the bookkeeping to
  periodic checkpoints lets the interval's kernels run back to back.  Reusing
  `niche_best` removes a `cudaMalloc` per placement that synchronized the device.
  A debounce halt is steadier than one long windowed average on the gated
  domain's trickling soft boundary: a lone spike resets it, a sustained lull fires
  it.
- **Measured:** host round-trips in the loop drop about eightfold (per batch to
  per checkpoint) and the interval kernels overlap.  The total wall improves
  modestly, since the per-checkpoint fitness copy and host stats, plus the
  one-time chain setup and the final tree reconstruction, still bound it.
- **Correctness:** CPU/GPU parity, convergence, and gate tests pass at small and
  large domains; `compute-sanitizer` memcheck and racecheck are clean on the
  back-to-back buffer reuse.  New constants `ARCHIVE_STREAM_CHECK`,
  `ARCHIVE_STREAM_HALT`.  1026 pass.

## D-072 - Unrooted branch-score metric

- **What:** The tree metric keys each split by its bipartition, not by one side's
  clade, and merges the virtual root's two child edges into one split.  A split
  key is min(clade_xor, full_xor ^ clade_xor): clade_xor is the XOR of a per-leaf
  value over the leaves below a node, and full_xor is the XOR over all leaves, so
  a clade and its complement key the same.  The two root-child edges are the two
  halves of one unrooted split, so their lengths sum in the reference table, and
  the distance adds 2 * a * b to the per-node A at evaluation (a, b the root-child
  edge lengths).  The device computes full_xor from the leaf table in
  split_key_device; the walk and eval kernels apply the A merge from the root
  (node n_nodes - 1).  The metric code moved into a `metric` package (splits,
  branch_score, device).
- **Why:** the rep is rooted but the root is arbitrary (no outgroup, no monophyly
  input), so a clade-keyed score depended on it.  CBS(t, reroot(t)) was nonzero,
  which breaks the metric identity axiom, and the NJ anchors each carry their own
  root, so anchor and chain splits were compared across mismatched rootings.
- **Measured:** two rootings of one unrooted tree now give distance 0, and one NNI
  is the unrooted Robinson-Foulds count 2, not the clade count 4.  The reference
  table holds one entry per unrooted split (n_nodes - 2).
- **Correctness:** a SymPy script verifies the root-edge merge, the XOR key's
  side-independence, and that two rootings collapse to one split vector.  The CPU
  and GPU distances agree (parity tests pass).  compute-sanitizer memcheck and
  racecheck are clean on the walk survey.  1040 pass.

## D-073 - Normalized branch-score metric on the chart and the GPU

- The tree metric is `d^2 = (1-w) CBS^2/C_ref + w RF/R_ref`.  The weight `w` in
  [0, 1] sets topology (Robinson-Foulds) against branch length (clade branch
  score).  `C_ref` and `R_ref` are the mean CBS^2 and RF over the anchor set, so
  `w` means the same across datasets.  The chart owns a metric instance:
  `AnchorTriangle.from_anchors` builds and validates the chart and stores the
  metric; the plain constructor stores precomputed geometry.  The former
  `validate_anchors` function and the `metric=` override parameters are gone, so
  a tree cannot be placed under a metric inconsistent with its chart.  The GPU
  computes the RF term from a shared-split count with root-pair dedup, folded
  into the squared distance in every kernel (archive walk, eval, and the surface
  kernels before their removal).
- **Why:** the additive generalized form left `alpha` an open-ended per-flip cost
  that changed the absolute scale.  The normalized weight is bounded and portable.
  A raw-versus-normalized fork would let a tree be charted under one metric and
  measured under another.
- **Measured:** at `w = 0` the metric is the pure branch score; at `w = 1` a
  four-taxon chart collapses to the discrete Robinson-Foulds topology.  The GPU
  niche matches the CPU oracle at `w = 0.5` for topologically varied trees.
- **Correctness:** SymPy verifies the weighted-L2 form, the w-limits, portability
  under branch rescaling, and the RF shared-split identity.  compute-sanitizer
  memcheck is clean on the new device code.  1043 pass.

## D-074 - Remove the two superseded survey engines

- The elite-archive (MAP-Elites) survey replaces both earlier engines: the 1D
  field metadynamics engine (field, embedding, reweighting, metadynamics,
  convergence, diagnostics, gpu_metadynamics, anchor_tree) and the 2D
  metadynamics surface engine (surface, gpu_surface, kernel_particle, interest,
  modes, convergence2d).  Fourteen modules, twenty-one test files, nine API doc
  pages, four completed plans, and three notebooks leave the tree.  `chain_tree`
  loses its dead 1D functions; `analysis2d` loses its bias diagnostics; `cli`
  reduces to a skeleton pending the survey command; the docs retarget the
  archive engine.  Removed source and the surface HDF5 schema note are filed in
  the untracked `attic/`, indexed by `attic/MANIFEST.md`.
- **Why:** the two engines were dead or superseded, still wired to the CLI, the
  docs, and the notebooks.  They were construction rubble around the shipped
  engine.
- **Measured:** `src/hifuku` goes from 34 to 20 modules; the branch removes about
  20,000 lines net.  The keeper suite is green at every step.
- **Correctness:** the current engine is independent of the removed lineage
  (verified by import graph); the full suite passes and `mkdocs build` succeeds
  with no broken references.  See PLAN_CLEANUP.md.

## D-075 - Survey command and the archive HDF5 schema

- The elite-archive engine gains a `survey` command, an `inspect` command, and a
  self-contained HDF5 format read and written by `survey_io.py`.  `survey` takes
  three alignments, builds one chart from their NJ anchors, surveys each gene on
  it, and writes one file.  The schema (`field_type="survey"`, `schema_version=1`)
  is tiered: a global namespace, a gene tier, an anchor graph, and a chart tier,
  so more than three genes and more than one chart fit later without a schema
  break.  Every niche's elite tree is stored as newick, so any elite is a real
  tree offline.  `load_survey` rebuilds the namespace, the chart and its metric,
  and one `EliteArchive` per gene; `EliteArchive.tree_at` parses an elite's tree
  on first access, so a large survey opens fast.  Provenance records the author
  (or the system user), the host, the os, the Python, numba, and cuda versions,
  the git SHA, and the input checksums.  A `description` field takes a free-form
  note.
- **Why:** the archive engine had no entry point and no on-disk format.  The
  earlier surface schema was tied to the removed engine and was filed in the
  attic.  A fresh format organized around the science (genes, a chart, per-gene
  maps) serves analysis better than one organized around the engine.
- **Measured:** a three-gene survey on the synthetic dataset writes a file that
  `inspect` reads and `load_survey` round-trips: the niches, log-likelihoods,
  out-of-plane residuals, chart geometry, metric, and elite trees all match.
- **Correctness:** each task was reviewed against its brief.  A review found that
  `len(tree.names)` is the node count, not the taxon count; the `inspect` taxa
  line now uses `n_leaves`, and a `test_tree_semantics.py` suite locks the tree
  invariants so the footgun is caught.  The full suite passes (489).  See
  PLAN_SURVEY_IO.md.

## D-076 - Retarget the theory documentation to the elite-archive engine

- The theory documentation still described the removed metadynamics engines.  The
  old `docs/theory/index.md` moves to the attic.  A new theory index describes the
  current design: illumination (MAP-Elites) search, the elite-archive survey and
  its discovery-saturation halt, the likelihood as the map elevation, the
  substitution models, the normalized branch-score metric, the three-anchor chart
  with barycentric trilateration, the out-of-plane residual, and Shepard
  rendering.  Twenty removed-engine literature mini-reviews and three bias-surface
  SymPy scripts move to the attic.  Six surviving mini-reviews lose their
  removed-engine framing.  Eleven new mini-reviews come from their source papers,
  including the MAP-Elites paper with a quality-diversity context section.
  `naming.md` now connects phylogenetics and quality-diversity, and adds a table
  for the words that carry two meanings.  The README and the documentation
  bibliographies lose the stale removed-engine citations.  The reference database
  stays unchanged.
- **Why:** the code and the CLI already use the elite-archive engine.  The
  scientific narrative still described the removed metadynamics engine.  Quality-
  diversity search borrows biology's words, so the narrative must mark which
  meaning it uses.
- **Measured:** `mkdocs build` is clean, with no broken cross-references.  The
  literature set drops from 52 mini-reviews to 32.  No document cites a removed
  engine.
- **Correctness:** every rewritten mini-review comes from its source paper, read
  before the writing, per the CLAUDE.md literature rule.  The two book sources
  (Jukes and Cantor 1969, Kimura 1983) use a PubMed secondary source for the
  narrow result the code uses.  See PLAN_THEORY_CLEANUP.md (atticked).
