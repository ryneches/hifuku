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
