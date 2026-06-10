# Hifuku — Architectural Decision Log

Append-only. Each entry: date, decision, rationale.

---

## 2026-06-10 — Phase 0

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

### D-004: float32 partials + host float64 accumulation
Mandated by CONSTRAINTS.md §5 and HIFUKU_AGENT_PROMPT.md §1. GB10 has weak FP64;
bandwidth is the bottleneck, not FLOP. Per-node rescaling in float32; log-scale
factors and final site-logL reduction in float64 on host.

### D-007: Felsenstein traversal order for quarimo node layout (2026-06-10)
The quarimo array layout (D-006) assigns internal nodes in DFS pre-order within
block n_leaves…n_nodes-2: any ancestor of an internal node has a strictly smaller
index than that node. Reversing the block (iterating from n_nodes-2 down to n_leaves)
therefore processes every internal node after all of its internal children
(post-order / peeling order). Tips (0…n_leaves-1) are initialised as leaf partials
before the loop; root (n_nodes-1) is reduced last. This traversal is implemented in
pruning.log_likelihood() and is also used by _reference_logL() in the test suite.
Ref: felsenstein1981pruning (peeling/post-order requirement).
Ref: ayres2019beagle3 (rescaling per-pattern per-node, float32 partials).
