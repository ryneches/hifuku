# Hifuku - Checkpoint

phase: 6 - Field assembly and HDF5 serialization (COMPLETE)

done:
  - 353b554  _version.py removed from git tracking (fix hatch-vcs)
  - src/hifuku/taxa.py - TaxonTable (global taxon namespace), AlignmentIndex
    (local↔global mapping, build_mask)
  - src/hifuku/alignment.py - load_alignment: FASTA/PHYLIP → Alignment
    (seq_type, patterns uint8, weights int32, site-pattern compression)
    DNA 4-bit encoding (Ref: ayres2019beagle3); AA 0-based 20-state encoding.
  - src/hifuku/tree_io.py - HifukuTree (quarimo array layout, D-006),
    read_tree, Newick parser (iterative/stack-based, Ref: quarimo),
    Newick writer (explicit-stack, no recursion limit),
    restrict (degree-2 collapse, edge length summation)
  - src/hifuku/substitution.py - JC69 and GTR eigendecomposition (scipy.eigh
    via symmetrisation), EigenDecomp.p_t(t) → float64 transition matrix.
    Rate normalization (mean rate = 1). Ref: felsenstein1981pruning,
    tavare1986gtr, fourment2025torchtree.
  - src/hifuku/pruning.py - log_likelihood(tree, alignment, model):
    Felsenstein peeling recursion. Traversal: tips 0…n_leaves-1, internals
    n_nodes-2…n_leaves (reversed pre-order = post-order, D-007), root last.
    float32 partials, per-node per-pattern rescaling (Ref: ayres2019beagle3),
    float64 log-scale accumulation.
  - tests/test_phase1.py - 56 tests covering TaxonTable, AlignmentIndex,
    tree parsing, polytomy binarisation, Newick round-trip, restriction
    correctness, DNA/AA alignment loading, pattern compression
  - tests/test_phase2.py - 34 tests: JC69/GTR shape/normalization/detailed-
    balance, P(t) vs scipy.linalg.expm, tip partial LUT, log_likelihood
    validated against closed-form (2-taxon) and expm reference (3/4-taxon
    balanced and caterpillar), long-branch rescaling, weights, error paths.
  - src/hifuku/embedding.py - TreeEmbedding dataclass; embed() builds
    patristic + topological flat global-namespace vectors (NaN for absent
    taxa); masked_distance() over co-observed coords; collective_variable()
    = masked_distance(embed(T), ref_emb). O(n) depth arrays via quarimo
    node order (D-009). Ref: billera2001bhv, robinson1981rf.
  - tests/test_phase4.py - 29 tests: index helpers, patristic/topo
    distances on known topologies, restriction-invariance (2 topologies),
    label-awareness (3 tests), zero-length internal edges, masked_distance
    geometry, CV zero/positive/monotone/subset. 142/142 total tests pass.
  - D-009 recorded in DECISIONS.md
  - tag: v0.4.0  (Phase 4)
  - src/hifuku/gpu_pruning.py - log_likelihood_gpu: numba.cuda kernel
    _pruning_node_kernel (one thread/pattern, 4 states per thread, float32
    partials on device, float64 log_scale on device, host reduction D-004).
    Grid: ceil(n_patterns/128) × 128 threads. Traversal D-007 (host loop).
    P matrices precomputed float32 (n_nodes,4,4), indexed by child node id.
  - tests/test_phase3.py - 17 tests: CUDA availability, GPU vs CPU oracle
    (JC69 + GTR, 2–5 taxa, long branches, >128 patterns), error paths.
  - 113/113 tests pass (6+56+34+17)
  - D-008 recorded in DECISIONS.md
  - tag: v0.2.0  (Phase 2)

  - src/hifuku/moves.py - MCMC tree moves: nni_move (symmetric, log_hr=0),
    spr_move (exact Hastings via n_valid_prune ratio, _N recursive helper),
    branch_scale_move (global exp(U) scaling, Jacobian log_hr),
    branch_slide_move (single branch Normal slide, symmetric log_hr=0).
    All topology moves round-trip via Newick to restore quarimo ordering (D-006).
    Ref: minh2020iqtree2 (NNI/SPR framework). D-010.
  - src/hifuku/metadynamics.py - BiasGrid (1-D well-tempered Gaussian grid,
    linear interp, deposit(), height_at()), Walker (cached logL/s, __post_init__),
    _step() (biased MH acceptance, Gaussian deposition after accept/reject),
    run_walkers() (multi-walker loop, shared bias, Trajectory output). D-011.
  - src/hifuku/reweighting.py - tiwary_weights (exp(+V_bias/kT) normalized),
    free_energy_profile (reweighted histogram F(s), NaN for empty bins, shifted
    to min=0), concat_trajectories (multi-walker merge). D-011.
  - tests/test_phase5.py - 44 tests: TestMoves (14), TestBiasGrid (8),
    TestWalker (5), TestMultiWalker (5), TestReweighting (7), TestValidation (5).
    Fixed-seed reproducibility verified. Smoke test on minimal_4taxon dataset.
    186/186 total tests pass.
  - D-010 and D-011 recorded in DECISIONS.md.
  - tag: v0.5.0  (Phase 5)

  - src/hifuku/field.py - LikelihoodField dataclass (per-alignment deliverable):
    taxon_names (global namespace snapshot), alignment_labels, embeddings
    (n_samples, n_pairs) float64 with NaN for absent taxa, logL, weights
    (Tiwary-Parrinello), s_history, bias_history, accepted, fe profile,
    bias grid state, provenance. is_commensurable_with() checks taxon_names equality.
    run_field(): multi-walker loop calling _mstep + embed at each step, captures
    all arrays, computes tiwary_weights + free_energy_profile at end.
    save_field() / load_field(): HDF5 via h5py (groups: namespace/, samples/,
    free_energy/, bias_grid/); embeddings gzip-compressed.
    Commensurability contract (D-012): caller must pre-register all ref trees
    into shared TaxonTable before calling run_field for any gene.
  - tests/test_phase6.py - 36 tests: TestLikelihoodField (8), TestSaveLoad (5),
    TestFieldProperties (11), TestRunField (3), TestMultigene (9).
    Multigene parallel and nonparallel scenarios on multigene_overlap dataset.
    222/222 total tests pass.
  - D-012 recorded in DECISIONS.md.
  - tag: v0.6.0  (Phase 6)

  - src/hifuku/anchor_tree.py - AnchorTree (immutable RMQ-CSR anchor tree):
    GPU-resident d_ref_flat (float32, all leaf-pair distances), R_ref (per-leaf row
    sums), C_ref (scalar, sum d_ref^2), ref_cross_children (for delta-B after NNI).
    Euler-tour + precomputed patristic distances from pruning.py oracle. D-014.
  - src/hifuku/chain_tree.py - ChainTrees (M GPU-resident mutable chain trees):
    flat-packed parent/lc/rc/edge_len/partials/scratch arrays per chain; auxiliary
    statistics subtree_depth_sum, subtree_leaf_cnt, leaf_row_sum, A, B, log_L;
    explicit node_order (n_internal x 3) post-order list; xorshift128+ rng_state.
    Device functions: nni_device, branch_slide_device, branch_scale_device, spr_device,
    _rebuild_node_order_dfs_device. D-014, D-015, D-018.
  - src/hifuku/gpu_metadynamics.py - Three-kernel loop (D-A9):
    snapshot_kernel, kstep_kernel_dna, kstep_kernel_aa (tree variants),
    deposit_kernel. run_chains() host loop. SCALARS/TREES/FULL record modes (D-A10).
    DNA and AA 4-kernel variants for tree and scalar alignment types.
    Full Felsenstein into scratch buffer; accept = commit scratch → partials;
    reject = no-op (scratch discarded). D-A7 protocol.
  - field.py rewired to GPU path (device='cuda') via run_chains(); CPU path retained
    as permanent device='cpu' path. HDF5 schema v2 (D-010, SCALEABLE_SPEC.md).
  - tests/test_anchor_tree.py, tests/test_chain_tree.py, tests/test_gpu_metadynamics.py
    - 371 tests pass, covering anchor RMQ, GPU move correctness, kernel integration,
    CPU/GPU cross-validation, TREES/FULL record modes, SPR device function.
  - Bug D-019 (2026-06-17): NNI node_order post-order corruption when C_node is an
    internal node with row index > u's row (partial path update invalid). Fix: replace
    all quarimo-index or partial-path node_order rebuilds with _rebuild_node_order_dfs_device
    in nni_device (chain_tree.py) and all NNI/SPR rollback paths (gpu_metadynamics.py,
    4 kstep kernels). Regression test: test_nni_node_order_valid_post_order (TestNNIDevice).
  - tag: v0.8.0  (Scaleable GPU implementation, spec complete)

pending:
  - Dirty-path Felsenstein optimization (SCALEABLE_SPEC.md Obstacle 2): currently full
    Felsenstein into scratch buffer; dirty-path would reduce to O(depth x n_patterns).
  - Multi-anchor ordination system (SCALEABLE_SPEC.md Obstacle 4): deferred.

next_action: Evaluate convergence diagnostics on real data (geneA/B/C fields).
  geneB weight degeneracy (all weights ~equal) indicates insufficient s-range exploration;
  consider adjusting sigma_G or s_max for that gene.

invariants_touched:
  D-006: quarimo array layout as HifukuTree design pattern
  D-007: Felsenstein traversal order for quarimo layout
  D-008: GPU kernel parallelism design
  D-009: Tree embedding - patristic/topological flat vectors
  D-010: MCMC move design
  D-011: Well-tempered metadynamics engine design
  D-012: LikelihoodField commensurability pre-registration contract
  D-013 through D-019: Scaleable GPU redesign decisions

known_issues:
  - geneB bias saturation: all Tiwary-Parrinello weights are approximately equal (~2.81e-6),
    indicating the accumulated bias is flat across the sampled s range [0, 0.527]. The
    metadynamics cannot push chains beyond s~0.5 for this gene; free energy reconstruction
    for geneB is effectively unweighted. More rounds or a rescaled s coordinate may help.

last_tag: v0.11.0

---

## Phase 7 (2D CV) progress

```
current step: COMPLETE
last green:   E4 @ 835 pass (v0.11.0)

steps:
  0.1 done D-020   0.2 done D-021
  A1 done D-022   A2 done D-023   A3 done D-023
  B1 done D-024   B2 done D-025   B3 done D-026  B4 done D-027
  C1 done D-028  C2 done D-029  C3 done D-030
  D1 done D-031  D2 done D-032  D3 done D-033  D4 done D-034
  E1 done  E2 done D-035  E3 done  E4 done

detours:
  D-006/D-007 deprecation: eliminated fragile arange(n_nodes-2,n_leaves-1,-1)
    post-order shortcut; replaced with HifukuTree.compute_node_order() everywhere.
    Fixed silent depth bug in embedding.py and crash in _n_to_tree. 611/611 pass.
```

---

## Phase 8 (cartographic redesign) progress

Plan: `PLAN_CARTOGRAPHY.md`. Elevation is measured `logL`; the bias is an exploration
diagnostic. Version bumps: patch per task, minor per phase, computed from the latest git
tag (`git describe --tags --abbrev=0`), never a hard-coded number.

```
current step: COMPLETE
next step:    (Phase 8 complete)
last green:   F4 @ v0.19.0

steps:
  0.1 done D-036   0.2 done D-037   0.3 done D-038
  A1 done D-039  A2 done D-040  A3 done D-041
  B1 done D-042  B2 done D-043  B3 done D-044  B4 done D-045
  C1 done D-046  C2 done D-047  C3 done D-048
  D1 done D-049
  E1 done D-050  E2 done D-051
  E3a done D-052  E3b done D-053  E4 done D-054
  F1 done D-055  F2 done D-056  F3 done D-057  F4 done D-059

deferred (Phase F): DONE D-058 - GPU in-loop map-fidelity monitor + auto-halt wired into
  _run_surface_gpu (v0.18.4).

detours:
  - stale site-packages install under A3: resolved D-041 (pip install -e . relinked src)
```

## MAP-Elites experiment progress

Plan: `PLAN_MAP_ELITES.md`. Branch `coverage-driven-policy`, off `main` at `v0.19.0`.
Replace the metadynamics engine with an elite archive; the metadynamics engine stays on
`main` as the fallback. Steps are committed but not tagged until the release or a merge, to
keep the tag namespace clean while the branch may be reverted.

```
current step: C2 (multi-gene MDS render) and E (delete metadynamics, release v0.20.0)
last green:   B2 done D-065 (GPU walk kernel + driver; K=1 default; sanitizer clean; 989 pass)

REORDER: validated the science on CPU (C1 render, D validation) before the GPU port (B).
Phase D verdict: KEEP.  The elite engine finds better trees in all three genes, auto-halts,
and is far simpler.

B1: device archive + packed-atomicMax placement, tested in isolation, sanitizer clean.
B2: gpu_walk.py adds the walk kernel and run_archive_gpu.  Unconditional walk (beta=0), no
    bias/MH/modes/save-restore; full Felsenstein each step.  Tree state flattens to B1's float
    buffer so placement is reused unchanged.  Every seed tree is relabeled to one shared leaf
    order (init_chain_trees_2d carries one tip-partials array).  DEFAULT K=1 with large M, set
    by measurement: a full Felsenstein per step gives no reuse to amortize, wall-time is flat in
    K, and larger K drifts off the elite set (per-niche gap to CPU: K=1 -1.6 nats, K=16 -21).
    K=1 == batched MAP-Elites and matches the CPU archive.  K stays a knob for a future
    dirty-path Felsenstein.

steps:
  0 done D-060   A done D-061   C1 done D-062   D done D-063
  B1 done D-064  B2 done D-065  C2 deferred   E todo

deferred (A2): hierarchical coarse-to-fine refinement; z-core reachable-set rule.
deferred (C2): multi-gene MDS render.  A much larger problem than the plan implies:
  cross-gene logL is not on one scale, the cross-gene tree metric is undefined when
  taxon sets differ, and an N-point MDS of the non-Euclidean (CAT(0)) tree space is
  not obviously stable.  Single-gene render (C1) stands.

post-B2 refinements (branch, not plan phases):
  D-066 utils.py: barycentric<->Cartesian conversions, z accessor, elite dataframe.
  D-067 log-likelihood domain gate (relative margin or absolute floor); usable_mask.
  D-068 removed the rectangular domain: unbounded cell-based grid, gate is the sole
    domain, GPU keeps an internal allocation as a memory bound only.  1016 pass.
```
