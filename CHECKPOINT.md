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

pending:
  Scaleable GPU redesign — see SCALEABLE_SPEC.md. Decisions D-013 through D-018
  recorded in DECISIONS.md (2026-06-16). No code written yet for this redesign.

next_action: Begin obstacle #1 from SCALEABLE_SPEC.md — GPU-native tree mutation.
  Specifically:
    1. Amend D-010 in moves.py: replace Newick round-trip with node_order array (D-018)
    2. Implement flat-packed mutable chain-tree struct as GPU-resident arrays
    3. Implement nni_device(), branch_slide_device(), branch_scale_device() as
       @cuda.jit device functions operating on flat-packed arrays
    4. Implement propagate_dirty() and update_node_order() as device functions

  After obstacle #1: GPU RNG (xorshift64 per-chain) → dirty-path Felsenstein
  → cooperative-groups K-step kernel → scalar trajectory recording → bias grid on GPU.

invariants_touched:
  D-006: quarimo array layout as HifukuTree design pattern
  D-007: Felsenstein traversal order for quarimo layout
  D-008: GPU kernel parallelism design
  D-009: Tree embedding - patristic/topological flat vectors
  D-010: MCMC move design
  D-011: Well-tempered metadynamics engine design
  D-012: LikelihoodField commensurability pre-registration contract

known_issues: none

last_tag: v0.6.0
